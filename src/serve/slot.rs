//! The model on the GPU. There is only one at a time.

use std::{
    collections::HashMap,
    ops::Deref,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
};

use llm::{
    Event, Model, ReplyStream,
    catalog::{self, Entry},
    nn::Device,
};
use serde_json::Value;
use tokio::{
    sync::{
        OwnedMutexGuard, OwnedSemaphorePermit, Semaphore,
        mpsc::{UnboundedReceiver, unbounded_channel},
    },
    task::{JoinHandle, block_in_place, spawn_blocking},
};

use super::error::ApiError;
use crate::{
    cli::Place,
    devices::{Devices, check_size},
    open,
};

/// More requests at once than any server can have
const MOST: u32 = 1 << 24;

/// A model that is ready
pub struct Running {
    pub entry: Entry,
    /// Its name in answers
    pub name: String,
    pub model: Model,
    /// The GPUs it is on
    devices: Vec<Device>,
}

/// The model for one request. It stays on the GPU until the request is done.
pub struct Lease {
    // Fields go in this order. When the last permit is back, nobody else has the model.
    running: Arc<Running>,
    _permit: OwnedSemaphorePermit,
}

impl Deref for Lease {
    type Target = Running;

    fn deref(&self) -> &Running {
        &self.running
    }
}

/// An answer that is being written. The model is free as soon as it is done, also if the client
/// takes its time to read.
pub struct Answer(UnboundedReceiver<llm::Result<Event>>);

impl Answer {
    pub fn new(mut events: ReplyStream, lease: Lease) -> Self {
        let (sender, receiver) = unbounded_channel();
        tokio::spawn(async move {
            loop {
                let event = tokio::select! {
                    event = events.recv() => event,
                    // The client is gone. This cancels the request.
                    () = sender.closed() => None,
                };
                let is_last =
                    !matches!(&event, Some(Ok(event)) if !matches!(event, Event::Done(_)));
                if is_last {
                    // Whoever reads the end can count on it.
                    drop(events);
                    drop(lease);
                    if let Some(event) = event {
                        let _ = sender.send(event);
                    }
                    return;
                }
                if event.is_none_or(|event| sender.send(event).is_err()) {
                    return;
                }
            }
        });
        Self(receiver)
    }

    pub async fn recv(&mut self) -> Option<llm::Result<Event>> {
        self.0.recv().await
    }
}

pub struct Slot {
    devices: Devices,
    place: Place,
    /// Another name for the model
    served_name: Option<String>,
    /// Whether the server was started for one model. Otherwise, requests decide which one runs.
    pub is_fixed: bool,
    /// Whoever has this can change the model. The others wait in order.
    turn: Arc<tokio::sync::Mutex<()>>,
    state: Mutex<State>,
    is_stopping: AtomicBool,
}

#[derive(Default)]
struct State {
    /// The model that requests get if the server is fixed
    chosen: Option<Entry>,
    /// Counts what `load` and `unload` were asked for. Only the last one matters.
    wish: u64,
    current: Option<(Arc<Running>, Arc<Semaphore>)>,
    /// Those that wait for the GPU, or are on their way
    loading: Vec<Entry>,
    /// The one that still answers its last requests
    leaving: Option<Entry>,
    /// Why a model could not be loaded
    problems: HashMap<String, Value>,
}

/// Where a model is
pub enum Stage {
    Away(Option<Value>),
    Loading,
    Loaded,
}

fn is_same(a: &Entry, b: &Entry) -> bool {
    std::ptr::eq(a.version, b.version)
}

/// Finds a model that is on this computer.
fn here(entry: Entry) -> Result<Entry, ApiError> {
    entry.here().map_err(|error| match error {
        llm::Error::NotHere(name) => ApiError::unknown_model(format!(
            "`{name}` is not on this computer. `ollm add {name}` or `POST /v1/models` downloads it"
        )),
        error => ApiError::unknown_model(error.to_string()),
    })
}

/// Finds a model in the list.
pub fn find(name: &str) -> Result<Entry, ApiError> {
    catalog::find(name).map_err(|error| ApiError::unknown_model(error.to_string()))
}

impl Slot {
    pub fn new(
        devices: Devices,
        place: Place,
        served_name: Option<String>,
        chosen: Option<Entry>,
    ) -> Self {
        Self {
            devices,
            place,
            served_name,
            is_fixed: chosen.is_some(),
            turn: Arc::default(),
            state: Mutex::new(State {
                chosen,
                ..State::default()
            }),
            is_stopping: AtomicBool::new(false),
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn stop(&self) {
        self.is_stopping.store(true, Ordering::Relaxed);
    }

    /// The model that requests get if the server is fixed, and its name for them
    pub fn chosen(&self) -> Option<(Entry, String)> {
        let entry = self.state().chosen.filter(|_| self.is_fixed)?;
        Some((entry, self.name_of(&entry)))
    }

    /// The model that is ready now
    pub fn current(&self) -> Option<Entry> {
        let state = self.state();
        state.current.as_ref().map(|(running, _)| running.entry)
    }

    /// The GPUs in use, or the CPU
    pub fn devices(&self) -> Vec<Device> {
        let state = self.state();
        let current = state.current.as_ref();
        let devices = current.map_or(self.devices.first(), |(running, _)| &running.devices);
        devices.to_vec()
    }

    /// The GPUs for a model. Fails if it is too large for them.
    fn devices_of(&self, entry: &Entry) -> Result<Vec<Device>, ApiError> {
        // The first use of a GPU takes a moment.
        let devices = block_in_place(|| self.devices.of(entry));
        check_size(entry, &devices).map_err(ApiError::too_large)?;
        Ok(devices)
    }

    fn name_of(&self, entry: &Entry) -> String {
        let served_name = self.served_name.clone();
        served_name.unwrap_or_else(|| entry.to_string())
    }

    /// Finds a model by one of its names. Without a version, the one that runs comes first.
    /// It can be one that is not on this computer.
    pub fn find(&self, name: &str) -> Result<Entry, ApiError> {
        let is_served = |served: &String| served.eq_ignore_ascii_case(name);
        let chosen = self.chosen().map(|(entry, _)| entry);
        if self.served_name.as_ref().is_some_and(is_served) {
            return chosen.ok_or_else(|| ApiError::unknown_model("no model is loaded"));
        }
        let entry = find(name)?;
        let mut first = self.current().into_iter().chain(chosen);
        let same = first.find(|first| std::ptr::eq(first.model, entry.model));
        if let Some(same) = same.filter(|_| !name.contains('@')) {
            return Ok(same);
        }
        match entry.here() {
            Ok(entry) => Ok(entry),
            Err(llm::Error::NotHere(_)) => Ok(entry),
            Err(error) => Err(ApiError::unknown_model(error.to_string())),
        }
    }

    pub fn stage(&self, entry: &Entry) -> Stage {
        let state = self.state();
        if state.loading.iter().any(|loading| is_same(loading, entry)) {
            return Stage::Loading;
        }
        let current = state.current.as_ref().map(|(running, _)| &running.entry);
        let mut here = current.into_iter().chain(&state.leaving);
        if here.any(|here| is_same(here, entry)) {
            return Stage::Loaded;
        }
        Stage::Away(state.problems.get(&entry.to_string()).cloned())
    }

    pub fn check_running(&self) -> Result<(), ApiError> {
        if self.is_stopping.load(Ordering::Relaxed) {
            return Err(ApiError::unavailable("the server is stopping"));
        }
        Ok(())
    }

    /// The model for a request. If the server is not fixed, this waits until it is there.
    pub async fn take(self: &Arc<Self>, name: &str) -> Result<Lease, ApiError> {
        self.check_running()?;
        if self.is_fixed {
            return self.take_chosen(name);
        }
        let entry = here(self.find(name)?)?;
        let turn = self.turn.clone().lock_owned().await;
        self.check_running()?;
        if let Some(lease) = self.lease(&entry) {
            return Ok(lease);
        }
        self.devices_of(&entry)?;
        // If this request goes away, the next one may want the same model.
        let slot = self.clone();
        let change = tokio::spawn(async move { slot.change(turn, Some(entry)).await });
        let _turn = change.await.map_err(|_| ApiError::broken())??;
        self.lease(&entry).ok_or_else(ApiError::broken)
    }

    fn take_chosen(&self, name: &str) -> Result<Lease, ApiError> {
        let Some((entry, known)) = self.chosen() else {
            return Err(ApiError::unknown_model("no model is loaded"));
        };
        let full = entry.to_string();
        let mut names = [&*full, &*entry.model.name, &*known].into_iter();
        if !names.any(|known| known.eq_ignore_ascii_case(name)) {
            let message = format!("`{name}` does not run here, only `{known}`");
            return Err(ApiError::unknown_model(message));
        }
        self.lease(&entry).ok_or_else(ApiError::loading)
    }

    fn lease(&self, entry: &Entry) -> Option<Lease> {
        let state = self.state();
        let (running, uses) = state.current.as_ref()?;
        if !is_same(&running.entry, entry) {
            return None;
        }
        Some(Lease {
            running: running.clone(),
            _permit: uses.clone().try_acquire_owned().ok()?,
        })
    }

    /// Starts to load a model, also if another one runs. The result comes later.
    pub fn load(
        self: &Arc<Self>,
        entry: Entry,
    ) -> Result<JoinHandle<Result<(), ApiError>>, ApiError> {
        self.check_running()?;
        let entry = here(entry)?;
        self.devices_of(&entry)?;
        let mut state = self.state();
        state.wish += 1;
        state.chosen = Some(entry);
        state.problems.remove(&entry.to_string());
        let wish = state.wish;
        let current = state.current.as_ref().map(|(running, _)| running.entry);
        if current.is_none_or(|current| !is_same(&current, &entry)) {
            state.loading.push(entry);
        }
        drop(state);
        let slot = self.clone();
        Ok(tokio::spawn(async move {
            let turn = slot.turn.clone().lock_owned().await;
            let is_wanted = slot.state().wish == wish && slot.lease(&entry).is_none();
            let result = if is_wanted {
                slot.change(turn, Some(entry)).await.map(drop)
            } else {
                Ok(())
            };
            let mut state = slot.state();
            let mut loading = state.loading.iter();
            if let Some(index) = loading.position(|loading| is_same(loading, &entry)) {
                state.loading.remove(index);
            }
            if result.is_err() && state.wish == wish {
                state.chosen = None;
            }
            result
        }))
    }

    /// Takes a model off the GPU, and waits until its last answers are done.
    pub async fn unload(self: &Arc<Self>, entry: Entry) -> Result<(), ApiError> {
        if matches!(self.stage(&entry), Stage::Away(_)) {
            return Ok(());
        }
        let wish = {
            let mut state = self.state();
            state.wish += 1;
            state.chosen = None;
            state.wish
        };
        let slot = self.clone();
        // This goes on if the client does not wait.
        let change = tokio::spawn(async move {
            let turn = slot.turn.clone().lock_owned().await;
            if slot.state().wish == wish && slot.lease(&entry).is_some() {
                slot.change(turn, None).await?;
            }
            Ok(())
        });
        change.await.map_err(|_| ApiError::broken())?
    }

    /// Replaces the model. The old one goes first, because there is rarely room for both.
    async fn change(
        &self,
        turn: OwnedMutexGuard<()>,
        entry: Option<Entry>,
    ) -> Result<OwnedMutexGuard<()>, ApiError> {
        let old = {
            let mut state = self.state();
            state.loading.extend(entry);
            let old = state.current.take();
            state.leaving = old.as_ref().map(|(running, _)| running.entry);
            old
        };
        if let Some((running, uses)) = old {
            let name = running.entry;
            // New requests cannot get it anymore. This waits for those that have it.
            let _all = uses.acquire_many(MOST).await;
            let close = move || {
                let devices = running.devices.clone();
                drop(running);
                devices.iter().try_for_each(Device::release_memory)
            };
            if let Ok(Err(error)) = spawn_blocking(close).await {
                eprintln!("error: {}", crate::describe(&error));
            }
            self.state().leaving = None;
            eprintln!("Unloaded {name}");
        }
        let Some(entry) = entry else {
            return Ok(turn);
        };
        let devices = self.devices_of(&entry);
        let place = self.place.clone();
        let opened = spawn_blocking(move || {
            let devices = devices?;
            match open::open(&entry, &devices, &place) {
                Ok(model) => Ok((model, devices)),
                Err(error) => {
                    // Some of it was already on the GPUs. The next model needs that memory.
                    if let Err(error) = devices.iter().try_for_each(Device::release_memory) {
                        eprintln!("error: {}", crate::describe(&error));
                    }
                    Err(ApiError::load_failed(error.to_string()))
                }
            }
        });
        let opened = opened.await.unwrap_or_else(|_| Err(ApiError::broken()));
        let mut state = self.state();
        let mut loading = state.loading.iter();
        if let Some(index) = loading.position(|loading| is_same(loading, &entry)) {
            state.loading.remove(index);
        }
        match opened {
            Ok((model, devices)) => {
                let engine = model.engine();
                let (tokens, requests) = (engine.cache_tokens(), engine.requests_at_once());
                eprintln!("{entry} has room for {tokens} tokens and {requests} requests at once");
                state.problems.remove(&entry.to_string());
                let name = self.name_of(&entry);
                let running = Arc::new(Running {
                    entry,
                    name,
                    model,
                    devices,
                });
                state.current = Some((running, Arc::new(Semaphore::new(MOST as usize))));
                Ok(turn)
            }
            Err(error) => {
                eprintln!("error: cannot load {entry}: {}", error.message());
                state.problems.insert(entry.to_string(), error.problem());
                Err(error)
            }
        }
    }
}

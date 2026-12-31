//! Downloads models, one after the other.

use std::{
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread,
};

use llm::{Progress, catalog::Entry};
use serde_json::Value;
use tokio::sync::Notify;

use super::error::ApiError;
use crate::{describe, open};

/// What has to stay free on the disk
const RESERVE: u64 = 1_000_000_000;

#[derive(Default)]
pub struct Downloads {
    /// In the order in which they were asked for
    list: Mutex<Vec<Download>>,
    /// Says that a download has ended
    ended: Notify,
}

struct Download {
    entry: Entry,
    step: Step,
    /// How many bytes are here
    done: Arc<AtomicU64>,
    is_stopped: Arc<AtomicBool>,
}

#[derive(Clone)]
pub enum Step {
    Queued,
    Running,
    Failed(Value),
}

impl Downloads {
    fn list(&self) -> MutexGuard<'_, Vec<Download>> {
        self.list.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// How far a download is, and how many bytes are here.
    pub fn step(&self, entry: &Entry) -> Option<(Step, u64)> {
        let list = self.list();
        let found = list.iter().find(|download| download.is(entry))?;
        Some((found.step.clone(), found.done.load(Ordering::Relaxed)))
    }

    /// Adds a model, unless it is already on its way. This looks at the disk, so it can take a
    /// moment.
    pub fn add(self: &Arc<Self>, entry: Entry) -> Result<(), ApiError> {
        let here = entry.downloaded_bytes();
        let mut list = self.list();
        let is_failed = |download: &Download| matches!(download.step, Step::Failed(_));
        if list
            .iter()
            .any(|other| other.is(&entry) && !is_failed(other))
        {
            return Ok(());
        }
        // The others need their room, too.
        let others = list
            .iter()
            .filter(|other| !is_failed(other) && !other.is(&entry));
        let missing = |entry: &Entry, here| entry.version.download.saturating_sub(here);
        let others = others.map(|other| missing(&other.entry, other.done.load(Ordering::Relaxed)));
        let needed = missing(&entry, here) + others.sum::<u64>() + RESERVE;
        if let Ok(free) = open::free_disk()
            && free < needed
        {
            let [needed, free] = [needed, free].map(open::gigabytes);
            return Err(ApiError::no_room(format!(
                "{entry} needs {needed} on the disk with all that is queued, but only {free} are free"
            )));
        }
        list.retain(|other| !other.is(&entry));
        list.push(Download {
            entry,
            step: Step::Queued,
            done: Arc::new(here.into()),
            is_stopped: Arc::default(),
        });
        drop(list);
        self.start_next();
        Ok(())
    }

    fn start_next(self: &Arc<Self>) {
        let mut list = self.list();
        if list
            .iter()
            .any(|download| matches!(download.step, Step::Running))
        {
            return;
        }
        let mut waiting = list.iter_mut();
        let Some(next) = waiting.find(|download| matches!(download.step, Step::Queued)) else {
            return;
        };
        next.step = Step::Running;
        let (entry, done) = (next.entry, next.done.clone());
        let is_stopped = next.is_stopped.clone();
        drop(list);
        let downloads = self.clone();
        thread::spawn(move || {
            let before = done.load(Ordering::Relaxed);
            let report = move |progress| {
                if let Progress::Bytes { done: new, .. } = progress {
                    done.store(before + new, Ordering::Relaxed);
                }
            };
            let check = is_stopped.clone();
            let result = entry.download_until(report, move || check.load(Ordering::Relaxed));
            downloads.end(&entry, result, is_stopped.load(Ordering::Relaxed));
            downloads.start_next();
        });
    }

    fn end(&self, entry: &Entry, result: llm::Result<()>, is_stopped: bool) {
        let mut list = self.list();
        match result {
            Err(error) if !is_stopped => {
                let message = describe(&error);
                eprintln!("error: the download of {entry} failed: {message}");
                let error = if message.contains("No space left") {
                    ApiError::no_room(message)
                } else {
                    ApiError::download_failed(message)
                };
                if let Some(download) = list.iter_mut().find(|download| download.is(entry)) {
                    download.step = Step::Failed(error.problem());
                }
            }
            _ => {
                if !is_stopped {
                    eprintln!("Downloaded {entry}");
                }
                list.retain(|download| !download.is(entry));
            }
        }
        drop(list);
        self.ended.notify_waiters();
    }

    /// Takes a model off the list, and waits until its download has stopped. Returns whether it
    /// was there.
    pub async fn stop(&self, entry: &Entry) -> bool {
        let mut was_there = false;
        loop {
            // This also counts what happens before the wait.
            let ended = self.ended.notified();
            {
                let mut list = self.list();
                let Some(index) = list.iter().position(|download| download.is(entry)) else {
                    return was_there;
                };
                was_there = true;
                if !matches!(list[index].step, Step::Running) {
                    list.remove(index);
                    return true;
                }
                list[index].is_stopped.store(true, Ordering::Relaxed);
            }
            ended.await;
        }
    }
}

impl Download {
    fn is(&self, entry: &Entry) -> bool {
        std::ptr::eq(self.entry.version, entry.version)
    }
}

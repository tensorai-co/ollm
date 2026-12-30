//! Downloads and opens models.

use std::{
    io::{IsTerminal, Write, stderr, stdin},
    path::{Path, PathBuf},
    sync::Mutex,
    time::Instant,
};

use llm::{
    Decoder, Model,
    hf::{self, Progress},
    nn::{self, Device, DeviceKind, KernelInfo},
};

use crate::{
    Result,
    catalog::{Choice, Entry, MODELS, find},
    cli::Place,
    describe,
};

/// Finds what somebody typed, or lets them pick a model.
pub fn choose(text: Option<&str>, device: &Device) -> Result<Choice> {
    match text {
        Some(text) => find(text),
        None if stdin().is_terminal() && stderr().is_terminal() => pick(device),
        None => Err("which model? `ollm list` shows them".into()),
    }
}

/// Shows models that fit: first those that are already here, then the newest.
fn pick(device: &Device) -> Result<Choice> {
    const MOST: usize = 12;
    let memory = total_memory(device);
    let fits = |entry: &&Entry| memory.is_none_or(|memory| fits(entry, memory));
    let (mut models, others): (Vec<_>, Vec<_>) = MODELS
        .iter()
        .filter(fits)
        .partition(|entry| entry.is_here());
    let more = others.into_iter().take(MOST.saturating_sub(models.len()));
    models.extend(more);
    eprintln!("Models for {}:\n", device.name());
    for (number, entry) in (1..).zip(&models) {
        let here = if entry.is_here() { "  downloaded" } else { "" };
        let size = gigabytes(entry.download);
        eprintln!("{number:>4}  {:<40} {size:>9}{here}", entry.name());
    }
    eprint!("\nA number, or a name from `ollm list`: ");
    let mut line = String::new();
    stdin().read_line(&mut line)?;
    let line = line.trim();
    let number = line.parse::<usize>().ok();
    match number.and_then(|number| models.get(number.checked_sub(1)?)) {
        Some(entry) => Ok(Choice::Listed(entry)),
        None => find(line),
    }
}

/// Whether a GPU can use NVIDIA's library, or `None` for the CPU.
pub fn has_cublaslt(device: &Device) -> Option<bool> {
    let found = |kernel: &KernelInfo| kernel.name == "cublaslt" && kernel.available;
    (device.kind() != DeviceKind::Cpu).then(|| nn::kernels(device).iter().any(found))
}

/// Whether the weights leave room for a cache.
pub fn fits(entry: &Entry, memory: u64) -> bool {
    entry.memory < memory / 10 * 9
}

/// The memory of a GPU, or `None` for the CPU.
pub fn total_memory(device: &Device) -> Option<u64> {
    let memory = device.memory().ok().flatten()?;
    Some(memory.total as u64)
}

pub fn gigabytes(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

/// The device with this name, or the best one.
pub fn device(name: Option<&str>) -> Result<Device> {
    let Some(name) = name else {
        let device = Device::best();
        if device.kind() == DeviceKind::Cpu
            && let Err(error) = Device::cuda(0)
        {
            eprintln!("No GPU, so this runs on the CPU, which is slow ({error}).");
        }
        return Ok(device);
    };
    let index = match name.split_once(':') {
        _ if name == "cpu" => return Ok(Device::cpu()),
        _ if name == "cuda" => Some(0),
        Some(("cuda", index)) => index.parse().ok(),
        _ => None,
    };
    let index = index.ok_or_else(|| {
        format!("there is no device `{name}`. Use `cpu`, `cuda:0`, `cuda:1` and so on")
    })?;
    Ok(Device::cuda(index)?)
}

/// Downloads a model if it is not here, and returns its folder.
fn fetch(choice: &Choice) -> Result<PathBuf> {
    let bar = Bar::default();
    let options = hf::options().progress(move |progress| bar.show(progress));
    let options = Decoder::options().hf(options);
    match choice {
        Choice::Folder(folder) => Ok(folder.clone()),
        Choice::Listed(entry) => Ok(options.fetch(&entry.address)?),
        Choice::Other(name) => Ok(options.fetch(name)?),
    }
}

pub fn pull(text: &str) -> Result<PathBuf> {
    let choice = find(text)?;
    if let Choice::Folder(folder) = &choice {
        return Err(format!("{} is a folder, not a name", folder.display()).into());
    }
    eprintln!("{}", choice.name());
    fetch(&choice)
}

/// Opens a model, and downloads it before if needed.
pub fn open(choice: &Choice, device: &Device, place: &Place) -> Result<Model> {
    load(&prepare(choice, device, place)?, device, place)
}

/// Downloads a model if needed, and returns its folder.
pub fn prepare(choice: &Choice, device: &Device, place: &Place) -> Result<PathBuf> {
    if !(place.memory > 0.0 && place.memory <= 1.0) {
        return Err("--memory has to be above 0 and at most 1".into());
    }
    // This is better to know before a long download.
    if let (Choice::Listed(entry), Some(memory)) = (choice, total_memory(device))
        && entry.memory > memory
    {
        return Err(format!(
            "{} needs more than {}, but the {} has only {}. `ollm list` shows what fits",
            entry.name(),
            gigabytes(entry.memory),
            device.name(),
            gigabytes(memory)
        )
        .into());
    }
    if let Choice::Other(name) = choice {
        eprintln!("{name} is not in `ollm list`, so its results were not compared.");
    }
    fetch(choice)
}

pub fn load(folder: &Path, device: &Device, place: &Place) -> Result<Model> {
    let memory = device.memory().ok().flatten();
    let options = Model::options().device(device).memory(place.memory);
    options.open(folder).map_err(|error| {
        let text = describe(&error);
        match memory {
            // Usually, another program uses the GPU.
            Some(memory) if text.contains("memory") => format!(
                "{text}. {} of {} were free on {}, and --memory allows {:.0}% of them",
                gigabytes(memory.free as u64),
                gigabytes(memory.total as u64),
                device.name(),
                place.memory * 100.0
            )
            .into(),
            _ => error.into(),
        }
    })
}

/// Shows how far a download is.
#[derive(Default)]
struct Bar(Mutex<Option<State>>);

struct State {
    start: Instant,
    /// How much was there at the start
    before: u64,
    shown: Instant,
    /// The last percentage without a terminal
    percent: u64,
    is_complete: bool,
}

impl Bar {
    fn show(&self, progress: Progress) {
        let Progress::Bytes { done, total } = progress else {
            eprintln!("{progress}");
            return;
        };
        let now = Instant::now();
        let mut state = self.0.lock().unwrap_or_else(|error| error.into_inner());
        let is_first = state.is_none();
        let state = state.get_or_insert(State {
            start: now,
            before: done,
            shown: now,
            percent: 0,
            is_complete: false,
        });
        let percent = (done * 100).checked_div(total).unwrap_or(100);
        let is_last = done >= total;
        // The end can be reported more than once.
        if state.is_complete && is_last {
            return;
        }
        state.is_complete = is_last;
        if !stderr().is_terminal() {
            if is_first || percent >= state.percent + 10 || is_last {
                state.percent = percent;
                eprintln!("{progress} ({percent}%)");
            }
            return;
        }
        if !is_first && !is_last && (now - state.shown).as_millis() < 100 {
            return;
        }
        state.shown = now;
        let seconds = (now - state.start).as_secs_f64();
        let speed = (done - state.before.min(done)) as f64 / seconds.max(0.001);
        let filled = (percent / 5) as usize;
        let bar = "█".repeat(filled) + &"░".repeat(20 - filled.min(20));
        let left = match (total - done.min(total)) as f64 / speed.max(1.0) {
            left if is_last || seconds < 2.0 || left > 360_000.0 => String::new(),
            left => format!("  {}:{:02} left", left as u64 / 60, left as u64 % 60),
        };
        let end = if is_last { "\n" } else { "" };
        let speed = speed / 1e6;
        eprint!("\r{bar} {percent:>3}%  {progress}  {speed:.0} MB/s{left}\x1b[K{end}");
        let _ = stderr().flush();
    }
}

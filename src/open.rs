//! Downloads and opens models.

use std::{
    io::{IsTerminal, Write, stderr, stdin},
    sync::Mutex,
    time::Instant,
};

use llm::{
    Model, Progress,
    catalog::{self, Entry, Listed, models},
    nn::{self, Device, DeviceKind, KernelInfo},
};

use crate::{Result, cli::Place, describe};

pub fn find(text: &str) -> Result<Entry> {
    catalog::find(text).map_err(|error| format!("{error}. `ollm list` shows all models").into())
}

fn here(entry: Entry) -> Result<Entry> {
    entry.here().map_err(|error| match error {
        llm::Error::NotHere(name) => {
            format!("{name} is not on this computer. This downloads it: ollm add {name}").into()
        }
        error => error.into(),
    })
}

/// Finds a model on this computer, or lets somebody pick one of them.
pub fn choose(text: Option<&str>, device: &Device) -> Result<Entry> {
    let entry = match text {
        Some(text) => here(find(text)?)?,
        None if is_terminal() => {
            let here: Vec<_> = entries().filter(Entry::is_here).collect();
            if here.is_empty() {
                return Err("there are no models on this computer yet. `ollm add` gets one".into());
            }
            eprintln!("Models on this computer:\n");
            self::here(pick(&here)?)?
        }
        None => {
            return Err("which model? `ollm list --downloaded` shows those that are here".into());
        }
    };
    eprintln!("{entry} on {}", device.name());
    Ok(entry)
}

fn is_terminal() -> bool {
    stdin().is_terminal() && stderr().is_terminal()
}

fn entries() -> impl Iterator<Item = Entry> {
    models().iter().flat_map(Listed::entries)
}

/// Lets somebody pick a model by its number or by its name.
fn pick(entries: &[Entry]) -> Result<Entry> {
    for (number, entry) in (1..).zip(entries) {
        let size = gigabytes(entry.version.download);
        eprintln!("{number:>4}  {:<40} {size:>9}", entry.to_string());
    }
    eprint!("\nA number, or a name from `ollm list`: ");
    let mut line = String::new();
    stdin().read_line(&mut line)?;
    let line = line.trim();
    let number = line.parse::<usize>().ok();
    match number.and_then(|number| entries.get(number.checked_sub(1)?)) {
        Some(entry) => Ok(*entry),
        None => find(line),
    }
}

/// Downloads a model. Without a name, it shows the newest models that fit.
pub fn add(text: Option<&str>, has_bar: bool) -> Result {
    const MOST: usize = 12;
    let device = Device::best();
    let memory = total_memory(&device);
    let entry = match text {
        Some(text) => find(text)?,
        None if is_terminal() => {
            let fits = |entry: &Entry| memory.is_none_or(|memory| fits(entry, memory));
            // The largest version of each model that fits
            let models = models().iter().filter(|model| !model.is_base);
            let models = models.filter_map(|model| model.entries().find(fits));
            let new: Vec<_> = models.filter(|entry| !entry.is_here()).take(MOST).collect();
            eprintln!("New models for {}:\n", device.name());
            pick(&new)?
        }
        None => return Err("which model? `ollm list` shows them".into()),
    };
    if let Some(memory) = memory.filter(|&memory| entry.version.memory > memory) {
        let message = too_large(&entry, &device, memory);
        eprintln!("{message}, so it cannot run here.");
    }
    eprintln!("Downloading {entry}");
    let bar = Bar::default();
    entry.download(move |progress| match progress {
        Progress::Bytes { .. } if !has_bar => {}
        progress => bar.show(progress),
    })?;
    eprintln!("Ready. This starts a chat: ollm run {entry}");
    Ok(())
}

fn too_large(entry: &Entry, device: &Device, memory: u64) -> String {
    let (needs, has) = (gigabytes(entry.version.memory), gigabytes(memory));
    format!(
        "{entry} needs about {needs}, but the {} has only {has}",
        device.name()
    )
}

/// Whether a GPU can use NVIDIA's library, or `None` for the CPU.
pub fn has_cublaslt(device: &Device) -> Option<bool> {
    let found = |kernel: &KernelInfo| kernel.name == "cublaslt" && kernel.available;
    (device.kind() != DeviceKind::Cpu).then(|| nn::kernels(device).iter().any(found))
}

/// Whether the weights leave room for a cache.
pub fn fits(entry: &Entry, memory: u64) -> bool {
    entry.version.memory < memory / 10 * 9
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

/// Fails if a model is larger than the memory of the GPU.
pub fn check_size(entry: &Entry, device: &Device) -> Result<(), String> {
    match total_memory(device) {
        Some(memory) if entry.version.memory > memory => {
            let message = too_large(entry, device, memory);
            Err(format!("{message}. `ollm list` shows what fits"))
        }
        _ => Ok(()),
    }
}

/// How many bytes are free where the models are.
pub fn free_disk() -> Result<u64> {
    let folder = catalog::folder()?;
    // The first download creates the folder.
    let here = folder.ancestors().find(|folder| folder.exists());
    Ok(fs4::available_space(here.unwrap_or(&folder))?)
}

/// Why a model cannot be deleted
pub fn shared(entry: &Entry) -> String {
    format!(
        "{entry} is in the folder of Hugging Face, which other programs use, too. Only they can \
         delete it, for example with `hf cache rm`"
    )
}

/// Deletes a model from this computer.
pub fn remove(name: &str) -> Result {
    let entry = find(name)?;
    let entry = match entry.here() {
        // A download that was stopped can also leave something.
        Err(llm::Error::NotHere(_)) => entry,
        found => found?,
    };
    match entry.remove()? {
        0 if entry.is_shared() => Err(shared(&entry).into()),
        0 => Err(format!("{entry} is not on this computer").into()),
        freed => {
            eprintln!("Deleted {entry}, which had {}", gigabytes(freed));
            Ok(())
        }
    }
}

/// Opens a model that is on this computer.
pub fn open(entry: &Entry, device: &Device, place: &Place) -> Result<Model> {
    if !(place.memory > 0.0 && place.memory <= 1.0) {
        return Err("--memory has to be above 0 and at most 1".into());
    }
    check_size(entry, device)?;
    let memory = device.memory().ok().flatten();
    let options = Model::options().device(device).memory(place.memory);
    options.open(&entry.to_string()).map_err(|error| {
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
        let line = line(progress, state.before, seconds);
        eprint!("\r{line}\x1b[K{}", if is_last { "\n" } else { "" });
        let _ = stderr().flush();
    }
}

/// The bar, how much is here, how fast it goes, and how long it still takes.
fn line(progress: Progress, before: u64, seconds: f64) -> String {
    /// How many characters the bar has
    const WIDTH: usize = 32;
    let Progress::Bytes { done, total } = progress else {
        return progress.to_string();
    };
    let done = done.min(total);
    let share = if total == 0 {
        1.0
    } else {
        done as f64 / total as f64
    };
    // It grows by half a character at a time.
    let halves = (share * (2 * WIDTH) as f64) as usize;
    let half = if halves % 2 == 1 { "╸" } else { "" };
    let full = "━".repeat(halves / 2) + half;
    let rest = "─".repeat(WIDTH - halves.div_ceil(2));
    let speed = done.saturating_sub(before) as f64 / seconds.max(0.001);
    let time = match (total - done) as f64 / speed.max(1.0) {
        _ if done == total => format!("  in {}", clock(seconds)),
        // The first numbers are far off.
        left if seconds < 2.0 || left > 360_000.0 => String::new(),
        left => format!("  {} left", clock(left)),
    };
    let (percent, speed) = ((share * 100.0) as u64, speed / 1e6);
    // The rest of the bar is dim.
    format!("{full}\x1b[2m{rest}\x1b[0m {percent:>3}%  {progress}  {speed:.0} MB/s{time}")
}

/// Seconds as `1:05`, or `2:01:05`.
fn clock(seconds: f64) -> String {
    let seconds = seconds as u64;
    let (hours, minutes, seconds) = (seconds / 3600, seconds / 60 % 60, seconds % 60);
    if hours > 0 {
        format!("{hours}:{minutes:02}:{seconds:02}")
    } else {
        format!("{minutes}:{seconds:02}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bar_fills_up() {
        let total = 2_740_000_000;
        let line = |done, seconds| {
            let line = line(Progress::Bytes { done, total }, 0, seconds);
            assert!(line.chars().filter(|char| "━╸─".contains(*char)).count() == 32);
            line.replace("\x1b[2m", "").replace("\x1b[0m", "")
        };
        let start = line(0, 0.0);
        assert!(start.starts_with("────") && start.contains("   0%  "));
        assert!(!start.contains("left"));
        let middle = line(total / 64 * 33, 10.0);
        assert!(middle.starts_with(&("━".repeat(16) + "╸─")), "{middle}");
        assert!(middle.contains("  51%  ") && middle.ends_with("141 MB/s  0:09 left"));
        let end = line(total, 65.0);
        assert!(end.starts_with(&"━".repeat(32)) && end.ends_with("42 MB/s  in 1:05"));
    }

    #[test]
    fn long_times_have_hours() {
        assert_eq!(clock(7265.4), "2:01:05");
        assert_eq!(clock(9.0), "0:09");
    }
}

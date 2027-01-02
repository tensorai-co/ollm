//! Which GPUs a model runs on.

use llm::{
    catalog::Entry,
    nn::{self, Device, DeviceKind, KernelInfo},
};

use crate::{Result, open::gigabytes};

/// What `--device` says
pub enum Devices {
    /// Nothing, so this one is the first GPU, or the CPU. Models that are too large for it get
    /// more GPUs.
    Any(Device),
    /// Every model runs on all of these.
    These(Vec<Device>),
}

impl Devices {
    /// Reads names such as `cuda:0,cuda:1`.
    pub fn read(names: Option<&str>) -> Result<Self> {
        let Some(names) = names else {
            let device = Device::best();
            if device.kind() == DeviceKind::Cpu
                && let Err(error) = Device::cuda(0)
            {
                eprintln!("No GPU, so this runs on the CPU, which is slow ({error}).");
            }
            return Ok(Self::Any(device));
        };
        let mut devices = Vec::new();
        for name in names.split(',').map(str::trim) {
            let device = one(name)?;
            if devices.contains(&device) {
                return Err(format!("`{name}` is in --device twice").into());
            }
            devices.push(device);
        }
        if devices.iter().any(|it| it.kind() != devices[0].kind()) {
            return Err("--device can be `cpu` or GPUs, but not both".into());
        }
        Ok(Self::These(devices))
    }

    /// Those in use before there is a model
    pub fn first(&self) -> &[Device] {
        match self {
            Self::Any(device) => std::slice::from_ref(device),
            Self::These(devices) => devices,
        }
    }

    /// All that a model can have
    pub fn all(&self) -> Vec<Device> {
        self.until(|_| false)
    }

    /// Those for one model: as few as it fits on, or all if it is too large.
    pub fn of(&self, entry: &Entry) -> Vec<Device> {
        self.until(|devices| {
            total_memory(devices).is_none_or(|memory| fits(entry.version.memory, memory))
        })
    }

    /// Adds GPUs until there are enough. This only opens those that it needs, because each one
    /// that is open takes some memory.
    fn until(&self, is_enough: impl Fn(&[Device]) -> bool) -> Vec<Device> {
        let mut devices = self.first().to_vec();
        if let Self::Any(first) = self
            && first.kind() == DeviceKind::Cuda
        {
            let others = (0..Device::cuda_count()).filter_map(|index| Device::cuda(index).ok());
            for other in others {
                if is_enough(&devices) {
                    break;
                }
                if !devices.contains(&other) {
                    devices.push(other);
                }
            }
        }
        devices
    }
}

fn one(name: &str) -> Result<Device> {
    let index = match name.split_once(':') {
        _ if name == "cpu" => return Ok(Device::cpu()),
        _ if name == "cuda" => Some(0),
        Some(("cuda", index)) => index.parse().ok(),
        // The same processor as another device, to test models on two of them without GPUs
        Some(("cpu", _)) => return Ok(name.parse()?),
        _ => None,
    };
    let index = index.ok_or_else(|| {
        format!("there is no device `{name}`. Use `cpu`, `cuda:0`, `cuda:1` and so on")
    })?;
    Ok(Device::cuda(index)?)
}

/// `NVIDIA A40`, `2x NVIDIA A40`, or different ones with `and`
pub fn name(devices: &[Device]) -> String {
    names(devices.iter().map(Device::name))
}

fn names(all: impl Iterator<Item = impl Into<String>>) -> String {
    let mut counts: Vec<(String, usize)> = Vec::new();
    for name in all.map(Into::into) {
        match counts.iter_mut().find(|(known, _)| *known == name) {
            Some((_, count)) => *count += 1,
            None => counts.push((name, 1)),
        }
    }
    let names = counts.into_iter().map(|(name, count)| match count {
        1 => name,
        _ => format!("{count}x {name}"),
    });
    names.collect::<Vec<_>>().join(" and ")
}

/// The memory of all GPUs together, or `None` for the CPU.
pub fn total_memory(devices: &[Device]) -> Option<u64> {
    let memory = |device: &Device| Some(device.memory().ok().flatten()?.total as u64);
    devices.iter().map(memory).sum()
}

/// Whether weights of this size leave room for a cache.
pub fn fits(weights: u64, memory: u64) -> bool {
    weights < memory / 10 * 9
}

pub fn too_large(entry: &Entry, devices: &[Device], memory: u64) -> String {
    let (needs, has) = (gigabytes(entry.version.memory), gigabytes(memory));
    let (name, has_word) = (
        name(devices),
        if devices.len() == 1 { "has" } else { "have" },
    );
    format!("{entry} needs about {needs}, but the {name} {has_word} only {has}")
}

/// Fails if a model is larger than the memory of the GPUs.
pub fn check_size(entry: &Entry, devices: &[Device]) -> Result<(), String> {
    match total_memory(devices) {
        Some(memory) if entry.version.memory > memory => {
            let message = too_large(entry, devices, memory);
            Err(format!("{message}. `ollm list` shows what fits"))
        }
        _ => Ok(()),
    }
}

/// How much memory was free on each GPU, for an error
pub fn free_memory(devices: &[Device]) -> Option<String> {
    let text = |device: &Device| {
        let memory = device.memory().ok().flatten()?;
        let name = match devices.len() {
            1 => device.name().to_owned(),
            _ => device.to_string(),
        };
        let (free, total) = (memory.free as u64, memory.total as u64);
        Some(format!(
            "{} of {} were free on {name}",
            gigabytes(free),
            gigabytes(total)
        ))
    };
    let texts: Option<Vec<_>> = devices.iter().map(text).collect();
    texts.map(|texts| texts.join(", "))
}

/// Whether a GPU can use NVIDIA's library, or `None` for the CPU.
pub fn has_cublaslt(device: &Device) -> Option<bool> {
    let found = |kernel: &KernelInfo| kernel.name == "cublaslt" && kernel.available;
    (device.kind() != DeviceKind::Cpu).then(|| nn::kernels(device).iter().any(found))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_lists() {
        let read = |text| Devices::read(Some(text)).map(|devices| devices.all());
        assert_eq!(read("cpu").unwrap(), [Device::cpu()]);
        assert_eq!(read("cpu, cpu:1").unwrap().len(), 2);
        let problem = |text| read(text).unwrap_err().to_string();
        assert!(problem("cpu,tpu").contains("no device `tpu`"));
        assert!(problem("").contains("no device ``"));
        assert!(problem("cpu,cpu").contains("twice"));
    }

    #[test]
    fn counts_equal_names() {
        assert_eq!(names(["A40"].into_iter()), "A40");
        assert_eq!(names(["A40", "A40"].into_iter()), "2x A40");
        assert_eq!(names(["A40", "T4", "A40"].into_iter()), "2x A40 and T4");
    }
}

//! `ollm info`

use llm::{
    catalog::{Entry, Listed, folder, models},
    nn::Device,
};

use crate::{
    Result, describe,
    open::{gigabytes, has_cublaslt},
    print,
};

pub fn info() -> Result {
    let mut lines = vec![format!("ollm      {}", env!("CARGO_PKG_VERSION"))];
    let mut index = 0;
    loop {
        let device = match Device::cuda(index) {
            Ok(device) => device,
            Err(error) if index == 0 => {
                lines.push(format!("GPU       none ({})", describe(&error)));
                break;
            }
            Err(_) => break,
        };
        lines.push(format!(
            "cuda:{index}    {} ({})",
            device.name(),
            device.arch()
        ));
        if let Some(memory) = device.memory()? {
            let (free, total) = (memory.free as u64, memory.total as u64);
            lines.push(format!(
                "          {} of {} free",
                gigabytes(free),
                gigabytes(total)
            ));
        }
        if index == 0 {
            let found = if has_cublaslt(&device) == Some(true) {
                "found"
            } else {
                "not found, only needed for more speed"
            };
            lines.push(format!("cuBLASLt  {found}"));
        }
        index += 1;
    }
    let here = models()
        .iter()
        .flat_map(Listed::entries)
        .filter(Entry::is_here)
        .count();
    lines.push(format!(
        "models    {} ({here} downloaded)",
        folder()?.display()
    ));
    print(&(lines.join("\n") + "\n"))
}

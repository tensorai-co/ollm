//! `ollm info`

use llm::{
    Capability, Modality,
    catalog::{Entry, Listed, folder, models},
    nn::Device,
};

use crate::{
    Result, describe,
    devices::has_cublaslt,
    open::{find, gigabytes},
    print,
};

pub fn info() -> Result {
    let mut lines = vec![format!("ollm      {}", env!("CARGO_PKG_VERSION"))];
    // Without any, this says why.
    for index in 0..Device::cuda_count().max(1) {
        let device = match Device::cuda(index) {
            Ok(device) => device,
            Err(error) if index == 0 => {
                lines.push(format!("GPU       none ({})", describe(&error)));
                continue;
            }
            Err(error) => {
                lines.push(format!("cuda:{index}    {}", describe(&error)));
                continue;
            }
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

/// What one model can do
pub fn model(name: &str) -> Result {
    let entry = find(name)?;
    let model = entry.model;
    let reads = model.input_modalities.iter().map(|input| match input {
        Modality::Text => "text",
        Modality::Image => "pictures",
        Modality::Video => "videos",
        Modality::Audio => "sound",
        other => other.as_str(),
    });
    let can = model
        .capabilities
        .iter()
        .map(|capability| match capability {
            Capability::Tools => "use tools",
            Capability::Reasoning => "reason",
            Capability::StructuredOutputs => "follow a JSON schema",
            other => other.as_str(),
        });
    let can = if model.is_base {
        vec!["continue a text"]
    } else {
        [vec!["chat"], can.collect()].concat()
    };
    let mut text = format!("{}\n", model.name);
    text += &format!("publisher  {}, {}\n", model.publisher, model.added);
    text += &format!("reads      {}\n", words(&reads.collect::<Vec<_>>()));
    text += &format!("can        {}\n", words(&can));
    for (index, entry) in model.entries().enumerate() {
        let title = if index == 0 { "versions" } else { "" };
        let here = if entry.is_here() {
            ", on this computer"
        } else {
            ""
        };
        let size = gigabytes(entry.version.download);
        text += &format!("{title:<10} {} {size}{here}\n", entry.version.name);
    }
    print(&text)
}

/// `a, b and c`
fn words(words: &[&str]) -> String {
    match words {
        [first @ .., last] if !first.is_empty() => format!("{} and {last}", first.join(", ")),
        _ => words.concat(),
    }
}

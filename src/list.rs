//! `ollm list`

use std::io::{ErrorKind, Write, stdout};

use llm::nn::Device;

use crate::{
    Result,
    catalog::{Entry, MODELS},
    open::{fits, gigabytes, total_memory},
};

pub fn list(filter: Option<&str>, downloaded: bool, json: bool) -> Result {
    let filter = filter.unwrap_or_default().to_lowercase();
    let models = MODELS.iter().filter(|entry| {
        entry.full_name().to_lowercase().contains(&filter) && (!downloaded || entry.is_here())
    });
    let models: Vec<_> = models.collect();
    let text = if json {
        serde_json::to_string_pretty(&models)? + "\n"
    } else {
        table(&models, total_memory(&Device::best()))
    };
    match stdout().write_all(text.as_bytes()) {
        // Such as with `ollm list | head`
        Err(error) if error.kind() == ErrorKind::BrokenPipe => {}
        result => result?,
    }
    if models.is_empty() {
        eprintln!("No models. `ollm list` without anything else shows all of them.");
    }
    Ok(())
}

/// The publisher with the newest model comes first.
fn table(models: &[&Entry], memory: Option<u64>) -> String {
    let mut publishers: Vec<&str> = Vec::new();
    for entry in models {
        if !publishers.contains(&entry.publisher()) {
            publishers.push(entry.publisher());
        }
    }
    let width = models.iter().map(|entry| entry.name().len()).max();
    let width = width.unwrap_or(0) + 2;
    let mut text = String::new();
    if !models.is_empty() {
        text += &format!("{:<width$}{:>9}  {:>9}\n", "NAME", "DOWNLOAD", "MEMORY");
    }
    for publisher in publishers {
        text += &format!("\n{publisher}\n");
        for entry in models.iter().filter(|entry| entry.publisher() == publisher) {
            let (download, needs) = (gigabytes(entry.download), gigabytes(entry.memory));
            let note = match memory {
                _ if entry.is_here() => "  downloaded",
                Some(memory) if !fits(entry, memory) => "  too large for this GPU",
                _ => "",
            };
            let name = entry.name();
            text += &format!("{name:<width$}{download:>9}  {needs:>9}{note}\n");
        }
    }
    text
}

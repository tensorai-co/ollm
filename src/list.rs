//! `ollm list`

use std::fmt::Write;

use llm::{
    catalog::{Entry, Listed, models},
    nn::Device,
};
use serde_json::{Value, json};

use crate::{
    Result,
    open::{fits, gigabytes, total_memory},
    print,
};

pub fn list(filter: Option<&str>, downloaded: bool, json: bool) -> Result {
    let filter = filter.unwrap_or_default().to_lowercase();
    let mut found = Vec::new();
    // Base models don't chat, so only those who know one get it.
    for model in models().iter().filter(|model| !model.is_base || downloaded) {
        let name = format!("{} {}", model.publisher, model.name).to_lowercase();
        let entries = model.entries().map(|entry| (entry, entry.is_here()));
        let entries: Vec<_> = entries
            .filter(|(entry, is_here)| {
                let name = format!("{name}@{}", entry.version.name);
                name.contains(&filter) && (*is_here || !downloaded)
            })
            .collect();
        if !entries.is_empty() {
            found.push((model, entries));
        }
    }
    if json {
        let entries = found.iter().flat_map(|(_, entries)| entries);
        let entries: Vec<_> = entries
            .map(|(entry, is_here)| fields(entry, *is_here))
            .collect();
        print(&(serde_json::to_string_pretty(&entries)? + "\n"))?;
    } else {
        print(&table(&found, total_memory(&Device::best())))?;
    }
    if found.is_empty() {
        eprintln!("No models. `ollm list` without anything else shows all of them.");
    }
    Ok(())
}

fn fields(entry: &Entry, is_here: bool) -> Value {
    json!({
        "name": entry.to_string(),
        "publisher": entry.model.publisher,
        "address": entry.version.address,
        "download": entry.version.download,
        "memory": entry.version.memory,
        "added": entry.model.added,
        "downloaded": is_here,
    })
}

/// The publisher with the newest model comes first.
fn table(models: &[(&Listed, Vec<(Entry, bool)>)], memory: Option<u64>) -> String {
    const CELL: usize = 20;
    let mut publishers: Vec<&str> = Vec::new();
    for (model, _) in models {
        if !publishers.contains(&&*model.publisher) {
            publishers.push(&model.publisher);
        }
    }
    let width = models.iter().map(|(model, _)| model.name.len()).max();
    let width = width.unwrap_or(0) + 2;
    let mut text = String::new();
    let mut marks = [false; 3];
    if !models.is_empty() {
        let sizes = ["ORIGINAL", "8 BITS", "4 BITS"].map(|size| format!("{size:<CELL$}"));
        let _ = writeln!(text, "{:<width$}{}", "NAME", sizes.concat().trim_end());
    }
    for publisher in publishers {
        let _ = writeln!(text, "\n{publisher}");
        for (model, entries) in models {
            if model.publisher != publisher {
                continue;
            }
            let mut cells = [const { String::new() }; 3];
            for (entry, is_here) in entries {
                let version = entry.version;
                let is_large = memory.is_some_and(|memory| !fits(entry, memory));
                let found = [*is_here, version.maker().is_some(), is_large && !is_here];
                let mut cell = format!("{} {}", version.name, gigabytes(version.download));
                for ((mark, found), seen) in ["+", "*", "!"].iter().zip(found).zip(&mut marks) {
                    if found {
                        cell += mark;
                        *seen = true;
                    }
                }
                let column = match &*version.name {
                    _ if entry.is_original() => 0,
                    "fp8" | "q8_0" => 1,
                    _ => 2,
                };
                cells[column] = cell;
            }
            let cells = cells.map(|cell| format!("{cell:<CELL$}")).concat();
            let _ = writeln!(text, "{:<width$}{}", model.name, cells.trim_end());
        }
    }
    let notes = [
        "+ is on this computer",
        "* is from unsloth, because the publisher has none",
        "! is too large for this GPU",
    ];
    if marks.contains(&true) {
        text += "\n";
    }
    for (note, _) in notes.iter().zip(marks).filter(|(_, seen)| *seen) {
        let _ = writeln!(text, "{note}");
    }
    text
}

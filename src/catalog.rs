//! The models that were compared with Transformers, and how to find one by its name.

use std::{path::PathBuf, sync::LazyLock};

use llm::hf::Name;
use serde::{Deserialize, Serialize};

use crate::Result;

/// A published model in an exact version.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    /// Its address on Hugging Face, with the commit
    #[serde(rename = "model")]
    pub address: String,
    /// The size of its weights in bytes
    pub download: u64,
    /// About how many bytes they need on the GPU
    pub memory: u64,
    /// When its page appeared
    pub added: String,
}

/// Newest first
pub static MODELS: LazyLock<Vec<Entry>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../models.json")).expect("a test reads this file")
});

impl Entry {
    /// `publisher/model`
    pub fn full_name(&self) -> &str {
        let path = self.address.trim_start_matches("https://huggingface.co/");
        path.split_once("/tree/").map_or(path, |(name, _)| name)
    }

    pub fn publisher(&self) -> &str {
        self.full_name().split('/').next().unwrap_or_default()
    }

    /// The name without the publisher
    pub fn name(&self) -> &str {
        let name = self.full_name();
        name.split_once('/').map_or(name, |(_, name)| name)
    }

    /// Whether all of its files are on this computer.
    pub fn is_here(&self) -> bool {
        matches!(llm::hf::cached(&*self.address), Ok(Some(_)))
    }
}

/// What somebody meant with the name of a model.
#[derive(Debug)]
pub enum Choice {
    Folder(PathBuf),
    Listed(&'static Entry),
    /// Another model on Hugging Face
    Other(String),
}

impl Choice {
    /// How to call the model.
    pub fn name(&self) -> String {
        match self {
            Self::Folder(folder) => {
                let folder = folder.canonicalize().unwrap_or_else(|_| folder.clone());
                let name = folder.file_name().unwrap_or(folder.as_os_str());
                name.to_string_lossy().into_owned()
            }
            Self::Listed(entry) => entry.full_name().into(),
            Self::Other(name) => name.trim_start_matches("hf://").into(),
        }
    }
}

/// Finds a model. It never guesses: if several fit, that is an error.
pub fn find(text: &str) -> Result<Choice> {
    if text.is_empty() {
        return Err("the name of the model is empty".into());
    }
    if text.starts_with(['.', '/', '~']) || text.contains('\\') {
        return Ok(Choice::Folder(text.into()));
    }
    if text.contains('/') {
        let name: Name = text.parse()?;
        let full = format!("{}/{}", name.publisher(), name.model());
        let listed = MODELS
            .iter()
            .find(|entry| entry.full_name().eq_ignore_ascii_case(&full));
        return Ok(match listed {
            // The list has the exact version.
            Some(entry) if name.version().is_none_or(|v| entry.address.ends_with(v)) => {
                Choice::Listed(entry)
            }
            _ => Choice::Other(name.to_string()),
        });
    }

    let all = |fits: &dyn Fn(&Entry) -> bool| -> Vec<&'static Entry> {
        MODELS.iter().filter(|entry| fits(entry)).collect()
    };
    let mut found = all(&|entry| entry.name().eq_ignore_ascii_case(text));
    if found.is_empty() {
        found = all(&|entry| short(entry.name()) == short(text));
    }
    if let [entry] = found[..] {
        return Ok(Choice::Listed(entry));
    }
    let several = !found.is_empty();
    if !several {
        let part = text.to_lowercase();
        found = all(&|entry| entry.name().to_lowercase().contains(&part));
        // The shortest names are the closest.
        found.sort_by_key(|entry| entry.name().len());
    }
    let names: Vec<_> = found.iter().take(8).map(|entry| entry.name()).collect();
    let names = names.join(", ");
    Err(match (several, names.is_empty()) {
        (true, _) => format!("`{text}` can be any of these: {names}"),
        (false, false) => format!("there is no model `{text}`. Similar ones are: {names}"),
        (false, true) => format!(
            "there is no model `{text}`. `ollm list` shows all of them. Others on Hugging \
             Face need their full name, such as publisher/model-7b, and folders start with `./`"
        ),
    }
    .into())
}

/// The name without what only says the format, the use or the month.
fn short(name: &str) -> String {
    const ENDINGS: [&str; 5] = ["-fp8", "-bf16", "-instruct", "-it", "-chat"];
    let name = name.to_lowercase();
    let mut name = name.strip_prefix("nvidia-").unwrap_or(&name);
    loop {
        let month = name.rsplit_once('-').filter(|(_, end)| {
            end.len() == 4 && end.starts_with('2') && end.bytes().all(|b| b.is_ascii_digit())
        });
        let shorter = ENDINGS.iter().find_map(|end| name.strip_suffix(end));
        match shorter.or(month.map(|(start, _)| start)) {
            Some(shorter) => name = shorter,
            None => return name.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    fn listed(text: &str) -> &'static str {
        match find(text) {
            Ok(Choice::Listed(entry)) => entry.full_name(),
            other => panic!("{text}: {other:?}"),
        }
    }

    #[test]
    fn the_list_is_the_one_from_llm() {
        let known = llm::MODELS.iter().flat_map(|model| model.compared);
        let known: BTreeSet<&str> = known.copied().collect();
        let here: BTreeSet<_> = MODELS.iter().map(|entry| &*entry.address).collect();
        assert_eq!(here, known, "run scripts/models.py");
        assert_eq!(MODELS.len(), known.len());
        assert!(MODELS.is_sorted_by(|a, b| a.added >= b.added));
        for entry in MODELS.iter() {
            let name: Name = entry.address.parse().unwrap();
            assert!(name.is_exact());
            assert!(entry.memory <= entry.download && entry.memory * 2 >= entry.download);
        }
    }

    #[test]
    fn every_name_finds_its_model() {
        for entry in MODELS.iter() {
            assert_eq!(listed(entry.name()), entry.full_name());
            assert_eq!(listed(&entry.name().to_lowercase()), entry.full_name());
            assert_eq!(listed(entry.full_name()), entry.full_name());
            assert_eq!(listed(&entry.address), entry.full_name());
        }
    }

    #[test]
    fn endings_can_be_left_out() {
        for (text, name) in [
            ("qwen3-0.6b", "Qwen/Qwen3-0.6B"),
            ("qwen3-32b", "Qwen/Qwen3-32B-FP8"),
            ("gemma-4-e2b", "google/gemma-4-E2B-it"),
            (
                "ministral-3-3b",
                "mistralai/Ministral-3-3B-Instruct-2512-BF16",
            ),
            (
                "nemotron-3-nano-4b",
                "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
            ),
        ] {
            assert_eq!(listed(text), name);
        }
    }

    #[test]
    fn never_guesses() {
        let error = |text: &str| find(text).unwrap_err().to_string();
        assert!(error("qwen3").contains("Similar ones are: "));
        assert!(error("qwen3").contains("Qwen3-0.6B"));
        assert!(error("llama-2").contains("`ollm list`"));
        assert!(find("").is_err());
        assert!(find("a/b/c").is_err());
    }

    #[test]
    fn other_models_keep_their_version() {
        for (text, name) in [
            ("maker/model", "maker/model"),
            ("Qwen/Qwen3-0.6B@main", "Qwen/Qwen3-0.6B@main"),
            ("https://huggingface.co/maker/model", "maker/model"),
        ] {
            let choice = find(text).unwrap();
            assert!(matches!(choice, Choice::Other(_)), "{text}");
            assert_eq!(choice.name(), name);
        }
        for folder in ["./model", "/models/a", "../a/b", "."] {
            assert!(matches!(find(folder), Ok(Choice::Folder(_))));
        }
    }
}

//! API keys and what they may do.

pub mod command;

use std::{
    fs,
    io::{ErrorKind, Write},
    path::Path,
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::Result;

/// What a key may do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    ModelsUse,
    ModelsRead,
    ModelsWrite,
    ServerRead,
    All,
}

impl Scope {
    const EVERY: [Self; 5] = [
        Self::ModelsUse,
        Self::ModelsRead,
        Self::ModelsWrite,
        Self::ServerRead,
        Self::All,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::ModelsUse => "models:use",
            Self::ModelsRead => "models:read",
            Self::ModelsWrite => "models:write",
            Self::ServerRead => "server:read",
            Self::All => "all",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::EVERY.into_iter().find(|scope| scope.as_str() == name)
    }

    pub fn includes(self, other: Self) -> bool {
        self == Self::All || self == other || (self, other) == (Self::ModelsWrite, Self::ModelsRead)
    }
}

/// A key without the key itself. Nobody can guess it from its hash, because it has 256 random
/// bits.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Key {
    pub name: String,
    /// The SHA-256 of the key as hexadecimal digits
    hash: String,
    /// The last letters, to recognize it
    ending: String,
    /// As text, so that newer versions of this program can add some
    scopes: Vec<String>,
    created_at: u64,
    pub expires_at: Option<u64>,
}

impl Key {
    pub fn scopes(&self) -> Vec<Scope> {
        let scopes = self.scopes.iter();
        scopes.filter_map(|name| Scope::from_name(name)).collect()
    }

    pub fn is(&self, hash: &str) -> bool {
        self.hash == hash
    }

    pub fn is_expired(&self, now: u64) -> bool {
        self.expires_at.is_some_and(|end| end <= now)
    }
}

/// The hash of a key as hexadecimal digits
pub fn hash(key: &str) -> String {
    let hash = Sha256::digest(key.as_bytes());
    hash.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[derive(Default, Serialize, Deserialize)]
struct Contents {
    keys: Vec<Key>,
}

/// The keys in a file. If it does not exist, there are none.
pub fn read(path: &Path) -> Result<Vec<Key>> {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(format!("{}: {error}", path.display()).into()),
    };
    let contents = serde_json::from_str::<Contents>(&text);
    let wrong = |error| format!("{} is not a file with keys: {error}", path.display());
    Ok(contents.map_err(wrong)?.keys)
}

/// Changes the keys in a file. A server that reads it sees either the old or the new ones.
fn change<T>(path: &Path, change: impl FnOnce(&mut Vec<Key>) -> Result<T>) -> Result<T> {
    let fail = |error| format!("{}: {error}", path.display());
    let folder = path.parent().ok_or("this is not a path of a file")?;
    fs::create_dir_all(folder).map_err(fail)?;
    // Two commands at the same time come one after the other.
    let lock = private(&path.with_extension("lock"), true).map_err(fail)?;
    lock.lock().map_err(fail)?;
    let mut keys = read(path)?;
    let result = change(&mut keys)?;
    let new = path.with_extension(format!("{}.new", std::process::id()));
    let text = serde_json::to_string_pretty(&Contents { keys })? + "\n";
    let write = || {
        let mut file = private(&new, false)?;
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
        fs::rename(&new, path)
    };
    write().map_err(|error| {
        let _ = fs::remove_file(&new);
        fail(error)
    })?;
    Ok(result)
}

/// Creates a file that only its owner can read.
fn private(path: &Path, can_exist: bool) -> std::io::Result<fs::File> {
    let mut options = fs::OpenOptions::new();
    options.write(true);
    if can_exist {
        options.create(true).truncate(false);
    } else {
        options.create_new(true);
    }
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options.open(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scopes_include_others() {
        use Scope::*;
        assert!(Scope::EVERY.iter().all(|scope| All.includes(*scope)));
        assert!(ModelsWrite.includes(ModelsRead) && !ModelsRead.includes(ModelsWrite));
        assert!(!ModelsWrite.includes(ModelsUse) && !ModelsUse.includes(ModelsRead));
        for scope in Scope::EVERY {
            assert_eq!(Scope::from_name(scope.as_str()), Some(scope));
        }
        assert_eq!(Scope::from_name("models"), None);
    }

    #[test]
    fn hashes_as_everybody_does() {
        let expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        assert_eq!(hash("abc"), expected);
    }
}

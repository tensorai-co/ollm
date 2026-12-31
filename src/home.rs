//! Where `ollm` keeps its files

use std::{env, path::PathBuf};

use llm::catalog;

use crate::Result;

/// A file or a folder in `~/.ollm`
fn path(name: &str) -> Result<PathBuf> {
    let home = env::home_dir().filter(|home| !home.as_os_str().is_empty());
    let home = home.ok_or("there is no home folder. OLLM_MODELS says where the models are")?;
    Ok(home.join(".ollm").join(name))
}

/// Keeps the models in `OLLM_MODELS`, or else in `~/.ollm/models`.
pub fn use_models() -> Result {
    let folder = env::var_os("OLLM_MODELS").filter(|folder| !folder.is_empty());
    let folder = folder.map_or_else(|| path("models"), |folder| Ok(folder.into()))?;
    catalog::set_folder(folder);
    Ok(())
}

/// The file with the API keys if nobody chose another one
pub fn keys() -> Result<PathBuf> {
    path("keys.json")
}

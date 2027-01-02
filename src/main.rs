//! oLLM - Open Inference Large Language Models

mod bench;
mod cli;
mod devices;
mod home;
mod info;
mod keys;
mod list;
mod open;
mod run;
mod serve;

use std::{
    error::Error,
    io::{ErrorKind, Write, stdout},
    time::{SystemTime, UNIX_EPOCH},
};

use clap::Parser;

type Result<T = (), E = Box<dyn Error + Send + Sync>> = std::result::Result<T, E>;

fn main() {
    let cli = cli::Cli::parse();
    let result = home::use_models().and_then(|()| cli.run());
    if let Err(error) = &result {
        eprintln!("error: {}", describe(&**error));
    }
    end(i32::from(result.is_err()))
}

/// Ends the program at once, also while a model still loads or answers on another thread. The
/// usual way would let the GPU driver clean up under it, and that can crash.
fn end(code: i32) -> ! {
    let _ = stdout().flush();
    signal_hook::low_level::exit(code)
}

/// Prints text. It is no error if nobody reads all of it, as in `ollm list | head`.
fn print(text: &str) -> Result {
    match stdout().write_all(text.as_bytes()) {
        Err(error) if error.kind() == ErrorKind::BrokenPipe => Ok(()),
        result => Ok(result?),
    }
}

/// Seconds since 1970
fn now() -> u64 {
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    now.unwrap_or_default().as_secs()
}

/// An error with its reasons, in one line.
fn describe(error: &(dyn Error + 'static)) -> String {
    let mut text = error.to_string();
    let mut next = error.source();
    while let Some(reason) = next {
        let reason_text = reason.to_string();
        // Some errors already have their reason in their own text.
        if !text.contains(&reason_text) {
            text += &format!(": {reason_text}");
        }
        next = reason.source();
    }
    text
}

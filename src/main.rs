//! oLLM - Open Inference Large Language Models

mod bench;
mod catalog;
mod cli;
mod info;
mod list;
mod open;
mod run;
mod serve;

use std::{error::Error, process::ExitCode};

use clap::Parser;

type Result<T = (), E = Box<dyn Error + Send + Sync>> = std::result::Result<T, E>;

fn main() -> ExitCode {
    match cli::Cli::parse().run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {}", describe(&*error));
            ExitCode::FAILURE
        }
    }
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

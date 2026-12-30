//! The commands and their flags.

use std::{net::IpAddr, path::PathBuf};

use clap::{Args, Parser, Subcommand};

use crate::{Result, bench, info, list, open, run, serve};

/// oLLM - Open Inference Large Language Models
#[derive(Parser)]
#[command(version, arg_required_else_help = true, after_help = EXAMPLES)]
pub struct Cli {
    #[command(subcommand)]
    command: Command,
}

const EXAMPLES: &str = "\
Examples:
  ollm run                                   Pick a model and chat
  ollm run model-7b \"Why is the sky blue?\"
  ollm serve model-7b                        An API for the OpenAI libraries
  ollm bench model-7b                        How fast is this GPU?
  ollm list 7b                               The models to choose from

A model can be a name from `ollm list`, a name on Hugging Face such as
publisher/model-7b, or a folder such as ./model-7b.";

#[derive(Subcommand)]
enum Command {
    /// Chat with a model, or answer one prompt
    Run(RunArgs),
    /// Start an API that works with the OpenAI libraries
    Serve(ServeArgs),
    /// Measure how fast a model is on this computer
    Bench(BenchArgs),
    /// Download a model
    Pull {
        /// The name of the model
        model: String,
    },
    /// Show the models to choose from
    #[command(visible_alias = "ls")]
    List {
        /// Only models with this in their name
        filter: Option<String>,
        /// Only models that are on this computer
        #[arg(long)]
        downloaded: bool,
        /// Print JSON, with the exact address of each model
        #[arg(long)]
        json: bool,
    },
    /// Show the GPUs, the memory and the folder of the models
    Info,
}

/// Where a model runs
#[derive(Args, Clone)]
pub struct Place {
    /// `cuda:0`, `cuda:1` or `cpu` [default: the first GPU, or else the CPU]
    #[arg(long, env = "OLLM_DEVICE", value_name = "NAME")]
    pub device: Option<String>,
    /// The share of the GPU's memory to use
    #[arg(long, env = "OLLM_MEMORY", value_name = "SHARE", default_value_t = 0.9)]
    pub memory: f32,
}

#[derive(Args)]
pub struct RunArgs {
    /// The model. Without it, you can pick one
    pub model: Option<String>,
    /// What to ask. Without it, you can chat
    pub prompt: Vec<String>,
    /// Says how to answer
    #[arg(long, value_name = "TEXT")]
    pub system: Option<String>,
    /// The most new tokens of an answer, with reasoning
    #[arg(long, value_name = "COUNT")]
    pub max_tokens: Option<usize>,
    /// How much is left to chance, from 0 on [default: what the publisher recommends]
    #[arg(long, value_name = "NUMBER")]
    pub temperature: Option<f32>,
    /// Choose only from the most likely tokens with this probability together
    #[arg(long, value_name = "NUMBER")]
    pub top_p: Option<f32>,
    /// Choose only from this many of the most likely tokens
    #[arg(long, value_name = "COUNT")]
    pub top_k: Option<usize>,
    /// Makes the answers repeatable
    #[arg(long, value_name = "NUMBER")]
    pub seed: Option<u64>,
    #[command(flatten)]
    pub place: Place,
}

#[derive(Args)]
pub struct ServeArgs {
    /// The model. Without it, you can pick one
    pub model: Option<String>,
    /// The address to listen on. `0.0.0.0` lets other computers connect
    #[arg(long, env = "OLLM_HOST", default_value = "127.0.0.1")]
    pub host: IpAddr,
    /// The port to listen on
    #[arg(long, env = "OLLM_PORT", default_value_t = 8000)]
    pub port: u16,
    /// Only accept requests with this key
    #[arg(long, env = "OLLM_API_KEY", value_name = "KEY", hide_env_values = true)]
    pub api_key: Option<String>,
    /// Another name for the model in the API
    #[arg(long, env = "OLLM_SERVED_MODEL_NAME", value_name = "NAME")]
    pub served_model_name: Option<String>,
    #[command(flatten)]
    pub place: Place,
}

#[derive(Args)]
pub struct BenchArgs {
    /// The model. Without it, you can pick one
    pub model: Option<String>,
    /// The tokens in each prompt
    #[arg(long, value_name = "COUNT", default_value = "1024", value_parser = at_least::<1>)]
    pub input_tokens: usize,
    /// The new tokens for each prompt
    #[arg(long, value_name = "COUNT", default_value = "256", value_parser = at_least::<2>)]
    pub output_tokens: usize,
    /// How many requests to start at once, such as 1,8,32 [default: 1,8,64,256, or what fits]
    #[arg(long, value_name = "COUNTS", value_delimiter = ',', value_parser = at_least::<1>)]
    pub concurrency: Vec<usize>,
    /// What the computer costs in an hour. Adds the cost of 1M tokens
    #[arg(long, value_name = "DOLLARS")]
    pub price_per_hour: Option<f64>,
    /// Print JSON, with more details
    #[arg(long)]
    pub json: bool,
    #[command(flatten)]
    pub place: Place,
}

fn at_least<const LEAST: usize>(text: &str) -> Result<usize, String> {
    match text.parse() {
        Ok(count) if (LEAST..=10_000_000).contains(&count) => Ok(count),
        _ => Err(format!("this has to be a number from {LEAST} on")),
    }
}

impl Cli {
    pub fn run(self) -> Result {
        match self.command {
            Command::Run(args) => run::run(args),
            Command::Serve(args) => serve::serve(args),
            Command::Bench(args) => bench::bench(args),
            Command::Pull { model } => {
                let folder: PathBuf = open::pull(&model)?;
                // Scripts can use this.
                println!("{}", folder.display());
                Ok(())
            }
            Command::List {
                filter,
                downloaded,
                json,
            } => list::list(filter.as_deref(), downloaded, json),
            Command::Info => info::info(),
        }
    }
}

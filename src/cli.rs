//! The commands and their flags.

use std::{net::IpAddr, path::PathBuf};

use clap::{Args, Parser, Subcommand};

use crate::{
    Result, bench, home, info,
    keys::{Scope, command},
    list, open, run, serve,
};

/// oLLM - Open Inference Large Language Models
#[derive(Parser)]
#[command(version, arg_required_else_help = true, after_help = EXAMPLES)]
pub struct Cli {
    #[command(subcommand)]
    command: Command,
}

const EXAMPLES: &str = "\
Examples:
  ollm list qwen                             The models to choose from
  ollm add qwen3.5:4b                        Download one of them
  ollm add qwen3.5:4b@q4_k_m                 The same in another version
  ollm run qwen3.5:4b                        Chat
  ollm run qwen3.5:4b \"Why is the sky blue?\"
  ollm serve gpt-oss:20b                     An API for the OpenAI libraries
  ollm serve                                 The same for all models you have
  ollm bench gemma4:e4b                      How fast is this GPU?

A model is always a name from `ollm list`: model:size, or model:size@version.";

#[derive(Subcommand)]
enum Command {
    /// Download a model
    // The name of older versions of this program
    #[command(alias = "pull")]
    Add {
        /// The model. Without it, you can pick one
        model: Option<String>,
        /// Do not show the progress bar
        #[arg(long)]
        no_progress: bool,
    },
    /// Delete a model from this computer
    #[command(alias = "remove")]
    Rm {
        /// The model
        model: String,
    },
    /// Chat with a model, or answer one prompt
    Run(RunArgs),
    /// Start an API that works with the OpenAI libraries
    Serve(ServeArgs),
    /// Measure how fast a model is on this computer
    Bench(BenchArgs),
    /// Show the models to choose from
    #[command(visible_alias = "ls")]
    List {
        /// Only models with this in their name, or from this publisher
        filter: Option<String>,
        /// Only models that can do this: tools, reasoning, structured_outputs, or read image
        #[arg(long, value_name = "NAME", value_parser = CAPABILITIES)]
        capability: Option<String>,
        /// Only models that are on this computer
        #[arg(long)]
        downloaded: bool,
        /// Print JSON, with the exact address of each model
        #[arg(long)]
        json: bool,
    },
    /// Make and delete API keys for `ollm serve`
    Key {
        #[command(subcommand)]
        command: KeyCommand,
        #[command(flatten)]
        file: KeyFile,
    },
    /// Show what a model can do. Without one, show the GPUs and the folder of the models
    Info {
        /// The model
        model: Option<String>,
    },
}

#[derive(Subcommand)]
enum KeyCommand {
    /// Make a key. It is shown only once
    Add {
        /// What the key is for, such as the name of an app
        name: String,
        /// What it may do: models:use, models:read, models:write, server:read or all
        #[arg(
            long,
            value_name = "SCOPES",
            value_delimiter = ',',
            default_value = "models:use"
        )]
        #[arg(value_parser = command::scope)]
        scopes: Vec<Scope>,
        /// How long it works, such as 12h, 90d or 1y [default: until it is deleted]
        #[arg(long, value_name = "TIME", value_parser = command::time)]
        expires: Option<u64>,
    },
    /// Show all keys, but not the secret part
    #[command(visible_alias = "ls")]
    List,
    /// Delete a key. A running server refuses it at once
    #[command(alias = "remove")]
    Rm {
        /// The name of the key
        name: String,
    },
}

/// Where the keys are
#[derive(Args, Clone)]
pub struct KeyFile {
    /// The file with the keys of `ollm key` [default: ~/.ollm/keys.json]
    #[arg(long, env = "OLLM_API_KEY_FILE", value_name = "FILE", global = true)]
    pub api_key_file: Option<PathBuf>,
}

impl KeyFile {
    pub fn path(self) -> Result<PathBuf> {
        self.api_key_file.map_or_else(home::keys, Ok)
    }
}

/// What `ollm list --capability` knows
const CAPABILITIES: [&str; 4] = ["tools", "reasoning", "structured_outputs", "image"];

/// Where a model runs
#[derive(Args, Clone)]
pub struct Place {
    /// `cuda:0`, `cuda:1` or `cpu`, or several GPUs for one model, as `cuda:0,cuda:1` [default:
    /// the first GPU, and more if a model needs them, or else the CPU]
    #[arg(long, env = "OLLM_DEVICE", value_name = "NAMES")]
    pub device: Option<String>,
    /// The share of each GPU's memory to use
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
    /// A picture for the first message, as a JPEG, PNG, WebP or GIF file. Can be repeated
    #[arg(long, value_name = "FILE")]
    pub image: Vec<PathBuf>,
    /// Answer with JSON that fits to the JSON schema in this file
    #[arg(long, value_name = "FILE")]
    pub schema: Option<PathBuf>,
    #[command(flatten)]
    pub place: Place,
}

#[derive(Args)]
pub struct ServeArgs {
    /// The only model that requests can use. Without it, they can use all that are downloaded
    pub model: Option<String>,
    /// The address to listen on. `0.0.0.0` lets other computers connect
    #[arg(long, env = "OLLM_HOST", default_value = "127.0.0.1")]
    pub host: IpAddr,
    /// The port to listen on
    #[arg(long, env = "OLLM_PORT", default_value_t = 8000)]
    pub port: u16,
    /// A key that may do everything. `ollm key add` makes others that may do less
    #[arg(long, env = "OLLM_API_KEY", value_name = "KEY", hide_env_values = true)]
    pub api_key: Option<String>,
    #[command(flatten)]
    pub key_file: KeyFile,
    /// The certificate for HTTPS, as a PEM file
    #[arg(long, env = "OLLM_TLS_CERT", value_name = "FILE", requires = "tls_key")]
    pub tls_cert: Option<PathBuf>,
    /// The key of the certificate, as a PEM file
    #[arg(long, env = "OLLM_TLS_KEY", value_name = "FILE", requires = "tls_cert")]
    pub tls_key: Option<PathBuf>,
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
            Command::Add { model, no_progress } => open::add(model.as_deref(), !no_progress),
            Command::Rm { model } => open::remove(&model),
            Command::Key { command, file } => {
                let file = file.path()?;
                match command {
                    KeyCommand::Add {
                        name,
                        scopes,
                        expires,
                    } => command::add(&file, &name, &scopes, expires),
                    KeyCommand::List => command::list(&file),
                    KeyCommand::Rm { name } => command::remove(&file, &name),
                }
            }
            Command::List {
                filter,
                capability,
                downloaded,
                json,
            } => {
                let filter = filter.as_deref();
                list::list(filter, capability.as_deref(), downloaded, json)
            }
            Command::Info { model } => match model {
                Some(model) => info::model(&model),
                None => info::info(),
            },
        }
    }
}

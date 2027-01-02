//! `ollm run`

use std::{
    error::Error,
    fs,
    io::{IsTerminal, Read, Write, stderr, stdin, stdout},
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use llm::{Event, Finish, Image, Message, Modality, Model};
use rustyline::{DefaultEditor, error::ReadlineError};
use serde_json::Value;

use crate::{Result, cli::RunArgs, devices::Devices, open};

const GRAY: &str = "\x1b[2m";
const PLAIN: &str = "\x1b[0m";

/// The most tokens of a model that does not chat. It rarely comes to an end by itself.
const CONTINUED: usize = 256;

pub fn run(args: RunArgs) -> Result {
    let prompt = prompt(&args)?;
    let schema = args.schema.as_deref().map(schema).transpose()?;
    let images: llm::Result<_> = args.image.iter().map(Image::open).collect();
    let images: Vec<_> = images?;
    let devices = Devices::read(args.place.device.as_deref())?;
    let (entry, devices) = open::choose(args.model.as_deref(), &devices)?;
    if !images.is_empty() && !entry.model.input_modalities.contains(&Modality::Image) {
        let name = &entry.model.name;
        let hint = "Models that can: ollm list --capability image";
        return Err(format!("{name} cannot read pictures. {hint}").into());
    }
    let model = open::open(&entry, &devices, &args.place)?;
    if !model.can_chat() {
        eprintln!("This is a base model. It does not chat, and only continues what you write.");
    }

    // Stops an answer. If there is none, it ends the program.
    let stop = Arc::new(AtomicBool::new(false));
    let is_writing = Arc::new(AtomicBool::new(false));
    let (signal, busy) = (stop.clone(), is_writing.clone());
    ctrlc::set_handler(move || {
        if !busy.load(Ordering::Relaxed) || signal.swap(true, Ordering::Relaxed) {
            eprintln!("{PLAIN}");
            crate::end(130);
        }
    })?;

    let mut chat = Chat {
        model,
        messages: args.system.iter().map(Message::system).collect(),
        args,
        schema,
        images,
        stop,
        is_writing,
    };
    match prompt {
        Some(prompt) => chat.ask(prompt),
        None => chat.talk(),
    }
}

/// What to ask, from the arguments and from a pipe. `None` starts a chat.
fn prompt(args: &RunArgs) -> Result<Option<String>> {
    let mut prompt = args.prompt.join(" ");
    if !stdin().is_terminal() {
        let mut piped = String::new();
        // Without a prompt, the pipe has all of it.
        stdin().read_to_string(&mut piped)?;
        if !piped.trim().is_empty() {
            if !prompt.is_empty() {
                prompt += "\n\n";
            }
            prompt += piped.trim_end();
        }
        if prompt.is_empty() {
            return Err("there is nothing to answer".into());
        }
    }
    Ok((!prompt.is_empty()).then_some(prompt))
}

fn schema(path: &Path) -> Result<Value> {
    let problem = |error: &dyn Error| format!("{}: {error}", path.display());
    let text = fs::read_to_string(path).map_err(|error| problem(&error))?;
    Ok(serde_json::from_str(&text).map_err(|error| problem(&error))?)
}

struct Chat {
    model: Model,
    messages: Vec<Message>,
    args: RunArgs,
    schema: Option<Value>,
    /// For the next message
    images: Vec<Image>,
    stop: Arc<AtomicBool>,
    is_writing: Arc<AtomicBool>,
}

impl Chat {
    fn talk(&mut self) -> Result {
        eprintln!("Type a message. `/clear` starts again, and `/bye` ends.");
        let start = self.messages.len();
        let mut editor = DefaultEditor::new()?;
        loop {
            let line = match editor.readline("> ") {
                Ok(line) => line,
                Err(ReadlineError::Interrupted | ReadlineError::Eof) => return Ok(()),
                Err(error) => return Err(error.into()),
            };
            match line.trim() {
                "" => continue,
                "/bye" | "/exit" => return Ok(()),
                "/clear" => {
                    self.messages.truncate(start);
                    continue;
                }
                _ => {}
            }
            editor.add_history_entry(&line)?;
            let count = self.messages.len();
            // A message that does not fit is no reason to lose the chat.
            if let Err(error) = self.ask(line) {
                eprintln!("error: {}", crate::describe(&*error));
                self.messages.truncate(count);
            } else {
                self.images.clear();
            }
        }
    }

    /// Asks, prints the answer and remembers both.
    fn ask(&mut self, prompt: String) -> Result {
        let message = Message::user(prompt);
        let images = self.images.iter().cloned();
        self.messages.push(images.fold(message, Message::image));
        self.stop.store(false, Ordering::Relaxed);
        self.is_writing.store(true, Ordering::Relaxed);
        let result = self.answer();
        self.is_writing.store(false, Ordering::Relaxed);
        self.messages.push(result?);
        Ok(())
    }

    fn answer(&self) -> Result<Message> {
        let args = &self.args;
        let mut request = match self.messages.last() {
            Some(last) if !self.model.can_chat() => {
                let request = self.model.complete(last.text());
                request.max_tokens(CONTINUED)
            }
            _ => self.model.chat(&self.messages),
        };
        if let Some(count) = args.max_tokens {
            request = request.max_tokens(count);
        }
        if let Some(temperature) = args.temperature {
            request = request.temperature(temperature);
        }
        if let Some(share) = args.top_p {
            request = request.top_p(share);
        }
        if let Some(count) = args.top_k {
            request = request.top_k(count);
        }
        if let Some(seed) = args.seed {
            request = request.seed(seed);
        }

        if let Some(schema) = &self.schema {
            request = request.json_schema(schema.clone());
        }

        let show_reasoning = stdout().is_terminal() && stderr().is_terminal();
        let mut answer = String::new();
        let mut reasoning = None::<String>;
        let mut is_reasoning = false;
        for event in request.stream()? {
            match event? {
                Event::Reasoning(text) => {
                    if show_reasoning {
                        let color = if is_reasoning { "" } else { GRAY };
                        eprint!("{color}{text}");
                    }
                    is_reasoning = true;
                    reasoning.get_or_insert_default().push_str(&text);
                }
                Event::Text(text) => {
                    if is_reasoning && show_reasoning {
                        eprintln!("{PLAIN}\n");
                    }
                    is_reasoning = false;
                    print!("{text}");
                    answer += &text;
                }
                Event::Done(summary) => {
                    if is_reasoning && show_reasoning {
                        eprint!("{PLAIN}");
                    }
                    println!();
                    if summary.finish == Finish::Length {
                        eprintln!("(The answer was cut off after {} tokens.)", summary.tokens);
                    }
                }
                _ => {}
            }
            stdout().flush()?;
            if self.stop.load(Ordering::Relaxed) {
                eprintln!("{PLAIN}");
                break;
            }
        }
        let mut answer = Message::assistant(answer);
        answer.reasoning = reasoning;
        Ok(answer)
    }
}

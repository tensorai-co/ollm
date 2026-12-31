//! `ollm run`

use std::{
    io::{IsTerminal, Read, Write, stderr, stdin, stdout},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use llm::{Event, Finish, Message, Model};
use rustyline::{DefaultEditor, error::ReadlineError};

use crate::{Result, cli::RunArgs, open};

const GRAY: &str = "\x1b[2m";
const PLAIN: &str = "\x1b[0m";

/// The most tokens of a model that does not chat. It rarely comes to an end by itself.
const CONTINUED: usize = 256;

pub fn run(args: RunArgs) -> Result {
    let prompt = prompt(&args)?;
    let device = open::device(args.place.device.as_deref())?;
    let entry = open::choose(args.model.as_deref(), &device)?;
    let model = open::open(&entry, &device, &args.place)?;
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

struct Chat {
    model: Model,
    messages: Vec<Message>,
    args: RunArgs,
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
            }
        }
    }

    /// Asks, prints the answer and remembers both.
    fn ask(&mut self, prompt: String) -> Result {
        self.messages.push(Message::user(prompt));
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
                let request = self.model.complete(&last.text);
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

        let show_reasoning = stdout().is_terminal() && stderr().is_terminal();
        let mut answer = Message::assistant("");
        let mut is_reasoning = false;
        for event in request.stream()? {
            match event? {
                Event::Reasoning(text) => {
                    if show_reasoning {
                        let color = if is_reasoning { "" } else { GRAY };
                        eprint!("{color}{text}");
                    }
                    is_reasoning = true;
                    answer.reasoning.get_or_insert_default().push_str(&text);
                }
                Event::Text(text) => {
                    if is_reasoning && show_reasoning {
                        eprintln!("{PLAIN}\n");
                    }
                    is_reasoning = false;
                    print!("{text}");
                    answer.text += &text;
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
        Ok(answer)
    }
}

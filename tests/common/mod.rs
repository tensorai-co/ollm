//! The real program with tiny models. They have random weights, so what they write makes no
//! sense.
#![allow(dead_code)] // Each test file needs only a part.

use std::{
    fs,
    io::{BufRead, BufReader},
    path::Path,
    process::{Child, Command, Output, Stdio},
    sync::LazyLock,
    thread,
};

use llm::catalog::find;
use serde_json::{Value, json};
use tempfile::TempDir;

/// A name from the list. In the tests, a tiny model takes its place. It knows 41 tokens: the
/// small letters and a few others.
pub const MODEL: &str = "qwen3:0.6b";

/// A base model from the list. The same tiny model stands for it, without a template.
pub const BASE: &str = "tri-base:0.5b";

/// A model from the list that can use tools. The same tiny model stands for it, but with the
/// letters for JSON.
pub const TOOLS: &str = "qwen3:1.7b";

/// A model from the list that can read pictures. A tiny model of the same kind stands for it,
/// with the same tokenizer as the others and the marks for pictures.
pub const SEES: &str = "qwen3.5:0.8b";

pub const TINY: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/tiny");

pub const TINY_IMAGE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/tiny-image");

/// The folder of downloaded models, which has only the tiny ones.
pub fn cache() -> &'static Path {
    static CACHE: LazyLock<TempDir> = LazyLock::new(|| {
        let cache = tempfile::tempdir().unwrap();
        for name in [MODEL, BASE, TOOLS, SEES] {
            let address = &find(name).unwrap().version.address;
            let path = address.trim_start_matches("https://huggingface.co/");
            let (page, commit) = path.split_once("/tree/").unwrap();
            let folder = format!("models--{}/snapshots/{commit}", page.replace('/', "--"));
            let folder = cache.path().join(folder);
            fs::create_dir_all(&folder).unwrap();
            let sources = [TINY, TINY_IMAGE];
            for source in &sources[..1 + usize::from(name == SEES)] {
                for file in fs::read_dir(source).unwrap() {
                    let file = file.unwrap();
                    fs::copy(file.path(), folder.join(file.file_name())).unwrap();
                }
            }
            if name == BASE {
                fs::write(folder.join("tokenizer_config.json"), "{}").unwrap();
            }
            if name == TOOLS {
                can_use_tools(&folder);
            }
            if name == SEES {
                can_see(&folder);
            }
        }
        cache
    });
    CACHE.path()
}

/// Adds the marks for pictures.
pub fn can_see(folder: &Path) {
    let path = folder.join("tokenizer.json");
    let mut tokenizer = read(&fs::read_to_string(&path).unwrap());
    let marks = ["<|vision_end|>", "<|vision_start|>", "<|image_pad|>"];
    for (id, token) in [57, 58, 60].into_iter().zip(marks) {
        tokenizer["added_tokens"]
            .as_array_mut()
            .unwrap()
            .push(json!({
                "id": id, "content": token, "special": true, "normalized": false,
                "single_word": false, "lstrip": false, "rstrip": false,
            }));
    }
    fs::write(path, tokenizer.to_string()).unwrap();
    let template = "\
        {% for message in messages %}{{ '<|model|>' if message.role == 'assistant' else '<|user|>' }}\
        {% if message.content is string %}{{ message.content }}{% else %}\
        {% for part in message.content %}{% if part.type == 'image' %}\
        <|vision_start|><|image_pad|><|vision_end|>{% else %}{{ part.text }}{% endif %}\
        {% endfor %}{% endif %}<|end|>{% endfor %}<|model|>";
    let config = json!({"chat_template": template, "eos_token": "<|end|>"});
    fs::write(folder.join("tokenizer_config.json"), config.to_string()).unwrap();
}

/// Changes the tokenizer of a tiny model.
pub fn can_use_tools(folder: &Path) {
    let letter = |char| match char {
        ' ' => "\u{120}".to_owned(),
        '\n' => "\u{10a}".to_owned(),
        char => String::from(char),
    };
    // The model has scores for 64 tokens. All others are only for prompts.
    let first = "{}[]\":,.-0123456789abcdefgilmnorstuy_ <>/\\\n";
    let control = [
        "<|end|>",
        "<|user|>",
        "<|model|>",
        "<tool_call>",
        "</tool_call>",
    ];
    let others = (' '..='~').filter(|char| !first.contains(*char));
    let words = first.chars().map(letter).chain(control.map(str::to_owned));
    let words = words.chain(others.map(letter)).enumerate();
    let vocab = words.map(|(id, word)| (word, id.into()));
    let added = control.iter().enumerate().map(|(at, token)| {
        json!({
            "id": first.len() + at, "content": token, "special": true, "normalized": false,
            "single_word": false, "lstrip": false, "rstrip": false,
        })
    });
    let path = folder.join("tokenizer.json");
    let mut tokenizer = read(&fs::read_to_string(&path).unwrap());
    tokenizer["added_tokens"] = added.collect();
    tokenizer["model"]["vocab"] = Value::Object(vocab.collect());
    fs::write(path, tokenizer.to_string()).unwrap();

    let template = "\
        {% for tool in tools or [] %}<|user|>{{ tool.function.name }}\
        {{ tool.function.description or '' }}<|end|>{% endfor %}\
        {% for message in messages %}{% if message.role == 'assistant' %}<|model|>\
        {{ message.reasoning_content or '' }}\
        {{ message.content or '' }}{% for call in message.tool_calls or [] %}<tool_call>\
        {{ {'name': call.function.name, 'arguments': call.function.arguments} | tojson }}\
        </tool_call>{% endfor %}{% else %}<|user|>{{ message.content }}{% endif %}<|end|>\
        {% endfor %}<|model|>";
    let config = json!({"chat_template": template, "eos_token": "<|end|>"});
    fs::write(folder.join("tokenizer_config.json"), config.to_string()).unwrap();
    let path = folder.join("config.json");
    let mut config = read(&fs::read_to_string(&path).unwrap());
    config["max_position_embeddings"] = 2048.into();
    fs::write(path, config.to_string()).unwrap();
}

pub fn ollm(arguments: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_ollm"));
    command.args(arguments).env("HF_HUB_OFFLINE", "1");
    command.env("OLLM_MODELS", cache());
    // Nothing from the folder that other programs share
    command.env("HF_HUB_CACHE", cache().join("nothing"));
    command.env("OLLM_API_KEY_FILE", cache().join("no-keys.json"));
    for name in [
        "OLLM_API_KEY",
        "OLLM_HOST",
        "OLLM_PORT",
        "OLLM_MEMORY",
        "OLLM_SERVED_MODEL_NAME",
        "OLLM_TLS_CERT",
        "OLLM_TLS_KEY",
    ] {
        command.env_remove(name);
    }
    command.env("OLLM_DEVICE", "cpu").stdin(Stdio::null());
    command
}

pub fn text(bytes: &[u8]) -> String {
    String::from_utf8(bytes.to_vec()).unwrap()
}

pub fn error(output: &Output) -> String {
    assert_eq!(output.status.code(), Some(1));
    text(&output.stderr)
}

/// Ends with the test.
pub struct Server {
    pub child: Child,
    pub port: u16,
}

impl Server {
    pub fn start(more: &[&str]) -> Self {
        Self::with(MODEL, more)
    }

    pub fn with(model: &str, more: &[&str]) -> Self {
        let start = ["serve", model, "--port", "0", "--served-model-name", "tiny"];
        Self::run(&mut ollm(&[&start, more].concat()))
    }

    /// Runs a command, and waits until it is ready.
    pub fn run(command: &mut Command) -> Self {
        let mut child = command.stderr(Stdio::piped()).spawn().unwrap();
        let mut lines = BufReader::new(child.stderr.take().unwrap()).lines();
        let ready = lines.find_map(|line| {
            let line = line.unwrap();
            let address = line.strip_prefix("Ready at http")?;
            let (_, port) = address.strip_suffix("/v1")?.rsplit_once(':')?;
            port.parse().ok()
        });
        thread::spawn(move || lines.for_each(drop));
        Self {
            child,
            port: ready.expect("the server did not start"),
        }
    }

    pub fn call(&self, path: &str, body: Option<Value>, key: Option<&str>) -> (u16, String) {
        let address = format!("http://127.0.0.1:{}{path}", self.port);
        let config = ureq::Agent::config_builder().http_status_as_error(false);
        let agent = ureq::Agent::new_with_config(config.build());
        let key = key.map(|key| format!("Bearer {key}")).unwrap_or_default();
        let reply = match body {
            Some(body) => agent
                .post(address)
                .header("Authorization", key)
                .send_json(body),
            None => agent.get(address).header("Authorization", key).call(),
        };
        let mut reply = reply.unwrap();
        let text = reply.body_mut().read_to_string().unwrap();
        (reply.status().as_u16(), text)
    }

    pub fn respond(&self, more: Value) -> (u16, String) {
        let mut body = json!({
            "model": "tiny", "input": "all", "max_output_tokens": 8, "temperature": 0,
        });
        body.as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        self.call("/v1/responses", Some(body), None)
    }

    pub fn chat(&self, more: Value) -> (u16, String) {
        let mut body = json!({
            "model": "tiny", "messages": [{"role": "user", "content": "all"}],
            "max_tokens": 8, "temperature": 0,
        });
        body.as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        self.call("/v1/chat/completions", Some(body), None)
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub fn read(text: &str) -> Value {
    serde_json::from_str(text).unwrap()
}

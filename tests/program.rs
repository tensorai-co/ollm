//! Runs the real program with a tiny model. The model has random weights, so what it
//! writes makes no sense. The network is off.

use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    path::Path,
    process::{Child, Command, Output, Stdio},
    sync::LazyLock,
    thread,
    time::{Duration, Instant},
};

use base64::{Engine, engine::general_purpose::STANDARD};
use llm::catalog::find;
use serde_json::{Value, json};
use tempfile::TempDir;

/// A name from the list. In the tests, a tiny model takes its place. It knows 41 tokens: the
/// small letters and a few others.
const MODEL: &str = "qwen3:0.6b";

/// A base model from the list. The same tiny model stands for it, without a template.
const BASE: &str = "tri-base:0.5b";

/// A model from the list that can use tools. The same tiny model stands for it, but with the
/// letters for JSON.
const TOOLS: &str = "qwen3:1.7b";

/// A model from the list that can read pictures. A tiny model of the same kind stands for it,
/// with the same tokenizer as the others and the marks for pictures.
const SEES: &str = "qwen3.5:0.8b";

/// A PNG file with 24 x 16 pixels, red on the left and blue on the right
const PICTURE: &str = "iVBORw0KGgoAAAANSUhEUgAAABgAAAAQCAIAAACDRijCAAAAHklEQVR42mM4ISdHEBGh5ATDqEGjBo0aNGoQZQYBAOinhhDdMNLQAAAAAElFTkSuQmCC";

const TINY: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/tiny");

const TINY_IMAGE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/tiny-image");

/// The folder of downloaded models, which has only the tiny ones.
fn cache() -> &'static Path {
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
fn can_see(folder: &Path) {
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
fn can_use_tools(folder: &Path) {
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

fn ollm(arguments: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_ollm"));
    command.args(arguments).env("HF_HUB_OFFLINE", "1");
    command.env("HF_HUB_CACHE", cache());
    for name in ["OLLM_API_KEY", "OLLM_HOST", "OLLM_PORT", "OLLM_MEMORY"] {
        command.env_remove(name);
    }
    command.env("OLLM_DEVICE", "cpu").stdin(Stdio::null());
    command
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8(bytes.to_vec()).unwrap()
}

fn error(output: &Output) -> String {
    assert_eq!(output.status.code(), Some(1));
    text(&output.stderr)
}

#[test]
fn answers_a_prompt() {
    let arguments = [
        "run",
        MODEL,
        "hello",
        "--max-tokens",
        "5",
        "--temperature",
        "0",
    ];
    let output = ollm(&arguments).output().unwrap();
    assert!(output.status.success(), "{}", text(&output.stderr));
    assert!(!output.stdout.is_empty());

    // The same prompt from a pipe
    let mut command = ollm(&["run", MODEL, "--max-tokens", "5", "--temperature", "0"]);
    let command = command.stdin(Stdio::piped()).stdout(Stdio::piped());
    let mut child = command.stderr(Stdio::null()).spawn().unwrap();
    child.stdin.take().unwrap().write_all(b"hello\n").unwrap();
    let piped = child.wait_with_output().unwrap();
    assert_eq!(piped.stdout, output.stdout);
}

#[test]
fn says_what_is_wrong() {
    let run = |arguments: &[&str]| error(&ollm(arguments).output().unwrap());
    assert!(run(&["run", "gpt-5", "hi"]).contains("there is no model `gpt-5`"));
    assert!(run(&["add", "qwen3"]).contains("which size? There is qwen3:"));
    assert!(run(&["add", "gemma4:e"]).contains("Similar ones are"));
    assert!(run(&["add"]).contains("which model?"));
    // Only names from the list work: no folders, and no pages.
    for name in [TINY, "maker/model", "https://huggingface.co/maker/model"] {
        assert!(run(&["run", name, "hi"]).contains("`ollm list`"));
        assert!(run(&["add", name]).contains("`ollm list`"));
    }
    assert!(run(&["add", "Qwen/Qwen3-0.6B"]).contains("It is called `qwen3:0.6b`"));
    assert!(run(&["serve"]).contains("which model?"));
    assert!(run(&["run", MODEL]).contains("nothing to answer"));
    assert!(run(&["run", MODEL, "hi", "--memory", "2"]).contains("--memory"));
    assert!(run(&["run", MODEL, "hi", "--device", "tpu"]).contains("no device `tpu`"));
}

/// Only `ollm add` downloads. The other commands say how to call it.
#[test]
fn only_add_downloads() {
    let cache = tempfile::tempdir().unwrap();
    let run = |command: &str, model: &str| {
        let mut command = ollm(&[command, model]);
        let output = command.env("HF_HUB_CACHE", cache.path()).output();
        error(&output.unwrap())
    };
    let small = "qwen3.5:4b@q4_k_m";
    let expected = format!("{small} is not on this computer. This downloads it: ollm add {small}");
    for command in ["serve", "bench"] {
        assert!(run(command, small).contains(&expected));
    }
    let mut command = ollm(&["run", small, "hi"]);
    let output = command.env("HF_HUB_CACHE", cache.path()).output().unwrap();
    assert!(error(&output).contains(&expected));
    assert!(run("add", small).contains("the network is off"));
    assert!(run("add", "--no-progress").contains("which model?"));
}

#[test]
fn base_models_continue_a_text() {
    let output = ollm(&["run", BASE, "hello", "--max-tokens", "5"]).output();
    let output = output.unwrap();
    assert!(output.status.success(), "{}", text(&output.stderr));
    assert!(text(&output.stderr).contains("This is a base model"));
}

#[test]
fn measures_the_speed() {
    let short = [
        "--input-tokens",
        "20",
        "--output-tokens",
        "4",
        "--price-per-hour",
        "0.5",
    ];
    let start = ["bench", MODEL, "--concurrency", "1,3"];
    let bench = |more: &[&str]| {
        let output = ollm(&[&start[..], &short, more].concat()).output().unwrap();
        assert!(output.status.success(), "{}", text(&output.stderr));
        text(&output.stdout)
    };
    let table = bench(&[]);
    assert!(table.contains("| Requests at once |") && table.contains("| $"));
    let report = read(&bench(&["--json"]));
    assert_eq!(report["input_tokens"], 20);
    let loads = report["loads"].as_array().unwrap();
    assert_eq!(loads.len(), 2);
    for (load, count) in loads.iter().zip([1, 3]) {
        assert_eq!(load["concurrency"], count);
        assert_eq!(load["requests"], count * 3);
        let of = |name: &str| load[name]["median"].as_f64().unwrap();
        assert!(of("ttft_ms") > 0.0 && of("ttft_ms") <= of("e2e_ms"));
    }
    for name in ["input", "output"] {
        assert!(report[name]["dollars_per_million"].as_f64().unwrap() > 0.0);
    }
    let error = error(
        &ollm(&["bench", MODEL, "--input-tokens", "9000000"])
            .output()
            .unwrap(),
    );
    assert!(error.contains("only room for"), "{error}");
}

#[test]
fn lists_models() {
    let cache = tempfile::tempdir().unwrap();
    let list = |arguments: &[&str]| {
        let output = ollm(arguments).env("HF_HUB_CACHE", cache.path()).output();
        text(&output.unwrap().stdout)
    };
    let all = list(&["list"]);
    assert!(all.contains("qwen3:0.6b") && all.contains("gpt-oss:20b"));
    assert!(!list(&["ls", "qwen"]).contains("gpt-oss:20b"));
    assert_eq!(list(&["list", "--downloaded"]), "");
    let here = text(&ollm(&["list", "--downloaded"]).output().unwrap().stdout);
    assert!(here.contains(MODEL) && here.contains(BASE) && !here.contains("gpt-oss"));
    assert!(!all.contains(BASE));
    let entries: Value = serde_json::from_str(&list(&["list", "--json"])).unwrap();
    let address = entries[0]["address"].as_str().unwrap();
    assert!(address.starts_with("https://huggingface.co/") && address.contains("/tree/"));
    assert_eq!(entries[0]["downloaded"], false);
}

/// Ends with the test.
struct Server {
    child: Child,
    port: u16,
}

impl Server {
    fn start(more: &[&str]) -> Self {
        Self::with(MODEL, more)
    }

    fn with(model: &str, more: &[&str]) -> Self {
        let start = ["serve", model, "--port", "0", "--served-model-name", "tiny"];
        let mut command = ollm(&[&start, more].concat());
        let mut child = command.stderr(Stdio::piped()).spawn().unwrap();
        let mut lines = BufReader::new(child.stderr.take().unwrap()).lines();
        let ready = lines.find_map(|line| {
            let line = line.unwrap();
            let address = line.strip_prefix("Ready at http://127.0.0.1:")?;
            address.strip_suffix("/v1")?.parse().ok()
        });
        thread::spawn(move || lines.for_each(drop));
        Self {
            child,
            port: ready.expect("the server did not start"),
        }
    }

    fn call(&self, path: &str, body: Option<Value>, key: Option<&str>) -> (u16, String) {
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

    fn respond(&self, more: Value) -> (u16, String) {
        let mut body = json!({
            "model": "tiny", "input": "all", "max_output_tokens": 8, "temperature": 0,
        });
        body.as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        self.call("/v1/responses", Some(body), None)
    }

    fn chat(&self, more: Value) -> (u16, String) {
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

fn read(text: &str) -> Value {
    serde_json::from_str(text).unwrap()
}

#[test]
fn streams_the_same_answer() {
    let server = Server::start(&[]);
    let (status, whole) = server.chat(json!({}));
    assert_eq!(status, 200, "{whole}");
    let whole = read(&whole);
    assert_eq!(whole["object"], "chat.completion");
    let answer = whole["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(!answer.is_empty());

    let options = json!({"stream": true, "stream_options": {"include_usage": true}});
    let (status, events) = server.chat(options);
    assert_eq!(status, 200);
    let events: Vec<_> = events
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .collect();
    let (last, chunks) = events.split_last().unwrap();
    assert_eq!(*last, "[DONE]");
    let chunks: Vec<_> = chunks.iter().map(|chunk| read(chunk)).collect();
    let pieces = chunks
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str());
    assert_eq!(pieces.collect::<String>(), answer);
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    let [.., end, usage] = &chunks[..] else {
        panic!()
    };
    assert_eq!(
        end["choices"][0]["finish_reason"],
        whole["choices"][0]["finish_reason"]
    );
    assert_eq!(usage["usage"], whole["usage"]);
    assert_eq!(usage["choices"], json!([]));
}

/// The parts of a streamed answer
fn chunks(events: &str) -> Vec<Value> {
    let lines = events
        .lines()
        .filter_map(|line| line.strip_prefix("data: "));
    let lines = lines.filter(|line| *line != "[DONE]");
    lines.map(read).collect()
}

#[test]
fn answers_with_json() {
    let server = Server::with(TOOLS, &[]);
    let schema = json!({
        "type": "object",
        "properties": {"name": {"type": "string", "maxLength": 9}, "age": {"type": "integer"}},
        "required": ["name", "age"], "additionalProperties": false,
    });
    for seed in 0..4 {
        let format = json!({"type": "json_schema", "json_schema": {
            "name": "city", "strict": true, "schema": schema,
        }});
        let more = json!({
            "response_format": format, "seed": seed, "temperature": 1.5, "max_tokens": 300,
        });
        let (status, text) = server.chat(more);
        assert_eq!(status, 200, "{text}");
        let choice = &read(&text)["choices"][0];
        assert_eq!(choice["finish_reason"], "stop");
        let city = read(choice["message"]["content"].as_str().unwrap());
        assert!(city["name"].is_string() && city["age"].is_number());
        assert_eq!(city.as_object().unwrap().len(), 2);
    }
    let object = json!({"response_format": {"type": "json_object"}});
    let (status, text) = server.chat(object);
    let start = read(&text)["choices"][0]["message"]["content"].to_string();
    assert!(status == 200 && start.starts_with("\"{"), "{text}");
    let format = json!({"type": "json_schema", "json_schema": {
        "name": "list", "schema": {"type": "array", "uniqueItems": true},
    }});
    let (status, text) = server.chat(json!({"response_format": format}));
    assert!(
        status == 400 && text.contains("`/uniqueItems` is not supported"),
        "{text}"
    );

    // The same from the command line
    let file = tempfile::NamedTempFile::new().unwrap();
    fs::write(file.path(), schema.to_string()).unwrap();
    let path = file.path().to_str().unwrap();
    let output = ollm(&["run", TOOLS, "a", "--schema", path, "--max-tokens", "300"]).output();
    let output = output.unwrap();
    assert!(output.status.success(), "{}", text_of(&output));
    assert!(read(&text_of(&output))["name"].is_string());
    let missing = ollm(&["run", TOOLS, "a", "--schema", "no.json"]).output();
    assert!(error(&missing.unwrap()).contains("no.json"));
}

fn text_of(output: &Output) -> String {
    text(&output.stdout)
}

#[test]
fn calls_tools() {
    let server = Server::with(TOOLS, &[]);
    let tools = json!([{"type": "function", "function": {
        "name": "get_rate", "description": "a rate", "parameters": {
            "type": "object",
            "properties": {"city": {"enum": ["rome", "bern"]}, "day": {"type": "integer"}},
            "required": ["city", "day"], "additionalProperties": false,
        },
    }}]);
    let more = json!({
        "tools": tools, "tool_choice": "required", "parallel_tool_calls": false,
        "max_tokens": 400, "temperature": 1, "seed": 5,
    });
    let (status, text) = server.chat(more.clone());
    assert_eq!(status, 200, "{text}");
    let choice = &read(&text)["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    let message = &choice["message"];
    assert_eq!(message["content"], Value::Null);
    let [call] = &message["tool_calls"].as_array().unwrap()[..] else {
        panic!("{text}")
    };
    assert_eq!(
        (&call["type"], &call["function"]["name"]),
        (&json!("function"), &json!("get_rate"))
    );
    let arguments = read(call["function"]["arguments"].as_str().unwrap());
    assert!(["rome", "bern"].contains(&arguments["city"].as_str().unwrap()));

    let mut stream = more.clone();
    stream["stream"] = true.into();
    let (_, events) = server.chat(stream);
    let events = chunks(&events);
    let deltas = events
        .iter()
        .map(|chunk| &chunk["choices"][0]["delta"]["tool_calls"]);
    let calls: Vec<_> = deltas.filter_map(Value::as_array).flatten().collect();
    assert_eq!(calls.len(), 1);
    assert_eq!(
        (&calls[0]["index"], &calls[0]["function"]),
        (&json!(0), &call["function"])
    );
    assert_eq!(
        events.last().unwrap()["choices"][0]["finish_reason"],
        "tool_calls"
    );

    // A named tool, and the result of a call
    let mut named = more;
    named["tool_choice"] = json!({"type": "function", "function": {"name": "get_rate"}});
    named["messages"] = json!([
        {"role": "user", "content": "a"}, message,
        {"role": "tool", "tool_call_id": call["id"], "content": "24"},
    ]);
    let (status, text) = server.chat(named);
    assert_eq!(status, 200, "{text}");
    for (body, problem) in [
        (
            json!({"tools": tools, "tool_choice": {"type": "function", "function": {"name": "x"}}}),
            "`x`",
        ),
        (json!({"tool_choice": "required"}), "there is none"),
        (
            json!({"messages": [{"role": "tool", "tool_call_id": "x", "content": "1"}]}),
            "`x`",
        ),
    ] {
        let (status, text) = server.chat(body);
        assert!(status == 400 && text.contains(problem), "{text}");
    }

    let (_, models) = server.call("/v1/models", None, None);
    let model = &read(&models)["data"][0];
    assert_eq!(
        model["capabilities"],
        json!(["tools", "reasoning", "structured_outputs"])
    );
}

#[test]
fn nothing_is_ignored_silently() {
    let server = Server::start(&[]);
    // These change nothing.
    let harmless = json!({
        "n": 1, "tools": [], "response_format": {"type": "text"}, "user": "me",
        "frequency_penalty": 0, "logprobs": false, "seed": null,
        "messages": [
            {"role": "developer", "content": "be nice"},
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"role": "assistant", "content": "ho", "reasoning": "hm", "tool_calls": []},
            {"role": "user", "content": "hi"},
        ],
    });
    let (status, text) = server.chat(harmless);
    assert_eq!(status, 200, "{text}");

    for (body, param) in [
        (json!({"n": 2}), "n"),
        (json!({"tools": [{"type": "web_search"}]}), "tools[0].type"),
        (
            json!({"tools": [{"type": "function", "function": {"name": "a"}}]}),
            "tools",
        ),
        (json!({"new_setting": true}), "new_setting"),
        (
            json!({"messages": [{"role": "critic", "content": "1"}]}),
            "messages[0].role",
        ),
        (
            json!({"messages": [{"role": "user", "content": [{"type": "file"}]}]}),
            "messages[0].content[0].type",
        ),
    ] {
        let (status, text) = server.chat(body);
        let error = &read(&text)["error"];
        let expected = (400, &json!("unsupported_parameter"));
        assert_eq!((status, &error["code"]), expected, "{param}: {text}");
        assert_eq!(error["param"], param);
    }
    let (_, text) = server.chat(json!({"tools": [{"type": "function"}]}));
    assert!(text.contains("tools[0].function is missing"), "{text}");
    for body in [
        json!({"messages": []}),
        json!({"messages": "hi"}),
        json!({"temperature": -1}),
        json!({"max_tokens": 0}),
        json!({"stop": [""]}),
    ] {
        let (status, text) = server.chat(body);
        assert_eq!(
            (status, &read(&text)["error"]["type"]),
            (400, &json!("invalid_request_error"))
        );
    }
    let (status, text) = server.chat(json!({"model": "gpt-5"}));
    assert_eq!(
        (status, &read(&text)["error"]["code"]),
        (404, &json!("model_not_found"))
    );
}

#[test]
fn says_which_models_can_do_it() {
    let server = Server::with(BASE, &[]);
    let (status, text) = server.chat(json!({"reasoning_effort": "high"}));
    let error = &read(&text)["error"];
    assert_eq!((status, &error["param"]), (400, &json!("reasoning_effort")));
    let message = error["message"].as_str().unwrap();
    let expected = format!("{BASE} cannot reason. Models that can: `ollm list --capability");
    assert!(message.starts_with(&expected), "{message}");
}

#[test]
fn other_addresses() {
    let server = Server::start(&["--api-key", "secret"]);
    let get = |path, key| server.call(path, None, key);
    // Health checks have no key.
    assert_eq!(get("/health", None), (200, r#"{"status":"ok"}"#.into()));
    for key in [None, Some("wrong!"), Some("secre")] {
        assert_eq!(get("/v1/models", key).0, 401);
    }
    let (status, models) = get("/v1/models", Some("secret"));
    assert_eq!(
        (status, &read(&models)["data"][0]["id"]),
        (200, &json!("tiny"))
    );
    assert_eq!(get("/v1/models/tiny", Some("secret")).0, 200);
    assert_eq!(get("/v1/models/other", Some("secret")).0, 404);
    let (status, text) = get("/v1/nothing", Some("secret"));
    assert_eq!(
        (status, &read(&text)["error"]["type"]),
        (404, &json!("invalid_request_error"))
    );
    assert_eq!(get("/v1/chat/completions", Some("secret")).0, 405);
}

#[test]
fn a_port_in_use_is_an_error() {
    let server = Server::start(&[]);
    let output = ollm(&["serve", MODEL, "--port", &server.port.to_string()]).output();
    assert!(error(&output.unwrap()).contains("cannot listen on"));
}

#[cfg(unix)]
#[test]
fn stops_after_the_running_requests() {
    let mut server = Server::start(&[]);
    // A request that takes a while
    let body = json!({
        "model": "tiny", "messages": [{"role": "user", "content": "all"}],
        "max_tokens": 60, "temperature": 0, "stream": true,
    });
    let body = body.to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", server.port)).unwrap();
    write!(
        stream,
        "POST /v1/chat/completions HTTP/1.1\r\nhost: localhost\r\nconnection: close\r\n\
         content-type: application/json\r\ncontent-length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut first = [0; 200];
    stream.read_exact(&mut first).unwrap();
    let id = server.child.id().to_string();
    assert!(
        Command::new("kill")
            .args(["-TERM", &id])
            .status()
            .unwrap()
            .success()
    );
    let mut rest = String::new();
    stream.read_to_string(&mut rest).unwrap();
    assert!(rest.contains("data: [DONE]"), "{rest}");
    let start = Instant::now();
    loop {
        if let Some(status) = server.child.try_wait().unwrap() {
            assert!(status.success());
            return;
        }
        assert!(start.elapsed() < Duration::from_secs(10));
        thread::sleep(Duration::from_millis(20));
    }
}

/// A picture as an address
fn data() -> String {
    format!("data:image/png;base64,{PICTURE}")
}

#[test]
fn reads_pictures() {
    let server = Server::with(SEES, &[]);
    let ask = |parts: Value| server.chat(json!({"messages": [{"role": "user", "content": parts}]}));
    let text = json!({"type": "text", "text": "what is it"});
    let (_, without) = ask(json!([text]));
    let picture = json!({"type": "image_url", "image_url": {"url": data(), "detail": "auto"}});
    let (status, with) = ask(json!([picture, text]));
    assert_eq!(status, 200, "{with}");
    let count = |reply: &str| read(reply)["usage"]["prompt_tokens"].as_u64().unwrap();
    // 24 x 16 pixels are 3 x 2 groups of 8 x 8, and there is a mark on each side.
    assert_eq!(count(&with), count(&without) + 3 * 2 + 2);
    let answer = read(&with)["choices"][0]["message"]["content"].clone();
    assert_ne!(answer, read(&without)["choices"][0]["message"]["content"]);

    // The other API gives the same answer.
    let (status, other) = server.respond(json!({"input": [{"role": "user", "content": [
        {"type": "input_image", "image_url": data(), "detail": "auto"},
        {"type": "input_text", "text": "what is it"},
    ]}]}));
    assert_eq!(status, 200, "{other}");
    let other = read(&other);
    assert_eq!(other["output"][0]["content"][0]["text"], answer);

    for (url, problem) in [
        ("https://example.com/cat.png", "does not fetch"),
        ("file:///etc/passwd", "does not fetch"),
        ("data:text/plain;base64,YQ==", "not a picture"),
        ("data:image/png;base64,%", "not valid base64"),
        ("data:image/png;base64,YWJj", "not a JPEG, PNG, WebP or GIF"),
    ] {
        let picture = json!({"type": "image_url", "image_url": {"url": url}});
        let (status, reply) = ask(json!([text, picture]));
        let error = &read(&reply)["error"];
        let expected = (400, &json!("messages[0].content[1]"));
        assert_eq!((status, &error["param"]), expected, "{reply}");
        assert!(
            error["message"].as_str().unwrap().contains(problem),
            "{reply}"
        );
    }
    let (_, models) = server.call("/v1/models", None, None);
    let model = &read(&models)["data"][0];
    let inputs = &model["architecture"]["input_modalities"];
    assert_eq!(*inputs, json!(["text", "image"]));

    // A model that cannot do it
    let server = Server::start(&[]);
    let content = json!([picture, text]);
    let (status, reply) = server.chat(json!({"messages": [{"role": "user", "content": content}]}));
    let message = read(&reply)["error"]["message"].clone();
    assert!(status == 400 && message.as_str().unwrap().contains("--capability image"));
}

#[test]
fn runs_with_a_picture() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("a.png");
    let bytes = STANDARD.decode(PICTURE).unwrap();
    fs::write(&path, bytes).unwrap();
    let path = path.to_str().unwrap();
    let run = |model: &str, path: &str| {
        let more = ["--max-tokens", "5", "--temperature", "0", "--image", path];
        ollm(&[&["run", model, "what is it"], &more[..]].concat())
            .output()
            .unwrap()
    };
    let output = run(SEES, path);
    assert!(output.status.success(), "{}", text(&output.stderr));
    assert!(!output.stdout.is_empty());
    let problem = error(&run(MODEL, path));
    assert!(problem.contains("--capability image"), "{problem}");
    assert!(error(&run(SEES, "nothing.png")).contains("cannot read nothing.png"));
}

/// The names and the contents of the events
fn named(events: &str) -> Vec<(String, Value)> {
    let events = events.split("\n\n").filter(|event| !event.is_empty());
    let events = events.map(|event| {
        let (name, data) = event.split_once('\n').unwrap();
        let name = name.strip_prefix("event: ").unwrap();
        (name.to_owned(), read(data.strip_prefix("data: ").unwrap()))
    });
    events.collect()
}

#[test]
fn responses_have_the_same_answer() {
    let server = Server::start(&[]);
    let (_, chat) = server.chat(json!({}));
    let chat = read(&chat);
    let (status, whole) = server.respond(json!({"input": "all"}));
    assert_eq!(status, 200, "{whole}");
    let whole = read(&whole);
    let message = &whole["output"][0];
    let answer = &message["content"][0]["text"];
    assert_eq!(*answer, chat["choices"][0]["message"]["content"]);
    assert_eq!(
        (&whole["object"], &whole["store"]),
        (&json!("response"), &json!(false))
    );
    // The 8 tokens were not enough.
    assert_eq!(whole["status"], "incomplete");
    assert_eq!(whole["incomplete_details"]["reason"], "max_output_tokens");
    assert_eq!(message["status"], "incomplete");
    let usage = [
        &whole["usage"]["input_tokens"],
        &whole["usage"]["output_tokens"],
    ];
    let expected = [
        &chat["usage"]["prompt_tokens"],
        &chat["usage"]["completion_tokens"],
    ];
    assert_eq!(usage, expected);

    let (status, events) = server.respond(json!({"input": "all", "stream": true}));
    assert_eq!(status, 200, "{events}");
    let events = named(&events);
    for (number, (name, event)) in events.iter().enumerate() {
        assert_eq!(
            (&event["type"], &event["sequence_number"]),
            (&json!(name), &json!(number))
        );
    }
    let names: Vec<_> = events
        .iter()
        .map(|(name, _)| &name["response.".len()..])
        .collect();
    let mut short = names.clone();
    short.dedup();
    let expected = [
        "created",
        "in_progress",
        "output_item.added",
        "content_part.added",
        "output_text.delta",
        "output_text.done",
        "content_part.done",
        "output_item.done",
        "incomplete",
    ];
    assert_eq!(short, expected);
    let deltas = events
        .iter()
        .filter_map(|(_, event)| event["delta"].as_str());
    assert_eq!(deltas.collect::<String>(), answer.as_str().unwrap());
    let last = &events.last().unwrap().1["response"];
    assert_eq!(last["output"][0]["content"], message["content"]);
    assert_eq!(last["usage"], whole["usage"]);
}

#[test]
fn responses_with_tools_and_reasoning() {
    let server = Server::with(TOOLS, &[]);
    let rate = json!({
        "type": "function", "name": "get_rate", "description": "a rate", "strict": true,
        "parameters": {
            "type": "object", "properties": {"city": {"enum": ["rome", "bern"]}},
            "required": ["city"], "additionalProperties": false,
        },
    });
    // Codex sends groups like this one.
    let group =
        json!({"type": "namespace", "name": "coin", "description": "money", "tools": [rate]});
    let more = json!({
        "tools": [group], "tool_choice": "required", "parallel_tool_calls": false, "store": false,
        "max_output_tokens": 400, "temperature": 1, "seed": 5, "input": "a",
        "reasoning": {"summary": "auto"}, "include": ["reasoning.encrypted_content"],
        "client_metadata": {"a": "b"}, "prompt_cache_key": "a",
    });
    let (status, whole) = server.respond(more.clone());
    assert_eq!(status, 200, "{whole}");
    let whole = read(&whole);
    assert_eq!(whole["status"], "completed");
    let call = whole["output"].as_array().unwrap().last().unwrap();
    assert_eq!(
        [
            &call["type"],
            &call["namespace"],
            &call["name"],
            &call["status"]
        ],
        ["function_call", "coin", "get_rate", "completed"]
    );
    let arguments = read(call["arguments"].as_str().unwrap());
    assert!(["rome", "bern"].contains(&arguments["city"].as_str().unwrap()));
    assert_eq!(whole["tools"], json!([group]));

    let mut stream = more.clone();
    stream["stream"] = true.into();
    let events = named(&server.respond(stream).1);
    let done = events
        .iter()
        .filter(|(name, _)| name == "response.output_item.done");
    let done: Vec<_> = done.map(|(_, event)| &event["item"]).collect();
    let (last, response) = events.last().unwrap();
    assert_eq!(last, "response.completed");
    assert_eq!(
        done,
        response["response"]["output"]
            .as_array()
            .unwrap()
            .iter()
            .collect::<Vec<_>>()
    );
    assert_eq!(done.last().unwrap()["arguments"], call["arguments"]);

    // The items of a turn are one message for the template, and so are the instructions.
    let reasoning = json!({
        "type": "reasoning", "summary": [], "content": null, "encrypted_content": "ollm:bW0=",
    });
    let items = json!([
        {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "b"}]},
        {"role": "user", "content": "c"},
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "d"}]},
        reasoning, call,
        {"type": "function_call_output", "call_id": call["call_id"], "output": "24"},
    ]);
    let mut next = more.clone();
    let settings = json!({"instructions": "a", "input": items});
    next.as_object_mut()
        .unwrap()
        .extend(settings.as_object().unwrap().clone());
    let (status, reply) = server.respond(next);
    assert_eq!(status, 200, "{reply}");
    let function = json!({"name": "coin__get_rate", "arguments": call["arguments"]});
    let (status, chat) = server.chat(json!({
        "messages": [
            {"role": "system", "content": "a\n\nb"}, {"role": "user", "content": "c\n\nd"},
            {"role": "assistant", "reasoning_content": "mm",
             "tool_calls": [{"id": "x", "type": "function", "function": function}]},
            {"role": "tool", "tool_call_id": "x", "content": "24"},
        ],
        "tools": [{"type": "function", "function": {
            "name": "coin__get_rate", "description": "money\na rate",
            "parameters": rate["parameters"],
        }}],
    }));
    assert_eq!(status, 200, "{chat}");
    let count = &read(&chat)["usage"]["prompt_tokens"];
    assert_eq!(read(&reply)["usage"]["input_tokens"], *count);
}

#[test]
fn responses_ignore_nothing_silently() {
    let server = Server::start(&[]);
    for (body, param) in [
        (
            json!({"previous_response_id": "resp_1"}),
            "previous_response_id",
        ),
        (json!({"store": true}), "store"),
        (json!({"background": true}), "background"),
        (json!({"truncation": "auto"}), "truncation"),
        (
            json!({"include": ["message.output_text.logprobs"]}),
            "include",
        ),
        (json!({"tools": [{"type": "web_search"}]}), "tools[0].type"),
        (
            json!({"tools": [{"type": "custom", "name": "a"}]}),
            "tools[0].type",
        ),
        (json!({"text": {"verbosity": "low"}}), "text.verbosity"),
        (
            json!({"reasoning": {"summary": "detailed"}}),
            "reasoning.summary",
        ),
        (json!({"reasoning": {"effort": "huge"}}), "reasoning.effort"),
        (
            json!({"input": [{"type": "item_reference", "id": "a"}]}),
            "input[0].type",
        ),
        (
            json!({"input": [{"role": "tool", "content": "a"}]}),
            "input[0].role",
        ),
        (
            json!({"input": [{"role": "user", "content": [{"type": "input_file"}]}]}),
            "input[0].content[0].type",
        ),
    ] {
        let (status, text) = server.respond(body);
        let error = &read(&text)["error"];
        let expected = (400, &json!("unsupported_parameter"));
        assert_eq!((status, &error["code"]), expected, "{param}: {text}");
        assert_eq!(error["param"], param);
    }
    for (body, param) in [
        (json!({"input": []}), "input"),
        (
            json!({"input": [{"type": "function_call", "name": "a"}]}),
            "input[0]",
        ),
        (json!({"max_output_tokens": 0}), "max_output_tokens"),
    ] {
        let (status, text) = server.respond(body);
        assert_eq!(
            (status, &read(&text)["error"]["param"]),
            (400, &json!(param)),
            "{text}"
        );
    }
}

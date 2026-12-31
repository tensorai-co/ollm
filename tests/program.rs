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

use llm::catalog::find;
use serde_json::{Value, json};
use tempfile::TempDir;

/// A name from the list. In the tests, a tiny model takes its place. It knows 41 tokens: the
/// small letters and a few others.
const MODEL: &str = "qwen3:0.6b";

/// A base model from the list. The same tiny model stands for it, without a template.
const BASE: &str = "tri-base:0.5b";

const TINY: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/tiny");

/// The folder of downloaded models, which has only the tiny ones.
fn cache() -> &'static Path {
    static CACHE: LazyLock<TempDir> = LazyLock::new(|| {
        let cache = tempfile::tempdir().unwrap();
        for name in [MODEL, BASE] {
            let address = &find(name).unwrap().version.address;
            let path = address.trim_start_matches("https://huggingface.co/");
            let (page, commit) = path.split_once("/tree/").unwrap();
            let folder = format!("models--{}/snapshots/{commit}", page.replace('/', "--"));
            let folder = cache.path().join(folder);
            fs::create_dir_all(&folder).unwrap();
            for file in fs::read_dir(TINY).unwrap() {
                let file = file.unwrap();
                fs::copy(file.path(), folder.join(file.file_name())).unwrap();
            }
            if name == BASE {
                fs::write(folder.join("tokenizer_config.json"), "{}").unwrap();
            }
        }
        cache
    });
    CACHE.path()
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
        let start = ["serve", MODEL, "--port", "0", "--served-model-name", "tiny"];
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

    fn chat(&self, more: Value) -> (u16, String) {
        let mut body = json!({
            "model": "tiny", "messages": [{"role": "user", "content": "hello"}],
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
        (json!({"tools": [{"type": "function"}]}), "tools"),
        (
            json!({"response_format": {"type": "json_object"}}),
            "response_format",
        ),
        (json!({"new_setting": true}), "new_setting"),
        (
            json!({"messages": [{"role": "tool", "content": "1"}]}),
            "messages[0].role",
        ),
        (
            json!({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}),
            "messages[0].content",
        ),
    ] {
        let (status, text) = server.chat(body);
        let error = &read(&text)["error"];
        assert_eq!(
            (status, &error["code"]),
            (400, &json!("unsupported_parameter"))
        );
        assert_eq!(error["param"], param);
    }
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
        "model": "tiny", "messages": [{"role": "user", "content": "hello"}],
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

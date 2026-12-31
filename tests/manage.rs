//! Manages a server through its API. The models come from a tiny Hugging Face on this computer.

mod common;

use std::{
    collections::BTreeMap,
    fs,
    io::{BufRead, BufReader, Write},
    net::{TcpListener, TcpStream},
    path::Path,
    process::Command,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use common::*;
use llm::catalog::find;
use serde_json::{Value, json};

const FULL: &str = "qwen3:0.6b@bf16";

/// Answers with the files of the tiny model, whatever model it is.
struct Hub {
    address: String,
    /// Whether the weights stop halfway
    is_stuck: Arc<AtomicBool>,
}

impl Hub {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = format!("http://{}", listener.local_addr().unwrap());
        let is_stuck = Arc::new(AtomicBool::new(false));
        let files = fs::read_dir(TINY).unwrap().map(|file| {
            let file = file.unwrap();
            let name = file.file_name().into_string().unwrap();
            (name, fs::read(file.path()).unwrap())
        });
        let files: Arc<BTreeMap<_, _>> = Arc::new(files.collect());
        let shared = is_stuck.clone();
        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let (files, is_stuck) = (files.clone(), shared.clone());
                thread::spawn(move || while answer(&stream, &files, &is_stuck).is_some() {});
            }
        });
        Self { address, is_stuck }
    }
}

fn answer(
    mut stream: &TcpStream,
    files: &BTreeMap<String, Vec<u8>>,
    is_stuck: &AtomicBool,
) -> Option<()> {
    let mut lines = BufReader::new(stream).lines();
    let first = lines.next()?.ok()?;
    lines
        .find(|line| line.as_ref().is_ok_and(String::is_empty))?
        .ok()?;
    let mut words = first.split(' ');
    let (method, path) = (words.next()?, words.next()?.split('?').next()?);
    let commit = |rest: &str| rest.split('/').next().unwrap().to_owned();
    let mut headers = String::new();
    let mut is_weight = false;
    let body = if let Some((_, rest)) = path.split_once("/revision/") {
        json!({"id": "maker/model", "sha": commit(rest)})
            .to_string()
            .into()
    } else if path.contains("/tree/") {
        let files = files.iter().map(
            |(name, data)| json!({"type": "file", "oid": "0", "size": data.len(), "path": name}),
        );
        Value::Array(files.collect()).to_string().into()
    } else {
        let (_, rest) = path.split_once("/resolve/")?;
        let name = rest.split_once('/')?.1;
        is_weight = name.ends_with(".safetensors");
        headers = format!(
            "etag: \"{}\"\r\nx-repo-commit: {}\r\n",
            name.replace('.', ""),
            commit(rest)
        );
        files.get(name)?.clone()
    };
    let length = body.len();
    let head = format!("HTTP/1.1 200 -\r\n{headers}content-length: {length}\r\n\r\n");
    stream.write_all(head.as_bytes()).ok()?;
    if method == "HEAD" {
        return Some(());
    }
    if is_weight && is_stuck.load(Ordering::Relaxed) {
        stream.write_all(&body[..length / 2]).ok()?;
        thread::sleep(Duration::from_secs(60));
        return None;
    }
    stream.write_all(&body).ok()
}

/// A request with any method and any headers. It returns the status and the whole answer.
fn request(port: u16, method: &str, path: &str, headers: &[&str], body: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let mut headers = headers.join("\r\n");
    if !headers.is_empty() {
        headers += "\r\n";
    }
    if !headers.contains("Host: ") {
        headers += "Host: localhost\r\n";
    }
    let length = body.len();
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\n{headers}Connection: close\r\n\
         Content-Type: application/json\r\nContent-Length: {length}\r\n\r\n{body}"
    )
    .unwrap();
    let text = std::io::read_to_string(&stream).unwrap();
    (text.split(' ').nth(1).unwrap().parse().unwrap(), text)
}

fn body(text: &str) -> Value {
    read(text.split_once("\r\n\r\n").unwrap().1)
}

impl Server {
    fn ask(&self, method: &str, path: &str, sent: Value) -> (u16, Value) {
        let sent = if sent.is_null() {
            String::new()
        } else {
            sent.to_string()
        };
        let (status, text) = request(self.port, method, path, &[], &sent);
        (status, body(&text))
    }

    fn status(&self, model: &str) -> String {
        let (status, model) = self.ask("GET", &format!("/v1/models/{model}"), Value::Null);
        assert_eq!(status, 200, "{model}");
        model["status"].as_str().unwrap().into()
    }

    fn wait(&self, model: &str, wanted: &str) {
        let begin = Instant::now();
        loop {
            let status = self.status(model);
            if status == wanted {
                return;
            }
            assert_ne!(status, "failed");
            assert!(
                begin.elapsed() < Duration::from_secs(30),
                "{model} is {status}"
            );
            thread::sleep(Duration::from_millis(20));
        }
    }

    fn answers(&self, model: &str) -> (u16, Value) {
        let (status, text) = self.chat(json!({"model": model}));
        (status, read(&text))
    }

    fn list(&self, query: &str) -> Vec<Value> {
        let (status, list) = self.ask("GET", &format!("/v1/models{query}"), Value::Null);
        assert_eq!(status, 200);
        list["data"].as_array().unwrap().clone()
    }
}

/// A server without a model, and its own folder for them
fn empty(hub: &Hub, folder: &Path) -> Server {
    let mut command = ollm(&["serve", "--port", "0"]);
    command.env("OLLM_MODELS", folder);
    command.env("HF_ENDPOINT", &hub.address);
    command.env("HF_HUB_OFFLINE", "0");
    Server::run(&mut command)
}

#[test]
fn downloads_loads_and_deletes() {
    let (hub, folder) = (Hub::start(), tempfile::tempdir().unwrap());
    let server = empty(&hub, folder.path());
    assert_eq!(server.call("/health", None, None).0, 200);
    assert_eq!(server.list(""), [Value::Null; 0]);
    let (status, error) = server.answers("qwen3:0.6b");
    assert_eq!(
        (status, &error["error"]["code"]),
        (404, &json!("model_not_found"))
    );
    assert_eq!(server.status(FULL), "available");

    let (status, model) = server.ask("POST", "/v1/models", json!({"model": "qwen3:0.6b"}));
    assert_eq!((status, &model["id"]), (200, &json!(FULL)));
    assert!(["queued", "downloading", "downloaded"].contains(&model["status"].as_str().unwrap()));
    server.wait(FULL, "downloaded");
    let (_, again) = server.ask("POST", "/v1/models", json!({"model": FULL}));
    assert_eq!(
        (&again["status"], &again["progress"]),
        (&json!("downloaded"), &json!(100))
    );
    let list = server.list("");
    assert_eq!((list.len(), &list[0]["id"]), (1, &json!(FULL)));

    // A request loads it.
    let (status, answer) = server.answers("qwen3:0.6b");
    assert_eq!((status, &answer["model"]), (200, &json!(FULL)), "{answer}");
    assert_eq!(server.status(FULL), "loaded");
    let (_, about) = server.ask("GET", "/v1/server", Value::Null);
    assert_eq!(about["model"], FULL);
    let path = format!("/v1/models/{FULL}");
    let (status, error) = server.ask("DELETE", &path, Value::Null);
    assert_eq!(
        (status, &error["error"]["code"]),
        (409, &json!("model_in_use"))
    );

    let (status, model) = server.ask("POST", &format!("{path}/unload"), Value::Null);
    assert_eq!((status, &model["status"]), (200, &json!("downloaded")));
    let deleted = json!({"id": FULL, "object": "model", "deleted": true});
    assert_eq!(server.ask("DELETE", &path, Value::Null), (200, deleted));
    assert_eq!(server.ask("DELETE", &path, Value::Null).0, 404);
    assert_eq!(server.status(FULL), "available");
    let left = fs::read_dir(folder.path()).unwrap();
    let left: Vec<_> = left.map(|entry| entry.unwrap().file_name()).collect();
    assert_eq!(left, [".locks"]);
}

#[test]
fn a_download_can_be_stopped() {
    let (hub, folder) = (Hub::start(), tempfile::tempdir().unwrap());
    let server = empty(&hub, folder.path());
    hub.is_stuck.store(true, Ordering::Relaxed);
    for model in [FULL, "qwen3:1.7b@bf16"] {
        assert_eq!(
            server.ask("POST", "/v1/models", json!({"model": model})).0,
            200
        );
    }
    server.wait(FULL, "downloading");
    assert_eq!(server.status("qwen3:1.7b@bf16"), "queued");
    // Everything else goes on.
    assert_eq!(server.list(""), [Value::Null; 0]);
    thread::sleep(Duration::from_millis(500));
    let begin = Instant::now();
    assert_eq!(
        server
            .ask("DELETE", &format!("/v1/models/{FULL}"), Value::Null)
            .0,
        200
    );
    assert!(begin.elapsed() < Duration::from_secs(5));
    assert_eq!(server.status(FULL), "available");
    // Now it is the turn of the next one.
    server.wait("qwen3:1.7b@bf16", "downloading");
    assert_eq!(
        server
            .ask("DELETE", "/v1/models/qwen3:1.7b@bf16", Value::Null)
            .0,
        200
    );

    hub.is_stuck.store(false, Ordering::Relaxed);
    assert_eq!(
        server.ask("POST", "/v1/models", json!({"model": FULL})).0,
        200
    );
    server.wait(FULL, "downloaded");
}

#[test]
fn failures_have_a_reason() {
    let folder = tempfile::tempdir().unwrap();
    let mut command = ollm(&["serve", "--port", "0"]);
    // The network is off.
    let server = Server::run(command.env("OLLM_MODELS", folder.path()));
    assert_eq!(
        server.ask("POST", "/v1/models", json!({"model": FULL})).0,
        200
    );
    let path = format!("/v1/models/{FULL}");
    let begin = Instant::now();
    let model = loop {
        let (_, model) = server.ask("GET", &path, Value::Null);
        if model["status"] == "failed" {
            break model;
        }
        assert!(begin.elapsed() < Duration::from_secs(20));
    };
    assert_eq!(model["error"]["code"], "download_failed");
    assert!(
        model["error"]["message"]
            .as_str()
            .unwrap()
            .contains("network is off")
    );
    assert_eq!(server.ask("DELETE", &path, Value::Null).0, 200);
    assert_eq!(server.status(FULL), "available");

    for (sent, status, code) in [
        (json!({"model": "gpt-5"}), 404, json!("model_not_found")),
        (
            json!({"model": "Qwen/Qwen3-0.6B"}),
            404,
            json!("model_not_found"),
        ),
        (
            json!({"model": FULL, "force": true}),
            400,
            json!("unsupported_parameter"),
        ),
        (json!({}), 400, Value::Null),
    ] {
        let (found, error) = server.ask("POST", "/v1/models", sent);
        assert_eq!((found, &error["error"]["code"]), (status, &code), "{error}");
    }
    let (status, error) = server.ask("POST", &format!("{path}/load"), Value::Null);
    assert_eq!(status, 404);
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("ollm add")
    );
}

#[test]
fn requests_switch_the_model() {
    let server = Server::run(&mut ollm(&["serve", "--port", "0"]));
    let names = [FULL, "qwen3:1.7b@bf16"];
    // They take turns, also if all come together.
    thread::scope(|scope| {
        for index in 0..8 {
            let (server, name) = (&server, names[index % 2]);
            scope.spawn(move || {
                let (status, answer) = server.answers(name);
                assert_eq!((status, &answer["model"]), (200, &json!(name)), "{answer}");
            });
        }
    });
    let loaded = server.list("");
    let loaded = loaded.iter().filter(|model| model["status"] == "loaded");
    assert_eq!(loaded.count(), 1);

    let list = server.list("?include_available=true&capability=image&limit=3");
    assert_eq!(list.len(), 3);
    let after = list[0]["id"].as_str().unwrap();
    let next = server.list(&format!(
        "?include_available=true&capability=image&after={after}"
    ));
    assert_eq!(next[0], list[1]);
    assert_eq!(server.ask("GET", "/v1/models?order=up", Value::Null).0, 400);
}

#[test]
fn a_server_for_one_model_can_get_another_one() {
    let server = Server::start(&[]);
    // Requests cannot use what they were not meant to.
    assert_eq!(server.answers("qwen3:1.7b").0, 404);
    assert_eq!(server.answers("qwen3:0.6b").0, 200);
    assert_eq!(server.list("").len(), 1);

    // A long answer comes to its end first.
    let long = json!({
        "model": "tiny", "messages": [{"role": "user", "content": "all"}],
        "max_tokens": 60, "temperature": 0,
    });
    let port = server.port;
    let path = "/v1/chat/completions";
    let running = thread::spawn(move || request(port, "POST", path, &[], &long.to_string()));
    let (status, model) = server.ask("POST", "/v1/models/qwen3:1.7b/load", Value::Null);
    assert_eq!((status, &model["status"]), (200, &json!("loading")));
    let (status, text) = running.join().unwrap();
    assert!(status == 200 || text.contains("retry-after: 5"), "{text}");
    server.wait("qwen3:1.7b", "loaded");
    // Apps need no change.
    let (status, answer) = server.answers("tiny");
    assert_eq!((status, &answer["model"]), (200, &json!("tiny")));
    assert_eq!(server.answers("qwen3:1.7b").0, 200);
    assert_eq!(server.answers("qwen3:0.6b").0, 404);

    assert_eq!(
        server.ask("POST", "/v1/models/tiny/unload", Value::Null).0,
        200
    );
    assert_eq!(server.answers("tiny").0, 404);
    assert_eq!(server.call("/health", None, None).0, 503);
    assert_eq!(server.list(""), [Value::Null; 0]);
    assert_eq!(
        server
            .ask("POST", "/v1/models/qwen3:0.6b/load", Value::Null)
            .0,
        200
    );
    server.wait("qwen3:0.6b", "loaded");
    assert_eq!(server.answers("tiny").0, 200);
}

#[test]
fn a_client_that_does_not_read_blocks_nobody() {
    let server = Server::run(&mut ollm(&["serve", "--port", "0"]));
    // The connections stay open, and nobody reads the answers.
    let body = json!({
        "model": FULL, "messages": [{"role": "user", "content": "all"}],
        "max_tokens": 60, "stream": true,
    });
    let body = body.to_string();
    let streams: Vec<_> = (0..8)
        .map(|_| {
            let mut stream = TcpStream::connect(("127.0.0.1", server.port)).unwrap();
            let length = body.len();
            write!(
                stream,
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\
                 Content-Type: application/json\r\nContent-Length: {length}\r\n\r\n{body}"
            )
            .unwrap();
            stream
        })
        .collect();
    server.wait(FULL, "loaded");
    let begin = Instant::now();
    assert_eq!(server.answers("qwen3:1.7b").0, 200);
    assert!(begin.elapsed() < Duration::from_secs(20));
    drop(streams);
}

#[test]
fn a_model_that_does_not_open_says_why() {
    let folder = tempfile::tempdir().unwrap();
    let hub = Hub::start();
    let server = empty(&hub, folder.path());
    assert_eq!(
        server.ask("POST", "/v1/models", json!({"model": FULL})).0,
        200
    );
    server.wait(FULL, "downloaded");
    let address = &find(FULL).unwrap().version.address;
    let commit = address.rsplit('/').next().unwrap();
    let snapshots = folder.path().join("models--Qwen--Qwen3-0.6B/snapshots");
    fs::write(snapshots.join(commit).join("config.json"), "{").unwrap();
    let (status, error) = server.answers(FULL);
    assert_eq!(
        (status, &error["error"]["code"]),
        (500, &json!("load_failed"))
    );
    let (_, model) = server.ask("GET", &format!("/v1/models/{FULL}"), Value::Null);
    assert_eq!(model["status"], "downloaded");
    assert_eq!(model["error"]["code"], "load_failed");
}

#[test]
fn keys_have_scopes() {
    let folder = tempfile::tempdir().unwrap();
    let file = folder.path().join("deep/keys.json");
    let key = |arguments: &[&str]| {
        let mut command = ollm(&[&["key"], arguments].concat());
        command.env("OLLM_API_KEY_FILE", &file).output().unwrap()
    };
    let add = |arguments: &[&str]| {
        let output = key(&[&["add"], arguments].concat());
        assert!(output.status.success(), "{}", text(&output.stderr));
        text(&output.stdout).trim().to_owned()
    };
    let mut command = ollm(&["serve", MODEL, "--port", "0"]);
    let server = Server::run(command.env("OLLM_API_KEY_FILE", &file));
    let get = |path: &str, key: Option<&str>| server.call(path, None, key);
    let post = |path: &str, key: &str| {
        let key = format!("Authorization: Bearer {key}");
        request(server.port, "POST", path, &[&key], "")
    };
    // The first key closes the server.
    assert_eq!(get("/v1/server", None).0, 200);
    let app = add(&["app"]);
    assert!(app.starts_with("sk-ollm-") && app.len() == 51);
    assert_eq!(get("/v1/models", None).0, 401);
    assert_eq!(get("/v1/models", Some(&app)).0, 200);
    assert_eq!(get("/v1/models/qwen3:0.6b", Some(&app)).0, 200);
    assert_eq!(get("/v1/models/qwen3:1.7b", Some(&app)).0, 404);
    let unload = format!("/v1/models/{FULL}/unload");
    for (status, answer) in [
        get("/v1/models?include_available=true", Some(&app)),
        get("/v1/server", Some(&app)),
        post("/v1/models", &app),
        post(&unload, &app),
    ] {
        assert_eq!(status, 403, "{answer}");
        assert!(answer.contains("this key needs the scope "), "{answer}");
    }

    let deploy = add(&[
        "deploy",
        "--scopes",
        "models:write,server:read",
        "--expires",
        "90d",
    ]);
    assert_eq!(get("/v1/server", Some(&deploy)).0, 200);
    assert_eq!(get("/v1/models/qwen3:1.7b", Some(&deploy)).0, 200);
    assert_eq!(get("/version", Some(&deploy)).0, 200);
    assert_eq!(get("/version", None).0, 401);
    let chat = json!({"model": MODEL, "messages": [{"role": "user", "content": "all"}]});
    let chat = |key: &str| {
        server
            .call("/v1/chat/completions", Some(chat.clone()), Some(key))
            .0
    };
    assert_eq!((chat(&deploy), chat(&app)), (403, 200));

    let list = text(&key(&["list"]).stdout);
    assert!(
        list.contains("models:write,server:read  in 90 days"),
        "{list}"
    );
    assert!(!list.contains(&app) && list.contains(&app[app.len() - 4..]));
    let saved = fs::read_to_string(&file).unwrap();
    assert!(!saved.contains(&app));
    assert!(!key(&["add", "app"]).status.success());
    assert!(!key(&["add", "a b"]).status.success());
    assert!(!key(&["add", "new", "--scopes", "models"]).status.success());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(file.metadata().unwrap().permissions().mode() & 0o777, 0o600);
    }

    let mut keys = read(&saved);
    keys["keys"][1]["expires_at"] = 1.into();
    fs::write(&file, keys.to_string()).unwrap();
    let (status, answer) = get("/v1/server", Some(&deploy));
    assert!(status == 401 && answer.contains("has expired"), "{answer}");
    // Without keys, the server stays closed.
    assert!(key(&["rm", "app"]).status.success());
    assert_eq!(get("/v1/models", Some(&app)).0, 401);
    assert!(key(&["rm", "deploy"]).status.success());
    assert_eq!(get("/v1/models", None).0, 401);
    assert!(!key(&["rm", "deploy"]).status.success());
}

#[test]
fn websites_need_a_key() {
    let server = Server::start(&[]);
    let get = |headers: &[&str]| request(server.port, "GET", "/v1/server", headers, "").0;
    assert_eq!(get(&["Host: 127.0.0.1:8000"]), 200);
    assert_eq!(get(&["Origin: http://localhost:3000"]), 200);
    assert_eq!(get(&["Host: evil.example.com"]), 403);
    assert_eq!(get(&["Origin: https://evil.example.com"]), 403);
    let (_, answer) = request(server.port, "GET", "/version", &[], "");
    assert!(answer.contains("x-request-id: req_"), "{answer}");

    // With a key, everybody can use it from everywhere.
    let server = Server::start(&["--api-key", "secret"]);
    let headers = ["Host: gpu.example.com", "Authorization: Bearer secret"];
    assert_eq!(
        request(server.port, "GET", "/v1/server", &headers, "").0,
        200
    );
}

/// This listens on the network, which some computers ask their owner about.
#[cfg(target_os = "linux")]
#[test]
fn strangers_cannot_manage() {
    let server = Server::start(&["--host", "0.0.0.0"]);
    assert_eq!(server.chat(json!({})).0, 200);
    let (status, error) = server.ask("POST", "/v1/models/tiny/unload", Value::Null);
    assert_eq!(
        (status, &error["error"]["code"]),
        (403, &json!("insufficient_permissions"))
    );
    assert_eq!(server.ask("GET", "/v1/server", Value::Null).0, 403);
}

#[test]
fn speaks_https() {
    let folder = tempfile::tempdir().unwrap();
    let [certificate, key] = ["cert.pem", "key.pem"].map(|name| folder.path().join(name));
    let made = rcgen::generate_simple_self_signed(["localhost".to_owned()]).unwrap();
    fs::write(&certificate, made.cert.pem()).unwrap();
    fs::write(&key, made.signing_key.serialize_pem()).unwrap();
    let paths = [&certificate, &key].map(|path| path.to_str().unwrap());
    let server = Server::start(&["--tls-cert", paths[0], "--tls-key", paths[1]]);
    let address = format!("https://localhost:{}/v1/chat/completions", server.port);
    let body = json!({
        "model": "tiny", "messages": [{"role": "user", "content": "all"}],
        "max_tokens": 4, "stream": true,
    });
    let curl = |more: &[&str]| {
        let mut command = Command::new("curl");
        command.args(["--silent", "--max-time", "20", "--resolve"]);
        command.arg(format!("localhost:{}:127.0.0.1", server.port));
        command.args(["--header", "Content-Type: application/json"]);
        command.args(["--data", &body.to_string(), &address]);
        command.args(more).output().unwrap()
    };
    let output = curl(&["--cacert", paths[0]]);
    assert!(
        text(&output.stdout).ends_with("data: [DONE]\n\n"),
        "{output:?}"
    );
    assert!(!curl(&[]).status.success());

    let output = ollm(&["serve", MODEL, "--port", "0", "--tls-cert", paths[0]]).output();
    assert_eq!(output.unwrap().status.code(), Some(2));
    let swapped = [
        "serve",
        MODEL,
        "--port",
        "0",
        "--tls-cert",
        paths[1],
        "--tls-key",
        paths[0],
    ];
    assert!(error(&ollm(&swapped).output().unwrap()).contains("cannot use the certificate"));
}

#[test]
fn deletes_on_the_command_line() {
    let folder = tempfile::tempdir().unwrap();
    let hub = Hub::start();
    let run = |arguments: &[&str]| {
        let mut command = ollm(arguments);
        command
            .env("OLLM_MODELS", folder.path())
            .env("HF_HUB_OFFLINE", "0");
        command.env("HF_ENDPOINT", &hub.address).output().unwrap()
    };
    assert!(run(&["add", MODEL]).status.success());
    assert!(text(&run(&["list", "--downloaded"]).stdout).contains(MODEL));
    let output = run(&["rm", MODEL]);
    assert!(output.status.success(), "{}", text(&output.stderr));
    assert_eq!(text(&run(&["list", "--downloaded"]).stdout), "");
    assert!(error(&run(&["rm", MODEL])).contains("is not on this computer"));
}

#[test]
fn uses_what_other_programs_have() {
    let own = tempfile::tempdir().unwrap();
    let run = |arguments: &[&str]| {
        let mut command = ollm(arguments);
        // Here, the tiny models are those of others.
        command
            .env("OLLM_MODELS", own.path())
            .env("HF_HUB_CACHE", cache());
        command.output().unwrap()
    };
    assert!(
        run(&["run", MODEL, "hello", "--max-tokens", "2"])
            .status
            .success()
    );
    // It is not downloaded again, but it cannot be deleted either.
    assert!(run(&["add", MODEL]).status.success());
    assert!(error(&run(&["rm", MODEL])).contains("which other programs use"));
    assert!(
        run(&["run", MODEL, "hello", "--max-tokens", "2"])
            .status
            .success()
    );
    assert_eq!(fs::read_dir(own.path()).unwrap().count(), 0);
}

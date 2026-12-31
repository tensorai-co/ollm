//! `ollm serve`

mod chat;
mod common;
mod error;
mod responses;

use std::{
    net::SocketAddr,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Duration,
};

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Request, State},
    http::{StatusCode, header::AUTHORIZATION},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use llm::{Model, catalog::Entry};
use serde_json::json;
use tokio::{net::TcpListener, sync::oneshot};

use self::error::ApiError;
use crate::{Result, cli::ServeArgs, open};

/// How long running requests can go on after a signal to stop
const DRAIN: Duration = Duration::from_secs(30);
/// Room for a picture of 50 MB, which is a third larger as text, and for a long chat
const LARGEST_BODY: usize = 72 << 20;

/// What all requests share.
struct Server {
    /// The name of the model in answers
    name: String,
    /// Other names that requests can use
    names: Vec<String>,
    /// What runs here
    entry: Entry,
    created: u64,
    key: Option<String>,
    /// Empty while the model loads
    model: OnceLock<Model>,
    is_stopping: AtomicBool,
}

impl Server {
    /// The model, if it can take requests.
    fn model(&self) -> Result<&Model, ApiError> {
        if self.is_stopping.load(Ordering::Relaxed) {
            return Err(ApiError::unavailable("the server is stopping"));
        }
        let loading = || ApiError::unavailable("the model is still loading");
        self.model.get().ok_or_else(loading)
    }

    fn is_named(&self, name: &str) -> bool {
        let mut names = self.names.iter().chain([&self.name]);
        names.any(|known| known.eq_ignore_ascii_case(name))
    }
}

pub fn serve(args: ServeArgs) -> Result {
    let device = open::device(args.place.device.as_deref())?;
    let entry = open::choose(args.model.as_deref(), &device)?;
    let full = entry.to_string();
    // Without the version, and without the publisher
    let base = full.split('@').next().unwrap_or(&full);
    let short = [&full, base].map(|name| name.rsplit('/').next().unwrap_or(name).to_owned());
    let names = [&[full.clone(), base.to_owned()], &short[..]].concat();
    let server = Arc::new(Server {
        name: args.served_model_name.unwrap_or(full),
        names,
        entry,
        created: common::now(),
        key: args.api_key.filter(|key| !key.is_empty()),
        model: OnceLock::new(),
        is_stopping: AtomicBool::new(false),
    });
    let address = SocketAddr::new(args.host, args.port);
    let runtime = tokio::runtime::Runtime::new()?;
    let result = runtime.block_on(async {
        // A port in use should show up before the model loads.
        let listener = TcpListener::bind(address)
            .await
            .map_err(|error| format!("cannot listen on {address}: {error}"))?;
        let address = listener.local_addr()?;
        if server.key.is_none() && !address.ip().is_loopback() {
            eprintln!("Anybody who can reach {address} can use it. --api-key changes that.");
        }

        let (loaded, wait) = oneshot::channel();
        let shared = server.clone();
        thread::spawn(move || {
            let result = open::open(&entry, &device, &args.place);
            let _ = loaded.send(result.map(|model| {
                let engine = model.engine();
                let (tokens, requests) = (engine.cache_tokens(), engine.requests_at_once());
                eprintln!("Room for {tokens} tokens and {requests} requests at once");
                // From here on, it takes requests. Whoever reads the next line can send one.
                let _ = shared.model.set(model);
                eprintln!("Ready at http://{address}/v1");
            }));
        });
        let (stop, stopped) = oneshot::channel::<()>();
        let run = axum::serve(listener, routes(server.clone()))
            .with_graceful_shutdown(async move {
                let _ = stopped.await;
            })
            .into_future();
        tokio::pin!(run);

        let mut signals = Signals::new()?;
        tokio::select! {
            result = &mut run => return Ok(result?),
            () = signals.next() => {}
            // If it worked, this waits for a signal.
            Err(error) = async { match wait.await {
                Ok(Ok(())) => std::future::pending().await,
                Ok(error) => error,
                Err(_) => Err("opening the model failed".into()),
            } } => return Err(error),
        }
        server.is_stopping.store(true, Ordering::Relaxed);
        eprintln!(
            "Stopping. Running requests have {} seconds.",
            DRAIN.as_secs()
        );
        let _ = stop.send(());
        tokio::select! {
            result = &mut run => Ok(result?),
            () = signals.next() => Ok(()),
            () = tokio::time::sleep(DRAIN) => Ok(()),
        }
    });
    // A request may still run.
    runtime.shutdown_background();
    result
}

/// `SIGINT` and `SIGTERM`
struct Signals {
    #[cfg(unix)]
    terminate: tokio::signal::unix::Signal,
}

impl Signals {
    fn new() -> Result<Self> {
        Ok(Self {
            #[cfg(unix)]
            terminate: tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?,
        })
    }

    async fn next(&mut self) {
        #[cfg(unix)]
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = self.terminate.recv() => {}
        }
        #[cfg(not(unix))]
        let _ = tokio::signal::ctrl_c().await;
    }
}

fn routes(server: Arc<Server>) -> Router {
    let with_key = middleware::from_fn_with_state(server.clone(), check_key);
    Router::new()
        .route("/v1/chat/completions", post(chat::complete))
        .route("/v1/responses", post(responses::create))
        .route("/v1/models", get(models))
        .route("/v1/models/{*name}", get(model))
        .route_layer(with_key)
        .route("/health", get(health))
        .fallback(async || ApiError::not_found("there is nothing at this address"))
        .method_not_allowed_fallback(async || ApiError::wrong_method())
        .layer(DefaultBodyLimit::max(LARGEST_BODY))
        .with_state(server)
}

async fn check_key(State(server): State<Arc<Server>>, request: Request, next: Next) -> Response {
    let Some(key) = &server.key else {
        return next.run(request).await;
    };
    let header = request.headers().get(AUTHORIZATION);
    let given = header.and_then(|value| value.as_bytes().strip_prefix(b"Bearer "));
    if given.is_some_and(|given| is_same(given, key.as_bytes())) {
        return next.run(request).await;
    }
    ApiError::wrong_key().into_response()
}

/// Takes the same time wherever the first difference is, so that nobody can find the
/// key letter by letter.
fn is_same(a: &[u8], b: &[u8]) -> bool {
    let different = a.iter().zip(b).fold(0, |all, (a, b)| all | (a ^ b));
    a.len() == b.len() && std::hint::black_box(different) == 0
}

async fn health(State(server): State<Arc<Server>>) -> Response {
    let (code, status) = match server.model() {
        Ok(_) => (StatusCode::OK, "ok"),
        Err(_) if server.is_stopping.load(Ordering::Relaxed) => {
            (StatusCode::SERVICE_UNAVAILABLE, "stopping")
        }
        Err(_) => (StatusCode::SERVICE_UNAVAILABLE, "loading"),
    };
    (code, Json(json!({ "status": status }))).into_response()
}

/// `architecture` has the same form as in the lists of OpenRouter and Hugging Face.
fn description(server: &Server) -> serde_json::Value {
    let model = server.entry.model;
    json!({
        "id": server.name, "object": "model", "created": server.created,
        "owned_by": model.publisher,
        "architecture": {
            "input_modalities": model.input_modalities,
            "output_modalities": model.output_modalities,
        },
        "capabilities": model.capabilities,
    })
}

async fn models(State(server): State<Arc<Server>>) -> Response {
    Json(json!({"object": "list", "data": [description(&server)]})).into_response()
}

async fn model(
    State(server): State<Arc<Server>>,
    axum::extract::Path(name): axum::extract::Path<String>,
) -> Response {
    if server.is_named(&name) {
        return Json(description(&server)).into_response();
    }
    ApiError::unknown_model(&name, &server.name).into_response()
}

//! `ollm serve`

mod about;
mod access;
mod chat;
mod common;
mod downloads;
mod error;
mod models;
mod responses;
mod slot;
mod tls;

use std::{
    net::{SocketAddr, TcpListener},
    sync::Arc,
    time::Duration,
};

use axum::{
    Router,
    extract::DefaultBodyLimit,
    middleware,
    routing::{get, post},
};
use axum_server::Handle;

use self::{access::Access, downloads::Downloads, error::ApiError, slot::Slot, tls::Certificate};
use crate::{
    Result,
    cli::ServeArgs,
    devices::{self, Devices},
    now, open,
};

/// How long running requests can go on after a signal to stop
const DRAIN: Duration = Duration::from_secs(30);
/// Room for a picture of 50 MB, which is a third larger as text, and for a long chat
const LARGEST_BODY: usize = 72 << 20;

/// What all requests share.
struct Server {
    slot: Arc<Slot>,
    downloads: Arc<Downloads>,
    /// Whoever changes the files of the models has this.
    changes: Arc<tokio::sync::Mutex<()>>,
    started_at: u64,
}

pub fn serve(args: ServeArgs) -> Result {
    let devices = Devices::read(args.place.device.as_deref())?;
    let entry = match &args.model {
        Some(model) => Some(open::choose(Some(model), &devices)?.0),
        None if args.served_model_name.is_some() => {
            return Err("--served-model-name is for one model, so it needs the model, too".into());
        }
        None => {
            eprintln!(
                "All downloaded models, one at a time, on {}",
                devices::name(devices.first())
            );
            None
        }
    };
    let address = SocketAddr::new(args.host, args.port);
    // A port in use should show up before the model loads.
    let fail = |error| format!("cannot listen on {address}: {error}");
    let listener = TcpListener::bind(address).map_err(fail)?;
    listener.set_nonblocking(true)?;
    let address = listener.local_addr()?;
    let access = Access::new(args.api_key, args.key_file.path()?, address)?;
    let server = Arc::new(Server {
        slot: Arc::new(Slot::new(
            devices,
            args.place,
            args.served_model_name,
            entry,
        )),
        downloads: Arc::default(),
        changes: Arc::default(),
        started_at: now(),
    });

    let runtime = tokio::runtime::Runtime::new()?;
    let result = runtime.block_on(async {
        let certificate = match (&args.tls_cert, &args.tls_key) {
            (Some(certificate), Some(key)) => Some(Certificate::open(certificate, key).await?),
            _ => None,
        };
        warn(&access, address, certificate.is_some());
        let scheme = if certificate.is_some() {
            "https"
        } else {
            "http"
        };
        let app = routes(server.clone(), Arc::new(access)).into_make_service();
        let handle = Handle::new();
        let stop = handle.clone();
        let run = tokio::spawn(async move {
            match certificate {
                Some(certificate) => {
                    let config = certificate.config.clone();
                    tokio::spawn(certificate.watch());
                    let server = axum_server::from_tcp_rustls(listener, config)?;
                    server.handle(handle).serve(app).await
                }
                None => {
                    axum_server::from_tcp(listener)?
                        .handle(handle)
                        .serve(app)
                        .await
                }
            }
        });
        tokio::pin!(run);

        let slot = server.slot.clone();
        let mut signals = Signals::new()?;
        tokio::select! {
            result = &mut run => return Ok(result??),
            () = signals.next() => {}
            // If it worked, this waits for a signal.
            Err(error) = async {
                if let Some(entry) = entry {
                    let loaded = slot.load(entry).map_err(|error| error.message().to_owned())?;
                    let loaded = loaded.await.map_err(|error| error.to_string())?;
                    loaded.map_err(|error| error.message().to_owned())?;
                }
                eprintln!("Ready at {scheme}://{address}/v1");
                std::future::pending::<Result<(), String>>().await
            } => return Err(error.into()),
        }
        server.slot.stop();
        eprintln!(
            "Stopping. Running requests have {} seconds.",
            DRAIN.as_secs()
        );
        stop.graceful_shutdown(Some(DRAIN));
        tokio::select! {
            result = &mut run => Ok(result??),
            () = signals.next() => Ok(()),
        }
    });
    // A request may still run.
    runtime.shutdown_background();
    result
}

/// Says what others could do.
fn warn(access: &Access, address: SocketAddr, has_tls: bool) {
    if address.ip().is_loopback() {
        return;
    }
    if !access.has_keys() {
        eprintln!(
            "Anybody who can reach {address} can use it, but not manage it. \
             `ollm key add` makes an API key."
        );
    } else if !has_tls {
        eprintln!(
            "Without HTTPS, others on the network can read the API keys. --tls-cert and --tls-key \
             change that, or a proxy."
        );
    }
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

fn routes(server: Arc<Server>, access: Arc<Access>) -> Router {
    let model = get(models::get).delete(models::delete);
    Router::new()
        .route("/v1/chat/completions", post(chat::complete))
        .route("/v1/responses", post(responses::create))
        .route("/v1/models", get(models::list).post(models::create))
        .route("/v1/models/{model}", model)
        .route("/v1/models/{model}/load", post(models::load))
        .route("/v1/models/{model}/unload", post(models::unload))
        .route("/v1/server", get(about::server))
        .route("/version", get(about::version))
        .route_layer(middleware::from_fn_with_state(access, access::identify))
        .route("/health", get(about::health))
        .fallback(async || ApiError::not_found("there is nothing at this address"))
        .method_not_allowed_fallback(async || ApiError::wrong_method())
        .layer(DefaultBodyLimit::max(LARGEST_BODY))
        .layer(middleware::from_fn(access::number))
        .with_state(server)
}

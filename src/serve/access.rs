//! Who may do what.

use std::{
    net::{IpAddr, SocketAddr},
    path::PathBuf,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
    time::SystemTime,
};

use axum::{
    extract::{Request, State},
    http::{HeaderMap, HeaderValue, Uri, header},
    middleware::Next,
    response::{IntoResponse, Response},
};

use super::{common::new_id, error::ApiError};
use crate::{
    Result,
    keys::{self, Key, Scope},
    now,
};

/// The keys of a server
pub struct Access {
    /// The hash of `OLLM_API_KEY`, which may do everything
    owner: Option<String>,
    file: PathBuf,
    /// The keys in the file, and what the file was when they were read
    known: Mutex<(Option<Version>, Vec<Key>)>,
    /// Once there was a key, the server stays closed without one.
    is_closed: AtomicBool,
    /// Whether only programs on this computer can connect
    is_local: bool,
}

/// When a file was changed, and its length
type Version = (SystemTime, u64);

/// Who sent a request
#[derive(Clone)]
pub struct Caller {
    /// The name of the key
    name: Option<String>,
    scopes: Vec<Scope>,
    /// The number of the request
    id: String,
}

#[derive(Clone)]
struct RequestId(String);

impl Access {
    pub fn new(key: Option<String>, file: PathBuf, address: SocketAddr) -> Result<Self> {
        let keys = keys::read(&file)?;
        let owner = key.filter(|key| !key.is_empty());
        Ok(Self {
            is_closed: AtomicBool::new(owner.is_some() || !keys.is_empty()),
            owner: owner.map(|key| keys::hash(&key)),
            file,
            known: Mutex::new((None, keys)),
            is_local: address.ip().is_loopback(),
        })
    }

    pub fn has_keys(&self) -> bool {
        self.is_closed.load(Ordering::Relaxed)
    }

    /// Reads the file again if it has changed. `ollm key` works without a restart.
    fn update(&self) {
        let data = self.file.metadata().ok();
        let version = data.and_then(|data| Some((data.modified().ok()?, data.len())));
        let mut known = self.known.lock().unwrap_or_else(PoisonError::into_inner);
        if known.0 == version {
            return;
        }
        match keys::read(&self.file) {
            Ok(keys) => {
                if !keys.is_empty() {
                    self.is_closed.store(true, Ordering::Relaxed);
                }
                known.1 = keys;
            }
            Err(error) => eprintln!("error: {error}. The keys from before still work"),
        }
        known.0 = version;
    }

    fn caller(&self, headers: &HeaderMap, uri: &Uri, id: String) -> Result<Caller, ApiError> {
        self.update();
        if !self.has_keys() {
            if self.is_local {
                check_origin(headers, uri)?;
            }
            // Strangers can use it, but not change it.
            let scope = [Scope::ModelsUse, Scope::All][usize::from(self.is_local)];
            return Ok(Caller {
                name: None,
                scopes: vec![scope],
                id,
            });
        }
        let header = headers.get(header::AUTHORIZATION);
        let given = header.and_then(|value| value.to_str().ok());
        let given = given.and_then(|value| value.split_once(' '));
        let given = given.filter(|(kind, _)| kind.eq_ignore_ascii_case("bearer"));
        let (_, given) = given.ok_or_else(|| ApiError::wrong_key("the API key is missing"))?;
        // Comparing hashes tells nothing about the key, however long it takes.
        let given = keys::hash(given.trim());
        if self.owner.as_ref() == Some(&given) {
            return Ok(Caller {
                name: Some("OLLM_API_KEY".into()),
                scopes: vec![Scope::All],
                id,
            });
        }
        let known = self.known.lock().unwrap_or_else(PoisonError::into_inner);
        match known.1.iter().find(|key| key.is(&given)) {
            None => Err(ApiError::wrong_key("the API key is wrong")),
            Some(key) if key.is_expired(now()) => {
                let message = format!("the API key `{}` has expired", key.name);
                Err(ApiError::wrong_key(message))
            }
            Some(key) => Ok(Caller {
                name: Some(key.name.clone()),
                scopes: key.scopes(),
                id,
            }),
        }
    }
}

impl Caller {
    pub fn can(&self, scope: Scope) -> bool {
        self.scopes.iter().any(|known| known.includes(scope))
    }

    pub fn need(&self, scope: Scope) -> Result<(), ApiError> {
        if self.can(scope) {
            return Ok(());
        }
        Err(ApiError::forbidden(match self.name {
            Some(_) => format!("this key needs the scope {}", scope.as_str()),
            None => "other computers can reach this server, so managing it needs an API key. \
                     `ollm key add` makes one"
                .into(),
        }))
    }

    /// Writes down a change.
    pub fn log(&self, what: &str) {
        let name = self.name.as_deref().unwrap_or("without a key");
        eprintln!("{what} ({name}, {})", self.id);
    }
}

/// Without a key, a website in a browser on this computer could try to use the server, too.
/// Browsers always say which site it is.
fn check_origin(headers: &HeaderMap, uri: &Uri) -> Result<(), ApiError> {
    let text = |name| headers.get(name).map(|value| value.to_str().unwrap_or("?"));
    let host = text(header::HOST).or(uri.authority().map(|authority| authority.as_str()));
    if let Some(host) = host.filter(|host| !is_here(host)) {
        return Err(ApiError::forbidden(format!(
            "without an API key, only this computer can use the server, and not `{host}`"
        )));
    }
    if let Some(origin) = text(header::ORIGIN)
        && !origin
            .split_once("://")
            .is_some_and(|(_, host)| is_here(host))
    {
        return Err(ApiError::forbidden(format!(
            "without an API key, websites such as `{origin}` cannot use the server"
        )));
    }
    Ok(())
}

/// Whether this is an address of this computer or of its own network. Nobody can buy a domain
/// that looks like one of these.
fn is_here(host: &str) -> bool {
    let name = match host.strip_prefix('[') {
        Some(rest) => rest.split(']').next().unwrap_or(rest),
        None => host.split(':').next().unwrap_or(host),
    };
    let name = name.trim_end_matches('.').to_ascii_lowercase();
    let ends = [".localhost", ".local", ".internal"];
    name == "localhost"
        || name.parse::<IpAddr>().is_ok()
        || ends.iter().any(|end| name.ends_with(end))
}

/// Gives each request a number, as OpenAI does.
pub async fn number(mut request: Request, next: Next) -> Response {
    let id = new_id("req_");
    request.extensions_mut().insert(RequestId(id.clone()));
    let what = format!("{} {}", request.method(), request.uri().path());
    let mut response = next.run(request).await;
    if response.status().as_u16() == 500 {
        eprintln!("error: {what} failed ({id})");
    }
    if let Ok(id) = HeaderValue::from_str(&id) {
        response.headers_mut().insert("x-request-id", id);
    }
    response
}

/// Finds out who sent a request. What this one may do is up to each path.
pub async fn identify(
    State(access): State<Arc<Access>>,
    mut request: Request,
    next: Next,
) -> Response {
    let id = request.extensions().get::<RequestId>().cloned();
    let id = id.map(|RequestId(id)| id).unwrap_or_default();
    match access.caller(request.headers(), request.uri(), id) {
        Ok(caller) => {
            request.extensions_mut().insert(caller);
            next.run(request).await
        }
        Err(error) => error.into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn knows_this_computer() {
        for host in [
            "localhost",
            "LOCALHOST:8000",
            "127.0.0.1:8000",
            "[::1]:8000",
            "192.168.1.2",
            "app.localhost:3000",
            "host.docker.internal:8000",
        ] {
            assert!(is_here(host), "{host}");
        }
        for host in [
            "",
            "example.com",
            "localhost.example.com",
            "127.0.0.1.example.com:8000",
            "evil-localhost",
            "null",
        ] {
            assert!(!is_here(host), "{host}");
        }
    }

    #[test]
    fn websites_need_a_key() {
        let check = |host: &'static str, origin: Option<&'static str>| {
            let mut headers = HeaderMap::new();
            headers.insert(header::HOST, HeaderValue::from_static(host));
            if let Some(origin) = origin {
                headers.insert(header::ORIGIN, HeaderValue::from_static(origin));
            }
            check_origin(&headers, &Uri::from_static("/v1/models")).is_ok()
        };
        assert!(check("localhost:8000", None));
        assert!(check("localhost:8000", Some("http://localhost:3000")));
        assert!(check("127.0.0.1:8000", Some("app://localhost")));
        assert!(!check("localhost:8000", Some("https://example.com")));
        assert!(!check("localhost:8000", Some("null")));
        assert!(!check("example.com:8000", None));
        // HTTP/2 has no such header.
        let uri = Uri::from_static("https://example.com/v1/models");
        assert!(check_origin(&HeaderMap::new(), &uri).is_err());
    }
}

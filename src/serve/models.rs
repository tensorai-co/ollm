//! `/v1/models` and everything below it

use std::sync::Arc;

use axum::{
    Extension, Json,
    extract::{Path, Query, State, rejection::JsonRejection},
};
use llm::catalog::{Entry, Listed, models};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::task::spawn_blocking;

use super::{
    Server,
    access::Caller,
    common::check,
    downloads::Step,
    error::ApiError,
    slot::{Stage, find},
};
use crate::{keys::Scope, list::can, open};

type Reply = Result<Json<Value>, ApiError>;

/// The OpenAI fields come first, then ours.
fn object(server: &Server, entry: &Entry, id: Option<String>) -> Value {
    let bytes = entry.version.download;
    let step = server.downloads.step(entry);
    let (status, error, downloaded) = match (server.slot.stage(entry), step) {
        (Stage::Loading, _) => ("loading", None, bytes),
        (Stage::Loaded, _) => ("loaded", None, bytes),
        (_, Some((Step::Queued, done))) => ("queued", None, done),
        (_, Some((Step::Running, done))) => ("downloading", None, done),
        (_, Some((Step::Failed(error), done))) => ("failed", Some(error), done),
        (Stage::Away(error), None) if entry.is_here() => ("downloaded", error, bytes),
        _ => ("available", None, entry.downloaded_bytes()),
    };
    let downloaded = downloaded.min(bytes);
    let model = entry.model;
    let versions: Vec<_> = model.versions.iter().map(|version| &version.name).collect();
    json!({
        "id": id.unwrap_or_else(|| entry.to_string()), "object": "model",
        "created": day(&model.added), "owned_by": model.publisher,
        "status": status, "progress": downloaded * 100 / bytes.max(1), "error": error,
        "bytes": bytes, "downloaded_bytes": downloaded, "memory_bytes": entry.version.memory,
        "versions": versions,
        // The same form as in the lists of OpenRouter and Hugging Face
        "architecture": {
            "input_modalities": model.input_modalities,
            "output_modalities": model.output_modalities,
        },
        "capabilities": model.capabilities,
    })
}

/// The start of a day such as `2026-02-16`, in seconds since 1970
fn day(date: &str) -> i64 {
    let mut parts = date.split('-').map(|part| part.parse().unwrap_or(1));
    let mut next = || parts.next().unwrap_or(1);
    let (year, month, day): (i64, i64, i64) = (next(), next(), next());
    // The year starts in March, so that the leap day is at its end.
    let (year, month) = if month > 2 {
        (year, month - 3)
    } else {
        (year - 1, month + 9)
    };
    let days = year * 365 + year / 4 - year / 100 + year / 400 + (month * 153 + 2) / 5 + day;
    (days - 719_469) * 86_400
}

#[derive(Deserialize)]
pub struct Filter {
    #[serde(default)]
    include_available: bool,
    capability: Option<String>,
    after: Option<String>,
    limit: Option<usize>,
    order: Option<String>,
}

pub async fn list(
    State(server): State<Arc<Server>>,
    Extension(caller): Extension<Caller>,
    filter: Result<Query<Filter>, axum::extract::rejection::QueryRejection>,
) -> Reply {
    let Query(filter) = filter.map_err(|error| ApiError::invalid(error.body_text()))?;
    if filter.include_available || !caller.can(Scope::ModelsUse) {
        caller.need(Scope::ModelsRead)?;
    }
    let is_ascending = match filter.order.as_deref() {
        None | Some("desc") => false,
        Some("asc") => true,
        Some(_) => return Err(ApiError::invalid("this is `asc` or `desc`").at("order")),
    };
    if filter.limit == Some(0) {
        return Err(ApiError::invalid("the least is 1").at("limit"));
    }
    // This looks for the files of all models.
    in_background(move || {
        let mut objects = match server.slot.chosen() {
            Some((entry, name)) if !filter.include_available => {
                vec![object(&server, &entry, Some(name))]
            }
            _ if server.slot.is_fixed && !filter.include_available => Vec::new(),
            _ => {
                let word = filter.capability.as_deref();
                let models = models().iter();
                let models = models.filter(|model| word.is_none_or(|word| can(model, word)));
                let objects = models.flat_map(Listed::entries);
                let objects = objects.map(|entry| object(&server, &entry, None));
                let works = |object: &Value| {
                    let status = object["status"].as_str().unwrap_or_default();
                    matches!(status, "downloaded" | "loading" | "loaded")
                };
                let objects = objects.filter(|object| filter.include_available || works(object));
                objects.collect()
            }
        };
        if is_ascending {
            objects.reverse();
        }
        if let Some(after) = &filter.after {
            let mut ids = objects.iter().map(|object| object["id"].as_str());
            let Some(index) = ids.position(|id| id == Some(after)) else {
                let message = format!("`{after}` is not in this list");
                return Err(ApiError::invalid(message).at("after"));
            };
            objects.drain(..=index);
        }
        let limit = filter.limit.unwrap_or(objects.len());
        let has_more = objects.len() > limit;
        objects.truncate(limit);
        let id = |object: Option<&Value>| object.map(|object| object["id"].clone());
        Ok(Json(json!({
            "object": "list", "first_id": id(objects.first()), "last_id": id(objects.last()),
            "has_more": has_more, "data": objects,
        })))
    })
    .await
}

pub async fn get(
    State(server): State<Arc<Server>>,
    Extension(caller): Extension<Caller>,
    Path(name): Path<String>,
) -> Reply {
    if !caller.can(Scope::ModelsRead) {
        caller.need(Scope::ModelsUse)?;
    }
    let can_read = caller.can(Scope::ModelsRead);
    in_background(move || {
        let entry = server.slot.find(&name)?;
        let chosen = server.slot.chosen();
        let chosen = chosen.filter(|(chosen, _)| std::ptr::eq(chosen.version, entry.version));
        let can_use = if server.slot.is_fixed {
            chosen.is_some()
        } else {
            entry.is_here()
        };
        if !can_use && !can_read {
            let message = format!("requests cannot use `{name}` here");
            return Err(ApiError::unknown_model(message));
        }
        // A name of its own stays what it is.
        let is_own = |known: &String| known.eq_ignore_ascii_case(&name);
        let id = chosen.map(|(_, known)| known).filter(is_own);
        Ok(Json(object(&server, &entry, id)))
    })
    .await
}

#[derive(Deserialize)]
pub struct Body {
    model: String,
    #[serde(flatten)]
    rest: Map<String, Value>,
}

/// Starts a download.
pub async fn create(
    State(server): State<Arc<Server>>,
    Extension(caller): Extension<Caller>,
    body: Result<Json<Body>, JsonRejection>,
) -> Reply {
    caller.need(Scope::ModelsWrite)?;
    let Json(body) = body.map_err(|error| ApiError::invalid(error.body_text()))?;
    check(&body.rest, "")?;
    server.slot.check_running()?;
    let changes = server.changes.clone().lock_owned().await;
    in_background(move || {
        let _changes = changes;
        let entry = find(&body.model).map_err(|error| error.at("model"))?;
        if !entry.is_here() {
            let is_new = !matches!(
                server.downloads.step(&entry),
                Some((Step::Queued | Step::Running, _))
            );
            server.downloads.add(entry)?;
            if is_new {
                caller.log(&format!("Downloading {entry}"));
            }
        }
        Ok(Json(object(&server, &entry, None)))
    })
    .await
}

pub async fn delete(
    State(server): State<Arc<Server>>,
    Extension(caller): Extension<Caller>,
    Path(name): Path<String>,
) -> Reply {
    caller.need(Scope::ModelsWrite)?;
    // This goes on if the client does not wait.
    let task = tokio::spawn(async move {
        let _changes = server.changes.clone().lock_owned().await;
        let entry = server.slot.find(&name)?;
        if !matches!(server.slot.stage(&entry), Stage::Away(_)) {
            return Err(ApiError::in_use(format!(
                "{entry} is loaded. `POST /v1/models/{entry}/unload` comes first"
            )));
        }
        let was_there = server.downloads.stop(&entry).await;
        in_background(move || {
            let freed = entry.remove().map_err(ApiError::from)?;
            if freed == 0 && entry.is_shared() {
                return Err(ApiError::in_use(open::shared(&entry)));
            }
            if freed == 0 && !was_there {
                let message = format!("`{entry}` is not on this computer");
                return Err(ApiError::unknown_model(message));
            }
            caller.log(&format!("Deleted {entry}"));
            let id = entry.to_string();
            Ok(Json(json!({"id": id, "object": "model", "deleted": true})))
        })
        .await
    });
    task.await.map_err(|_| ApiError::broken())?
}

pub async fn load(
    State(server): State<Arc<Server>>,
    Extension(caller): Extension<Caller>,
    Path(name): Path<String>,
) -> Reply {
    caller.need(Scope::ModelsWrite)?;
    let _changes = server.changes.lock().await;
    let entry = server.slot.find(&name)?;
    server.slot.load(entry)?;
    caller.log(&format!("Loading {entry}"));
    Ok(Json(object(&server, &entry, None)))
}

pub async fn unload(
    State(server): State<Arc<Server>>,
    Extension(caller): Extension<Caller>,
    Path(name): Path<String>,
) -> Reply {
    caller.need(Scope::ModelsWrite)?;
    let entry = server.slot.find(&name)?;
    caller.log(&format!("Unloading {entry}"));
    server.slot.unload(entry).await?;
    Ok(Json(object(&server, &entry, None)))
}

/// Runs something that uses the disk. Other requests go on in the meantime.
pub async fn in_background<T: Send + 'static>(
    task: impl FnOnce() -> Result<T, ApiError> + Send + 'static,
) -> Result<T, ApiError> {
    spawn_blocking(task).await.map_err(|_| ApiError::broken())?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn knows_the_calendar() {
        assert_eq!(day("1970-01-01"), 0);
        assert_eq!(day("2024-02-29"), 1_709_164_800);
        assert_eq!(day("2026-02-27"), 1_772_150_400);
        assert_eq!(day("2026-12-31"), 1_798_675_200);
        assert!(
            models()
                .iter()
                .all(|model| day(&model.added) > day("2023-12-31"))
        );
    }
}

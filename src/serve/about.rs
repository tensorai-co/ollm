//! What the server says about itself.

use std::sync::Arc;

use axum::{
    Extension, Json,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use llm::{
    catalog::{Entry, Listed, models},
    nn::DeviceKind,
};
use serde_json::{Value, json};

use super::{Server, access::Caller, error::ApiError, models::in_background, slot::Stage};
use crate::{keys::Scope, open};

const VERSION: &str = env!("CARGO_PKG_VERSION");

pub async fn server(
    State(server): State<Arc<Server>>,
    Extension(caller): Extension<Caller>,
) -> Result<Json<Value>, ApiError> {
    caller.need(Scope::ServerRead)?;
    in_background(move || {
        // Only the GPUs that it uses. Asking the others would take some of their memory.
        let devices = server.slot.devices();
        let gpus = devices.iter().filter(|it| it.kind() != DeviceKind::Cpu);
        let devices = gpus.map(|device| match device.memory() {
            Ok(Some(memory)) => json!({
                "id": device.to_string(), "name": device.name(),
                "memory_bytes": memory.total, "free_memory_bytes": memory.free,
            }),
            _ => json!({"id": device.to_string(), "name": device.name()}),
        });
        let devices: Vec<_> = devices.collect();
        let entries = models().iter().flat_map(Listed::entries);
        let here = entries.filter(Entry::is_here);
        let bytes: u64 = here.map(|entry| entry.version.download).sum();
        Ok(Json(json!({
            "object": "server", "version": VERSION, "started_at": server.started_at,
            "model": server.slot.current().map(|entry| entry.to_string()),
            "devices": devices,
            "disk": {"free_bytes": open::free_disk().ok(), "models_bytes": bytes},
        })))
    })
    .await
}

pub async fn version() -> Json<Value> {
    Json(json!({ "version": VERSION }))
}

/// Whether requests can be answered
pub async fn health(State(server): State<Arc<Server>>) -> Response {
    let slot = &server.slot;
    let status = match slot.chosen() {
        _ if slot.check_running().is_err() => "stopping",
        // It loads what a request needs.
        _ if !slot.is_fixed => "ok",
        None => "unloaded",
        Some((entry, _)) if matches!(slot.stage(&entry), Stage::Loaded) => "ok",
        Some(_) => "loading",
    };
    let code = match status {
        "ok" => StatusCode::OK,
        _ => StatusCode::SERVICE_UNAVAILABLE,
    };
    (code, Json(json!({ "status": status }))).into_response()
}

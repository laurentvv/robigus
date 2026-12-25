//! Web UI, health, status / events, model load / sleep, metrics and model list.
use crate::*;
use axum::extract::{Path as AxPath, State};
use axum::http::{header, HeaderName, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Response};
use axum::Json;
use base64::Engine as _;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::convert::Infallible;
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

const UI_HTML: &str = include_str!("../ui.html");

/// Strict hash-based CSP for the embedded single-page UI (zero `'unsafe-inline'` for scripts).
fn ui_csp() -> &'static str {
    static CSP: OnceLock<String> = OnceLock::new();
    CSP.get_or_init(|| {
        let script_src = UI_HTML
            .split_once("<script>")
            .and_then(|(_, rest)| rest.split_once("</script>"))
            .map(|(body, _)| {
                let digest = Sha256::digest(body.as_bytes());
                let b64 = base64::engine::general_purpose::STANDARD.encode(digest);
                format!("'sha256-{b64}'")
            })
            .unwrap_or_else(|| "'self'".to_string());
        format!(
            "default-src 'self'; script-src {script_src}; style-src 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' data: blob:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
        )
    })
}

pub(crate) async fn ui_page() -> Response {
    let mut resp = Html(UI_HTML).into_response();
    let h = resp.headers_mut();
    if let Ok(v) = HeaderValue::from_str(ui_csp()) {
        h.insert(header::CONTENT_SECURITY_POLICY, v);
    }
    h.insert(header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY"));
    h.insert(header::X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff"));
    h.insert(header::REFERRER_POLICY, HeaderValue::from_static("no-referrer"));
    h.insert(
        HeaderName::from_static("cross-origin-opener-policy"),
        HeaderValue::from_static("same-origin"),
    );
    h.insert(
        HeaderName::from_static("cross-origin-resource-policy"),
        HeaderValue::from_static("same-origin"),
    );
    h.insert(
        HeaderName::from_static("permissions-policy"),
        HeaderValue::from_static("camera=(), geolocation=(), microphone=(self)"),
    );
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    resp
}

/// `GET /health`: `gpu` is amdgpu's telemetry (Linux) or, where the OS has none (Windows), the name of the card in use;
/// `vram` the selected card's memory as the driver accounts it to this process; `model` the resident native model
/// (`null` when none is loaded, after an idle sleep for instance).
pub(crate) async fn health(State(st): State<Arc<AppState>>) -> Json<Value> {
    let snap = st.status_snapshot().await;
    let model = snap.active.as_ref().map(|a| {
        let mut obj = json!({
            "id": a.id,
            "backend": a.backend,
            "max_ctx": a.max_ctx,
            "estimated_vram_bytes": a.estimated_vram_bytes,
            "generating": a.generating,
        });
        if let Some(ref dt) = a.decision_type {
            obj["decision_type"] = json!(dt);
        }
        obj
    });
    // `null` here reads as "no graphics card": name the one in use where there is no telemetry to show.
    let gpu = match (snap.gpu, &snap.vram) {
        (Some(t), _) => json!(t),
        (None, Some(v)) => json!({ "name": v.name, "telemetry": null }),
        (None, None) => Value::Null,
    };
    Json(json!({ "status": "ok", "gpu": gpu, "vram": snap.vram, "model": model, "hip": snap.hip }))
}

pub(crate) async fn robigus_status(State(st): State<Arc<AppState>>) -> Json<StatusSnapshot> {
    Json(st.status_snapshot().await)
}

pub(crate) async fn robigus_events(State(st): State<Arc<AppState>>) -> Sse<impl futures::Stream<Item = Result<Event, Infallible>>> {
    let (tx, rx) = mpsc::channel(8);
    tokio::spawn(async move {
        let mut iv = tokio::time::interval(Duration::from_millis(500));
        loop {
            iv.tick().await;
            let snap = st.status_snapshot().await;
            let data = serde_json::to_string(&snap).unwrap_or_default();
            if tx.send(Ok(Event::default().data(data))).await.is_err() {
                break;
            }
        }
    });
    Sse::new(ReceiverStream::new(rx)).keep_alive(KeepAlive::default())
}

pub(crate) async fn robigus_load(State(st): State<Arc<AppState>>, AxPath(id): AxPath<String>) -> Response {
    let Some(entry) = st.find_model(&id) else {
        return (StatusCode::NOT_FOUND, Json(json!({ "error": "model not found" }))).into_response();
    };
    let res = if st.engine_kind(&entry) == "native-vulkan" {
        st.ensure_native(&entry).await.map(|_| ())
    } else {
        st.ensure_bridge(&entry).await.map(|_| ())
    };
    match res {
        Ok(()) => Json(json!({ "status": "loaded", "model": entry.id })).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": e }))).into_response(),
    }
}

pub(crate) async fn robigus_sleep(State(st): State<Arc<AppState>>, AxPath(id): AxPath<String>) -> Response {
    let Some(entry) = st.find_model(&id) else {
        return (StatusCode::NOT_FOUND, Json(json!({ "error": format!("unknown model '{id}'") }))).into_response();
    };
    st.sleep_model(&entry.id).await;
    Json(json!({ "status": "warm_sleep", "model": entry.id })).into_response()
}

#[derive(serde::Deserialize)]
pub(crate) struct SettingsUpdate {
    sleep_idle_seconds: Option<u64>,
    gpu: Option<String>,
}

/// Updates runtime server settings (`POST /v1/robigus/settings`), such as `sleep_idle_seconds` and `gpu`.
pub(crate) async fn robigus_settings(State(st): State<Arc<AppState>>, Json(req): Json<SettingsUpdate>) -> Response {
    if let Some(secs) = req.sleep_idle_seconds {
        let clamped = secs.min(86_400);
        st.set_sleep_idle_seconds(clamped).await;
        tracing::info!(sleep_idle_seconds = clamped, "updated runtime idle-sleep timeout");
    }
    let mut unloaded = false;
    if let Some(gpu_sel) = req.gpu {
        match st.set_gpu(Some(gpu_sel)).await {
            Ok(u) => {
                unloaded = u;
                tracing::info!(gpu = ?robigus_engine::preferred_gpu(), unloaded, "updated runtime GPU selection");
            }
            Err(e) => {
                return (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response();
            }
        }
    }
    let cur = st.governor.lock().await.cfg.sleep_idle_seconds;
    let (selected_gpu, gpu_devices) = st.gpu_devices_status();
    Json(json!({
        "sleep_idle_seconds": cur,
        "selected_gpu": selected_gpu,
        "gpu_devices": gpu_devices,
        "unloaded": unloaded,
    }))
    .into_response()
}

/// Deletes a model file from disk (`DELETE /v1/robigus/models/{id}`). The id must match exactly (no substring
/// lookup, which could pick another file), the model is unloaded first, and only `.gguf` files inside a
/// configured models directory are removed. Projectors and MTP heads are separate files and stay.
pub(crate) async fn robigus_delete(State(st): State<Arc<AppState>>, AxPath(id): AxPath<String>) -> Response {
    let err = |code: StatusCode, msg: String| (code, Json(json!({ "error": { "message": msg } }))).into_response();
    let clean = id.trim_end_matches(".gguf");
    let Some(entry) = st.catalog().iter().find(|e| e.id == clean).cloned() else {
        return err(StatusCode::NOT_FOUND, format!("unknown model '{id}'"));
    };
    // A split model is deleted whole, part by part.
    let files = robigus_gguf::model_files(&entry.path);
    let inside = files.iter().all(|f| {
        f.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf"))
            && std::fs::canonicalize(f.parent().unwrap_or(f)).is_ok_and(|parent| {
                st.cfg
                    .models_dirs
                    .iter()
                    .filter_map(|d| std::fs::canonicalize(d).ok())
                    .any(|d| parent.starts_with(d))
            })
    });
    if !inside {
        return err(StatusCode::FORBIDDEN, "the file is outside the models directories".into());
    }
    // Hold the load lock from the unload to the end: a request that reloads the model in between would map files
    // that are about to be unlinked.
    let _load_guard = st.load_lock.lock().await;
    st.sleep_model_locked(&entry.id).await;
    // A symlink is removed itself, never its target. A part already gone does not stop the others going.
    let mut failed = None;
    for f in &files {
        match std::fs::remove_file(f) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                failed = Some(format!("could not delete {}: {e}", f.display()));
                break;
            }
        }
    }
    // A model that sat alone in its own subfolder takes the folder with it (never a models directory itself,
    // never a folder that still holds files: remove_dir fails on those).
    if let Some(parent) = entry.path.parent() {
        if !st.cfg.models_dirs.iter().any(|d| d == parent) {
            let _ = std::fs::remove_dir(parent);
        }
    }
    st.rescan();
    match failed {
        None => {
            tracing::info!(model = %entry.id, path = %entry.path.display(), parts = files.len(), "model deleted");
            Json(json!({ "status": "deleted", "model": entry.id, "freed_bytes": entry.size_bytes })).into_response()
        }
        Some(msg) => err(StatusCode::INTERNAL_SERVER_ERROR, msg),
    }
}

/// `POST /v1/robigus/documents/estimate` `{ model, filename, file_data }`: extracts the document the way a chat request
/// would and counts its tokens with the model's tokenizer, so the web UI can warn before a send that cannot fit.
/// `context` is the loaded model's served context, or for a model on disk the configured limit capped by its training
/// context (the real one is clamped to the free VRAM when it loads).
pub(crate) async fn robigus_doc_estimate(State(st): State<Arc<AppState>>, Json(req): Json<Value>) -> Response {
    let err = |code: StatusCode, msg: String| (code, Json(json!({ "error": { "message": msg } }))).into_response();
    let Some(entry) = req.get("model").and_then(|m| m.as_str()).and_then(|m| st.find_model(m)) else {
        return err(StatusCode::NOT_FOUND, "unknown model".into());
    };
    let mut messages = vec![json!({ "role": "user", "content": [ {
        "type": "file",
        "file": { "filename": req.get("filename").cloned().unwrap_or(json!("document")), "file_data": req.get("file_data").cloned().unwrap_or(Value::Null) }
    } ] })];
    let images_ok = crate::documents::takes_images(&st, &entry.id);
    if let Err(e) = crate::documents::expand_documents_async(&mut messages, images_ok).await {
        return err(StatusCode::BAD_REQUEST, e);
    }
    // A scanned PDF becomes text markers and page images: `tokens` is the text, the images cost at most
    // `vision_max_tokens` each (`image_tokens`, an upper bound: the UI warns about it but does not block on it).
    let parts = messages[0]["content"].as_array().cloned().unwrap_or_default();
    let images = parts.iter().filter(|p| crate::vision::is_image_part(p)).count();
    let text: String = parts.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join("\n");
    let chars = text.chars().count();
    let tokens = cached_token_count(entry.path.clone(), text, false).await;
    let active = st.active_max_ctx.load(std::sync::atomic::Ordering::Relaxed) as usize;
    let loaded = active > 0 && st.status_snapshot().await.active.is_some_and(|a| a.id == entry.id);
    let context = if loaded { active } else { st.wanted_ctx(&entry) };
    Json(json!({
        "chars": chars,
        "tokens": tokens.unwrap_or(chars / 4),
        "images": images,
        "image_tokens": images * st.cfg.vision_max_tokens,
        "exact": tokens.is_some() && images == 0,
        "context": context,
        "context_is_loaded": loaded,
    }))
    .into_response()
}

pub(crate) async fn metrics(State(st): State<Arc<AppState>>) -> Response {
    let snap = st.status_snapshot().await;
    let body = st.http_metrics.render_prometheus(&snap);
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")], body).into_response()
}

pub(crate) async fn list_models(State(st): State<Arc<AppState>>) -> Json<Value> {
    let snap = st.status_snapshot().await;
    // Only the resident model has a served context: it is clamped to the VRAM free when it loaded. Its image limit can be
    // lower too: the image encoder could get less video memory than the configured size needs.
    let active = snap.active.as_ref().map(|a| (a.id.clone(), a.max_ctx));
    let mut data = Vec::with_capacity(snap.models.len());
    for m in snap.models.into_iter().filter(|m| !m.is_mmproj) {
        let served = active.as_ref().filter(|(id, _)| *id == m.id).map(|(_, c)| *c);
        let image = match st.find_model(&m.id) {
            Some(e) => st.image_limit(&e).await,
            None => None,
        };
        let mut details = json!({
            "arch": m.arch,
            "quant": m.quant,
            "size_bytes": m.size_bytes,
            "sha256": m.sha256,
            "engine": m.engine,
            "residency": m.residency,
            "modalities": m.modalities,
            "max_ctx": served,
            "image": image,
        });
        if let Some(ref dt) = m.decision_type {
            details["decision_type"] = json!(dt);
        }
        data.push(json!({
            "id": m.id,
            "object": "model",
            "owned_by": "robigus",
            "robigus": details,
        }));
    }
    Json(json!({ "object": "list", "data": data }))
}

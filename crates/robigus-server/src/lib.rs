//! Multi-protocol HTTP/SSE server: OpenAI, Anthropic `/v1/messages`, Embeddings, Audio/ASR,
//! Prometheus `/metrics`, Admin SSE, embedded `/ui`, and RX 6700 XT WarmSleep watchdog.
pub mod batch;
mod documents;
mod hf;
pub mod observability;
pub mod reasoning;
mod routes;
mod security;
mod state;
#[cfg(test)]
mod tests;
pub mod tools;
mod vision;

use axum::extract::{Request as AxRequest, State};
use axum::http::{Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::Response;
use axum::routing::{get, post};
use axum::Router;
use robigus_engine::BackendKind;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tower_http::compression::predicate::{NotForContentType, Predicate};
use tower_http::compression::{CompressionLayer, DefaultPredicate};
use tower_http::limit::RequestBodyLimitLayer;

pub(crate) use observability::observability_middleware;
pub use observability::HttpMetrics;
pub(crate) use routes::*;
pub(crate) use security::*;
pub use state::*;

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub models_dirs: Vec<PathBuf>,
    pub presets_path: PathBuf,
    pub sleep_idle_seconds: u64,
    pub backend: BackendKind,
    /// Context window asked for, for every model; None picks it per model (`resolve_max_ctx`).
    pub max_ctx: Option<usize>,
    /// Explicit KV page count; when None the server uses `2 * max_ctx / 16` pages.
    pub kv_pages: Option<usize>,
    pub api_key: Option<String>,
    /// Optional separate API key required for admin/destructive routes (model delete/load/sleep, settings, HF downloads).
    pub admin_api_key: Option<String>,
    pub allow_remote_host: bool,
    /// Explicit opt-in allowing non-loopback binding without `--api-key`.
    pub allow_unauthenticated: bool,
    /// Per-IP requests-per-minute cap for costly non-inference endpoints (`0` disables rate limiting).
    pub rate_limit_rpm: u32,
    /// Per-request timeout in seconds for fast non-streaming metadata/admin endpoints (`0` disables).
    pub route_timeout_seconds: u64,
    /// Max seconds a generation job may wait in the batch queue before starting (`0` disables).
    pub queue_timeout_seconds: u64,
    /// Serve vision models (Qwen3-VL, Qwen4, Gemma 3, Gemma 4: a decoder with a vision `mmproj` next to it) with the
    /// native engine, with image input. Off (`ROBIGUS_NATIVE_VISION=0`): they stay on the llama-server bridge.
    pub native_vision: bool,
    /// Upper bound on the decoder tokens one image may take (larger images are scaled down).
    pub vision_max_tokens: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        let models_dir = std::env::var("ROBIGUS_MODELS_DIR")
            .ok()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                std::env::var("HOME")
                    .map(|h| PathBuf::from(h).join("models"))
                    .unwrap_or_else(|_| PathBuf::from("./models"))
            });
        let presets_path = models_dir.join("models-preset.ini");
        Self {
            models_dirs: vec![models_dir],
            presets_path,
            sleep_idle_seconds: 120,
            backend: BackendKind::Vulkan,
            max_ctx: None,
            kv_pages: std::env::var("ROBIGUS_KV_PAGES")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&v| v > 0),
            api_key: std::env::var("ROBIGUS_API_KEY").ok().filter(|s| !s.is_empty()),
            admin_api_key: std::env::var("ROBIGUS_ADMIN_API_KEY").ok().filter(|s| !s.is_empty()),
            allow_remote_host: std::env::var("ROBIGUS_ALLOW_REMOTE_HOST").ok().as_deref() == Some("1"),
            allow_unauthenticated: std::env::var("ROBIGUS_ALLOW_UNAUTHENTICATED").ok().as_deref() == Some("1"),
            rate_limit_rpm: std::env::var("ROBIGUS_RATE_LIMIT_RPM")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(120),
            route_timeout_seconds: std::env::var("ROBIGUS_ROUTE_TIMEOUT_SECONDS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(30),
            queue_timeout_seconds: std::env::var("ROBIGUS_QUEUE_TIMEOUT_SECONDS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(300),
            native_vision: !matches!(std::env::var("ROBIGUS_NATIVE_VISION").ok().as_deref(), Some("0" | "false")),
            vision_max_tokens: std::env::var("ROBIGUS_VISION_MAX_TOKENS")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&v| v >= 8)
                .unwrap_or(2048),
        }
    }
}

/// The context to use for a model of architecture `arch` when none was asked for: the long window of Qwen4, whose
/// caches grow on demand, so it costs nothing until used; `other` for the rest, whose caches would take VRAM up front.
pub fn default_ctx(arch: &str, other: usize) -> usize {
    if arch == "qwen4exp" {
        131072
    } else {
        other
    }
}

/// The context `robigusd` serves a model with: `explicit` for every model, else `default_ctx` (16384 for other models),
/// never more than the model was trained with (`n_ctx_train`, 0 when unknown).
pub fn resolve_max_ctx(explicit: Option<usize>, arch: &str, n_ctx_train: usize) -> usize {
    let want = explicit.unwrap_or_else(|| default_ctx(arch, 16384));
    match n_ctx_train {
        0 => want,
        t => want.min(t),
    }
}

/// Largest accepted request body (audio uploads, long agent prompts).
const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;

/// The routes of the engine's own API under `prefix`.
fn native_api(prefix: &str) -> Router<Arc<AppState>> {
    let at = |path: &str| format!("{prefix}/{path}");
    Router::new()
        .route(&at("status"), get(robigus_status))
        .route(&at("events"), get(robigus_events))
        .route(&at("settings"), post(robigus_settings))
        .route(&at("chats"), get(chats_list))
        .route(&at("chats/{id}"), axum::routing::put(chat_put).delete(chat_delete))
        .route(&at("models/{id}/load"), post(robigus_load))
        .route(&at("models/{id}/sleep"), post(robigus_sleep))
        .route(&at("models/{id}"), axum::routing::delete(robigus_delete))
        .route(&at("documents/estimate"), post(robigus_doc_estimate))
        .route(&at("attachments"), axum::routing::put(attachment_put))
        .route(&at("attachments/{id}"), get(attachment_get).delete(attachment_delete))
        .route(&at("hf/search"), get(hf_search))
        .route(&at("hf/files"), get(hf_files))
        .route(&at("hf/download"), post(hf_download))
        .route(&at("hf/downloads"), get(hf_downloads))
        .route(&at("hf/downloads/clear"), post(hf_clear))
        .route(&at("hf/downloads/{id}/cancel"), post(hf_cancel))
        .route(&at("hf/downloads/{id}/resume"), post(hf_resume))
}

/// Fast non-streaming metadata/admin routes guarded by `ServerConfig::route_timeout_seconds`.
fn is_fast_timeout_route(method: &Method, path: &str) -> bool {
    matches!(
        path,
        "/health"
            | "/metrics"
            | "/v1/models"
            | "/props"
            | "/tokenize"
            | "/v1/robigus/status"
            | "/v1/robigus/settings"
            | "/v1/robigus/chats"
            | "/v1/robigus/documents/estimate"
            | "/v1/robigus/attachments"
            | "/v1/robigus/hf/search"
            | "/v1/robigus/hf/files"
            | "/v1/robigus/hf/download"
            | "/v1/robigus/hf/downloads"
            | "/v1/robigus/hf/downloads/clear"
    ) || path.starts_with("/v1/robigus/chats/")
        || path.starts_with("/v1/robigus/attachments/")
        || (method == Method::POST
            && path.starts_with("/v1/robigus/hf/downloads/")
            && (path.ends_with("/cancel") || path.ends_with("/resume")))
}

async fn route_timeout_middleware(State(st): State<Arc<AppState>>, req: AxRequest, next: Next) -> Response {
    let secs = st.cfg.route_timeout_seconds;
    if secs == 0 || !is_fast_timeout_route(req.method(), req.uri().path()) {
        return next.run(req).await;
    }
    match tokio::time::timeout(Duration::from_secs(secs), next.run(req)).await {
        Ok(resp) => resp,
        Err(_) => oai_error(StatusCode::GATEWAY_TIMEOUT, format!("request timed out after {secs}s")),
    }
}

pub fn build_router(state: Arc<AppState>) -> Router {
    if state.cfg.allow_remote_host && state.cfg.api_key.is_none() {
        tracing::warn!(
            "ROBIGUS_ALLOW_REMOTE_HOST=1 without ROBIGUS_API_KEY leaves API endpoints unauthenticated on non-loopback hosts; set ROBIGUS_API_KEY"
        );
    }
    let compression = CompressionLayer::new().compress_when(DefaultPredicate::new().and(NotForContentType::SSE));
    Router::new()
        .route("/", get(ui_page))
        .route("/ui", get(ui_page))
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/systemone", post(systemone))
        .route("/v1/audio/transcriptions", post(audio_transcriptions))
        .route("/v1/messages", post(anthropic_messages))
        .route("/v1/messages/count_tokens", post(anthropic_count_tokens))
        .route("/props", get(props))
        .route("/tokenize", post(tokenize))
        .route("/apply-template", post(apply_template))
        .merge(native_api("/v1/robigus"))
        .layer(middleware::from_fn_with_state(state.clone(), route_timeout_middleware))
        .layer(middleware::from_fn_with_state(state.clone(), security_middleware))
        .layer(middleware::from_fn_with_state(state.clone(), observability_middleware))
        .layer(compression)
        // axum's extractors (Json, Bytes) apply their own 2 MB default unless told otherwise,
        // which made long audio uploads and very large prompts fail with 413 despite the 64 MB
        // transport limit below.
        .layer(axum::extract::DefaultBodyLimit::max(MAX_BODY_BYTES))
        .layer(RequestBodyLimitLayer::new(MAX_BODY_BYTES))
        .with_state(state)
}

#[cfg(test)]
mod ctx_tests {
    use super::*;

    #[test]
    fn resolve_max_ctx_prefers_the_explicit_value_and_caps_at_the_trained_context() {
        assert_eq!(resolve_max_ctx(None, "qwen4exp", 262144), 131072);
        assert_eq!(resolve_max_ctx(None, "qwen4exp", 0), 131072);
        assert_eq!(resolve_max_ctx(None, "qwen4exp", 65536), 65536);
        assert_eq!(resolve_max_ctx(None, "qwen3", 40960), 16384);
        assert_eq!(resolve_max_ctx(None, "qwen3", 8192), 8192);
        assert_eq!(resolve_max_ctx(Some(32768), "qwen4exp", 262144), 32768);
        assert_eq!(resolve_max_ctx(Some(32768), "qwen3", 40960), 32768);
        assert_eq!(resolve_max_ctx(Some(131072), "qwen3", 40960), 40960);
        assert_eq!((default_ctx("qwen4exp", 32768), default_ctx("llama", 32768)), (131072, 32768));
    }
}

//! Structured HTTP request logging (`x-request-id`), latency histograms (p95/p99),
//! per-route status counters, and Prometheus exposition formatting.
use crate::{AppState, StatusSnapshot};
use axum::extract::{Request as AxRequest, State};
use axum::http::header::{HeaderName, HeaderValue};
use axum::middleware::Next;
use axum::response::Response;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tracing::Instrument;
use uuid::Uuid;

pub(crate) static X_REQUEST_ID: HeaderName = HeaderName::from_static("x-request-id");

/// Upper bounds (in seconds) for `robigus_http_request_duration_seconds`.
const HTTP_BUCKETS_SECS: &[f64] = &[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0];

/// Upper bounds (in seconds) for `robigus_ttft_seconds` (time to first token).
const TTFT_BUCKETS_SECS: &[f64] = &[0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 180.0];

struct AtomicHistogram<const N: usize> {
    bounds: &'static [f64],
    /// Non-cumulative per-bucket counts (`N` finite buckets + 1 `+Inf` overflow bucket).
    buckets: [AtomicU64; N],
    overflow: AtomicU64,
    sum_micros: AtomicU64,
    count: AtomicU64,
}

impl<const N: usize> AtomicHistogram<N> {
    fn new(bounds: &'static [f64]) -> Self {
        assert_eq!(bounds.len(), N);
        Self {
            bounds,
            buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            overflow: AtomicU64::new(0),
            sum_micros: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }

    fn observe_secs(&self, secs: f64) {
        if !secs.is_finite() || secs < 0.0 {
            return;
        }
        let micros = (secs * 1_000_000.0).round() as u64;
        self.sum_micros.fetch_add(micros, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
        for (i, &le) in self.bounds.iter().enumerate() {
            if secs <= le {
                self.buckets[i].fetch_add(1, Ordering::Relaxed);
                return;
            }
        }
        self.overflow.fetch_add(1, Ordering::Relaxed);
    }

    fn write_prometheus(&self, out: &mut String, name: &str, help: &str) {
        out.push_str(&format!("# HELP {name} {help}\n# TYPE {name} histogram\n"));
        let mut cumulative = 0u64;
        for (i, &le) in self.bounds.iter().enumerate() {
            cumulative += self.buckets[i].load(Ordering::Relaxed);
            out.push_str(&format!("{name}_bucket{{le=\"{le}\"}} {cumulative}\n"));
        }
        cumulative += self.overflow.load(Ordering::Relaxed);
        out.push_str(&format!("{name}_bucket{{le=\"+Inf\"}} {cumulative}\n"));
        let sum = self.sum_micros.load(Ordering::Relaxed) as f64 / 1_000_000.0;
        let count = self.count.load(Ordering::Relaxed);
        out.push_str(&format!("{name}_sum {sum:.6}\n"));
        out.push_str(&format!("{name}_count {count}\n"));
    }
}

pub struct HttpMetrics {
    /// `(normalized_route, status_class)` -> count. Bounded cardinality because routes are normalized.
    requests_by_route_status: Mutex<BTreeMap<(&'static str, &'static str), u64>>,
    http_duration: AtomicHistogram<13>,
    ttft_duration: AtomicHistogram<11>,
}

impl Default for HttpMetrics {
    fn default() -> Self {
        Self::new()
    }
}

impl HttpMetrics {
    pub fn new() -> Self {
        Self {
            requests_by_route_status: Mutex::new(BTreeMap::new()),
            http_duration: AtomicHistogram::new(HTTP_BUCKETS_SECS),
            ttft_duration: AtomicHistogram::new(TTFT_BUCKETS_SECS),
        }
    }

    pub fn observe_http(&self, route: &'static str, status: u16, elapsed_secs: f64) {
        let class = match status {
            200..=299 => "2xx",
            300..=399 => "3xx",
            400..=499 => "4xx",
            500..=599 => "5xx",
            _ => "other",
        };
        {
            let mut map = self.requests_by_route_status.lock().unwrap_or_else(|e| e.into_inner());
            *map.entry((route, class)).or_insert(0) += 1;
        }
        if route != "/v1/robigus/events" {
            self.http_duration.observe_secs(elapsed_secs);
        }
    }

    pub fn observe_ttft_ms(&self, ms: f64) {
        if ms.is_finite() && ms >= 0.0 {
            self.ttft_duration.observe_secs(ms / 1000.0);
        }
    }

    pub fn render_prometheus(&self, snap: &StatusSnapshot) -> String {
        let mut s = String::with_capacity(2048);
        if let Some(g) = snap.gpu {
            s.push_str("# HELP robigus_gpu_vram_used_bytes GPU VRAM currently used in bytes.\n");
            s.push_str("# TYPE robigus_gpu_vram_used_bytes gauge\n");
            s.push_str(&format!("robigus_gpu_vram_used_bytes {}\n", g.vram_used_bytes));
            s.push_str("# HELP robigus_gpu_vram_total_bytes Total GPU VRAM in bytes.\n");
            s.push_str("# TYPE robigus_gpu_vram_total_bytes gauge\n");
            s.push_str(&format!("robigus_gpu_vram_total_bytes {}\n", g.vram_total_bytes));
            s.push_str("# HELP robigus_gpu_gtt_used_bytes GPU GTT currently used in bytes.\n");
            s.push_str("# TYPE robigus_gpu_gtt_used_bytes gauge\n");
            s.push_str(&format!("robigus_gpu_gtt_used_bytes {}\n", g.gtt_used_bytes));
            s.push_str("# HELP robigus_gpu_power_watts GPU board power draw in watts.\n");
            s.push_str("# TYPE robigus_gpu_power_watts gauge\n");
            s.push_str(&format!("robigus_gpu_power_watts {:.3}\n", g.power_watts));
            s.push_str("# HELP robigus_gpu_temp_celsius GPU temperature in Celsius.\n");
            s.push_str("# TYPE robigus_gpu_temp_celsius gauge\n");
            s.push_str(&format!("robigus_gpu_temp_celsius {:.2}\n", g.temp_celsius));
            s.push_str("# HELP robigus_gpu_busy_percent GPU busy utilization percentage.\n");
            s.push_str("# TYPE robigus_gpu_busy_percent gauge\n");
            s.push_str(&format!("robigus_gpu_busy_percent {}\n", g.gpu_busy_percent));
        }
        s.push_str("# HELP robigus_tokens_generated_total Total tokens generated.\n");
        s.push_str("# TYPE robigus_tokens_generated_total counter\n");
        s.push_str(&format!("robigus_tokens_generated_total {}\n", snap.tokens_generated_total));

        s.push_str("# HELP robigus_kv_radix_hits_total Total prompt tokens served from the KV radix prefix cache.\n");
        s.push_str("# TYPE robigus_kv_radix_hits_total counter\n");
        s.push_str(&format!("robigus_kv_radix_hits_total {}\n", snap.kv_radix_hits_total));

        s.push_str("# HELP robigus_prompt_tokens_total Total prompt tokens evaluated.\n");
        s.push_str("# TYPE robigus_prompt_tokens_total counter\n");
        s.push_str(&format!("robigus_prompt_tokens_total {}\n", snap.prompt_tokens_total));

        s.push_str("# HELP robigus_requests_total Total inference API requests received.\n");
        s.push_str("# TYPE robigus_requests_total counter\n");
        s.push_str(&format!("robigus_requests_total {}\n", snap.requests_total));

        s.push_str("# HELP robigus_http_requests_total Total HTTP requests by normalized route and status class.\n");
        s.push_str("# TYPE robigus_http_requests_total counter\n");
        {
            let map = self.requests_by_route_status.lock().unwrap_or_else(|e| e.into_inner());
            for ((route, status_class), count) in map.iter() {
                s.push_str(&format!(
                    "robigus_http_requests_total{{route=\"{route}\",status_class=\"{status_class}\"}} {count}\n"
                ));
            }
        }

        self.http_duration.write_prometheus(
            &mut s,
            "robigus_http_request_duration_seconds",
            "HTTP request latency in seconds (response headers ready for SSE streams).",
        );
        self.ttft_duration.write_prometheus(
            &mut s,
            "robigus_ttft_seconds",
            "Model time-to-first-token (prompt evaluation) in seconds.",
        );
        s
    }
}

/// Maps dynamic request paths onto bounded low-cardinality route labels for metrics and structured logs.
pub(crate) fn normalize_route(path: &str) -> &'static str {
    match path {
        "/" => "/",
        "/ui" => "/ui",
        "/health" => "/health",
        "/metrics" => "/metrics",
        "/v1/models" => "/v1/models",
        "/v1/chat/completions" => "/v1/chat/completions",
        "/v1/completions" => "/v1/completions",
        "/v1/embeddings" => "/v1/embeddings",
        "/v1/systemone" => "/v1/systemone",
        "/v1/audio/transcriptions" => "/v1/audio/transcriptions",
        "/v1/messages" => "/v1/messages",
        "/v1/messages/count_tokens" => "/v1/messages/count_tokens",
        "/props" => "/props",
        "/tokenize" => "/tokenize",
        "/apply-template" => "/apply-template",
        "/v1/robigus/status" => "/v1/robigus/status",
        "/v1/robigus/events" => "/v1/robigus/events",
        "/v1/robigus/settings" => "/v1/robigus/settings",
        "/v1/robigus/chats" => "/v1/robigus/chats",
        "/v1/robigus/documents/estimate" => "/v1/robigus/documents/estimate",
        "/v1/robigus/attachments" => "/v1/robigus/attachments",
        "/v1/robigus/hf/search" => "/v1/robigus/hf/search",
        "/v1/robigus/hf/files" => "/v1/robigus/hf/files",
        "/v1/robigus/hf/download" => "/v1/robigus/hf/download",
        "/v1/robigus/hf/downloads" => "/v1/robigus/hf/downloads",
        "/v1/robigus/hf/downloads/clear" => "/v1/robigus/hf/downloads/clear",
        p if p.starts_with("/v1/robigus/chats/") => "/v1/robigus/chats/:id",
        p if p.starts_with("/v1/robigus/attachments/") => "/v1/robigus/attachments/:id",
        p if p.starts_with("/v1/robigus/models/") && p.ends_with("/load") => "/v1/robigus/models/:id/load",
        p if p.starts_with("/v1/robigus/models/") && p.ends_with("/sleep") => "/v1/robigus/models/:id/sleep",
        p if p.starts_with("/v1/robigus/models/") => "/v1/robigus/models/:id",
        p if p.starts_with("/v1/robigus/hf/downloads/") && p.ends_with("/cancel") => "/v1/robigus/hf/downloads/:id/cancel",
        p if p.starts_with("/v1/robigus/hf/downloads/") && p.ends_with("/resume") => "/v1/robigus/hf/downloads/:id/resume",
        _ => "other",
    }
}

fn valid_request_id(s: &str) -> bool {
    !s.is_empty() && s.len() <= 128 && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

/// Attaches a correlation `x-request-id` (reusing a valid client one or minting a UUID v4),
/// instruments the request with a structured `tracing` span, logs completion, and updates metrics.
pub(crate) async fn observability_middleware(State(st): State<Arc<AppState>>, req: AxRequest, next: Next) -> Response {
    let t0 = Instant::now();
    let method = req.method().clone();
    let route = normalize_route(req.uri().path());
    let req_id = req
        .headers()
        .get(&X_REQUEST_ID)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| valid_request_id(s))
        .map(str::to_string)
        .unwrap_or_else(|| Uuid::new_v4().simple().to_string());

    let span = tracing::info_span!(
        "http",
        request_id = %req_id,
        method = %method,
        route = %route
    );
    let mut resp = next.run(req).instrument(span.clone()).await;
    let status = resp.status().as_u16();
    let elapsed = t0.elapsed();
    st.http_metrics.observe_http(route, status, elapsed.as_secs_f64());

    if let Ok(val) = HeaderValue::from_str(&req_id) {
        resp.headers_mut().insert(X_REQUEST_ID.clone(), val);
    }

    let elapsed_ms = elapsed.as_millis() as u64;
    let _enter = span.enter();
    if status >= 500 {
        tracing::error!(status, elapsed_ms, "http request failed");
    } else if status >= 400 {
        tracing::warn!(status, elapsed_ms, "http request rejected");
    } else if matches!(route, "/health" | "/metrics") {
        tracing::debug!(status, elapsed_ms, "http request completed");
    } else {
        tracing::info!(status, elapsed_ms, "http request completed");
    }
    resp
}

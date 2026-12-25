//! Loopback / remote Host & Origin checks, API-key & admin-key authentication,
//! and lightweight per-IP in-memory rate limiting.
use crate::*;
use axum::extract::{ConnectInfo, Request as AxRequest, State};
use axum::http::{header, Method, StatusCode};
use axum::middleware::Next;
use axum::response::Response;
use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// `host[:port]` naming the loopback interface, and nothing else (no userinfo, path or junk).
pub(crate) fn is_loopback_host(host: &str) -> bool {
    let h = host.trim();
    let port_ok = |p: &str| {
        p.is_empty()
            || p.strip_prefix(':')
                .is_some_and(|d| !d.is_empty() && d.len() <= 5 && d.bytes().all(|b| b.is_ascii_digit()))
    };
    if let Some(rest) = h.strip_prefix('[') {
        return rest.strip_prefix("::1]").is_some_and(port_ok);
    }
    let (bare, port) = h.find(':').map_or((h, ""), |i| (&h[..i], &h[i..]));
    matches!(bare.to_ascii_lowercase().as_str(), "localhost" | "127.0.0.1") && port_ok(port)
}

pub(crate) fn is_loopback_origin(origin: &str) -> bool {
    let s = origin.trim();
    let rest = s.strip_prefix("http://").or_else(|| s.strip_prefix("https://")).unwrap_or("");
    if rest.is_empty() {
        return false;
    }
    let host_port = rest.split('/').next().unwrap_or("");
    is_loopback_host(host_port)
}

/// Port of a `host[:port]` (or `[::1][:port]`), with `default` when none is written.
fn port_of(host_port: &str, default: u16) -> Option<u16> {
    let after_host = match host_port.strip_prefix('[') {
        Some(r) => r.split_once(']').map(|x| x.1)?,
        None => host_port.find(':').map_or("", |i| &host_port[i..]),
    };
    match after_host.strip_prefix(':') {
        Some(p) => p.parse().ok(),
        None if after_host.is_empty() => Some(default),
        None => None,
    }
}

/// Bare hostname (without port or surrounding IPv6 brackets), lowercased.
fn host_of(host_port: &str) -> Option<String> {
    let s = host_port.trim();
    if let Some(rest) = s.strip_prefix('[') {
        let (addr, _) = rest.split_once(']')?;
        return (!addr.is_empty()).then(|| addr.to_ascii_lowercase());
    }
    let bare = s.split(':').next().unwrap_or("");
    (!bare.is_empty()).then(|| bare.to_ascii_lowercase())
}

/// A browser origin may only reach the server from a page the server itself serves: loopback and the same port as
/// the request's Host. A page on another local port (any dev server, any local app) could otherwise send simple
/// cross-origin POSTs, which need no preflight, to the model load / sleep endpoints.
pub(crate) fn origin_matches_host(origin: &str, host: &str) -> bool {
    let s = origin.trim();
    let (rest, default) = match (s.strip_prefix("http://"), s.strip_prefix("https://")) {
        (Some(r), _) => (r, 80),
        (_, Some(r)) => (r, 443),
        _ => return false,
    };
    let origin_hp = rest.split('/').next().unwrap_or("");
    is_loopback_origin(s) && port_of(origin_hp, default).is_some() && port_of(origin_hp, default) == port_of(host.trim(), 80)
}

/// Same-host + same-port Origin check for remote/LAN mode (prevents cross-site browser CSRF against LAN IPs
/// while allowing `/ui` served on that same LAN host/port).
pub(crate) fn origin_matches_remote_host(origin: &str, host: &str) -> bool {
    let s = origin.trim();
    let (rest, default) = match (s.strip_prefix("http://"), s.strip_prefix("https://")) {
        (Some(r), _) => (r, 80),
        (_, Some(r)) => (r, 443),
        _ => return false,
    };
    let origin_hp = rest.split('/').next().unwrap_or("");
    let host_hp = host.trim();
    let (Some(oh), Some(hh)) = (host_of(origin_hp), host_of(host_hp)) else {
        return false;
    };
    let same_host = oh == hh || (is_loopback_host(origin_hp) && is_loopback_host(host_hp));
    same_host && port_of(origin_hp, default).is_some() && port_of(origin_hp, default) == port_of(host_hp, default)
}

pub(crate) fn ct_eq(a: &str, b: &str) -> bool {
    let (ab, bb) = (a.as_bytes(), b.as_bytes());
    if ab.len() != bb.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in ab.iter().zip(bb.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Routes that mutate server state, disk models, or outbound Hugging Face downloads.
/// When `admin_api_key` is configured, these routes require the admin key specifically.
pub(crate) fn is_admin_route(method: &Method, path: &str) -> bool {
    if method == Method::DELETE && path.starts_with("/v1/robigus/models/") {
        return true;
    }
    if method == Method::POST {
        return path == "/v1/robigus/settings"
            || path == "/v1/robigus/hf/download"
            || path == "/v1/robigus/hf/downloads/clear"
            || (path.starts_with("/v1/robigus/models/") && (path.ends_with("/load") || path.ends_with("/sleep")))
            || (path.starts_with("/v1/robigus/hf/downloads/") && (path.ends_with("/cancel") || path.ends_with("/resume")));
    }
    false
}

/// Costly or storage-writing non-inference endpoints guarded by per-IP rate limiting.
pub(crate) fn is_rate_limited_route(method: &Method, path: &str) -> bool {
    (method == Method::PUT && path == "/v1/robigus/attachments")
        || (method == Method::POST && matches!(path, "/v1/robigus/hf/download" | "/v1/robigus/documents/estimate"))
        || (method == Method::GET && matches!(path, "/v1/robigus/hf/search" | "/v1/robigus/hf/files"))
}

const RATE_WINDOW: Duration = Duration::from_secs(60);
const MAX_TRACKED_IPS: usize = 4096;
/// Max failed auth attempts (401) per IP per minute before temporarily blocking with 429.
const AUTH_FAIL_LIMIT_PER_MIN: u32 = 20;

struct Bucket {
    window_start: Instant,
    count: u32,
}

/// Lightweight fixed-window per-IP rate limiter with bounded memory (no external dependencies).
pub struct RateLimiter {
    costly_rpm: u32,
    costly: Mutex<HashMap<IpAddr, Bucket>>,
    auth_failures: Mutex<HashMap<IpAddr, Bucket>>,
}

impl RateLimiter {
    pub fn new(costly_rpm: u32) -> Self {
        Self {
            costly_rpm,
            costly: Mutex::new(HashMap::new()),
            auth_failures: Mutex::new(HashMap::new()),
        }
    }

    fn enabled(&self) -> bool {
        self.costly_rpm > 0
    }

    fn prune_if_needed(map: &mut HashMap<IpAddr, Bucket>, now: Instant) {
        if map.len() >= MAX_TRACKED_IPS {
            map.retain(|_, b| now.duration_since(b.window_start) < RATE_WINDOW);
            if map.len() >= MAX_TRACKED_IPS {
                map.clear();
            }
        }
    }

    /// Returns `Err(retry_after_secs)` if this IP exceeded the costly-endpoint budget.
    pub fn check_costly(&self, ip: IpAddr) -> Result<(), u64> {
        if !self.enabled() {
            return Ok(());
        }
        let now = Instant::now();
        let mut map = self.costly.lock().unwrap_or_else(|e| e.into_inner());
        Self::prune_if_needed(&mut map, now);
        let entry = map.entry(ip).or_insert(Bucket {
            window_start: now,
            count: 0,
        });
        let elapsed = now.duration_since(entry.window_start);
        if elapsed >= RATE_WINDOW {
            entry.window_start = now;
            entry.count = 1;
            return Ok(());
        }
        if entry.count >= self.costly_rpm {
            let retry = RATE_WINDOW.saturating_sub(elapsed).as_secs().max(1);
            return Err(retry);
        }
        entry.count += 1;
        Ok(())
    }

    /// Returns `Err(retry_after_secs)` if this IP is temporarily throttled for repeated auth failures.
    pub fn check_auth_blocked(&self, ip: IpAddr) -> Result<(), u64> {
        if !self.enabled() {
            return Ok(());
        }
        let now = Instant::now();
        let map = self.auth_failures.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = map.get(&ip) {
            let elapsed = now.duration_since(entry.window_start);
            if elapsed < RATE_WINDOW && entry.count >= AUTH_FAIL_LIMIT_PER_MIN {
                let retry = RATE_WINDOW.saturating_sub(elapsed).as_secs().max(1);
                return Err(retry);
            }
        }
        Ok(())
    }

    /// Records a failed authentication attempt (401) for `ip`.
    pub fn record_auth_failure(&self, ip: IpAddr) {
        if !self.enabled() {
            return;
        }
        let now = Instant::now();
        let mut map = self.auth_failures.lock().unwrap_or_else(|e| e.into_inner());
        Self::prune_if_needed(&mut map, now);
        let entry = map.entry(ip).or_insert(Bucket {
            window_start: now,
            count: 0,
        });
        if now.duration_since(entry.window_start) >= RATE_WINDOW {
            entry.window_start = now;
            entry.count = 1;
        } else {
            entry.count = entry.count.saturating_add(1);
        }
    }
}

fn rate_limited_response(retry_after: u64, msg: &str) -> Response {
    let mut resp = oai_error(StatusCode::TOO_MANY_REQUESTS, msg);
    if let Ok(v) = header::HeaderValue::from_str(&retry_after.to_string()) {
        resp.headers_mut().insert(header::RETRY_AFTER, v);
    }
    resp
}

fn client_ip(req: &AxRequest) -> IpAddr {
    req.extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ci| ci.0.ip())
        .unwrap_or(IpAddr::V4(Ipv4Addr::LOCALHOST))
}

fn extract_auth_tokens(req: &AxRequest) -> (Option<&str>, Option<&str>, Option<&str>) {
    let bearer = req.headers().get("authorization").and_then(|v| v.to_str().ok()).and_then(|v| {
        let (scheme, token) = v.split_once(' ')?;
        scheme.eq_ignore_ascii_case("bearer").then_some(token)
    });
    let x_api = req.headers().get("x-api-key").and_then(|v| v.to_str().ok());
    let x_admin = req.headers().get("x-admin-key").and_then(|v| v.to_str().ok());
    (bearer, x_api, x_admin)
}

pub(crate) async fn security_middleware(State(st): State<Arc<AppState>>, req: AxRequest, next: Next) -> Response {
    let ip = client_ip(&req);
    let method = req.method().clone();
    let path = req.uri().path().to_string();

    if !st.cfg.allow_remote_host {
        // Missing or non-UTF-8 Host header fails closed against DNS-rebinding / HTTP/1.0 bypasses.
        let host_ok = req
            .headers()
            .get("host")
            .and_then(|h| h.to_str().ok())
            .is_some_and(is_loopback_host);
        if !host_ok {
            return oai_error(StatusCode::FORBIDDEN, "invalid Host header");
        }
        if let Some(origin) = req.headers().get("origin") {
            let host = req.headers().get("host").and_then(|h| h.to_str().ok()).unwrap_or("");
            if !origin.to_str().is_ok_and(|o| origin_matches_host(o, host)) {
                return oai_error(StatusCode::FORBIDDEN, "cross-origin request blocked");
            }
        }
    } else if let Some(origin) = req.headers().get("origin") {
        // In remote/LAN mode, still reject cross-origin browser requests whose Origin does not match Host.
        let host = req.headers().get("host").and_then(|h| h.to_str().ok()).unwrap_or("");
        if !origin.to_str().is_ok_and(|o| origin_matches_remote_host(o, host)) {
            return oai_error(StatusCode::FORBIDDEN, "cross-origin request blocked");
        }
    }

    let public_route = matches!(path.as_str(), "/" | "/ui" | "/health");
    let has_any_key = st.cfg.api_key.is_some() || st.cfg.admin_api_key.is_some();
    if has_any_key && !public_route {
        if let Err(retry_after) = st.rate_limiter.check_auth_blocked(ip) {
            return rate_limited_response(retry_after, "too many authentication failures; retry later");
        }
        let (bearer, x_api, x_admin) = extract_auth_tokens(&req);
        let matches_key = |expected: &str| {
            bearer.is_some_and(|k| ct_eq(k, expected))
                || x_api.is_some_and(|k| ct_eq(k, expected))
                || x_admin.is_some_and(|k| ct_eq(k, expected))
        };
        let is_admin_caller = st.cfg.admin_api_key.as_deref().is_some_and(matches_key);
        let is_regular_caller = st.cfg.api_key.as_deref().is_some_and(matches_key);

        if is_admin_route(&method, &path) {
            if let Some(ref _admin_key) = st.cfg.admin_api_key {
                if !is_admin_caller {
                    if is_regular_caller {
                        return oai_error(StatusCode::FORBIDDEN, "admin API key required for this endpoint");
                    }
                    st.rate_limiter.record_auth_failure(ip);
                    return oai_error(StatusCode::UNAUTHORIZED, "unauthorized");
                }
            } else if st.cfg.api_key.is_some() && !is_regular_caller {
                st.rate_limiter.record_auth_failure(ip);
                return oai_error(StatusCode::UNAUTHORIZED, "unauthorized");
            }
        } else if st.cfg.api_key.is_some() && !is_regular_caller && !is_admin_caller {
            st.rate_limiter.record_auth_failure(ip);
            return oai_error(StatusCode::UNAUTHORIZED, "unauthorized");
        }
    }

    if is_rate_limited_route(&method, &path) {
        if let Err(retry_after) = st.rate_limiter.check_costly(ip) {
            return rate_limited_response(retry_after, "rate limit exceeded; retry later");
        }
    }

    next.run(req).await
}

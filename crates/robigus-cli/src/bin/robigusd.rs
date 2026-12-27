use axum::extract::ConnectInfo;
use axum::Router;
use clap::Parser;
use hyper_util::rt::{TokioExecutor, TokioIo, TokioTimer};
use hyper_util::server::conn::auto::Builder as ConnBuilder;
use robigus_engine::BackendKind;
use robigus_server::{build_router, AppState, ServerConfig};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::net::TcpListener;
use tower::ServiceExt;

/// Default maximum size of `--log-file` before rotating to `<log-file>.1` (20 MiB).
const DEFAULT_LOG_MAX_BYTES: u64 = 20 * 1024 * 1024;
/// Bound on reading HTTP/1.1 request headers (Slowloris protection).
const HTTP1_HEADER_READ_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Parser)]
#[command(name = "robigusd", version, about = "Robigus ground-up LLM server daemon")]
struct Args {
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8090)]
    port: u16,
    #[arg(long)]
    compat_port: Option<u16>,
    #[arg(long, env = "ROBIGUS_MODELS_DIR")]
    models_dir: Option<PathBuf>,
    #[arg(long)]
    extra_models_dir: Option<PathBuf>,
    #[arg(long)]
    presets: Option<PathBuf>,
    #[arg(long, default_value_t = 120)]
    sleep_idle_seconds: u64,
    #[arg(long)]
    /// Context window per request (default: 131072 for Qwen4, 16384 for other models, at most the trained context);
    /// clamped per model to the VRAM actually free at load time
    max_ctx: Option<usize>,
    #[arg(long, env = "ROBIGUS_KV_PAGES")]
    /// Number of 16-token KV pages; default is twice the requested context
    kv_pages: Option<usize>,
    #[arg(long, default_value = "vk")]
    backend: String,
    /// Select GPU by 0-based index (from `robigus hw`) or case-insensitive name substring (e.g. `1` or `RTX 5060`)
    #[arg(long, env = "ROBIGUS_GPU")]
    gpu: Option<String>,
    #[arg(long, env = "ROBIGUS_API_KEY", hide_env_values = true)]
    api_key: Option<String>,
    /// Separate API key required for admin/destructive routes (model delete/load/sleep, settings, HF downloads)
    #[arg(long, env = "ROBIGUS_ADMIN_API_KEY", hide_env_values = true)]
    admin_api_key: Option<String>,
    /// Explicitly allow binding to a non-loopback address without `--api-key` (unsafe on untrusted networks)
    #[arg(long, env = "ROBIGUS_ALLOW_UNAUTHENTICATED", default_value_t = false)]
    allow_unauthenticated: bool,
    /// Per-IP requests-per-minute limit on costly non-inference endpoints (`0` disables rate limiting)
    #[arg(long, env = "ROBIGUS_RATE_LIMIT_RPM", default_value_t = 120)]
    rate_limit_rpm: u32,
    /// Timeout in seconds for fast non-streaming metadata/admin routes (`0` disables)
    #[arg(long, env = "ROBIGUS_ROUTE_TIMEOUT_SECONDS", default_value_t = 30)]
    route_timeout_seconds: u64,
    /// Max seconds a request may wait in the batch queue before starting (`0` disables)
    #[arg(long, env = "ROBIGUS_QUEUE_TIMEOUT_SECONDS", default_value_t = 300)]
    queue_timeout_seconds: u64,
    /// Serve vision models (Qwen3-VL, Qwen3.5, Qwen4, LFM3-VL, Gemma 3, Gemma 4, Muse Glimmer: decoder + vision mmproj) with the native engine and image input; `false` keeps them on the llama-server bridge
    #[arg(long, env = "ROBIGUS_NATIVE_VISION", default_value_t = true, action = clap::ArgAction::Set)]
    native_vision: bool,
    /// Most decoder tokens one image may take (larger images are scaled down)
    #[arg(long, env = "ROBIGUS_VISION_MAX_TOKENS", default_value_t = 2048)]
    vision_max_tokens: usize,
    /// Also write the log to this file (appended, rotated at `--log-max-bytes`)
    #[arg(long, env = "ROBIGUS_LOG_FILE")]
    log_file: Option<PathBuf>,
    /// Emit structured JSON logs instead of plain text
    #[arg(long, env = "ROBIGUS_LOG_JSON", default_value_t = false)]
    log_json: bool,
    /// Max bytes for `--log-file` before rotating to `<file>.1` (`0` disables rotation)
    #[arg(long, env = "ROBIGUS_LOG_MAX_BYTES", default_value_t = DEFAULT_LOG_MAX_BYTES)]
    log_max_bytes: u64,
}

struct RotatingFileInner {
    path: PathBuf,
    max_bytes: u64,
    written: u64,
    file: std::fs::File,
}

impl RotatingFileInner {
    fn open(path: PathBuf, max_bytes: u64) -> std::io::Result<Self> {
        let file = std::fs::OpenOptions::new().create(true).append(true).open(&path)?;
        let written = file.metadata().map(|m| m.len()).unwrap_or(0);
        Ok(Self {
            path,
            max_bytes,
            written,
            file,
        })
    }

    fn rotate_if_needed(&mut self, incoming: usize) {
        if self.max_bytes == 0 || self.written.saturating_add(incoming as u64) <= self.max_bytes {
            return;
        }
        let mut backup = self.path.as_os_str().to_owned();
        backup.push(".1");
        let backup_path = PathBuf::from(backup);
        let _ = std::io::Write::flush(&mut self.file);
        // Close handle before rename on Windows by replacing with a freshly opened handle after rename.
        // On Windows renaming an open file fails unless closed first, so fall back to truncating if rename fails.
        let _ = std::fs::remove_file(&backup_path);
        if std::fs::rename(&self.path, &backup_path).is_ok() {
            if let Ok(fresh) = std::fs::OpenOptions::new().create(true).write(true).truncate(true).open(&self.path) {
                self.file = fresh;
                self.written = 0;
                return;
            }
        }
        // Fallback when rename cannot replace an open file (Windows): copy to .1 and truncate in place.
        let _ = std::fs::copy(&self.path, &backup_path);
        if let Ok(fresh) = std::fs::OpenOptions::new().create(true).write(true).truncate(true).open(&self.path) {
            self.file = fresh;
            self.written = 0;
        }
    }
}

/// The log file of `--log-file`, next to the console: a tracing writer that locks and rotates the file.
#[derive(Clone)]
struct LogFile(Arc<Mutex<RotatingFileInner>>);

impl std::io::Write for LogFile {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let mut inner = self.0.lock().unwrap_or_else(|e| e.into_inner());
        inner.rotate_if_needed(buf.len());
        let n = inner.file.write(buf)?;
        inner.written = inner.written.saturating_add(n as u64);
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).file.flush()
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for LogFile {
    type Writer = LogFile;
    fn make_writer(&'a self) -> LogFile {
        self.clone()
    }
}

/// Logs go to the console and, when `log_file` opens, to that file too. The file's path when it is written.
fn init_logging(log_file: Option<PathBuf>, log_json: bool, log_max_bytes: u64) -> Option<PathBuf> {
    use std::io::IsTerminal;
    use tracing_subscriber::fmt::writer::MakeWriterExt;
    let ansi = !log_json && std::io::stdout().is_terminal();
    let filter = tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into());
    let file = log_file.and_then(|path| match RotatingFileInner::open(path.clone(), log_max_bytes) {
        Ok(inner) => Some((path, LogFile(Arc::new(Mutex::new(inner))))),
        Err(e) => {
            eprintln!("robigusd: log file {}: {e}", path.display());
            None
        }
    });
    match (file, log_json) {
        (Some((path, file)), true) => {
            tracing_subscriber::fmt()
                .json()
                .with_current_span(true)
                .with_env_filter(filter)
                .with_writer(std::io::stdout.and(file))
                .init();
            Some(path)
        }
        (None, true) => {
            tracing_subscriber::fmt()
                .json()
                .with_current_span(true)
                .with_env_filter(filter)
                .init();
            None
        }
        (Some((path, file)), false) => {
            tracing_subscriber::fmt()
                .with_ansi(ansi)
                .with_env_filter(filter)
                .with_writer(std::io::stdout.and(file))
                .init();
            Some(path)
        }
        (None, false) => {
            tracing_subscriber::fmt().with_ansi(ansi).with_env_filter(filter).init();
            None
        }
    }
}

/// Serves an Axum `Router` with HTTP/1.1 header read timeout (Slowloris protection),
/// `ConnectInfo<SocketAddr>` injection for per-IP rate limiting, and graceful shutdown.
async fn serve_router(listener: TcpListener, router: Router, mut stop: tokio::sync::watch::Receiver<bool>) {
    let mut builder = ConnBuilder::new(TokioExecutor::new());
    // The timer must ride the http1() builder itself: without it, `header_read_timeout` panics on every
    // connection ("header_read_timeout set, but no timer set") and clients see the connection reset.
    builder
        .http1()
        .timer(TokioTimer::new())
        .header_read_timeout(HTTP1_HEADER_READ_TIMEOUT);

    loop {
        let accepted = tokio::select! {
            _ = async { let _ = stop.wait_for(|v| *v).await; } => break,
            res = listener.accept() => res,
        };
        let (stream, peer) = match accepted {
            Ok(pair) => pair,
            Err(e) => {
                tracing::warn!(error = %e, "accept error");
                tokio::time::sleep(Duration::from_millis(50)).await;
                continue;
            }
        };
        let _ = stream.set_nodelay(true);
        let svc_router = router.clone();
        let conn_builder = builder.clone();
        let mut conn_stop = stop.clone();
        tokio::spawn(async move {
            let io = TokioIo::new(stream);
            let hyper_svc = hyper::service::service_fn(move |mut req: hyper::Request<hyper::body::Incoming>| {
                req.extensions_mut().insert(ConnectInfo(peer));
                svc_router.clone().oneshot(req)
            });
            let conn = conn_builder.serve_connection_with_upgrades(io, hyper_svc);
            tokio::pin!(conn);
            let stop_fut = async {
                let _ = conn_stop.wait_for(|v| *v).await;
            };
            tokio::select! {
                res = conn.as_mut() => {
                    if let Err(e) = res {
                        tracing::debug!(%peer, error = %e, "http connection closed");
                    }
                }
                _ = stop_fut => {
                    conn.as_mut().graceful_shutdown();
                    let _ = tokio::time::timeout(Duration::from_secs(4), conn).await;
                }
            }
        });
    }
}

fn main() -> anyhow::Result<()> {
    // Windows has no $HOME; the rest of the workspace derives config/cache paths from it. Set it before
    // the runtime spawns worker threads: mutating the environment afterwards races with their reads.
    #[cfg(windows)]
    if std::env::var_os("HOME").is_none() {
        if let Some(p) = std::env::var_os("USERPROFILE") {
            std::env::set_var("HOME", p);
        }
    }
    let args = Args::parse();
    if let Some(gpu) = args.gpu.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        std::env::set_var("ROBIGUS_GPU", gpu);
    }
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?
        .block_on(async_main(args))
}

async fn async_main(args: Args) -> anyhow::Result<()> {
    let log_file = init_logging(args.log_file, args.log_json, args.log_max_bytes);
    if let Some(path) = &log_file {
        tracing::info!(log = %path.display(), max_bytes = args.log_max_bytes, "robigusd also writes its log to a file");
    }
    let backend = match args.backend.as_str() {
        "cpu" => BackendKind::CpuAvx2,
        "hip" => BackendKind::Hip,
        "vk" | "vulkan" => BackendKind::Vulkan,
        other => anyhow::bail!("unknown backend {other:?} (expected vk, hip or cpu)"),
    };
    // Judge the *resolved* address: `localhost` and numeric spellings of loopback all count as local.
    let bound_non_loopback = !resolve_addr(&args.host, args.port)?.ip().is_loopback();
    let allow_remote_host = bound_non_loopback || std::env::var("ROBIGUS_ALLOW_REMOTE_HOST").ok().as_deref() == Some("1");
    let models_dir = args.models_dir.unwrap_or_else(|| {
        std::env::var("HOME")
            .map(|h| PathBuf::from(h).join("models"))
            .unwrap_or_else(|_| PathBuf::from("./models"))
    });
    let presets_path = args.presets.unwrap_or_else(|| models_dir.join("models-preset.ini"));
    let mut models_dirs = vec![models_dir];
    if let Some(extra) = args.extra_models_dir {
        models_dirs.push(extra);
    }
    let cfg = ServerConfig {
        models_dirs,
        presets_path,
        sleep_idle_seconds: args.sleep_idle_seconds,
        backend,
        max_ctx: args.max_ctx,
        kv_pages: args.kv_pages.filter(|&v| v > 0),
        api_key: args.api_key.filter(|s| !s.is_empty()),
        admin_api_key: args.admin_api_key.filter(|s| !s.is_empty()),
        allow_remote_host,
        allow_unauthenticated: args.allow_unauthenticated,
        rate_limit_rpm: args.rate_limit_rpm,
        route_timeout_seconds: args.route_timeout_seconds,
        queue_timeout_seconds: args.queue_timeout_seconds,
        native_vision: args.native_vision,
        vision_max_tokens: args.vision_max_tokens.max(8),
    };
    if bound_non_loopback && cfg.api_key.is_none() && !cfg.allow_unauthenticated {
        anyhow::bail!(
            "refusing to bind to non-loopback address '{}' without --api-key (or ROBIGUS_API_KEY); \
             pass --api-key KEY (and optionally --admin-api-key ADMIN_KEY for model/settings admin isolation), \
             or pass --allow-unauthenticated to explicitly opt in",
            args.host
        );
    }
    if cfg.allow_remote_host && cfg.api_key.is_none() {
        tracing::warn!(host = %args.host, "robigusd running with remote host access and no --api-key; every endpoint is unauthenticated");
    } else if cfg.allow_remote_host && cfg.admin_api_key.is_none() {
        tracing::info!(
            "tip: set --admin-api-key (ROBIGUS_ADMIN_API_KEY) to separate destructive admin routes from the regular inference API key"
        );
    }
    let state = AppState::new(cfg);
    state.spawn_watchdog();
    tracing::info!(
        models = state.catalog().len(),
        sleep_idle_seconds = args.sleep_idle_seconds,
        "robigusd catalog ready"
    );

    let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
    if let Some(cp) = args.compat_port {
        let addr = resolve_addr(&args.host, cp)?;
        let router = build_router(state.clone());
        let compat_stop_rx = stop_rx.clone();
        tokio::spawn(async move {
            match TcpListener::bind(addr).await {
                Ok(listener) => {
                    tracing::info!(%addr, "robigusd compat listener online");
                    serve_router(listener, router, compat_stop_rx).await;
                }
                Err(e) => {
                    tracing::warn!(%addr, error = %e, "robigusd compat listener failed to bind; continuing on primary port");
                }
            }
        });
    }

    let addr = resolve_addr(&args.host, args.port)?;
    let listener = TcpListener::bind(addr).await?;
    tracing::info!(%addr, ui = %format!("http://{addr}/ui"), "robigusd listening");
    let primary_stop_rx = stop_rx.clone();
    let mut server = tokio::spawn(serve_router(listener, build_router(state.clone()), primary_stop_rx));
    tokio::select! {
        _ = &mut server => {}
        _ = shutdown_signal() => {
            tracing::info!("robigusd shutting down");
            let _ = stop_tx.send(true);
            // Long-lived streams (the UI's event stream) are drained up to 5 s.
            let _ = tokio::time::timeout(Duration::from_secs(5), &mut server).await;
        }
    }
    if tokio::time::timeout(Duration::from_secs(10), state.shutdown()).await.is_err() {
        tracing::warn!("robigusd shutdown timed out after 10s");
    }
    // ROBIGUS_GPU_PROFILE=1: per-kernel GPU timing of everything the server ran.
    if let Some(report) = robigus_vk::take_gpu_profile_report() {
        eprintln!("{report}");
    }
    Ok(())
}

/// `--host` may be an IPv4 / IPv6 literal (with or without brackets) or a name like `localhost`.
fn resolve_addr(host: &str, port: u16) -> anyhow::Result<SocketAddr> {
    use std::net::ToSocketAddrs;
    let h = host.trim_start_matches('[').trim_end_matches(']');
    let addrs: Vec<SocketAddr> = (h, port).to_socket_addrs()?.collect();
    // Prefer IPv4 (`localhost` -> 127.0.0.1, which every client tries).
    addrs
        .iter()
        .find(|a| a.is_ipv4())
        .or(addrs.first())
        .copied()
        .ok_or_else(|| anyhow::anyhow!("--host {host}: no address"))
}

/// Resolves on SIGINT (Ctrl-C) or SIGTERM.
async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let term = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut s) => {
                s.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {}
        _ = term => {}
    }
}

//! `robigus launch <tool>`: configure a coding agent for robigusd and run it in this terminal.
//!
//! One command instead of three: it checks the tool's binary is installed before touching anything, starts a
//! private robigusd when none answers (it stops again when the tool exits), writes the tool's config exactly like
//! `robigus connect` does, then runs the tool in the foreground with the `--` arguments forwarded verbatim.

use anyhow::{anyhow, bail, Context, Result};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::chat::{self, healthy};
use crate::connect::{self, ConnectOpts, Tool};

pub struct LaunchOpts {
    pub tool: Tool,
    pub model: Option<String>,
    pub addr: String,
    pub api_key: Option<String>,
    pub context: Option<u64>,
    pub global: bool,
    pub models_dir: PathBuf,
    /// Run this instead of looking the tool up on PATH.
    pub binary: Option<PathBuf>,
    /// Everything after `--`, forwarded verbatim.
    pub args: Vec<String>,
}

impl LaunchOpts {
    /// The ChatOpts of a robigusd this command may start (no chat-specific settings).
    fn server_opts(&self) -> chat::ChatOpts {
        chat::ChatOpts {
            addr: self.addr.clone(),
            model: None,
            system: None,
            api_key: self.api_key.clone(),
            models_dir: Some(self.models_dir.clone()),
            max_ctx: None,
            max_tokens: None,
            temperature: None,
        }
    }
}

/// The program name each launchable tool ships under.
fn program(tool: Tool) -> Option<&'static str> {
    match tool {
        Tool::Claude => Some("claude"),
        Tool::Opencode => Some("opencode"),
        Tool::Pi => Some("pi"),
        Tool::Codex | Tool::Openai => None,
    }
}

/// Finds the tool's executable before anything is started or written: `--binary` when given, else its name on
/// PATH (Windows also tries the usual script suffixes, which a bare lookup would miss).
fn resolve_executable(tool: Tool, binary: &Option<PathBuf>) -> Result<PathBuf> {
    let name = match program(tool) {
        Some(n) => n,
        None => bail!(
            "{}",
            match tool {
                Tool::Codex => {
                    "robigusd does not serve the Responses API, so Codex cannot be pointed at it; `robigus connect \
                     codex` prints what works today"
                }
                _ => "`openai` only prints connection variables; run a client yourself",
            }
        ),
    };
    if let Some(b) = binary {
        return b
            .exists()
            .then_some(b.clone())
            .ok_or_else(|| anyhow!("--binary {} does not exist", b.display()));
    }
    let suffixes: &[&str] = if cfg!(windows) { &[".exe", ".cmd", ".bat"] } else { &[""] };
    let paths = std::env::var_os("PATH").unwrap_or_default();
    let dirs = std::env::split_paths(&paths);
    for dir in dirs {
        for sfx in suffixes {
            let p = dir.join(format!("{name}{sfx}"));
            if is_executable(&p) {
                return Ok(p);
            }
        }
    }
    bail!(
        "`{name}` is not on PATH — install it first, or point --binary at it (the config is written only once the \
         tool is found)"
    );
}

fn is_executable(p: &Path) -> bool {
    let Ok(md) = std::fs::metadata(p) else {
        return false;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        return md.is_file() && md.permissions().mode() & 0o111 != 0;
    }
    #[cfg(not(unix))]
    return md.is_file();
}

/// While the tool runs, Ctrl+C is its problem (it quits the tool, not robigus waiting on it).
#[cfg(unix)]
fn ignore_sigint() {
    // SAFETY: SIG_IGN is a valid handler for SIGINT; no state of ours depends on the default disposition.
    unsafe {
        libc::signal(libc::SIGINT, libc::SIG_IGN);
    }
}

#[cfg(not(unix))]
fn ignore_sigint() {}

pub fn run(o: LaunchOpts) -> Result<()> {
    // Fast-fail on the tool before a server is started or a config is touched.
    let exe = resolve_executable(o.tool, &o.binary)?;
    let agent = crate::hf::chat_agent();
    let https = o.addr.starts_with("https://");
    let addr = o
        .addr
        .trim_start_matches("https://")
        .trim_start_matches("http://")
        .trim_end_matches('/')
        .to_string();
    let base = format!("{}://{addr}", if https { "https" } else { "http" });
    let mut server = None;
    if !healthy(&agent, &base) {
        let (host, port) = addr.rsplit_once(':').ok_or_else(|| anyhow!("--addr must be host:port"))?;
        if !matches!(host, "127.0.0.1" | "localhost") {
            bail!("no robigusd answering at {addr}");
        }
        server = Some(chat::start_server(&o.server_opts(), port)?);
        eprintln!("no server at {addr}, starting robigusd for this session…");
        let deadline = Instant::now() + Duration::from_secs(60);
        while !healthy(&agent, &base) {
            if Instant::now() > deadline {
                bail!("robigusd did not come up within 60 s (try running `robigusd --port {port}` to see why)");
            }
            std::thread::sleep(Duration::from_millis(250));
        }
    }
    ignore_sigint();

    let started = Instant::now();
    // The same config writing as `robigus connect` (one-time backup, Robigus entries only).
    connect::run(ConnectOpts {
        tool: o.tool,
        addr: o.addr.clone(),
        model: o.model.clone(),
        api_key: o.api_key.clone(),
        context: o.context,
        global: o.global,
        dry_run: false,
        remove: false,
        models_dir: o.models_dir.clone(),
    })?;

    eprintln!(
        "starting {}{} — Ctrl+C quits it, then robigus cleans up…",
        program(o.tool).unwrap_or_default(),
        if o.args.is_empty() {
            String::new()
        } else {
            format!(" {}", o.args.join(" "))
        }
    );
    let status = std::process::Command::new(&exe)
        .args(&o.args)
        .status()
        .context(format!("running {}", exe.display()))?;
    // The private server, if this call started one, stops here (killed twice is fine: the drop ignores errors).
    if let Some(s) = server.take() {
        drop(s);
    }
    let secs = started.elapsed().as_secs();
    match status.code() {
        Some(0) => println!(
            "{} exited cleanly after {} s; its config keeps pointing at robigusd.",
            program(o.tool).unwrap_or_default(),
            secs
        ),
        Some(c) => println!("{} exited with status {c} after {} s.", program(o.tool).unwrap_or_default(), secs),
        None => println!(
            "{} was terminated by a signal after {} s.",
            program(o.tool).unwrap_or_default(),
            secs
        ),
    }
    Ok(())
}

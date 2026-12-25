//! Shared server state: model catalog, residency (VRAM governor), loaded engines and bridges.
use crate::*;
use robigus_engine::{EngineOptions, NativeEngine, VisionOpts};
use robigus_federation::{hip_probe, HipProbe, LlamaBridgeHandle, ManagedLlamaBridge, MergenBridge, StrataBridge};
use robigus_gguf::catalog::{scan, CatalogEntry};
use robigus_gguf::preset::Presets;
use robigus_sysfs::{
    cpu_info, discover_amd_gpu, host_memory, Admission, CpuInfo, GpuDevice, GpuTelemetry, HostMemory, ModelResidencyState,
    VramBudgetConfig, VramGovernor,
};
use robigus_tok::template::resolve_template;
use serde::Serialize;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Mutex;

pub(crate) struct ActiveNative {
    pub(crate) id: String,
    pub(crate) engine: NativeEngine,
}

pub struct AppState {
    pub cfg: ServerConfig,
    /// The models found in the models directories (replaced by `rescan` after a download).
    catalog: std::sync::RwLock<Arc<Vec<CatalogEntry>>>,
    pub presets: Presets,
    pub gpu: Option<GpuDevice>,
    pub vk_devices: Vec<robigus_engine::GpuDeviceInfo>,
    pub hip: HipProbe,
    pub strata: StrataBridge,
    pub mergen: MergenBridge,
    pub llama_bridge: ManagedLlamaBridge,
    pub(crate) governor: Mutex<VramGovernor>,
    pub(crate) load_lock: Mutex<()>,
    pub(crate) native: Mutex<Option<ActiveNative>>,
    pub(crate) asr: Mutex<Option<(String, robigus_engine::asr::Qwen3AsrEngine)>>,
    /// Loaded Qwen3-VL vision encoder, keyed by the decoder model it belongs to.
    pub(crate) vision: Mutex<Option<(String, Arc<robigus_engine::vision::VisionEncoder>)>>,
    /// Hugging Face downloads started from the web UI.
    pub(crate) downloads: crate::hf::Downloads,
    /// Gemma 4 audio encoder of the model last asked for audio (Vulkan conformer on E2B / E4B, else CPU).
    pub(crate) audio: Mutex<Option<(String, Arc<robigus_engine::audio_gemma::AudioEncoder>)>>,
    /// Recent encoder outputs by image content, so a multi-turn chat does not re-encode the same picture.
    pub(crate) vision_cache: std::sync::Mutex<Vec<(String, Arc<robigus_engine::vision::VisionEmbeds>)>>,
    /// Loaded native model: (id, template family, multi-slot, template opens `<think>` only on
    /// an explicit `enable_thinking: true`).
    pub(crate) active_meta: std::sync::RwLock<Option<(String, robigus_tok::TemplateFamily, bool, bool)>>,
    /// Effective context window of the loaded native model (0 = none), readable without waiting
    /// for the engine lock that the batcher holds during generation.
    /// The loaded model's own Jinja chat template when its family is `TemplateFamily::Jinja`.
    /// Chat template data of every model that was loaded, by model id, kept after the model is unloaded. A request
    /// renders its prompt from the template of the model it asked for, not of whichever model is resident when it
    /// gets to render (another request can swap models in between).
    pub(crate) templates: std::sync::RwLock<HashMap<String, ModelTemplate>>,
    pub(crate) active_max_ctx: AtomicU64,
    pub(crate) batcher: Arc<batch::BatchCoordinator>,
    pub rate_limiter: RateLimiter,
    pub http_metrics: HttpMetrics,
    pub(crate) bridges: Mutex<HashMap<String, LlamaBridgeHandle>>,
    pub(crate) next_bridge_port: AtomicU64,
    pub tokens_generated_total: AtomicU64,
    pub kv_radix_hits_total: AtomicU64,
    pub prompt_tokens_total: AtomicU64,
    pub requests_total: AtomicU64,
    /// Memoized `vision_mmproj` results per model id (probing opens GGUFs; cleared by `rescan`).
    vision_mmproj_cache: std::sync::Mutex<std::collections::HashMap<String, Option<std::path::PathBuf>>>,
    /// Memoized projector types per model id (see `projector_type`).
    projector_cache: std::sync::Mutex<HashMap<String, Option<String>>>,
    /// Memoized "the projector has an audio encoder" per model id (see `modalities`).
    audio_cache: std::sync::Mutex<std::collections::HashMap<String, bool>>,
    telemetry_cache: std::sync::Mutex<Option<(Instant, Option<GpuTelemetry>, HostMemory, CpuInfo, Option<VramStatus>)>>,
    /// Last engine status read while the engine was idle, served while a generation holds it.
    active_status_cache: std::sync::Mutex<Option<ActiveEngineStatus>>,
}

/// What a request needs from a model's chat template: the family, the Jinja template (when the family is Jinja), and
/// whether the template opens a `<think>` block on request.
#[derive(Clone)]
pub(crate) struct ModelTemplate {
    pub(crate) jinja: Option<std::sync::Arc<robigus_tok::template::JinjaTemplate>>,
    pub(crate) opens_think: bool,
    /// The template pins an empty think block: the model never reasons.
    pub(crate) never_thinks: bool,
    pub(crate) tool_dialect: Option<crate::tools::ToolDialect>,
    /// The context length the model was last loaded with (the engine clamps it to the free VRAM).
    pub(crate) max_ctx: usize,
}

pub(crate) fn resolve_for(
    tok: &robigus_tok::Tokenizer,
) -> (
    robigus_tok::TemplateFamily,
    Option<std::sync::Arc<robigus_tok::template::JinjaTemplate>>,
) {
    let text = |id: Option<u32>| id.and_then(|i| tok.token_text(i)).unwrap_or("").to_string();
    resolve_template(tok.chat_template(), &text(tok.bos()), &text(tok.eos()), tok.add_bos())
}

/// The models of the preset sections that name a file, under their section name, then those found in `dirs`.
fn catalog_of(dirs: &[std::path::PathBuf], presets: &Presets) -> Vec<CatalogEntry> {
    let mut out = Vec::new();
    for (id, path) in presets.model_paths() {
        match robigus_gguf::catalog::describe(path) {
            Some(e) => out.push(CatalogEntry {
                id: id.to_string(),
                is_mmproj: false,
                ..e
            }),
            None => tracing::warn!(model = id, path = %path.display(), "preset model not found or not a readable GGUF file"),
        }
    }
    out.extend(scan(dirs));
    out
}

/// Cache key of one image for one model and size limit.
fn image_key(model: &str, max_tokens: usize, bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(model.as_bytes());
    h.update(max_tokens.to_le_bytes());
    h.update(bytes);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// The per-model draft-model choice from the preset keys `draft-model` / `draft-tokens`.
///
/// `value`: `None` (key absent: use the environment), `none` / `off` (no draft), a path to a GGUF
/// (relative paths are tried against the models directories), or the id of a catalog model.
/// A draft that cannot be found, or that is the model itself, is switched off with a log message.
pub(crate) fn resolve_draft_choice(
    value: Option<&str>,
    tokens: Option<&str>,
    target: &CatalogEntry,
    catalog: &[CatalogEntry],
    models_dirs: &[std::path::PathBuf],
) -> robigus_engine::DraftChoice {
    use robigus_engine::DraftChoice;
    let Some(v) = value.map(str::trim) else {
        return DraftChoice::FromEnv;
    };
    if v.is_empty() || v.eq_ignore_ascii_case("none") || v.eq_ignore_ascii_case("off") {
        return DraftChoice::Off;
    }
    let as_path = std::path::PathBuf::from(v);
    let path = if as_path.is_file() {
        Some(as_path)
    } else {
        models_dirs.iter().map(|d| d.join(v)).find(|p| p.is_file()).or_else(|| {
            let q = v.trim_end_matches(".gguf");
            catalog
                .iter()
                .find(|e| !e.is_mmproj && (e.id == q || e.id.eq_ignore_ascii_case(q)))
                .map(|e| e.path.clone())
        })
    };
    match path {
        Some(p) if p == target.path => {
            tracing::warn!(model = %target.id, "draft-model is the model itself: draft disabled");
            DraftChoice::Off
        }
        Some(p) => DraftChoice::Model {
            path: p,
            tokens: tokens.and_then(|t| t.trim().parse::<usize>().ok()),
        },
        None => {
            tracing::warn!(model = %target.id, draft = %v, "draft-model not found: draft disabled");
            DraftChoice::Off
        }
    }
}

pub(crate) fn engine_kind_for(e: &CatalogEntry) -> &'static str {
    if robigus_engine::is_native_arch(&e.arch) {
        "native-vulkan"
    } else {
        "bridge-llama"
    }
}

impl AppState {
    /// The vision projector of a decoder that the native engine serves with image input (`native_vision` on, a
    /// projector of the model's family, see `probe_vision_mmproj`: `qwen3vl_merger` for Qwen3-VL / Qwen4, `gemma4v` /
    /// `gemma4uv` for Gemma 4, `gemma3` for Gemma 3, `muse-glimmer[-1.5]` for Muse Glimmer; not the ASR model).
    pub(crate) fn vision_mmproj(&self, e: &CatalogEntry) -> Option<std::path::PathBuf> {
        if !self.cfg.native_vision
            || !matches!(
                e.arch.as_str(),
                "qwen3vl" | "qwen4exp" | "qwen35" | "lfm3" | "gemma3" | "gemma4" | "muse-glimmer"
            )
            || e.is_mmproj
            || e.id.to_lowercase().contains("asr")
        {
            return None;
        }
        // A preset section says which projector to use, or that there is none.
        if self
            .presets
            .get(&e.id, "no-mmproj")
            .is_some_and(|v| !matches!(v, "0" | "false" | "off"))
        {
            return None;
        }
        if let Some(p) = self.presets.get(&e.id, "mmproj") {
            return Some(std::path::PathBuf::from(p));
        }
        if let Some(hit) = self.vision_mmproj_cache.lock().unwrap_or_else(|p| p.into_inner()).get(&e.id) {
            return hit.clone();
        }
        let found = self.probe_vision_mmproj(e);
        self.vision_mmproj_cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(e.id.clone(), found.clone());
        found
    }

    /// The projector for `e`: one of its family that ends in its embedding width, from the model's own folder, else from
    /// any models folder (e.g. a shared `gemma-mmproj/`), the closest file name first.
    fn probe_vision_mmproj(&self, e: &CatalogEntry) -> Option<std::path::PathBuf> {
        let dir = e.path.parent()?;
        // The projector must end in this model's embedding width (several Qwen-VL projectors can share a folder).
        let width = robigus_gguf::GgufFile::open(&e.path)
            .ok()
            .and_then(|g| g.arch_u64("embedding_length"));
        let catalog = self.catalog();
        let mut cands: Vec<&CatalogEntry> = catalog
            .iter()
            .filter(|m| m.is_mmproj && m.arch == "clip")
            // Most Qwen3.5 models are text-only, and another model's projector can have their width.
            .filter(|m| e.arch != "qwen35" || m.path.parent() == Some(dir))
            .filter(|m| {
                robigus_gguf::GgufFile::open(&m.path).ok().is_some_and(|g| {
                    let ty = g.get_str("clip.vision.projector_type").or_else(|| g.get_str("clip.projector_type"));
                    let family = match e.arch.as_str() {
                        "gemma4" => matches!(ty, Some("gemma4v" | "gemma4uv")),
                        "gemma3" => ty == Some("gemma3"),
                        "muse-glimmer" => matches!(ty, Some("muse-glimmer" | "muse-glimmer-1.5")),
                        "lfm3" => ty == Some("lfm3vl"),
                        _ => ty == Some("qwen3vl_merger"),
                    };
                    family && width.is_none_or(|w| g.get_u64("clip.vision.projection_dim").is_none_or(|d| d == w))
                })
            })
            .collect();
        // Same folder first, then the most file-name words in common with the model, then the validated F16.
        let words = |s: &str| -> Vec<String> {
            s.to_lowercase()
                .split(|c: char| !c.is_ascii_alphanumeric())
                .filter(|w| !w.is_empty() && *w != "mmproj")
                .map(str::to_string)
                .collect()
        };
        let model_words = words(&e.id);
        let common = |m: &CatalogEntry| words(&m.id).iter().filter(|w| model_words.contains(w)).count();
        cands.sort_by_key(|m| {
            (
                m.path.parent() != Some(dir),
                std::cmp::Reverse(common(m)),
                !m.id.to_lowercase().contains("f16"),
            )
        });
        cands.first().map(|m| m.path.clone())
    }

    /// What a chat model accepts: text, plus images when it has a vision projector and audio when that projector
    /// carries an audio encoder (Gemma 4 E2B / E4B / 12B).
    pub(crate) fn modalities(&self, e: &CatalogEntry) -> Vec<&'static str> {
        if e.is_mmproj {
            return Vec::new();
        }
        let mut out = vec!["text"];
        if let Some(mmproj) = self.vision_mmproj(e) {
            out.push("image");
            let cached = self.audio_cache.lock().unwrap_or_else(|p| p.into_inner()).get(&e.id).copied();
            let audio = cached.unwrap_or_else(|| {
                let has = robigus_gguf::GgufFile::open(&mmproj)
                    .ok()
                    .is_some_and(|g| robigus_engine::audio_gemma::GemmaAudioEncoder::kind_of(&g).is_some());
                self.audio_cache.lock().unwrap_or_else(|p| p.into_inner()).insert(e.id.clone(), has);
                has
            });
            if audio {
                out.push("audio");
            }
        }
        out
    }

    pub(crate) fn engine_kind(&self, e: &CatalogEntry) -> &'static str {
        if self.vision_mmproj(e).is_some() {
            "native-vulkan"
        } else {
            engine_kind_for(e)
        }
    }

    async fn ensure_vision(
        &self,
        entry: &CatalogEntry,
        mmproj: &std::path::Path,
    ) -> Result<Arc<robigus_engine::vision::VisionEncoder>, (axum::http::StatusCode, String)> {
        use axum::http::StatusCode;
        let oom = |e: robigus_engine::EngineError| {
            let free = robigus_engine::gpu_vram_figures().map_or_else(|| "unknown".to_string(), |f| format!("{} MiB", f.by_budget() >> 20));
            (
                StatusCode::PAYLOAD_TOO_LARGE,
                format!(
                    "the image encoder of {} could not be set up, no image can be read by this model now ({}; {} of video memory can still be had). \
                     Retry when the card is used less, or load the model with a smaller context",
                    entry.id, e, free
                ),
            )
        };
        {
            let slot = self.vision.lock().await;
            if let Some((id, enc)) = slot.as_ref() {
                if *id == entry.id {
                    return Ok(Arc::clone(enc));
                }
            }
        }
        // Loading the encoder allocates device memory: serialize with model loads and sleeps.
        let _load_guard = self.load_lock.lock().await;
        let mut slot = self.vision.lock().await;
        if let Some((id, enc)) = slot.as_ref() {
            if *id == entry.id {
                return Ok(Arc::clone(enc));
            }
        }
        if let Some(old) = slot.take() {
            // Dropping a GPU encoder tears down a device: keep that off the async workers.
            let _ = tokio::task::spawn_blocking(move || drop(old)).await;
        }
        let path = mmproj.to_path_buf();
        // ROBIGUS_VISION_CPU=1 forces the CPU reference encoder (diagnostic: compare against the Vulkan one).
        let gpu = self.cfg.backend != BackendKind::CpuAvx2 && std::env::var_os("ROBIGUS_VISION_CPU").is_none();
        let want = self.cfg.vision_max_tokens;
        let enc = tokio::task::spawn_blocking(move || robigus_engine::vision::VisionEncoder::load_budgeted(&path, gpu, want))
            .await
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
            .map_err(|e| {
                if e.is_out_of_memory() {
                    oom(e)
                } else {
                    (StatusCode::INTERNAL_SERVER_ERROR, format!("vision encoder load failed: {e}"))
                }
            })?;
        let enc = Arc::new(enc);
        *slot = Some((entry.id.clone(), Arc::clone(&enc)));
        Ok(enc)
    }

    /// The audio encoder in `mmproj` (Gemma 4 E2B / E4B / 12B), None when the projector has none.
    async fn ensure_audio(
        &self,
        entry: &CatalogEntry,
        mmproj: &std::path::Path,
    ) -> Result<Option<Arc<robigus_engine::audio_gemma::AudioEncoder>>, String> {
        {
            let slot = self.audio.lock().await;
            if let Some((id, enc)) = slot.as_ref() {
                if *id == entry.id {
                    return Ok(Some(Arc::clone(enc)));
                }
            }
        }
        // Loading the GPU encoder allocates device memory: serialize with model loads and sleeps.
        let _load_guard = self.load_lock.lock().await;
        let mut slot = self.audio.lock().await;
        if let Some((id, enc)) = slot.as_ref() {
            if *id == entry.id {
                return Ok(Some(Arc::clone(enc)));
            }
        }
        if let Some(old) = slot.take() {
            let _ = tokio::task::spawn_blocking(move || drop(old)).await;
        }
        let path = mmproj.to_path_buf();
        // ROBIGUS_VISION_CPU=1 forces the CPU reference encoders (diagnostic).
        let gpu = self.cfg.backend != BackendKind::CpuAvx2 && std::env::var_os("ROBIGUS_VISION_CPU").is_none();
        let enc = tokio::task::spawn_blocking(move || {
            robigus_engine::audio_gemma::AudioEncoder::load(&path, gpu).map_err(|e| format!("audio encoder load failed: {e}"))
        })
        .await
        .map_err(|e| e.to_string())??;
        let Some(enc) = enc else { return Ok(None) };
        let enc = Arc::new(enc);
        *slot = Some((entry.id.clone(), Arc::clone(&enc)));
        Ok(Some(enc))
    }

    /// Decodes the images and audio clips of a chat request and runs the vision / audio encoder on each. The error carries the HTTP
    /// status: 400 for something the client sent, 413 for an image the image encoder cannot hold with the video memory it has,
    /// 500 for a failing model.
    pub(crate) async fn prepare_images(
        &self,
        entry: &CatalogEntry,
        messages: &[serde_json::Value],
        tool_results_first: bool,
    ) -> Result<Vec<Arc<robigus_engine::vision::VisionEmbeds>>, (axum::http::StatusCode, String)> {
        use axum::http::StatusCode;
        let Some(mmproj) = self.vision_mmproj(entry) else {
            return Err((StatusCode::BAD_REQUEST, crate::routes::IMAGE_UNSUPPORTED.to_string()));
        };
        let sources = crate::vision::extract_media(messages, tool_results_first).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
        use crate::vision::Media;
        let enc = if sources.iter().any(|m| matches!(m, Media::Image(_))) {
            // Its error is a 413 when the encoder has no video memory, a 500 otherwise.
            Some(self.ensure_vision(entry, &mmproj).await?)
        } else {
            None
        };
        let audio_enc = if sources.iter().any(|m| matches!(m, Media::Audio(_))) {
            match self.ensure_audio(entry, &mmproj).await {
                Ok(Some(a)) => Some(a),
                Ok(None) => return Err((StatusCode::BAD_REQUEST, "this model takes no audio input".to_string())),
                Err(e) => return Err((StatusCode::INTERNAL_SERVER_ERROR, e)),
            }
        } else {
            None
        };
        // An image takes at most `vision_max_tokens` decoder tokens, fewer when the encoder's work memory holds fewer (next to
        // a model that fills the card: see `ensure_native`). The figure is part of the cache key, so a picture is not reused
        // at a size another request had to settle for.
        let max_tokens = enc
            .as_ref()
            .map_or(self.cfg.vision_max_tokens, |e| e.image_tokens().min(self.cfg.vision_max_tokens));
        let keys: Vec<String> = sources.iter().map(|m| image_key(&entry.id, max_tokens, m.bytes())).collect();
        let mut found: Vec<Option<Arc<robigus_engine::vision::VisionEmbeds>>> = {
            let c = self.vision_cache.lock().unwrap_or_else(|e| e.into_inner());
            keys.iter()
                .map(|k| c.iter().find(|(ck, _)| ck == k).map(|(_, v)| Arc::clone(v)))
                .collect()
        };
        let todo: Vec<(usize, Media)> = sources.into_iter().enumerate().filter(|(i, _)| found[*i].is_none()).collect();
        if !todo.is_empty() {
            let lost = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let lost_in = Arc::clone(&lost);
            let (model, configured) = (entry.id.clone(), self.cfg.vision_max_tokens);
            let encoded: Result<Vec<(usize, Arc<robigus_engine::vision::VisionEmbeds>)>, (StatusCode, String)> =
                tokio::task::spawn_blocking(move || {
                    todo.iter()
                        .map(|(i, media)| {
                            let bytes = match media {
                                Media::Image(b) => b,
                                Media::Audio(b) => {
                                    let pcm = crate::vision::decode_audio(b).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
                                    let a = audio_enc.as_ref().expect("audio encoder");
                                    return a
                                        .encode(&pcm)
                                        .map(|e| (*i, Arc::new(e)))
                                        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()));
                                }
                            };
                            let enc = enc
                                .as_ref()
                                .ok_or_else(|| (StatusCode::INTERNAL_SERVER_ERROR, "no image encoder for this model".to_string()))?;
                            crate::vision::encode_image(enc, bytes, max_tokens, configured, &model)
                                .map(|(emb, _)| (*i, emb))
                                .map_err(|f| f.response(&model, &lost_in))
                        })
                        .collect::<Result<Vec<_>, (StatusCode, String)>>()
                })
                .await
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            if lost.load(Ordering::Relaxed) {
                // The encoder's device is dead: drop it so the next image request loads a fresh one.
                tracing::error!(model = %entry.id, "GPU device lost in the vision encoder; it reloads on the next image request");
                if let Some(old) = self.vision.lock().await.take() {
                    let _ = tokio::task::spawn_blocking(move || drop(old)).await;
                }
            }
            let encoded = encoded?;
            let mut c = self.vision_cache.lock().unwrap_or_else(|e| e.into_inner());
            for (i, emb) in encoded {
                found[i] = Some(Arc::clone(&emb));
                c.retain(|(k, _)| *k != keys[i]);
                c.push((keys[i].clone(), emb));
            }
            // A few recent pictures are enough for a conversation; embeddings of big images are tens of MB.
            while c.len() > 4 {
                c.remove(0);
            }
        }
        Ok(found.into_iter().flatten().collect())
    }

    /// Stops all llama-server bridge processes and unloads the resident native model so the disk KV
    /// prefix cache is persisted and GPU devices are released cleanly before exit.
    pub async fn shutdown(&self) {
        let active_id = self
            .active_meta
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|m| m.0.clone());
        if let Some(id) = active_id {
            tracing::info!(model = %id, "shutdown: unloading active native model");
            self.sleep_model(&id).await;
        }
        // Drop any lingering ASR / vision / audio encoders that may outlive active_meta.
        if let Some(old) = self.asr.lock().await.take() {
            let _ = tokio::task::spawn_blocking(move || drop(old)).await;
        }
        if let Some(old) = self.vision.lock().await.take() {
            let _ = tokio::task::spawn_blocking(move || drop(old)).await;
        }
        if let Some(old) = self.audio.lock().await.take() {
            let _ = tokio::task::spawn_blocking(move || drop(old)).await;
        }
        let handles: Vec<_> = self.bridges.lock().await.drain().map(|(_, h)| h).collect();
        let _ = tokio::task::spawn_blocking(move || {
            for mut h in handles {
                h.stop();
            }
        })
        .await;
    }

    pub fn new(cfg: ServerConfig) -> Arc<Self> {
        let presets = Presets::load(&cfg.presets_path);
        let catalog = catalog_of(&cfg.models_dirs, &presets);
        let gpu = discover_amd_gpu();
        let vram_total = gpu.as_ref().map(|g| g.telemetry().effective_total_bytes()).unwrap_or(12 << 30);
        let sleep_secs = if cfg.sleep_idle_seconds > 0 {
            cfg.sleep_idle_seconds
        } else {
            presets
                .defaults
                .get("sleep-idle-seconds")
                .and_then(|s| s.parse().ok())
                .unwrap_or(120)
        };
        let gov = VramGovernor::new(VramBudgetConfig {
            vram_total_bytes: vram_total,
            compositor_headroom_bytes: 900 * 1024 * 1024,
            sleep_idle_seconds: sleep_secs,
        });
        let rate_limiter = RateLimiter::new(cfg.rate_limit_rpm);
        let http_metrics = HttpMetrics::new();
        let st = Arc::new(Self {
            cfg,
            catalog: std::sync::RwLock::new(Arc::new(catalog)),
            presets,
            gpu,
            vk_devices: robigus_engine::list_gpu_devices(),
            hip: hip_probe(),
            strata: StrataBridge::probe(),
            mergen: MergenBridge::default(),
            llama_bridge: ManagedLlamaBridge::default(),
            governor: Mutex::new(gov),
            load_lock: Mutex::new(()),
            native: Mutex::new(None),
            asr: Mutex::new(None),
            vision: Mutex::new(None),
            audio: Mutex::new(None),
            downloads: Default::default(),
            vision_cache: std::sync::Mutex::new(Vec::new()),
            active_meta: std::sync::RwLock::new(None),
            templates: std::sync::RwLock::new(HashMap::new()),
            active_max_ctx: AtomicU64::new(0),
            batcher: Arc::new(batch::BatchCoordinator::new()),
            rate_limiter,
            http_metrics,
            bridges: Mutex::new(HashMap::new()),
            next_bridge_port: AtomicU64::new(39100),
            tokens_generated_total: AtomicU64::new(0),
            kv_radix_hits_total: AtomicU64::new(0),
            prompt_tokens_total: AtomicU64::new(0),
            requests_total: AtomicU64::new(0),
            vision_mmproj_cache: std::sync::Mutex::new(Default::default()),
            projector_cache: std::sync::Mutex::new(HashMap::new()),
            audio_cache: std::sync::Mutex::new(Default::default()),
            telemetry_cache: std::sync::Mutex::new(None),
            active_status_cache: std::sync::Mutex::new(None),
        });
        crate::hf::restore(&st);
        st
    }

    pub fn spawn_watchdog(self: &Arc<Self>) {
        let st = Arc::clone(self);
        tokio::spawn(async move {
            let mut iv = tokio::time::interval(Duration::from_secs(1));
            loop {
                iv.tick().await;
                let idle = {
                    let g = st.governor.lock().await;
                    g.idle_candidates(Instant::now())
                };
                for id in idle {
                    // `last_used` is refreshed when a request is admitted and when a generation
                    // ends, so a reply running longer than the idle timeout looks idle. The
                    // batcher holds the engine lock for the whole generation: a busy engine is
                    // not idle, so restart its timer instead of unloading it right after the
                    // reply (which cost the next turn a full reload and the prefix cache).
                    let loaded = st.active_meta.read().unwrap().as_ref().map(|m| m.0.clone());
                    if loaded.as_deref() == Some(id.as_str()) && st.native.try_lock().is_err() {
                        st.governor.lock().await.touch(&id, Instant::now());
                        continue;
                    }
                    tracing::info!(model = %id, "idle timeout reached -> WarmSleep (releasing GPU)");
                    st.sleep_model(&id).await;
                }
            }
        });
    }

    /// A snapshot of the model catalog.
    pub fn catalog(&self) -> Arc<Vec<CatalogEntry>> {
        Arc::clone(&self.catalog.read().unwrap_or_else(|e| e.into_inner()))
    }

    /// Scans the models directories again (after a download) and forgets the per-model projector lookups.
    pub fn rescan(&self) -> usize {
        let fresh = catalog_of(&self.cfg.models_dirs, &self.presets);
        let n = fresh.len();
        *self.catalog.write().unwrap_or_else(|e| e.into_inner()) = Arc::new(fresh);
        self.vision_mmproj_cache.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.projector_cache.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.audio_cache.lock().unwrap_or_else(|e| e.into_inner()).clear();
        n
    }

    pub fn find_model(&self, id: &str) -> Option<CatalogEntry> {
        let clean = id.trim_end_matches(".gguf");
        let catalog = self.catalog();
        catalog
            .iter()
            .find(|e| e.id == clean || e.id.eq_ignore_ascii_case(clean) || e.path.as_os_str() == id)
            .or_else(|| {
                // A preset section whose file could not be opened is an error, never another model with a similar name.
                if self.presets.model_paths().any(|(id, _)| id.eq_ignore_ascii_case(clean)) {
                    return None;
                }
                // Substring fallback: lowercase the query once, not per catalog entry.
                let q = clean.to_lowercase();
                catalog.iter().find(|e| !e.is_mmproj && e.id.to_lowercase().contains(&q))
            })
            .cloned()
    }

    /// Puts `id` to warm sleep. Serialized with model loads; callers already holding `load_lock`
    /// (the `ensure_*` paths) use `sleep_model_locked` instead.
    pub async fn sleep_model(&self, id: &str) {
        let _load_guard = self.load_lock.lock().await;
        self.sleep_model_locked(id).await;
    }

    pub(crate) async fn sleep_model_locked(&self, id: &str) {
        let mut unloaded = false;
        {
            let mut nat = self.native.lock().await;
            if nat.as_ref().map(|a| a.id.as_str()) == Some(id) {
                // Persisting the prefix cache (GPU reads, compression, disk) and tearing the device
                // down take seconds: do it on a blocking thread so the async runtime keeps serving
                // other requests. The lock stays held so no model loads while this one is still
                // releasing VRAM.
                if let Some(mut a) = nat.take() {
                    let _ = tokio::task::spawn_blocking(move || {
                        a.engine.clear_kv(); // persists the compressed prefix cache when configured
                        drop(a); // Drop VkExec -> vkDestroyDevice -> releases RX 6700 XT clocks
                    })
                    .await;
                    unloaded = true;
                }
                *self.active_meta.write().unwrap() = None;
                self.active_max_ctx.store(0, Ordering::Relaxed);
                *self.active_status_cache.lock().unwrap_or_else(|e| e.into_inner()) = None;
            }
        }
        {
            let mut asr = self.asr.lock().await;
            if asr.as_ref().map(|(aid, _)| aid.as_str()) == Some(id) {
                if let Some(old) = asr.take() {
                    let _ = tokio::task::spawn_blocking(move || drop(old)).await;
                    unloaded = true;
                }
            }
        }
        {
            let mut aud = self.audio.lock().await;
            if aud.as_ref().map(|(aid, _)| aid.as_str()) == Some(id) {
                if let Some(old) = aud.take() {
                    let _ = tokio::task::spawn_blocking(move || drop(old)).await;
                    unloaded = true;
                }
            }
        }
        {
            // A sleeping model must not keep its vision encoder's VRAM.
            let mut vis = self.vision.lock().await;
            if vis.as_ref().map(|(vid, _)| vid.as_str()) == Some(id) {
                if let Some(old) = vis.take() {
                    let _ = tokio::task::spawn_blocking(move || drop(old)).await;
                    unloaded = true;
                }
            }
        }
        if unloaded {
            // Return freed glibc per-thread arena pages to the OS after model teardown so
            // repeated model swaps do not retain multi-GB fragmented RSS.
            trim_glibc_heap().await;
        }
        let handle = self.bridges.lock().await.remove(id);
        if let Some(mut h) = handle {
            let _ = tokio::task::spawn_blocking(move || h.stop()).await;
        }
        let mut g = self.governor.lock().await;
        g.set_state(id, 0, ModelResidencyState::WarmSleep, Instant::now());
    }

    pub async fn ensure_asr(&self, entry: &CatalogEntry, mmproj: &std::path::Path) -> Result<(), String> {
        {
            let asr = self.asr.lock().await;
            if asr.as_ref().map(|(aid, _)| aid.as_str()) == Some(entry.id.as_str()) {
                self.governor.lock().await.touch(&entry.id, Instant::now());
                return Ok(());
            }
        }
        let _load_guard = self.load_lock.lock().await;
        {
            let asr = self.asr.lock().await;
            if asr.as_ref().map(|(aid, _)| aid.as_str()) == Some(entry.id.as_str()) {
                self.governor.lock().await.touch(&entry.id, Instant::now());
                return Ok(());
            }
        }
        let mm_size = std::fs::metadata(mmproj).map(|m| m.len()).unwrap_or(0);
        let est = entry.size_bytes + mm_size + 512 * 1024 * 1024;
        let evict = {
            let g = self.governor.lock().await;
            match g.plan(est) {
                Admission::Fits => Vec::new(),
                Admission::EvictFirst(v) => v,
                Admission::TooLarge => Vec::new(),
            }
        };
        for old in evict {
            self.sleep_model_locked(&old).await;
        }
        let old_asr = self.asr.lock().await.take();
        if let Some((old_id, old)) = old_asr {
            // Drop off the async worker and release the old model's governor charge.
            let _ = tokio::task::spawn_blocking(move || drop(old)).await;
            self.governor
                .lock()
                .await
                .set_state(&old_id, 0, ModelResidencyState::WarmSleep, Instant::now());
        }
        self.governor
            .lock()
            .await
            .set_state(&entry.id, est, ModelResidencyState::Loading, Instant::now());
        let model_path = entry.path.clone();
        let mmproj_owned = mmproj.to_path_buf();
        let backend = self.cfg.backend;
        let res = tokio::task::spawn_blocking(move || {
            robigus_engine::asr::Qwen3AsrEngine::load_with_backend(&model_path, &mmproj_owned, backend)
        })
        .await
        .map_err(|e| format!("join error: {e}"))
        .and_then(|r| r.map_err(|e| format!("ASR load failed: {e}")));
        let eng = match res {
            Ok(e) => e,
            Err(e) => {
                // Do not keep the estimate reserved for a model that never loaded.
                self.governor
                    .lock()
                    .await
                    .set_state(&entry.id, 0, ModelResidencyState::ColdCatalog, Instant::now());
                return Err(e);
            }
        };
        *self.asr.lock().await = Some((entry.id.clone(), eng));
        self.governor
            .lock()
            .await
            .set_state(&entry.id, est, ModelResidencyState::ActiveGpu, Instant::now());
        Ok(())
    }

    /// Whether the loaded model `id`'s chat template opens a `<think>` block only when thinking
    /// is explicitly requested (Qwen3.5 style), so the prompt must do it for `enable_thinking: true`.
    pub(crate) fn template_opens_think(&self, id: &str) -> bool {
        self.templates.read().unwrap().get(id).is_some_and(|t| t.opens_think)
    }

    /// Whether the loaded model `id` was trained without reasoning, so requests for it are answered directly.
    pub(crate) fn template_never_thinks(&self, id: &str) -> bool {
        self.templates.read().unwrap().get(id).is_some_and(|t| t.never_thinks)
    }

    /// Tool-calling dialect of model `id`: template-detected dialect first, then architecture/family fallback.
    pub(crate) fn tool_dialect_for(&self, id: &str, fam: robigus_tok::TemplateFamily, arch: &str) -> crate::tools::ToolDialect {
        self.templates
            .read()
            .unwrap()
            .get(id)
            .and_then(|t| t.tool_dialect)
            .unwrap_or_else(|| crate::tools::ToolDialect::for_model(fam, arch))
    }

    /// The GPU device was lost (driver reset): drop the loaded engine so the next request reloads
    /// the model on a fresh device instead of failing forever. Called from the batcher thread.
    /// The context `entry` is loaded with: `--max-ctx`, else its preset section, else the default of its architecture.
    pub(crate) fn wanted_ctx(&self, entry: &CatalogEntry) -> usize {
        let explicit = self.cfg.max_ctx.or_else(|| self.presets.ctx(&entry.id));
        crate::resolve_max_ctx(explicit, &entry.arch, entry.n_ctx_train as usize)
    }

    /// The context length `id` was last loaded with, or 0 when it never was. Per model, unlike `active_max_ctx`, which
    /// a request for another model can change between this model's load and its use.
    pub(crate) fn max_ctx_of(&self, id: &str) -> usize {
        self.templates.read().unwrap().get(id).map_or(0, |t| t.max_ctx)
    }

    pub(crate) fn forget_native_after_device_loss(&self, guard: &mut Option<ActiveNative>, id: &str) {
        tracing::error!(model = %id, "GPU device lost; unloading the model, it reloads on the next request");
        *guard = None;
        *self.active_meta.write().unwrap() = None;
        self.active_max_ctx.store(0, Ordering::Relaxed);
        self.governor
            .blocking_lock()
            .set_state(id, 0, ModelResidencyState::ColdCatalog, Instant::now());
    }

    /// Renders `msgs` with the loaded model's chat template.
    pub(crate) fn render_prompt(
        &self,
        model_id: &str,
        fam: robigus_tok::TemplateFamily,
        msgs: &[robigus_tok::ChatMessage],
        enable_thinking: bool,
    ) -> String {
        self.render_prompt_effort(model_id, fam, msgs, enable_thinking, None)
    }

    /// `render_prompt` with a `reasoning_effort` (`xhigh`/`high`/`low`/`off`) for templates that read one.
    pub(crate) fn render_prompt_effort(
        &self,
        model_id: &str,
        fam: robigus_tok::TemplateFamily,
        msgs: &[robigus_tok::ChatMessage],
        enable_thinking: bool,
        effort: Option<&str>,
    ) -> String {
        let jinja = self.templates.read().unwrap().get(model_id).and_then(|t| t.jinja.clone());
        robigus_tok::template::render_resolved_effort(fam, jinja.as_deref(), msgs, true, enable_thinking, effort)
    }

    pub async fn ensure_native(&self, entry: &CatalogEntry) -> Result<(robigus_tok::TemplateFamily, bool), String> {
        // Fast lock-free check so concurrent requests can join the continuous batcher immediately!
        let fast = self.active_meta.read().unwrap().clone();
        if let Some((id, fam, multi, _)) = fast {
            if id == entry.id {
                if let Ok(mut g) = self.governor.try_lock() {
                    g.touch(&entry.id, Instant::now());
                }
                return Ok((fam, multi));
            }
        }
        // Serialize model loads so two cold requests never double-load and OOM VRAM
        let _load_guard = self.load_lock.lock().await;
        let cached = self.active_meta.read().unwrap().clone();
        if let Some((id, fam, multi, _)) = cached {
            if id == entry.id {
                self.governor.lock().await.touch(&entry.id, Instant::now());
                return Ok((fam, multi));
            }
        }
        {
            let nat = self.native.lock().await;
            if let Some(a) = nat.as_ref() {
                if a.id == entry.id {
                    let (fam, jinja) = resolve_for(&a.engine.tokenizer);
                    let multi = a.engine.supports_multi_slot();
                    let opens = robigus_tok::template::opens_think_on_request(a.engine.tokenizer.chat_template());
                    let tool_dialect = crate::tools::ToolDialect::from_template(a.engine.tokenizer.chat_template());
                    self.templates.write().unwrap().insert(
                        entry.id.clone(),
                        ModelTemplate {
                            jinja,
                            opens_think: opens,
                            never_thinks: robigus_tok::template::never_thinks(a.engine.tokenizer.chat_template()),
                            tool_dialect,
                            max_ctx: a.engine.max_ctx(),
                        },
                    );
                    self.active_max_ctx.store(a.engine.max_ctx() as u64, Ordering::Relaxed);
                    *self.active_meta.write().unwrap() = Some((entry.id.clone(), fam, multi, opens));
                    self.governor.lock().await.touch(&entry.id, Instant::now());
                    return Ok((fam, multi));
                }
            }
        }
        let draft = resolve_draft_choice(
            self.presets.get(&entry.id, "draft-model"),
            self.presets.get(&entry.id, "draft-tokens"),
            entry,
            &self.catalog(),
            &self.cfg.models_dirs,
        );
        // A draft model takes VRAM of its own: count it when planning evictions.
        let draft_bytes = match &draft {
            robigus_engine::DraftChoice::Model { path, .. } => std::fs::metadata(path).map(|m| m.len()).unwrap_or(0),
            _ => 0,
        };
        let est = entry.size_bytes + draft_bytes + 512 * 1024 * 1024;
        let evict = {
            let g = self.governor.lock().await;
            match g.plan(est) {
                Admission::Fits => Vec::new(),
                Admission::EvictFirst(v) => v,
                Admission::TooLarge => Vec::new(), // allow GTT spillover on Vulkan
            }
        };
        for old in evict {
            self.sleep_model_locked(&old).await;
        }
        // Release the previous native model through the sleep path so its governor charge is cleared
        // and its prefix cache persisted, even when the plan said the new model fits alongside it.
        let old_id = self.native.lock().await.as_ref().map(|a| a.id.clone());
        if let Some(old) = old_id {
            self.sleep_model_locked(&old).await;
        }
        *self.active_meta.write().unwrap() = None;
        self.governor
            .lock()
            .await
            .set_state(&entry.id, est, ModelResidencyState::Loading, Instant::now());

        let path = entry.path.clone();
        // Room for two full-length contexts (prefix cache + concurrent slots share the pool).
        // NativeEngine::load clamps this, and max_ctx itself, to the VRAM actually free.
        let max_ctx = self.wanted_ctx(entry);
        let kv_pages = self.cfg.kv_pages.unwrap_or((max_ctx / 16 * 2).max(1024));
        let opts = EngineOptions {
            backend: self.cfg.backend,
            max_ctx,
            kv_pages,
        };
        let template = self.presets.get(&entry.id, "chat-template-file").map(std::path::PathBuf::from);
        let vision = self.vision_opts(entry);
        let load = move || {
            let mut eng = NativeEngine::load_with_vision(&path, opts, draft, vision).map_err(|e| e.to_string())?;
            if let Some(f) = template {
                let text = std::fs::read_to_string(&f).map_err(|e| format!("chat template {}: {e}", f.display()))?;
                eng.tokenizer.set_chat_template(text);
            }
            Ok::<_, String>(eng)
        };
        let res = tokio::task::spawn_blocking(load).await.map_err(|e| e.to_string()).and_then(|r| r);
        let eng = match res {
            Ok(e) => e,
            Err(e) => {
                // Do not keep the estimate reserved for a model that never loaded.
                self.governor
                    .lock()
                    .await
                    .set_state(&entry.id, 0, ModelResidencyState::ColdCatalog, Instant::now());
                return Err(e);
            }
        };
        let vram = eng.estimated_vram_bytes();
        let (fam, jinja) = resolve_for(&eng.tokenizer);
        let opens = robigus_tok::template::opens_think_on_request(eng.tokenizer.chat_template());
        let tool_dialect = crate::tools::ToolDialect::from_template(eng.tokenizer.chat_template());
        self.templates.write().unwrap().insert(
            entry.id.clone(),
            ModelTemplate {
                jinja,
                opens_think: opens,
                never_thinks: robigus_tok::template::never_thinks(eng.tokenizer.chat_template()),
                tool_dialect,
                max_ctx: eng.max_ctx(),
            },
        );
        let multi = eng.supports_multi_slot();
        let loaded_vision = eng.vision().cloned();
        self.active_max_ctx.store(eng.max_ctx() as u64, Ordering::Relaxed);
        self.cache_engine_status(&entry.id, &eng);
        {
            let mut native = self.native.lock().await;
            // A reload of the same model must not inherit the previous engine's idle deadline.
            self.batcher.cancel_idle_timer();
            *native = Some(ActiveNative {
                id: entry.id.clone(),
                engine: eng,
            });
        }
        *self.active_meta.write().unwrap() = Some((entry.id.clone(), fam, multi, opens));
        if let Some(enc) = loaded_vision {
            *self.vision.lock().await = Some((entry.id.clone(), enc));
        }
        self.governor
            .lock()
            .await
            .set_state(&entry.id, vram, ModelResidencyState::ActiveGpu, Instant::now());
        Ok((fam, multi))
    }

    /// What the model is loaded with its image encoder (`NativeEngine::load_with_vision`): for a `qwen3vl_merger`
    /// projector, the one whose Vulkan encoder holds work buffers. The other encoders load with the first picture, as
    /// every encoder does on the CPU backend and with `ROBIGUS_VISION_CPU`.
    fn vision_opts(&self, entry: &CatalogEntry) -> Option<VisionOpts> {
        if std::env::var_os("ROBIGUS_VISION_CPU").is_some() || self.cfg.backend == BackendKind::CpuAvx2 {
            return None;
        }
        let mmproj = self.vision_mmproj(entry)?;
        (self.projector_type(entry).as_deref() == Some(PROJECTOR_QWEN3VL)).then(|| VisionOpts {
            mmproj,
            max_tokens: self.cfg.vision_max_tokens,
        })
    }

    /// The projector type of `e`'s vision projector (`qwen3vl_merger`, `gemma4v`, ...), read once per model.
    fn projector_type(&self, e: &CatalogEntry) -> Option<String> {
        if let Some(t) = self.projector_cache.lock().unwrap_or_else(|p| p.into_inner()).get(&e.id) {
            return t.clone();
        }
        let found = self
            .vision_mmproj(e)
            .and_then(|p| robigus_gguf::GgufFile::open(p).ok())
            .and_then(|g| {
                g.get_str("clip.projector_type")
                    .or_else(|| g.get_str("clip.vision.projector_type"))
                    .map(str::to_string)
            });
        self.projector_cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(e.id.clone(), found.clone());
        found
    }

    /// What an image may be for the model `id` as it is served now: the server's limit (`vision_max_tokens` decoder tokens), or
    /// less when the resident model's image encoder holds less video memory than that needs.
    pub(crate) async fn image_limit(&self, e: &CatalogEntry) -> Option<ImageLimit> {
        if !self.modalities(e).contains(&"image") {
            return None;
        }
        let configured = self.cfg.vision_max_tokens;
        let loaded = {
            let slot = self.vision.lock().await;
            slot.as_ref().filter(|(id, _)| *id == e.id).map(|(_, enc)| enc.image_tokens())
        };
        let max_tokens = loaded.unwrap_or(usize::MAX).min(configured);
        let qwen3vl = self.projector_type(e).as_deref() == Some(PROJECTOR_QWEN3VL);
        Some(ImageLimit {
            max_tokens,
            // A token is 2 x 2 patches of 16 pixels there.
            max_pixels: qwen3vl.then_some(max_tokens as u64 * 32 * 32),
            limited_by: if max_tokens < configured { "vram" } else { "config" },
        })
    }

    pub async fn ensure_bridge(&self, entry: &CatalogEntry) -> Result<String, String> {
        {
            let br = self.bridges.lock().await;
            if let Some(h) = br.get(&entry.id) {
                self.governor.lock().await.touch(&entry.id, Instant::now());
                return Ok(h.base_addr());
            }
        }
        let _load_guard = self.load_lock.lock().await;
        {
            let br = self.bridges.lock().await;
            if let Some(h) = br.get(&entry.id) {
                self.governor.lock().await.touch(&entry.id, Instant::now());
                return Ok(h.base_addr());
            }
        }
        let est = entry.size_bytes + 512 * 1024 * 1024;
        let evict = match self.governor.lock().await.plan(est) {
            Admission::EvictFirst(v) => v,
            _ => Vec::new(),
        };
        for old in evict {
            self.sleep_model_locked(&old).await;
        }
        let catalog = self.catalog();
        let mmproj = entry.path.parent().and_then(|dir| {
            catalog
                .iter()
                .find(|c| c.is_mmproj && c.arch == "clip" && c.path.parent() == Some(dir))
                .map(|c| c.path.as_path())
        });
        let port = self.next_bridge_port.fetch_add(1, Ordering::Relaxed) as u16;
        let handle = self
            .llama_bridge
            .spawn_model(&entry.id, &entry.path, mmproj, &self.presets, port)
            .await?;
        let addr = handle.base_addr();
        self.bridges.lock().await.insert(entry.id.clone(), handle);
        self.governor
            .lock()
            .await
            .set_state(&entry.id, est, ModelResidencyState::ActiveGpu, Instant::now());
        Ok(addr)
    }

    pub async fn status_snapshot(&self) -> StatusSnapshot {
        let models = {
            let catalog = self.catalog();
            let kinds: Vec<&'static str> = catalog.iter().map(|e| self.engine_kind(e)).collect();
            let mods: Vec<Vec<&'static str>> = catalog.iter().map(|e| self.modalities(e)).collect();
            let g = self.governor.lock().await;
            catalog
                .iter()
                .zip(kinds)
                .zip(mods)
                .map(|((e, kind), modalities)| ModelStatus {
                    id: e.id.clone(),
                    arch: e.arch.clone(),
                    quant: e.quant_summary.clone(),
                    size_bytes: e.size_bytes,
                    sha256: e.sha256.clone(),
                    engine: kind.into(),
                    residency: g.state_of(&e.id),
                    is_mmproj: e.is_mmproj,
                    decision_type: e.decision_type.clone(),
                    modalities,
                })
                .collect()
        };
        let (gpu, host_memory, cpu, vram) = {
            let now = Instant::now();
            let cached = {
                let guard = self.telemetry_cache.lock().unwrap_or_else(|e| e.into_inner());
                guard.as_ref().and_then(|(ts, g, hm, ci, v)| {
                    (now.duration_since(*ts) < Duration::from_millis(400)).then_some((*g, *hm, *ci, v.clone()))
                })
            };
            match cached {
                Some(hit) => hit,
                None => {
                    let g = self.gpu.as_ref().map(|d| d.telemetry());
                    let v = self.vram_status();
                    let hm = host_memory();
                    let ci = cpu_info();
                    let mut guard = self.telemetry_cache.lock().unwrap_or_else(|e| e.into_inner());
                    *guard = Some((now, g, hm, ci, v.clone()));
                    (g, hm, ci, v)
                }
            }
        };
        // The batcher holds the engine lock for a whole generation: never wait for it here (the
        // status endpoint would hang until the reply finished). Serve the last idle snapshot of
        // the same model with `generating: true` instead; pager counters may then be stale.
        let active = match self.native.try_lock() {
            Ok(guard) => {
                let fresh = guard.as_ref().map(|a| engine_status(&a.id, &a.engine));
                *self.active_status_cache.lock().unwrap_or_else(|e| e.into_inner()) = fresh.clone();
                fresh
            }
            Err(_) => {
                let loaded = self.active_meta.read().unwrap().as_ref().map(|m| m.0.clone());
                let cached = self.active_status_cache.lock().unwrap_or_else(|e| e.into_inner()).clone();
                cached
                    .filter(|c| Some(&c.id) == loaded.as_ref())
                    .map(|c| ActiveEngineStatus { generating: true, ..c })
            }
        };
        let sleep_idle_seconds = self.governor.lock().await.cfg.sleep_idle_seconds;
        let (selected_gpu, gpu_devices) = self.gpu_devices_status();
        StatusSnapshot {
            gpu,
            vram,
            gpu_devices,
            selected_gpu,
            host_memory,
            cpu,
            hip: self.hip.clone(),
            tokens_generated_total: self.tokens_generated_total.load(Ordering::Relaxed),
            kv_radix_hits_total: self.kv_radix_hits_total.load(Ordering::Relaxed),
            prompt_tokens_total: self.prompt_tokens_total.load(Ordering::Relaxed),
            requests_total: self.requests_total.load(Ordering::Relaxed),
            sleep_idle_seconds,
            models,
            active,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelStatus {
    pub id: String,
    pub arch: String,
    pub quant: String,
    pub size_bytes: u64,
    pub sha256: Option<String>,
    pub engine: String,
    pub residency: ModelResidencyState,
    pub is_mmproj: bool,
    /// Decision model family (`"kev"`, `"lev"`, `"openjev"`), omitted for generative models.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decision_type: Option<String>,
    /// Inputs a chat model accepts (`text`, `image`, `audio`); empty for projector files.
    pub modalities: Vec<&'static str>,
}

/// Status of a loaded engine (taken while its lock is held).
pub(crate) fn engine_status(id: &str, e: &NativeEngine) -> ActiveEngineStatus {
    let st = e.pager_stats();
    ActiveEngineStatus {
        id: id.to_string(),
        backend: e.backend_name().to_string(),
        kv_format: e.kv_format().to_string(),
        max_ctx: e.max_ctx(),
        kv_capacity: e.kv_capacity(),
        kv_pages: e.kv_pages(),
        estimated_vram_bytes: e.estimated_vram_bytes(),
        pager_hits: st.hits,
        pager_misses: st.misses,
        pager_evictions: st.evictions,
        pager_allocs: st.allocs,
        expert_cache: e.expert_cache_totals().map(|t| ExpertCacheStatus {
            hits: t.hits,
            misses: t.misses,
            fill_bytes: t.fill_bytes,
        }),
        decision_type: e.decision_type().map(str::to_string),
        generating: false,
    }
}

impl AppState {
    /// Refreshes the status snapshot served while the engine is busy (call with the lock held).
    pub(crate) fn cache_engine_status(&self, id: &str, e: &NativeEngine) {
        *self.active_status_cache.lock().unwrap_or_else(|e| e.into_inner()) = Some(engine_status(id, e));
    }

    /// Updates the runtime idle-sleep timeout (`0` disables automatic idle sleep).
    pub(crate) async fn set_sleep_idle_seconds(&self, secs: u64) {
        let mut g = self.governor.lock().await;
        g.cfg.sleep_idle_seconds = secs;
        let now = Instant::now();
        let active_ids: Vec<String> = g.snapshot().into_iter().map(|m| m.id).collect();
        for id in active_ids {
            g.touch(&id, now);
        }
    }

    /// Returns `(selected_gpu_override, gpu_devices)` for status/settings responses.
    pub(crate) fn gpu_devices_status(&self) -> (Option<String>, Vec<GpuDeviceStatus>) {
        let sel = robigus_engine::preferred_gpu();
        let chosen = robigus_engine::resolve_gpu_index(&self.vk_devices, sel.as_deref()).ok();
        let devs = self
            .vk_devices
            .iter()
            .map(|d| GpuDeviceStatus {
                index: d.index,
                name: d.name.clone(),
                vram_bytes: d.vram_bytes,
                discrete: d.discrete,
                selected: chosen == Some(d.index),
            })
            .collect();
        (sel, devs)
    }

    /// Memory of the selected GPU as this process's budget counts it (the Vulkan driver's and the OS's figures; `None`
    /// when the driver reports no budget).
    pub(crate) fn vram_status(&self) -> Option<VramStatus> {
        let f = robigus_engine::gpu_vram_figures()?;
        let name = self
            .gpu_devices_status()
            .1
            .into_iter()
            .find(|d| d.selected)
            .map_or_else(|| "GPU".to_string(), |d| d.name);
        Some(VramStatus {
            name,
            total_bytes: f.total,
            budget_bytes: f.budget,
            used_bytes: f.usage,
            free_bytes: f.by_budget(),
            adapter_used_bytes: f.in_use.map(|u| u.all),
            others_used_bytes: f.in_use.map(|u| u.others),
        })
    }

    /// Updates the preferred GPU (`None` / `"auto"` = automatic). If a model is currently resident,
    /// unloads it so the next load initializes on the newly selected GPU. Returns `Ok(true)` if an
    /// active model was unloaded.
    pub(crate) async fn set_gpu(&self, selector: Option<String>) -> Result<bool, String> {
        let clean = selector
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"));
        if !self.vk_devices.is_empty() {
            robigus_engine::resolve_gpu_index(&self.vk_devices, clean.as_deref())?;
        }
        let prev = robigus_engine::preferred_gpu();
        if prev == clean {
            return Ok(false);
        }
        let _load_guard = self.load_lock.lock().await;
        let mut unloaded = false;
        let active_id = self.active_meta.read().unwrap().as_ref().map(|m| m.0.clone());
        if let Some(id) = active_id {
            self.sleep_model_locked(&id).await;
            unloaded = true;
        }
        if self.vision.lock().await.take().is_some() {
            unloaded = true;
        }
        if self.audio.lock().await.take().is_some() {
            unloaded = true;
        }
        if self.asr.lock().await.take().is_some() {
            unloaded = true;
        }
        robigus_engine::set_preferred_gpu(clean);
        Ok(unloaded)
    }
}

async fn trim_glibc_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    let _ = tokio::task::spawn_blocking(|| unsafe {
        libc::malloc_trim(0);
    })
    .await;
}

#[derive(Debug, Clone, Serialize)]
pub struct ActiveEngineStatus {
    pub id: String,
    pub backend: String,
    pub kv_format: String,
    pub max_ctx: usize,
    /// Tokens the KV caches are allocated for now (they grow on demand up to `max_ctx`).
    pub kv_capacity: usize,
    pub kv_pages: usize,
    pub estimated_vram_bytes: u64,
    pub pager_hits: u64,
    pub pager_misses: u64,
    pub pager_evictions: u64,
    pub pager_allocs: u64,
    /// Routed-expert VRAM caches since load (MoE layers whose experts live in host memory); None without one.
    pub expert_cache: Option<ExpertCacheStatus>,
    /// Decision model family when the resident model serves `/v1/systemone`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decision_type: Option<String>,
    /// The engine was busy generating; the other fields are the last idle snapshot.
    pub generating: bool,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct ExpertCacheStatus {
    /// Expert lookups served from the VRAM cache.
    pub hits: u64,
    /// Lookups that copied the expert in from host memory.
    pub misses: u64,
    /// Bytes those copies moved (over PCIe on a discrete GPU).
    pub fill_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuDeviceStatus {
    pub index: usize,
    pub name: String,
    pub vram_bytes: u64,
    pub discrete: bool,
    pub selected: bool,
}

/// The projector of Qwen3-VL, Qwen3.5 and MolmoWeb2 models: the one whose Vulkan encoder holds work buffers.
const PROJECTOR_QWEN3VL: &str = "qwen3vl_merger";

/// What an image may be for a model (see [`AppState::image_limit`]).
#[derive(Debug, Clone, Serialize)]
pub struct ImageLimit {
    /// Most decoder tokens an image takes: a larger one is scaled down to fit.
    pub max_tokens: usize,
    /// Most pixels an image covers (`None` where the encoder fixes the size itself).
    pub max_pixels: Option<u64>,
    /// `config`: the server's own limit (`--vision-max-tokens`). `vram`: less than that, for the video memory the loaded
    /// model's image encoder could get.
    pub limited_by: &'static str,
}

/// Memory of the selected GPU, as the driver accounts it to this process (`robigus_engine::gpu_vram_figures`).
#[derive(Debug, Clone, Serialize)]
pub struct VramStatus {
    pub name: String,
    /// Device-local memory of the card.
    pub total_bytes: u64,
    /// Memory the driver lets this process hold on the card.
    pub budget_bytes: u64,
    /// What this process holds there.
    pub used_bytes: u64,
    /// What this process can still allocate: its budget less what it holds, at most what the other programs leave.
    pub free_bytes: u64,
    /// Dedicated memory in use on the card by every program, and by all but this one; `None` where the OS does not say.
    pub adapter_used_bytes: Option<u64>,
    pub others_used_bytes: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StatusSnapshot {
    /// amdgpu telemetry (power, temperature, busier GPUs): Linux only, `None` on Windows.
    pub gpu: Option<GpuTelemetry>,
    /// Memory of the selected GPU as the driver accounts it to this process; `None` without `VK_EXT_memory_budget`.
    pub vram: Option<VramStatus>,
    /// Eligible Vulkan 1.4+ compute devices detected at startup.
    pub gpu_devices: Vec<GpuDeviceStatus>,
    /// Active GPU selector override (`None` = auto).
    pub selected_gpu: Option<String>,
    pub host_memory: HostMemory,
    pub cpu: CpuInfo,
    pub hip: HipProbe,
    pub tokens_generated_total: u64,
    pub kv_radix_hits_total: u64,
    pub prompt_tokens_total: u64,
    pub requests_total: u64,
    /// Current automatic idle-sleep timeout in seconds (`0` = disabled).
    pub sleep_idle_seconds: u64,
    pub models: Vec<ModelStatus>,
    /// Effective settings of the currently resident native model (after VRAM/RAM clamping).
    pub active: Option<ActiveEngineStatus>,
}

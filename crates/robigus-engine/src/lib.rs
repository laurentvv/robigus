//! Native transformer engine: llama/qwen2/qwen3/gemma3 dense and Qwen3-MoE GGUF models on Vulkan or CPU.
pub mod arch;
pub mod asr;
pub mod audio_gemma;
#[cfg(feature = "vulkan")]
pub mod audio_gemma_vk;
pub mod config;
pub mod cpu_exec;
pub mod decision;
#[cfg(feature = "vulkan")]
pub mod dflash;
pub mod engine;
pub mod exec;
pub mod expert_cache;
pub mod fit;
#[cfg(feature = "vulkan")]
pub mod gpu_mem;
#[cfg(feature = "hip")]
pub mod hip_exec;
#[cfg(feature = "vulkan")]
pub mod inkling_exec;
#[cfg(feature = "hip")]
pub mod inkling_hip;
pub mod mtp;
pub mod nemochonk_exec;
#[cfg(feature = "vulkan")]
pub mod nemochonk_vk;
pub mod nemotron_h_exec;
#[cfg(feature = "vulkan")]
pub mod nemotron_h_vk;
pub mod qwen4_exec;
#[cfg(feature = "hip")]
pub mod qwen4_hip;
#[cfg(feature = "vulkan")]
pub mod qwen4_vk;
pub mod sampler;
pub mod stop;
pub mod swa_pool;
pub mod vision;
pub mod vision_gemma;
#[cfg(feature = "vulkan")]
pub mod vision_gemma_vk;
pub mod vision_lfm3;
#[cfg(feature = "vulkan")]
pub mod vision_lfm3_vk;
pub mod vision_muse;
#[cfg(feature = "vulkan")]
pub mod vision_muse_vk;
#[cfg(feature = "vulkan")]
pub mod vision_vk;
#[cfg(feature = "vulkan")]
pub mod vk_exec;
pub mod xing_exec;
#[cfg(feature = "hip")]
pub mod xing_hip;

pub use config::{is_native_arch, ModelConfig};
pub use decision::{
    DecisionError, DecisionHead, DecisionOption, DecisionQuestion, DecisionQuestionType, DecisionResult, DecisionTask, DecisionType,
};
pub use engine::{
    ActiveSlot, BackendKind, DraftChoice, EngineOptions, FinishReason, GenRequest, GenResult, NativeEngine, PendingSlot, ThinkingCfg,
    Timings, TokenLogprob, VisionOpts,
};
pub use exec::{EngineError, Executor, Out, SlotStep};
#[cfg(feature = "vulkan")]
pub use robigus_vk::{InUse, VramFigures};
pub use sampler::{Sampler, SamplerParams};

/// Eligible GPU device summary (for `robigus hw` and the Web UI device switcher).
#[derive(Debug, Clone)]
pub struct GpuDeviceInfo {
    pub index: usize,
    pub name: String,
    pub vendor_id: u32,
    pub subgroup_size: u32,
    pub vram_bytes: u64,
    pub discrete: bool,
}

/// Lists eligible Vulkan 1.4+ compute GPUs in 0-based selection order.
pub fn list_gpu_devices() -> Vec<GpuDeviceInfo> {
    #[cfg(feature = "vulkan")]
    {
        robigus_vk::VkContext::list_devices()
            .unwrap_or_default()
            .into_iter()
            .map(|d| GpuDeviceInfo {
                index: d.index,
                name: d.name,
                vendor_id: d.vendor_id,
                subgroup_size: d.subgroup_size,
                vram_bytes: d.vram_bytes,
                discrete: d.discrete,
            })
            .collect()
    }
    #[cfg(not(feature = "vulkan"))]
    {
        Vec::new()
    }
}

/// Memory of the GPU [`list_gpu_devices`] would select, as the driver accounts it to this process; `None` without
/// `VK_EXT_memory_budget` (see `robigus_vk::VramFigures`).
#[cfg(feature = "vulkan")]
pub fn gpu_vram_figures() -> Option<VramFigures> {
    robigus_vk::VkContext::selected_vram_figures()
}

#[cfg(not(feature = "vulkan"))]
pub fn gpu_vram_figures() -> Option<VramFigures> {
    None
}

/// Returns the active GPU selector (`None` = automatic).
pub fn preferred_gpu() -> Option<String> {
    #[cfg(feature = "vulkan")]
    {
        robigus_vk::preferred_gpu()
    }
    #[cfg(not(feature = "vulkan"))]
    {
        std::env::var("ROBIGUS_GPU")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
    }
}

/// Sets the process-wide preferred GPU for subsequent Vulkan and HIP context creations.
pub fn set_preferred_gpu(selector: Option<String>) {
    #[cfg(feature = "vulkan")]
    robigus_vk::set_preferred_gpu(selector.clone());
    #[cfg(feature = "hip")]
    robigus_hip::set_preferred_gpu(selector);
    #[cfg(not(any(feature = "vulkan", feature = "hip")))]
    let _ = selector;
}

/// Validates `selector` (`None` = auto) against `devices` and returns the matching index.
pub fn resolve_gpu_index(devices: &[GpuDeviceInfo], selector: Option<&str>) -> Result<usize, String> {
    #[cfg(feature = "vulkan")]
    {
        let vk_devs: Vec<robigus_vk::VkDeviceInfo> = devices
            .iter()
            .map(|d| robigus_vk::VkDeviceInfo {
                index: d.index,
                name: d.name.clone(),
                vendor_id: d.vendor_id,
                subgroup_size: d.subgroup_size,
                vram_bytes: d.vram_bytes,
                vram_free: None,
                discrete: d.discrete,
            })
            .collect();
        robigus_vk::VkContext::resolve_device_index(&vk_devs, selector).map_err(|e| e.to_string())
    }
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (devices, selector);
        Err("Vulkan backend not enabled".into())
    }
}

/// GPU tests load whole models; run concurrently on one card they thrash VRAM and can wedge the
/// amdgpu driver (threads stuck on buffer-object locks), so they take this lock.
#[cfg(test)]
pub(crate) static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Prefill chunk (tokens) of the Qwen4 Vulkan executor for a GPU with `vram_bytes` of device-local
/// memory: 2048 on 14+ GiB GPUs (fills grouped MoE BN=64 tiles for ~+7.6% prefill on 16 GB cards),
/// 1024 on <=12 GiB GPUs (avoids spending +416 MiB scratch at the expense of expert caches / max_ctx).
/// `ROBIGUS_QWEN4_PB` (clamped to 256..=3072) overrides it.
pub(crate) fn qwen4_vk_batch_for(vram_bytes: u64) -> usize {
    if let Ok(v) = std::env::var("ROBIGUS_QWEN4_PB") {
        if let Ok(n) = v.parse::<usize>() {
            return n.clamp(256, 3072);
        }
    }
    if vram_bytes >= (14u64 << 30) {
        2048
    } else {
        1024
    }
}

/// Prefill chunk (tokens) of the Qwen4 Vulkan executor, shared with the engine's VRAM planning.
/// Sized, like the executor's own choice, from the selected Vulkan device's device-local heap.
pub(crate) fn qwen4_vk_batch() -> usize {
    #[cfg(feature = "vulkan")]
    let vram = robigus_vk::VkContext::list_devices().ok().and_then(|devs| {
        devs.get(robigus_vk::VkContext::selected_device_index(&devs).ok()?)
            .map(|d| d.vram_bytes)
    });
    #[cfg(not(feature = "vulkan"))]
    let vram: Option<u64> = None;
    qwen4_vk_batch_for(vram.unwrap_or_else(|| {
        robigus_sysfs::amdgpu::discover_amd_gpu()
            .map(|d| d.telemetry().vram_total_bytes)
            .unwrap_or(0)
    }))
}

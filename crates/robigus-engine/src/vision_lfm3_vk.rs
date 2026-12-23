//! Vulkan version of the LFM3-VL vision encoder (`vision_lfm3.rs`). The patch embedding and the 2x2 merge run on the CPU,
//! the blocks and the projector on the GPU. The grouped K/V heads are repeated in the uploaded weights, so attention
//! uses the same kernels as Qwen3-VL (rows of q | k | v).

use crate::exec::EngineError;
use crate::vision::VisionEmbeds;
use crate::vision_gemma::{Lin, LinW};
use crate::vision_gemma_vk::{be, up_lin, up_vec, GemmaVkEncoder, VLin};
use crate::vision_lfm3::{Lfm3VisionEncoder, Mixer, PROJ_EPS, ROPE_BASE};
use robigus_gguf::GgufFile;
use robigus_vk::{Buffer, Recorder, VkContext, WType};
use std::path::Path;
use std::sync::Arc;

/// GELU (erf form) in `bias_act_mode`.
const ACT_GELU_ERF: u32 = 2;

enum VMixer {
    Conv {
        proj: VLin,
        spatial: Buffer,
        out: VLin,
    },
    Attn {
        qkv: Buffer,
        ty: WType,
        out: VLin,
        q_norm: Buffer,
        k_norm: Buffer,
    },
}

struct VBlock {
    ln1: Buffer,
    ln2: Buffer,
    mixer: VMixer,
    gate: VLin,
    up: VLin,
    down: VLin,
}

pub struct Lfm3VkEncoder {
    cpu: Lfm3VisionEncoder,
    ctx: Arc<VkContext>,
    blocks: Vec<VBlock>,
    proj_norm: (Buffer, Buffer),
    mm0: VLin,
    mm2: VLin,
}

/// Uploads q, k and v as one matrix of `3 * d` rows, each K/V head repeated for the query heads that share it.
fn up_qkv(ctx: &Arc<VkContext>, g: &GgufFile, parts: [&Lin; 3], nh: usize, nkv: usize) -> Result<(Buffer, WType), EngineError> {
    let mut bytes = Vec::new();
    let mut ty = None;
    for (l, heads) in parts.into_iter().zip([nh, nkv, nkv]) {
        let LinW::Gguf(t) = &l.w else {
            return Err(EngineError::Unsupported("lfm3 vision: dense attention weights".into()));
        };
        if l.b.is_some() || *ty.get_or_insert(t.ty) != t.ty {
            return Err(EngineError::Unsupported(
                "lfm3 vision: attention weights with biases or mixed types".into(),
            ));
        }
        let head = t.n_rows() / heads * t.row_bytes();
        let raw = g.tensor_data(t);
        for h in 0..nh {
            let src = h * heads / nh * head;
            bytes.extend_from_slice(&raw[src..src + head]);
        }
    }
    let ty = ty
        .map(WType::from_ggml)
        .transpose()
        .map_err(|e| EngineError::Unsupported(e.to_string()))?
        .ok_or_else(|| EngineError::Unsupported("lfm3 vision: no attention weights".into()))?;
    let w = ctx.create_device_buffer(bytes.len() as u64).map_err(be)?;
    ctx.upload(&w, 0, &bytes).map_err(be)?;
    Ok((w, ty))
}

impl Lfm3VkEncoder {
    pub fn load(mmproj_path: impl AsRef<Path>) -> Result<Self, EngineError> {
        let cpu = Lfm3VisionEncoder::load(mmproj_path)?;
        let hd = cpu.n_embd / cpu.n_head;
        if !matches!(hd, 64 | 72 | 96) {
            return Err(EngineError::Unsupported(format!(
                "GPU encoder supports head_dim 64, 72 and 96, got {hd}"
            )));
        }
        let ctx = VkContext::new_light().map_err(be)?;
        let g = Arc::clone(&cpu.g);
        let lin = |l: &Lin| up_lin(&ctx, &g, &[l], false, false);
        let mut blocks = Vec::with_capacity(cpu.blocks.len());
        for b in &cpu.blocks {
            let mixer = match &b.mixer {
                Mixer::Conv { proj, spatial, out } => VMixer::Conv {
                    proj: lin(proj)?,
                    spatial: up_vec(&ctx, spatial)?,
                    out: lin(out)?,
                },
                Mixer::Attn {
                    q,
                    k,
                    v,
                    out,
                    q_norm,
                    k_norm,
                } => {
                    let (qkv, ty) = up_qkv(&ctx, &g, [q, k, v], cpu.n_head, cpu.n_head_kv)?;
                    VMixer::Attn {
                        qkv,
                        ty,
                        out: lin(out)?,
                        q_norm: up_vec(&ctx, q_norm)?,
                        k_norm: up_vec(&ctx, k_norm)?,
                    }
                }
            };
            blocks.push(VBlock {
                ln1: up_vec(&ctx, &b.ln1)?,
                ln2: up_vec(&ctx, &b.ln2)?,
                mixer,
                gate: lin(&b.gate)?,
                up: lin(&b.up)?,
                down: lin(&b.down)?,
            });
        }
        Ok(Self {
            proj_norm: (up_vec(&ctx, &cpu.proj_norm.0)?, up_vec(&ctx, &cpu.proj_norm.1)?),
            mm0: lin(&cpu.mm0)?,
            mm2: lin(&cpu.mm2)?,
            blocks,
            cpu,
            ctx,
        })
    }

    pub fn cpu(&self) -> &Lfm3VisionEncoder {
        &self.cpu
    }

    fn begin(&self) -> Result<Recorder<'_>, EngineError> {
        let mut rec = self.ctx.try_begin().map_err(be)?;
        rec.set_defer_barriers(true);
        // 8-bit activations cost too much precision in vision encoders (see `vision_vk.rs`).
        rec.set_mmq(false);
        Ok(rec)
    }

    /// Same contract as `Lfm3VisionEncoder::encode`.
    pub fn encode(&self, chw: &[f32], h: usize, w: usize) -> Result<VisionEmbeds, EngineError> {
        let cpu = &self.cpu;
        let (hid0, ph, pw) = cpu.embed(chw, h, w)?;
        let (d, nh, n, ff) = (cpu.n_embd, cpu.n_head, ph * pw, cpu.n_ff);
        let hd = d / nh;
        let ctx = &self.ctx;
        // The tiled matmul kernels read whole tiles, so every buffer is padded past its last row.
        const PAD_ELEMS: usize = 256 * 4096;
        let mk = |elems: usize| ctx.create_device_buffer(((elems + PAD_ELEMS) * 4) as u64).map_err(be);
        let hid = mk(n * d)?;
        let xn = mk(n * d)?;
        let wide = mk(n * 3 * d)?;
        let mid = mk(n * d)?;
        let o = mk(n * d)?;
        let gate = mk(n * ff)?;
        let up = mk(n * ff)?;
        let act = mk(n * ff)?;
        let pos = mk(2 * n)?;
        ctx.upload(&hid, 0, bytemuck::cast_slice(&hid0)).map_err(be)?;
        let pos_data: Vec<u32> = (0..n).flat_map(|t| [(t / pw) as u32, (t % pw) as u32]).collect();
        ctx.upload(&pos, 0, bytemuck::cast_slice(&pos_data)).map_err(be)?;

        let (nn, dd, eps) = (n as u32, d as u32, cpu.eps);
        // One submit per block keeps each one far from the driver's job timeout on large images.
        for b in &self.blocks {
            let mut rec = self.begin()?;
            rec.rms_norm_batch(&hid, 0, &b.ln1, 0, &xn, 0, dd, eps, nn);
            rec.barrier();
            let out = match &b.mixer {
                VMixer::Conv { proj, spatial, out } => {
                    GemmaVkEncoder::lin(&mut rec, proj, &xn, 0, &act, &wide, 0, nn);
                    rec.conv2d_dw_gate(&wide, spatial, &mid, dd, pw as u32, ph as u32);
                    out
                }
                VMixer::Attn {
                    qkv,
                    ty,
                    out,
                    q_norm,
                    k_norm,
                } => {
                    rec.qmm(*ty, qkv, 0, &xn, 0, &wide, 0, dd, 3 * dd, nn);
                    rec.barrier();
                    for (part, norm) in [(0, q_norm), (d, k_norm)] {
                        for head in 0..nh {
                            let off = (part + head * hd) as u64;
                            rec.rms_norm_batch_strided(&wide, off, norm, 0, &wide, off, hd as u32, 3 * dd, eps, nn);
                        }
                    }
                    rec.barrier();
                    rec.rope_vision(&wide, &pos, nn, nh as u32, hd as u32, dd, ROPE_BASE);
                    rec.barrier();
                    rec.attention_bidir(&wide, &mid, nn, nh as u32, hd as u32, dd, 1.0 / (hd as f32).sqrt());
                    out
                }
            };
            rec.barrier();
            GemmaVkEncoder::lin(&mut rec, out, &mid, 0, &act, &o, 0, nn);
            rec.add(&hid, 0, &o, 0, nn * dd);
            rec.barrier();
            rec.rms_norm_batch(&hid, 0, &b.ln2, 0, &xn, 0, dd, eps, nn);
            rec.barrier();
            GemmaVkEncoder::lin(&mut rec, &b.gate, &xn, 0, &act, &gate, 0, nn);
            GemmaVkEncoder::lin(&mut rec, &b.up, &xn, 0, &act, &up, 0, nn);
            // One dispatch covers at most 65535 workgroups of 256 values.
            let step = 65535 * 256 / ff;
            for t in (0..n).step_by(step) {
                let off = (t * ff) as u64;
                rec.swiglu(&gate, off, &up, off, &act, off, ((n - t).min(step) * ff) as u32);
            }
            rec.barrier();
            GemmaVkEncoder::lin(&mut rec, &b.down, &act, 0, &gate, &o, 0, nn);
            rec.add(&hid, 0, &o, 0, nn * dd);
            rec.barrier();
            rec.finish_and_wait().map_err(be)?;
        }
        let mut rec = self.begin()?;
        rec.layernorm_rows(&hid, 0, &self.proj_norm.0, &self.proj_norm.1, &xn, 0, dd, nn, PROJ_EPS);
        rec.barrier();
        let mut normed = vec![0f32; n * d];
        rec.finish_and_read(&mut [(&xn, 0, bytemuck::cast_slice_mut(&mut normed))])
            .map_err(be)?;

        let nm = n / 4;
        ctx.upload(&hid, 0, bytemuck::cast_slice(&cpu.merge(&normed, ph, pw))).map_err(be)?;
        let mid = mk(nm * self.mm0.m as usize)?;
        let y = mk(nm * self.mm2.m as usize)?;
        // Uploads wait for the open recorder, so this one comes before `begin`.
        let zero = up_vec(ctx, &[0.0])?;
        let mut rec = self.begin()?;
        GemmaVkEncoder::lin(&mut rec, &self.mm0, &hid, 0, &act, &mid, 0, nm as u32);
        rec.bias_act_mode(&mid, 0, &zero, nm as u32 * self.mm0.m, 1, ACT_GELU_ERF);
        rec.barrier();
        GemmaVkEncoder::lin(&mut rec, &self.mm2, &mid, 0, &act, &y, 0, nm as u32);
        let mut out = vec![0f32; nm * cpu.n_out()];
        rec.finish_and_read(&mut [(&y, 0, bytemuck::cast_slice_mut(&mut out))])
            .map_err(be)?;
        Ok(VisionEmbeds::new(
            (ph / 2, pw / 2),
            out.chunks(cpu.n_out()).map(<[f32]>::to_vec).collect(),
            Vec::new(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The GPU encoder reproduces the CPU one. `ROBIGUS_TEST_LFM3_MMPROJ` = the projector (skipped without it).
    #[test]
    fn gpu_encoder_matches_cpu_encoder() {
        let Some(path) = std::env::var_os("ROBIGUS_TEST_LFM3_MMPROJ") else {
            return;
        };
        let _g = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = Lfm3VkEncoder::load(path).unwrap();
        for (h, w) in [(96usize, 160usize), (320, 256)] {
            let chw: Vec<f32> = (0..3 * h * w)
                .map(|i| {
                    let (c, y, x) = (i / (h * w), i / w % h, i % w);
                    ((x * 7 + y * 3 + c * 50) % 255) as f32 / 127.5 - 1.0
                })
                .collect();
            let a = gpu.cpu().encode(&chw, h, w).unwrap();
            let b = gpu.encode(&chw, h, w).unwrap();
            assert_eq!((a.grid, a.main.len()), (b.grid, h * w / 1024));
            let (mut dot, mut nx, mut ny) = (0f64, 0f64, 0f64);
            for (r, s) in a.main.iter().flatten().zip(b.main.iter().flatten()) {
                dot += (*r as f64) * (*s as f64);
                nx += (*r as f64).powi(2);
                ny += (*s as f64).powi(2);
            }
            let cos = dot / (nx.sqrt() * ny.sqrt());
            eprintln!("{h}x{w}: cosine {cos:.6}, sum {:.4}", a.main.iter().flatten().sum::<f32>());
            assert!(cos > 0.9995, "{h}x{w}: cosine {cos}");
        }
    }
}

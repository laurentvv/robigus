//! LFM3-VL vision encoder (`clip` mmproj, projector `lfm3vl`), CPU reference version (llama.cpp
//! `tools/mtmd/models/lfm3vl.cpp`):
//! - 16x16 patches in raster order (the two temporal kernels summed), RMS norm
//! - pre-RMS-norm blocks: a gated depthwise 3x3 convolution over the patch grid, or attention with grouped K/V heads,
//!   QK-norm and the 2D rotary positions of Qwen3-VL (base 1e6); then a SiLU-gated FFN
//! - LayerNorm, 2x2 patch merge, `mm.0`, GELU (erf), `mm.2`: one decoder-width embedding per 2x2 patches

use crate::asr::{gelu_erf, layer_norm};
use crate::exec::EngineError;
use crate::vision::{dot, VisionEmbeds};
use crate::vision_gemma::Lin;
use rayon::prelude::*;
use robigus_gguf::GgufFile;
use std::path::Path;
use std::sync::Arc;

const PATCH: usize = 16;
const PATCH_TAPS: usize = 3 * PATCH * PATCH;
/// Pixels per side of one output embedding (patch 16 x merge 2).
const ALIGN: usize = 2 * PATCH;
/// llama.cpp's cap on the embeddings of one image.
const MAX_TOKENS: usize = 4096;
pub(crate) const ROPE_BASE: f32 = 1e6;
pub(crate) const PROJ_EPS: f32 = 1e-6;

pub(crate) enum Mixer {
    /// `spatial`: 9 taps per channel.
    Conv { proj: Lin, spatial: Vec<f32>, out: Lin },
    Attn {
        q: Lin,
        k: Lin,
        v: Lin,
        out: Lin,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
    },
}

pub(crate) struct Block {
    pub ln1: Vec<f32>,
    pub ln2: Vec<f32>,
    pub mixer: Mixer,
    pub gate: Lin,
    pub up: Lin,
    pub down: Lin,
}

pub struct Lfm3VisionEncoder {
    pub(crate) g: Arc<GgufFile>,
    pub(crate) n_embd: usize,
    pub(crate) n_head: usize,
    pub(crate) n_head_kv: usize,
    pub(crate) n_ff: usize,
    pub(crate) eps: f32,
    min_pixels: usize,
    max_pixels: usize,
    patch_w: Vec<f32>, // [n_embd][3*16*16]
    embd_norm: Vec<f32>,
    pub(crate) blocks: Vec<Block>,
    pub(crate) proj_norm: (Vec<f32>, Vec<f32>),
    pub(crate) mm0: Lin,
    pub(crate) mm2: Lin,
}

fn bad(m: impl std::fmt::Display) -> EngineError {
    EngineError::Unsupported(format!("lfm3 vision: {m}"))
}

fn vec_of(g: &GgufFile, name: &str, len: usize) -> Result<Vec<f32>, EngineError> {
    let t = g.tensor(name).ok_or_else(|| bad(format!("missing {name}")))?;
    let v = g.tensor_to_f32(t);
    if v.len() != len {
        return Err(bad(format!("{name} has {} values, expected {len}", v.len())));
    }
    Ok(v)
}

fn rms_norm_rows(x: &mut [f32], width: usize, w: &[f32], eps: f32) {
    x.par_chunks_mut(width).for_each(|r| rms_norm(r, w, eps));
}

fn rms_norm(r: &mut [f32], w: &[f32], eps: f32) {
    let inv = 1.0 / (r.iter().map(|v| v * v).sum::<f32>() / r.len() as f32 + eps).sqrt();
    r.iter_mut().zip(w).for_each(|(v, g)| *v *= inv * g);
}

impl Lfm3VisionEncoder {
    pub fn is_lfm3(g: &GgufFile) -> bool {
        g.get_str("clip.vision.projector_type").or_else(|| g.get_str("clip.projector_type")) == Some("lfm3vl")
    }

    pub fn load(mmproj_path: impl AsRef<Path>) -> Result<Self, EngineError> {
        let g = Arc::new(GgufFile::open(mmproj_path).map_err(|e| EngineError::Gguf(e.to_string()))?);
        if !Self::is_lfm3(&g) {
            return Err(bad("the projector is not lfm3vl"));
        }
        let key = |k: &str| g.get_u64(&format!("clip.vision.{k}")).map(|v| v as usize);
        let need = |k: &str| key(k).filter(|&v| v > 0).ok_or_else(|| bad(format!("missing clip.vision.{k}")));
        let (d, nh, nkv) = (
            need("embedding_length")?,
            need("attention.head_count")?,
            need("attention.head_count_kv")?,
        );
        let (n_blk, n_ff) = (need("block_count")?, need("feed_forward_length")?);
        let (min_pixels, max_pixels) = (need("image_min_pixels")?, need("image_max_pixels")?);
        if key("patch_size") != Some(PATCH)
            || key("spatial_merge_size") != Some(2)
            || !d.is_multiple_of(nh)
            || !(d / nh).is_multiple_of(4)
            || !nh.is_multiple_of(nkv)
            || g.get_str("clip.vision.image_resize_algo") != Some("bicubic")
        {
            return Err(bad("unexpected geometry or resize filter"));
        }
        let hd = d / nh;
        let mut patch_w = vec_of(&g, "v.patch_embd.weight", d * PATCH_TAPS)?;
        if g.tensor("v.patch_embd.weight.1").is_some() {
            let second = vec_of(&g, "v.patch_embd.weight.1", d * PATCH_TAPS)?;
            patch_w.iter_mut().zip(second).for_each(|(a, b)| *a += b);
        }
        let lin = |base: String, k: usize, m: usize| -> Result<Lin, EngineError> {
            let l = Lin::load(&g, &base, false)?;
            l.check(&base, k, Some(m))?;
            Ok(l)
        };
        let mut blocks = Vec::with_capacity(n_blk);
        for i in 0..n_blk {
            let p = |s: &str| format!("v.blk.{i}.{s}");
            let mixer = if g.tensor(&p("conv2d_in_proj.weight")).is_some() {
                Mixer::Conv {
                    proj: lin(p("conv2d_in_proj"), d, 3 * d)?,
                    spatial: vec_of(&g, &p("conv2d_spatial.weight"), 9 * d)?,
                    out: lin(p("conv2d_out_proj"), d, d)?,
                }
            } else {
                Mixer::Attn {
                    q: lin(p("attn_q"), d, d)?,
                    k: lin(p("attn_k"), d, nkv * hd)?,
                    v: lin(p("attn_v"), d, nkv * hd)?,
                    out: lin(p("attn_out"), d, d)?,
                    q_norm: vec_of(&g, &p("attn_q_norm.weight"), hd)?,
                    k_norm: vec_of(&g, &p("attn_k_norm.weight"), hd)?,
                }
            };
            blocks.push(Block {
                ln1: vec_of(&g, &p("ln1.weight"), d)?,
                ln2: vec_of(&g, &p("ln2.weight"), d)?,
                mixer,
                gate: lin(p("ffn_gate"), d, n_ff)?,
                up: lin(p("ffn_up"), d, n_ff)?,
                down: lin(p("ffn_down"), n_ff, d)?,
            });
        }
        let mm0 = Lin::load(&g, "mm.0", false)?;
        let mid = mm0.check("mm.0", 4 * d, None)?;
        let mm2 = Lin::load(&g, "mm.2", false)?;
        mm2.check("mm.2", mid, None)?;
        Ok(Self {
            n_embd: d,
            n_head: nh,
            n_head_kv: nkv,
            n_ff,
            eps: g.get_f64("clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-5) as f32,
            min_pixels,
            max_pixels: max_pixels.min(MAX_TOKENS * ALIGN * ALIGN),
            patch_w,
            embd_norm: vec_of(&g, "v.embedding_norm.weight", d)?,
            blocks,
            proj_norm: (vec_of(&g, "mm.input_norm.weight", d)?, vec_of(&g, "mm.input_norm.bias", d)?),
            mm0,
            mm2,
            g,
        })
    }

    pub fn n_out(&self) -> usize {
        self.mm2.dims().1
    }

    /// The size an image is resized to: multiples of 32 near its own size, within the model's pixel limits and
    /// `max_tokens` embeddings (transformers' `smart_resize`).
    fn target_size(&self, w: usize, h: usize, max_tokens: usize) -> (usize, usize) {
        let f = ALIGN as f64;
        let (wf, hf) = (w as f64, h as f64);
        let max = self.max_pixels.min(max_tokens.max(1) * ALIGN * ALIGN);
        let min = self.min_pixels.min(max);
        let (mut w2, mut h2) = ((wf / f).round_ties_even() as usize, (hf / f).round_ties_even() as usize);
        if w2 * h2 * ALIGN * ALIGN > max {
            let beta = (hf * wf / max as f64).sqrt();
            (w2, h2) = ((wf / beta / f).floor() as usize, (hf / beta / f).floor() as usize);
        } else if w2 * h2 * ALIGN * ALIGN < min {
            let beta = (min as f64 / (hf * wf)).sqrt();
            (w2, h2) = ((wf * beta / f).ceil() as usize, (hf * beta / f).ceil() as usize);
        }
        // One cell on the short side can push a very thin image over the budget.
        let cells = max / (ALIGN * ALIGN);
        let (w2, h2) = (w2.max(1), h2.max(1));
        let (w2, h2) = if w2 >= h2 {
            (w2.min(cells / h2), h2)
        } else {
            (w2, h2.min(cells / w2))
        };
        (w2.max(1) * ALIGN, h2.max(1) * ALIGN)
    }

    /// Interleaved RGB bytes to the planar normalised `[3][h'][w']` input of `encode`.
    pub fn preprocess(&self, rgb: &[u8], w: usize, h: usize, max_tokens: usize) -> Result<(Vec<f32>, usize, usize), EngineError> {
        if w == 0 || h == 0 || w.checked_mul(h).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) {
            return Err(bad("empty or malformed image"));
        }
        if w.max(h) > 32768 || w as u64 * h as u64 > (256 << 20) {
            return Err(bad(format!("image of {w}x{h} pixels is too large")));
        }
        let (w2, h2) = self.target_size(w, h, max_tokens);
        let resized = if (w2, h2) == (w, h) {
            rgb.to_vec()
        } else {
            crate::vision_gemma::resize_pillow(rgb, w, h, w2, h2, true)
        };
        let mut chw = vec![0f32; 3 * h2 * w2];
        for (i, px) in resized.chunks_exact(3).enumerate() {
            for c in 0..3 {
                chw[c * h2 * w2 + i] = (px[c] as f32 / 255.0 - 0.5) / 0.5;
            }
        }
        Ok((chw, h2, w2))
    }

    /// Normed patch embeddings in raster order, with the patch grid (rows, columns).
    pub(crate) fn embed(&self, chw: &[f32], h: usize, w: usize) -> Result<(Vec<f32>, usize, usize), EngineError> {
        if h == 0 || w == 0 || !h.is_multiple_of(ALIGN) || !w.is_multiple_of(ALIGN) || chw.len() != 3 * h * w {
            return Err(bad(format!("image {w}x{h}: sides must be multiples of {ALIGN}")));
        }
        let (ph, pw) = (h / PATCH, w / PATCH);
        let d = self.n_embd;
        let mut hid = vec![0f32; ph * pw * d];
        hid.par_chunks_mut(d).enumerate().for_each(|(t, row)| {
            let (py, px) = (t / pw, t % pw);
            let mut patch = [0f32; PATCH_TAPS];
            for c in 0..3 {
                for ky in 0..PATCH {
                    let src = &chw[(c * h + py * PATCH + ky) * w + px * PATCH..][..PATCH];
                    patch[(c * PATCH + ky) * PATCH..][..PATCH].copy_from_slice(src);
                }
            }
            for (o, v) in row.iter_mut().enumerate() {
                *v = dot(&self.patch_w[o * PATCH_TAPS..(o + 1) * PATCH_TAPS], &patch);
            }
            rms_norm(row, &self.embd_norm, self.eps);
        });
        Ok((hid, ph, pw))
    }

    /// Raster-order rows with the four patches of every 2x2 window made consecutive (rows of `4 * n_embd`).
    pub(crate) fn merge(&self, hid: &[f32], ph: usize, pw: usize) -> Vec<f32> {
        let d = self.n_embd;
        let mut out = Vec::with_capacity(hid.len());
        for by in (0..ph).step_by(2) {
            for bx in (0..pw).step_by(2) {
                for (y, x) in [(by, bx), (by, bx + 1), (by + 1, bx), (by + 1, bx + 1)] {
                    out.extend_from_slice(&hid[(y * pw + x) * d..][..d]);
                }
            }
        }
        out
    }

    pub fn encode(&self, chw: &[f32], h: usize, w: usize) -> Result<VisionEmbeds, EngineError> {
        let (mut hid, ph, pw) = self.embed(chw, h, w)?;
        let (d, n) = (self.n_embd, ph * pw);
        for b in &self.blocks {
            let mut x = hid.clone();
            rms_norm_rows(&mut x, d, &b.ln1, self.eps);
            let y = match &b.mixer {
                Mixer::Conv { proj, spatial, out } => {
                    let p = proj.apply(&self.g, &x, n);
                    let c = self.gated_conv(&p, spatial, ph, pw);
                    out.apply(&self.g, &c, n)
                }
                Mixer::Attn {
                    q,
                    k,
                    v,
                    out,
                    q_norm,
                    k_norm,
                } => {
                    let q = self.positioned(q.apply(&self.g, &x, n), self.n_head, q_norm, pw);
                    let k = self.positioned(k.apply(&self.g, &x, n), self.n_head_kv, k_norm, pw);
                    let v = v.apply(&self.g, &x, n);
                    out.apply(&self.g, &self.attention(&q, &k, &v, n), n)
                }
            };
            hid.par_iter_mut().zip(y).for_each(|(a, b)| *a += b);
            let mut x = hid.clone();
            rms_norm_rows(&mut x, d, &b.ln2, self.eps);
            let mut act = b.gate.apply(&self.g, &x, n);
            let up = b.up.apply(&self.g, &x, n);
            act.par_iter_mut().zip(up).for_each(|(g, u)| *g = *g / (1.0 + (-*g).exp()) * u);
            let y = b.down.apply(&self.g, &act, n);
            hid.par_iter_mut().zip(y).for_each(|(a, b)| *a += b);
        }
        let (nw, nb) = &self.proj_norm;
        hid.par_chunks_mut(d)
            .for_each(|r| r.copy_from_slice(&layer_norm(r, nw, nb, PROJ_EPS)));
        let nm = n / 4;
        let mut y = self.mm0.apply(&self.g, &self.merge(&hid, ph, pw), nm);
        y.par_iter_mut().for_each(|v| *v = gelu_erf(*v));
        let y = self.mm2.apply(&self.g, &y, nm);
        Ok(VisionEmbeds::new(
            (ph / 2, pw / 2),
            y.chunks(self.n_out()).map(<[f32]>::to_vec).collect(),
            Vec::new(),
        ))
    }

    /// `b * conv3x3(a * c)` per channel for projected rows `[a | b | c]`, zeros outside the grid.
    fn gated_conv(&self, p: &[f32], w: &[f32], ph: usize, pw: usize) -> Vec<f32> {
        let d = self.n_embd;
        let mut out = vec![0f32; ph * pw * d];
        out.par_chunks_mut(d).enumerate().for_each(|(t, row)| {
            let (y, x) = (t / pw, t % pw);
            for i in 0..3 {
                for j in 0..3 {
                    let (yy, xx) = (y + i, x + j);
                    if yy == 0 || yy > ph || xx == 0 || xx > pw {
                        continue;
                    }
                    let src = &p[((yy - 1) * pw + xx - 1) * 3 * d..][..3 * d];
                    for (ch, o) in row.iter_mut().enumerate() {
                        *o += w[ch * 9 + i * 3 + j] * src[ch] * src[2 * d + ch];
                    }
                }
            }
            let mid = &p[t * 3 * d + d..][..d];
            row.iter_mut().zip(mid).for_each(|(o, m)| *o *= m);
        });
        out
    }

    /// QK-norm and 2D rotary positions on rows of `heads` heads: the first half of the pairs turns with the patch row,
    /// the second with the column.
    fn positioned(&self, mut x: Vec<f32>, heads: usize, norm: &[f32], pw: usize) -> Vec<f32> {
        let hd = self.n_embd / self.n_head;
        let (half, quarter) = (hd / 2, hd / 4);
        x.par_chunks_mut(heads * hd).enumerate().for_each(|(t, row)| {
            let (py, px) = (t / pw, t % pw);
            for head in row.chunks_mut(hd) {
                rms_norm(head, norm, self.eps);
                for p in 0..half {
                    let (pos, j) = if p < quarter { (py, p) } else { (px, p - quarter) };
                    let (s, c) = (pos as f32 * ROPE_BASE.powf(-(j as f32) / quarter as f32)).sin_cos();
                    let (a, b) = (head[p], head[p + half]);
                    head[p] = a * c - b * s;
                    head[p + half] = a * s + b * c;
                }
            }
        });
        x
    }

    fn attention(&self, q: &[f32], k: &[f32], v: &[f32], n: usize) -> Vec<f32> {
        let (d, nh) = (self.n_embd, self.n_head);
        let hd = d / nh;
        let kv = self.n_head_kv * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0f32; n * d];
        out.par_chunks_mut(d).enumerate().for_each(|(t, row)| {
            let mut sc = vec![0f32; n];
            for (head, o) in row.chunks_mut(hd).enumerate() {
                let kh = head * self.n_head_kv / nh * hd;
                let qh = &q[t * d + head * hd..][..hd];
                let mut mx = f32::NEG_INFINITY;
                for (s, sv) in sc.iter_mut().enumerate() {
                    *sv = dot(qh, &k[s * kv + kh..][..hd]) * scale;
                    mx = mx.max(*sv);
                }
                let mut den = 0f32;
                for s in &mut sc {
                    *s = (*s - mx).exp();
                    den += *s;
                }
                for (s, p) in sc.iter().enumerate() {
                    let vh = &v[s * kv + kh..][..hd];
                    o.iter_mut().zip(vh).for_each(|(o, x)| *o += p / den * x);
                }
            }
        });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encoder() -> Option<Lfm3VisionEncoder> {
        std::env::var_os("ROBIGUS_TEST_LFM3_MMPROJ").map(|p| Lfm3VisionEncoder::load(p).unwrap())
    }

    /// Corner values and sums printed by llama.cpp's `llama-mtmd-debug -p encode --image gray|cb -n 256` (CPU, Q8_0
    /// projector) on the same images. `ROBIGUS_TEST_LFM3_MMPROJ` = the projector (skipped without it).
    #[test]
    fn matches_llamacpp_embeddings() {
        let Some(enc) = encoder() else {
            return;
        };
        let n = 256;
        let gray = vec![0.5f32; 3 * n * n];
        let board: Vec<f32> = (0..3 * n * n).map(|i| 1.0 - ((i / n % n + i % n) % 2) as f32).collect();
        // First three values of the first three and the last three embeddings.
        type Corners = [[f32; 3]; 6];
        let cases: [(&str, Vec<f32>, f32, Corners); 2] = [
            (
                "gray",
                gray,
                -73.703_26,
                [
                    [0.0096, 0.0090, 0.0198],
                    [0.0252, 0.0052, -0.0102],
                    [0.0337, -0.0252, -0.0087],
                    [0.0234, 0.0038, 0.0017],
                    [0.0256, 0.0032, 0.0022],
                    [0.0099, 0.0208, -0.0105],
                ],
            ),
            (
                "checkerboard",
                board,
                -37.747_16,
                [
                    [0.0443, 0.0202, 0.0084],
                    [0.0287, 0.0206, -0.0030],
                    [0.0214, 0.0262, -0.0053],
                    [0.0269, -0.0059, 0.0173],
                    [0.0289, -0.0045, 0.0107],
                    [0.0639, -0.0153, -0.0186],
                ],
            ),
        ];
        for (name, img, sum, corners) in cases {
            let e = enc.encode(&img, n, n).unwrap();
            assert_eq!((e.grid, e.main.len()), ((8, 8), 64));
            let total: f32 = e.main.iter().flatten().sum();
            let mut worst = 0f32;
            for (row, want) in [0, 1, 2, 61, 62, 63].into_iter().zip(corners) {
                eprintln!("{name} {row}: {:?} / {want:?}", &e.main[row][..3]);
                for (a, b) in e.main[row].iter().zip(want) {
                    worst = worst.max((a - b).abs());
                }
            }
            eprintln!("{name}: sum {total} / {sum}, worst corner difference {worst}");
            assert!(worst < 0.004, "{name}: {worst}");
            assert!((total - sum).abs() < 4.0, "{name}: sum {total}, llama.cpp {sum}");
        }
    }

    #[test]
    fn target_size_follows_the_reference_rule() {
        let Some(enc) = encoder() else {
            return;
        };
        // Rounded to 32, scaled up to 65536 pixels, or shrunk into the token budget.
        assert_eq!(enc.target_size(1000, 600, 4096), (992, 608));
        assert_eq!(enc.target_size(64, 64, 4096), (256, 256));
        let (w, h) = enc.target_size(4000, 3000, 1024);
        assert!(w * h <= 1024 * 1024 && w > h, "{w}x{h}");
        for (w, h) in [(1, 30_000), (30_000, 1), (3, 5)] {
            let (w2, h2) = enc.target_size(w, h, 1024);
            assert!(w2 >= 32 && h2 >= 32 && w2 * h2 <= 1024 * 1024, "{w}x{h} -> {w2}x{h2}");
        }
    }
}

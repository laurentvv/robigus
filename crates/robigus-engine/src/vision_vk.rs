//! Vulkan version of the Qwen3-VL vision encoder: the patch embedding stays on the CPU (a 0.6 GFLOP
//! matmul), the 24 transformer blocks, the DeepStack taps and the patch merger run on the GPU.
//! Numerically the same pipeline as `Qwen3VlEncoder` (checked against it in the tests).
//!
//! Its work buffers are taken once, when the encoder is created with the model it belongs to (`load_pooled`), not for each
//! image: next to a model that fills the card, Windows only lets a process allocate while it loads (see `robigus_vk`'s
//! `vram_usage`), so memory left free for the first picture cannot be had any more then.

use crate::exec::EngineError;
use crate::vision::{Qwen3VlEncoder, VisionEmbeds, SCRATCH_BYTES};
use robigus_gguf::{GgufFile, TensorInfo};
use robigus_vk::{Buffer, VkContext, WType};
use std::path::Path;
use std::sync::{Arc, Mutex};

/// Longest patch sequence the GPU encoder accepts (the attention streams keys, so this only bounds memory).
pub const MAX_PATCHES: usize = 16384;
/// Above this many patches each transformer block is its own GPU submit.
const SPLIT_PATCHES: usize = 2048;
/// The tiled matmul kernels read whole tiles, so every work buffer is padded past its last row.
const PAD_ELEMS: usize = 256 * 4096;
/// Fewest decoder tokens of work buffers worth holding between two images; below, they are allocated for each image.
pub const MIN_POOL_TOKENS: usize = 64;
/// Left next to the work buffers: the free figure moves between the read and the allocation.
const POOL_MARGIN: u64 = 32 << 20;
/// What `VkContext::new_light` holds as long as the encoder lives (staging, matmul and attention scratch).
const LIGHT_CONTEXT_BYTES: u64 = 80 << 20;

fn be(e: impl ToString) -> EngineError {
    EngineError::Backend(e.to_string())
}

/// A weight matrix as `up_lin` uploads it: `k` inputs and `m` outputs, zero-padded to multiples of 32 where asked.
struct LinShape {
    k: usize,
    m: usize,
    /// Bytes of one padded row, and of all of them.
    row: usize,
    bytes: u64,
}

impl LinShape {
    /// `ti`: `m` rows of `k`. Only float rows can be widened; appended rows are all-zero bytes, which decode to zero in every
    /// weight format.
    fn of(ti: &TensorInfo, pad_rows: bool, pad_cols: bool) -> Option<Self> {
        let elem = match WType::from_ggml(ti.ty).ok()? {
            WType::F32 => 4,
            WType::F16 | WType::BF16 => 2,
            _ => 0,
        };
        let (k, m) = (ti.n_cols(), ti.n_rows());
        let k_pad = if pad_cols && elem > 0 { k.next_multiple_of(32) } else { k };
        let m_pad = if pad_rows { m.next_multiple_of(32) } else { m };
        let row = ti.row_bytes() + (k_pad - k) * elem;
        Some(Self {
            k: k_pad,
            m: m_pad,
            row,
            bytes: row as u64 * m_pad as u64,
        })
    }
}

/// Widths the work buffers of an encode are sized with.
#[derive(Clone, Copy)]
struct Dims {
    /// Hidden width of the encoder.
    d: usize,
    /// Rows of `ffn_up`, padded.
    ffn: usize,
    /// Widest input the merger's first matrix reads.
    fbuf_w: usize,
    /// Width of the embeddings the decoder gets.
    d_out: usize,
    /// DeepStack taps.
    taps: usize,
}

/// Work buffers of one encode, in f32 elements before padding (see `Dims::work`).
#[derive(Clone, Copy)]
struct Work {
    hid: usize,
    xn: usize,
    qkv: usize,
    attn: usize,
    o: usize,
    pos: usize,
    /// One DeepStack tap.
    tap: usize,
    main: usize,
}

impl Dims {
    /// Buffers for an image of `tokens` decoder tokens, 2 x 2 patches each. `encode` uses exactly these.
    fn work(&self, tokens: usize) -> Work {
        let n = tokens * 4;
        Work {
            hid: n * self.d,
            xn: n * self.d,
            qkv: n * self.ffn.max(3 * self.d),
            attn: n * self.d,
            o: (n * self.d).max(tokens * self.fbuf_w),
            pos: 2 * n,
            tap: tokens * self.d_out,
            main: tokens * self.d_out,
        }
    }
}

impl Work {
    /// Every buffer together, padding included.
    fn bytes(&self, taps: usize) -> u64 {
        let fixed = [self.hid, self.xn, self.qkv, self.attn, self.o, self.pos, self.main];
        (fixed.iter().sum::<usize>() + taps * self.tap + PAD_ELEMS * (fixed.len() + taps)) as u64 * 4
    }
}

/// Most decoder tokens of at most `want` whose work buffers fit in the `free` bytes this process can still allocate
/// (`None`: unknown, the planner then leaves `SCRATCH_BYTES` next to the model for them); 0 below `MIN_POOL_TOKENS`.
fn fitting_tokens(dims: &Dims, free: Option<u64>, want: usize) -> usize {
    let room = free.map_or(SCRATCH_BYTES, |f| f.saturating_sub(POOL_MARGIN));
    let bytes = |tokens: usize| dims.work(tokens).bytes(dims.taps);
    let (mut lo, mut hi) = (MIN_POOL_TOKENS, want.max(MIN_POOL_TOKENS));
    if bytes(hi) <= room {
        return hi;
    }
    if bytes(lo) > room {
        return 0;
    }
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if bytes(mid) <= room {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// The work buffers, for images of up to `tokens` decoder tokens (a smaller image uses the start of each).
struct WorkBufs {
    tokens: usize,
    hid: Buffer,
    xn: Buffer,
    qkv: Buffer,
    attn: Buffer,
    o: Buffer,
    pos: Buffer,
    taps: Vec<Buffer>,
    main: Buffer,
}

impl WorkBufs {
    fn alloc(ctx: &Arc<VkContext>, dims: &Dims, tokens: usize) -> Result<Self, EngineError> {
        let w = dims.work(tokens);
        let mk = |elems: usize| ctx.create_device_buffer(((elems + PAD_ELEMS) * 4) as u64).map_err(be);
        let hid = mk(w.hid)?;
        let xn = mk(w.xn)?;
        let qkv = mk(w.qkv)?;
        let attn = mk(w.attn)?;
        let o = mk(w.o)?;
        let pos = mk(w.pos)?;
        let taps = (0..dims.taps).map(|_| mk(w.tap)).collect::<Result<_, _>>()?;
        let main = mk(w.main)?;
        Ok(Self {
            tokens,
            hid,
            xn,
            qkv,
            attn,
            o,
            pos,
            taps,
            main,
        })
    }
}

struct GLin {
    w: Buffer,
    ty: WType,
    k: u32,
    m: u32,
    b: Buffer,
}

struct GBlock {
    ln1_w: Buffer,
    ln1_b: Buffer,
    ln2_w: Buffer,
    ln2_b: Buffer,
    qkv: GLin,
    out: GLin,
    up: GLin,
    down: GLin,
}

struct GDeep {
    block: usize,
    norm_w: Buffer,
    norm_b: Buffer,
    fc1: GLin,
    fc2: GLin,
}

pub struct Qwen3VlVkEncoder {
    cpu: Qwen3VlEncoder,
    ctx: Arc<VkContext>,
    blocks: Vec<GBlock>,
    /// VRAM for one block's four matrices when the blocks live in host memory: reading them over the bus once per tile
    /// of patches would be far slower than one copy per block.
    stage: Option<[Buffer; 4]>,
    deep: Vec<GDeep>,
    post_w: Buffer,
    post_b: Buffer,
    mm0: GLin,
    mm2: GLin,
    dims: Dims,
    /// Work buffers for images of up to `pool_tokens` decoder tokens, taken when the encoder was created; `None` when
    /// none would fit, and each image allocates its own.
    pool: Option<Mutex<WorkBufs>>,
}

fn up_f32(ctx: &Arc<VkContext>, g: &GgufFile, name: &str) -> Result<Buffer, EngineError> {
    let ti = g
        .tensor(name)
        .ok_or_else(|| EngineError::Unsupported(format!("qwen3vl vision: missing {name}")))?;
    let data = g.tensor_to_f32(ti);
    let buf = ctx.create_device_buffer((data.len().max(1) * 4) as u64).map_err(be)?;
    ctx.upload(&buf, 0, bytemuck::cast_slice(&data)).map_err(be)?;
    Ok(buf)
}

/// Uploads a linear layer. Float weights whose input width is not a multiple of 32 (the 8B FFN is 4304 wide) cannot use
/// the batched matmul and would fall back to one matrix-vector dispatch per token (tens of thousands of dispatches in
/// one command buffer, which hangs the GPU for large images), so they are zero-padded: `pad_cols` pads every row to the
/// next multiple of 32 (the producer of the input must write the same padded width), `pad_rows` appends zero rows (and
/// zero bias entries) so a layer feeding a column-padded one produces the padded width, whatever its own format (the
/// Q8_0 file of the 8B keeps `ffn_down` in F16, since 4304 is not a multiple of a block, but quantizes `ffn_up`).
/// `host`: the matrix stays in host memory the GPU can copy from.
fn up_lin(ctx: &Arc<VkContext>, g: &GgufFile, base: &str, pad_rows: bool, pad_cols: bool, host: bool) -> Result<GLin, EngineError> {
    let ti: &TensorInfo = g
        .tensor(&format!("{base}.weight"))
        .ok_or_else(|| EngineError::Unsupported(format!("qwen3vl vision: missing {base}.weight")))?;
    let ty = WType::from_ggml(ti.ty).map_err(|e| EngineError::Unsupported(e.to_string()))?;
    let raw = g.tensor_data(ti);
    let (k, m) = (ti.n_cols(), ti.n_rows());
    let row = ti.row_bytes();
    let LinShape {
        k: k_pad,
        m: m_pad,
        row: row_pad,
        ..
    } = LinShape::of(ti, pad_rows, pad_cols)
        .ok_or_else(|| EngineError::Unsupported(format!("qwen3vl vision: {base}.weight is in a format the encoder cannot pad")))?;
    let mut bias = g.tensor_to_f32(
        g.tensor(&format!("{base}.bias"))
            .ok_or_else(|| EngineError::Unsupported(format!("qwen3vl vision: missing {base}.bias")))?,
    );
    bias.resize(m_pad, 0.0);
    let padded;
    let bytes: &[u8] = if (k_pad, m_pad) == (k, m) {
        raw
    } else {
        if row == 0 || raw.len() < m * row {
            return Err(EngineError::Unsupported(format!("qwen3vl vision: {base}.weight is truncated")));
        }
        let mut v = vec![0u8; row_pad * m_pad];
        for r in 0..m {
            v[r * row_pad..r * row_pad + row].copy_from_slice(&raw[r * row..(r + 1) * row]);
        }
        padded = v;
        &padded
    };
    let w = if host {
        ctx.create_gtt_buffer_from_slice(bytes).map_err(be)?
    } else {
        let w = ctx.create_device_buffer(bytes.len() as u64).map_err(be)?;
        ctx.upload(&w, 0, bytes).map_err(be)?;
        w
    };
    let bb = ctx.create_device_buffer((bias.len().max(1) * 4) as u64).map_err(be)?;
    ctx.upload(&bb, 0, bytemuck::cast_slice(&bias)).map_err(be)?;
    Ok(GLin {
        w,
        ty,
        k: k_pad as u32,
        m: m_pad as u32,
        b: bb,
    })
}

impl Qwen3VlVkEncoder {
    pub fn load(mmproj_path: impl AsRef<Path>) -> Result<Self, EngineError> {
        Self::load_pooled(mmproj_path, 0)
    }

    /// `load`, holding work buffers for images of up to `pool_tokens` decoder tokens (none when that is below
    /// `MIN_POOL_TOKENS`): every image then uses them instead of taking video memory of its own. Call it while the model
    /// the encoder belongs to is being loaded, which is when the card's memory can still be had (see the module notes).
    /// What does not fit is left out: the buffers shrink by halves, and `image_tokens` says what they hold.
    pub fn load_pooled(mmproj_path: impl AsRef<Path>, pool_tokens: usize) -> Result<Self, EngineError> {
        let cpu = Qwen3VlEncoder::load(mmproj_path)?;
        let (d, n_head, _) = cpu.dims();
        let hd = d / n_head;
        if hd != 64 && hd != 72 {
            // The attention kernel is built for these widths (2B/4B and 8B/32B); the caller falls back to the CPU encoder.
            return Err(EngineError::Unsupported(format!(
                "GPU encoder supports head_dim 64 and 72, got {hd}"
            )));
        }
        let ctx = VkContext::new_light().map_err(be)?;
        let g = Arc::clone(cpu.gguf());
        // The encoder runs once per image, the decoder's layers once per token: when the decoder left no room for the
        // whole file, the blocks stay in host memory.
        let host = match std::env::var("ROBIGUS_VISION_HOST").as_deref() {
            Ok("1") => true,
            Ok("0") => false,
            _ => ctx.vram_free().is_some_and(|free| free < g.file_len() + SCRATCH_BYTES),
        };
        let mut blocks = Vec::new();
        for i in 0..cpu.n_blocks() {
            let p = |s: &str| format!("v.blk.{i}.{s}");
            blocks.push(GBlock {
                ln1_w: up_f32(&ctx, &g, &p("ln1.weight"))?,
                ln1_b: up_f32(&ctx, &g, &p("ln1.bias"))?,
                ln2_w: up_f32(&ctx, &g, &p("ln2.weight"))?,
                ln2_b: up_f32(&ctx, &g, &p("ln2.bias"))?,
                qkv: up_lin(&ctx, &g, &p("attn_qkv"), false, false, host)?,
                out: up_lin(&ctx, &g, &p("attn_out"), false, false, host)?,
                up: up_lin(&ctx, &g, &p("ffn_up"), true, false, host)?,
                down: up_lin(&ctx, &g, &p("ffn_down"), false, true, host)?,
            });
        }
        if blocks.iter().any(|b| b.up.m != b.down.k) {
            return Err(EngineError::Unsupported("vision FFN widths do not line up after padding".into()));
        }
        let stage = if host {
            let mk = |f: fn(&GBlock) -> &GLin| {
                let bytes = blocks.iter().map(|b| f(b).w.size()).max().unwrap_or(0);
                ctx.create_device_buffer(bytes).map_err(be)
            };
            Some([mk(|b| &b.qkv)?, mk(|b| &b.out)?, mk(|b| &b.up)?, mk(|b| &b.down)?])
        } else {
            None
        };
        let mut deep = Vec::new();
        for block in cpu.tap_blocks() {
            let p = format!("v.deepstack.{block}");
            deep.push(GDeep {
                block,
                norm_w: up_f32(&ctx, &g, &format!("{p}.norm.weight"))?,
                norm_b: up_f32(&ctx, &g, &format!("{p}.norm.bias"))?,
                fc1: up_lin(&ctx, &g, &format!("{p}.fc1"), false, false, false)?,
                fc2: up_lin(&ctx, &g, &format!("{p}.fc2"), false, false, false)?,
            });
        }
        let mm0 = up_lin(&ctx, &g, "mm.0", false, false, false)?;
        let mm2 = up_lin(&ctx, &g, "mm.2", false, false, false)?;
        let post_w = up_f32(&ctx, &g, "v.post_ln.weight")?;
        let post_b = up_f32(&ctx, &g, "v.post_ln.bias")?;
        let dims = dims_of(&g);
        let pool = Self::take_pool(&ctx, &dims, pool_tokens);
        Ok(Self {
            post_w,
            post_b,
            mm0,
            mm2,
            blocks,
            stage,
            deep,
            cpu,
            ctx,
            dims,
            pool,
        })
    }

    /// Work buffers for the largest image of at most `want` decoder tokens whose buffers fit in what this process can still
    /// allocate; `None` when even `MIN_POOL_TOKENS` do not.
    fn take_pool(ctx: &Arc<VkContext>, dims: &Dims, want: usize) -> Option<Mutex<WorkBufs>> {
        let mut had = ctx.vram_free();
        let mut tokens = fitting_tokens(dims, had, want);
        loop {
            if tokens < MIN_POOL_TOKENS {
                eprintln!(
                    "robigus: image encoder: no video memory for work buffers ({} MiB free); every image allocates its own",
                    had.unwrap_or(0) >> 20
                );
                return None;
            }
            match WorkBufs::alloc(ctx, dims, tokens) {
                Ok(b) => {
                    if tokens < want {
                        eprintln!(
                            "robigus: image encoder: images of {want} tokens need {} MiB of work buffers, {} MiB of video \
                             memory could be had: images are limited to {tokens} tokens ({:.2} megapixels)",
                            dims.work(want).bytes(dims.taps) >> 20,
                            had.unwrap_or(0) >> 20,
                            tokens as f64 * 1024.0 / 1e6
                        );
                    }
                    return Some(Mutex::new(b));
                }
                // Refused after all (the figure moved): fewer buffers may still pass.
                Err(e) if e.is_out_of_memory() => {
                    had = ctx.vram_free();
                    tokens = fitting_tokens(dims, had, tokens - 1);
                }
                Err(e) => {
                    eprintln!("robigus: image encoder without work buffers: {e}");
                    return None;
                }
            }
        }
    }

    /// Most decoder tokens an image may take in this encoder: what its work buffers hold (`usize::MAX` when every image
    /// allocates its own).
    pub fn image_tokens(&self) -> usize {
        self.pool
            .as_ref()
            .map_or(usize::MAX, |p| p.lock().unwrap_or_else(|e| e.into_inner()).tokens)
    }

    /// Video memory the encoder holds between two images: its context, the merger, the staging buffers and the work buffers.
    pub fn vram_bytes(&self) -> u64 {
        let mut b = LIGHT_CONTEXT_BYTES;
        if let Some(s) = &self.stage {
            b += s.iter().map(|x| x.size()).sum::<u64>();
        }
        b += self.deep.iter().map(|d| d.fc1.w.size() + d.fc2.w.size()).sum::<u64>();
        b += self.mm0.w.size() + self.mm2.w.size();
        if let Some(p) = &self.pool {
            let p = p.lock().unwrap_or_else(|e| e.into_inner());
            b += [&p.hid, &p.xn, &p.qkv, &p.attn, &p.o, &p.pos, &p.main]
                .iter()
                .map(|x| x.size())
                .sum::<u64>();
            b += p.taps.iter().map(|t| t.size()).sum::<u64>();
        }
        b
    }

    /// Work buffers an image of `tokens` decoder tokens needs, padding included.
    pub fn work_bytes(&self, tokens: usize) -> u64 {
        self.dims.work(tokens).bytes(self.dims.taps)
    }

    /// What this process can still allocate on the encoder's device, when the driver reports a budget.
    pub fn vram_free(&self) -> Option<u64> {
        self.ctx.vram_free()
    }

    pub fn n_deepstack(&self) -> usize {
        self.deep.len()
    }

    pub fn n_out(&self) -> usize {
        self.cpu.n_out()
    }

    /// Same contract as `Qwen3VlEncoder::encode`; `Unsupported` when the image has more than `MAX_PATCHES` patches, or
    /// needs more decoder tokens than the work buffers hold (`image_tokens`).
    pub fn encode(&self, chw: &[f32], h: usize, w: usize) -> Result<VisionEmbeds, EngineError> {
        let p = self.cpu.embed_patches(chw, h, w)?;
        let n = p.ph * p.pw;
        if n > MAX_PATCHES {
            return Err(EngineError::Unsupported(format!(
                "{n} patches exceed the GPU encoder limit {MAX_PATCHES}"
            )));
        }
        let (d, n_head, eps) = self.cpu.dims();
        let hd = d / n_head;
        let nm = n / 4;
        let d_out = self.cpu.n_out();
        let ctx = &self.ctx;
        // The work buffers (one image at a time) when the image fits in them; buffers of its own otherwise.
        let pooled = self.pool.as_ref().map(|pool| pool.lock().unwrap_or_else(|e| e.into_inner()));
        if let Some(held) = pooled.as_ref().filter(|b| nm > b.tokens) {
            return Err(EngineError::Unsupported(format!(
                "{n} patches need {nm} decoder tokens; this encoder's work buffers hold {}",
                held.tokens
            )));
        }
        let own = match &pooled {
            Some(_) => None,
            None => Some(WorkBufs::alloc(ctx, &self.dims, nm)?),
        };
        let bufs = pooled.as_ref().map(|g| &**g).or(own.as_ref()).expect("work buffers");
        // Values that are never live together share a buffer.
        let WorkBufs {
            hid,
            xn,
            qkv,
            attn,
            o,
            pos,
            taps,
            main,
            ..
        } = bufs;
        let (up, merged, fbuf) = (qkv, xn, o);
        ctx.upload(hid, 0, bytemuck::cast_slice(&p.hid)).map_err(be)?;
        let pos_data: Vec<u32> = p.order.iter().flat_map(|&(r, c)| [r as u32, c as u32]).collect();
        ctx.upload(pos, 0, bytemuck::cast_slice(&pos_data)).map_err(be)?;

        let (nn, dd) = (n as u32, d as u32);
        let mut rec = ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
        rec.set_defer_barriers(true);
        // 8-bit activations cost too much precision here (cosine 0.995 against the CPU encoder on a Q8_0 file).
        rec.set_mmq(false);
        // Diagnostic: ROBIGUS_ENC_BLOCKS=k returns the hidden state after k blocks instead of the embeddings.
        let stop_after: Option<usize> = std::env::var("ROBIGUS_ENC_BLOCKS").ok().and_then(|v| v.parse().ok());
        let n_blocks = self.blocks.len();
        for (bi, b) in self.blocks.iter().enumerate() {
            let lins = [&b.qkv, &b.out, &b.up, &b.down];
            let [w_qkv, w_out, w_up, w_down] = match &self.stage {
                Some(stage) => {
                    for (l, s) in lins.iter().zip(stage) {
                        rec.copy_buf_region(&l.w, 0, s, 0, l.w.size());
                    }
                    stage.each_ref()
                }
                None => lins.map(|l| &l.w),
            };
            rec.layernorm_rows(hid, 0, &b.ln1_w, &b.ln1_b, xn, 0, dd, nn, eps);
            rec.barrier();
            rec.qmm(b.qkv.ty, w_qkv, 0, xn, 0, qkv, 0, b.qkv.k, b.qkv.m, nn);
            rec.barrier();
            rec.bias_act(qkv, 0, &b.qkv.b, nn * 3 * dd, 3 * dd, false);
            rec.barrier();
            rec.rope_vision(qkv, pos, nn, n_head as u32, hd as u32, dd, 10000.0);
            rec.barrier();
            rec.attention_bidir(qkv, attn, nn, n_head as u32, hd as u32, dd, 1.0 / (hd as f32).sqrt());
            rec.barrier();
            rec.qmm(b.out.ty, w_out, 0, attn, 0, o, 0, b.out.k, b.out.m, nn);
            rec.barrier();
            rec.bias_act(o, 0, &b.out.b, nn * dd, dd, false);
            rec.barrier();
            rec.add(hid, 0, o, 0, nn * dd);
            rec.barrier();
            rec.layernorm_rows(hid, 0, &b.ln2_w, &b.ln2_b, xn, 0, dd, nn, eps);
            rec.barrier();
            rec.qmm(b.up.ty, w_up, 0, xn, 0, up, 0, b.up.k, b.up.m, nn);
            rec.barrier();
            rec.bias_act(up, 0, &b.up.b, nn * b.up.m, b.up.m, true);
            rec.barrier();
            rec.qmm(b.down.ty, w_down, 0, up, 0, o, 0, b.down.k, b.down.m, nn);
            rec.barrier();
            rec.bias_act(o, 0, &b.down.b, nn * dd, dd, false);
            rec.barrier();
            rec.add(hid, 0, o, 0, nn * dd);
            rec.barrier();
            // Attention cost grows with the square of the patch count; one submit for all blocks of a big image runs past
            // the driver's job timeout and the GPU is reset mid-flight, so large images submit block by block.
            if n > SPLIT_PATCHES && bi + 1 < n_blocks {
                rec.finish_and_wait().map_err(be)?;
                rec = ctx.try_begin().map_err(|e| EngineError::Backend(e.to_string()))?;
                rec.set_defer_barriers(true);
                rec.set_mmq(false);
            }
            if stop_after == Some(bi + 1) {
                let mut flat = vec![0f32; n * d];
                rec.finish_and_read(&mut [(hid, 0, bytemuck::cast_slice_mut(&mut flat))])
                    .map_err(be)?;
                return Ok(VisionEmbeds::new(
                    (p.ph, p.pw),
                    flat.chunks(d).map(|c| c.to_vec()).collect(),
                    Vec::new(),
                ));
            }
            if let Some(ti) = self.deep.iter().position(|x| x.block == bi) {
                // Four consecutive tokens (one 2x2 group) form one 4d-wide row of `hid`.
                let ds = &self.deep[ti];
                rec.layernorm_rows(hid, 0, &ds.norm_w, &ds.norm_b, merged, 0, 4 * dd, nm as u32, eps);
                rec.barrier();
                rec.qmm(ds.fc1.ty, &ds.fc1.w, 0, merged, 0, fbuf, 0, ds.fc1.k, ds.fc1.m, nm as u32);
                rec.barrier();
                rec.bias_act(fbuf, 0, &ds.fc1.b, nm as u32 * ds.fc1.m, ds.fc1.m, true);
                rec.barrier();
                rec.qmm(ds.fc2.ty, &ds.fc2.w, 0, fbuf, 0, &taps[ti], 0, ds.fc2.k, ds.fc2.m, nm as u32);
                rec.barrier();
                rec.bias_act(&taps[ti], 0, &ds.fc2.b, (nm * d_out) as u32, d_out as u32, false);
                rec.barrier();
            }
        }
        rec.layernorm_rows(hid, 0, &self.post_w, &self.post_b, xn, 0, dd, nn, eps);
        rec.barrier();
        rec.qmm(self.mm0.ty, &self.mm0.w, 0, xn, 0, fbuf, 0, self.mm0.k, self.mm0.m, nm as u32);
        rec.barrier();
        rec.bias_act(fbuf, 0, &self.mm0.b, nm as u32 * self.mm0.m, self.mm0.m, true);
        rec.barrier();
        rec.qmm(self.mm2.ty, &self.mm2.w, 0, fbuf, 0, main, 0, self.mm2.k, self.mm2.m, nm as u32);
        rec.barrier();
        rec.bias_act(main, 0, &self.mm2.b, (nm * d_out) as u32, d_out as u32, false);
        rec.barrier();

        let mut main_out = vec![0f32; nm * d_out];
        let mut tap_out: Vec<Vec<f32>> = self.deep.iter().map(|_| vec![0f32; nm * d_out]).collect();
        {
            let mut reads: Vec<(&Buffer, u64, &mut [u8])> = Vec::with_capacity(1 + taps.len());
            reads.push((main, 0, bytemuck::cast_slice_mut(&mut main_out)));
            for (t, out) in taps.iter().zip(tap_out.iter_mut()) {
                reads.push((t, 0, bytemuck::cast_slice_mut(out)));
            }
            rec.finish_and_read(&mut reads).map_err(be)?;
        }
        let rows = |flat: Vec<f32>| -> Vec<Vec<f32>> { flat.chunks(d_out).map(|c| c.to_vec()).collect() };
        Ok(VisionEmbeds::new(
            (p.ph / 2, p.pw / 2),
            rows(main_out),
            tap_out.into_iter().map(rows).collect(),
        ))
    }
}

/// A weight matrix of `g` as `up_lin` uploads it, 0 when there is none.
fn matrix(g: &GgufFile, name: &str, pad_rows: bool, pad_cols: bool) -> LinShape {
    g.tensor(&format!("{name}.weight"))
        .and_then(|ti| LinShape::of(ti, pad_rows, pad_cols))
        .unwrap_or(LinShape {
            k: 0,
            m: 0,
            row: 0,
            bytes: 0,
        })
}

/// Widths of a `qwen3vl_merger` projector's encoder, from its file: the same ones `load_pooled` uploads with.
fn dims_of(g: &GgufFile) -> Dims {
    let n_blk = g.get_u64("clip.vision.block_count").unwrap_or(24) as usize;
    Dims {
        d: g.get_u64("clip.vision.embedding_length").unwrap_or(1024) as usize,
        ffn: matrix(g, "v.blk.0.ffn_up", true, false).m.max(4),
        fbuf_w: (0..n_blk)
            .map(|i| matrix(g, &format!("v.deepstack.{i}.fc1"), false, false).m)
            .chain([matrix(g, "mm.0", false, false).m, 4])
            .max()
            .unwrap_or(4),
        d_out: matrix(g, "mm.2", false, false).m,
        taps: (0..n_blk)
            .filter(|i| g.tensor(&format!("v.deepstack.{i}.fc1.weight")).is_some())
            .count(),
    }
}

/// VRAM the Vulkan encoder holds between two images next to a decoder whose card is full (its block weights then stay in
/// host memory): its context, the staging buffers of one block, the merger and DeepStack weights and the small vectors.
/// The planner leaves this much next to the decoder (`engine::vision_vram_reserve`), on top of the work buffers.
pub(crate) fn resident_bytes(g: &GgufFile) -> u64 {
    let n_blk = g.get_u64("clip.vision.block_count").unwrap_or(24) as usize;
    let width = g.get_u64("clip.vision.embedding_length").unwrap_or(1024) as usize;
    let widest = |name: &str, pad_rows: bool, pad_cols: bool| {
        (0..n_blk)
            .map(|i| matrix(g, &format!("v.blk.{i}.{name}"), pad_rows, pad_cols).bytes)
            .max()
            .unwrap_or(0)
    };
    let stage = widest("attn_qkv", false, false)
        + widest("attn_out", false, false)
        + widest("ffn_up", true, false)
        + widest("ffn_down", false, true);
    let deep: u64 = (0..n_blk)
        .map(|i| {
            matrix(g, &format!("v.deepstack.{i}.fc1"), false, false).bytes + matrix(g, &format!("v.deepstack.{i}.fc2"), false, false).bytes
        })
        .sum();
    // Per block four norms and their biases, and the biases of its four matrices; the merger's and the DeepStacks' too.
    let vectors = (n_blk * 16 * width * 4) as u64;
    LIGHT_CONTEXT_BYTES + stage + deep + matrix(g, "mm.0", false, false).bytes + matrix(g, "mm.2", false, false).bytes + vectors
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The work buffers grow by the same amount for every decoder token of an image, and what the encoder holds between two
    /// images is read from the projector's tensors. `ROBIGUS_TEST_MMPROJ`: a `qwen3vl_merger` file (skipped without it).
    #[test]
    fn work_and_resident_memory_follow_the_projector() {
        let Some(path) = std::env::var_os("ROBIGUS_TEST_MMPROJ") else {
            return;
        };
        let g = GgufFile::open(std::path::Path::new(&path)).unwrap();
        let dims = dims_of(&g);
        let per_token = dims.work(9).bytes(dims.taps) - dims.work(8).bytes(dims.taps);
        assert_eq!(dims.work(100).bytes(dims.taps) - dims.work(90).bytes(dims.taps), 10 * per_token);
        // A 2048-token image (the server's default limit) fits in what the planner leaves for it.
        assert!(
            dims.work(2048).bytes(dims.taps) <= SCRATCH_BYTES,
            "{}",
            dims.work(2048).bytes(dims.taps)
        );
        let resident = resident_bytes(&g);
        assert!(resident > LIGHT_CONTEXT_BYTES && resident < LIGHT_CONTEXT_BYTES + g.file_len());
    }

    /// The pool takes the most tokens whose buffers fit in the video memory left, not a power of two below.
    #[test]
    fn pool_takes_the_most_tokens_that_fit() {
        let dims = Dims {
            d: 1152,
            ffn: 4320,
            fbuf_w: 4608,
            d_out: 5120,
            taps: 0,
        };
        let bytes = |tokens: usize| dims.work(tokens).bytes(dims.taps);
        assert_eq!(fitting_tokens(&dims, Some(u64::MAX), 2048), 2048);
        assert_eq!(
            fitting_tokens(&dims, None, 2048),
            if bytes(2048) <= SCRATCH_BYTES { 2048 } else { 0 }
        );
        // Room for half a 2048-token image and a good deal more: no halving down to 1024.
        let half = bytes(1024);
        let room = half + (bytes(2048) - half) / 2;
        let t = fitting_tokens(&dims, Some(room + POOL_MARGIN), 2048);
        assert!(t > 1024 && t < 2048, "{t}");
        assert!(bytes(t) <= room && bytes(t + 1) > room, "{t}");
        assert_eq!(fitting_tokens(&dims, Some(bytes(MIN_POOL_TOKENS - 1) + POOL_MARGIN), 2048), 0);
        assert_eq!(
            fitting_tokens(&dims, Some(bytes(MIN_POOL_TOKENS) + POOL_MARGIN), 2048),
            MIN_POOL_TOKENS
        );
        assert_eq!(fitting_tokens(&dims, Some(u64::MAX), 8), MIN_POOL_TOKENS);
    }

    /// The GPU encoder reproduces the CPU encoder (which matches llama.cpp) on a structured image.
    #[test]
    fn gpu_encoder_matches_cpu_encoder() {
        let _g = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let home = std::env::var("HOME").unwrap_or_default();
        // 2B/4B have 64-wide vision heads, 8B has 72-wide heads and a 4304-wide FFN.
        for rel in [
            "models/qwen3-vl-2b/mmproj-Qwen3VL-2B-Instruct-F16.gguf",
            "models/qwen3-vl-8b/mmproj-Qwen3VL-8B-Instruct-F16.gguf",
        ] {
            let p = std::path::PathBuf::from(&home).join(rel);
            if p.exists() {
                check_gpu_matches_cpu(&p);
            }
        }
        // Any other encoder file, such as a quantized one.
        if let Some(p) = std::env::var_os("ROBIGUS_TEST_MMPROJ") {
            check_gpu_matches_cpu(std::path::Path::new(&p));
        }
    }

    fn check_gpu_matches_cpu(p: &std::path::Path) {
        let cpu = Qwen3VlEncoder::load(p).unwrap();
        let gpu = Qwen3VlVkEncoder::load(p).unwrap();
        let cos = |x: &[Vec<f32>], y: &[Vec<f32>]| -> f64 {
            let (mut dot, mut nx, mut ny) = (0f64, 0f64, 0f64);
            for (r, s) in x.iter().flatten().zip(y.iter().flatten()) {
                dot += (*r as f64) * (*s as f64);
                nx += (*r as f64).powi(2);
                ny += (*s as f64).powi(2);
            }
            dot / (nx.sqrt() * ny.sqrt())
        };
        // 96x160 is below one 16-query attention tile row count; 320x256 runs several key tiles and a ragged last one.
        for (h, w) in [(96usize, 160usize), (320usize, 256usize)] {
            let mut chw = vec![0f32; 3 * h * w];
            for c in 0..3 {
                for y in 0..h {
                    for x in 0..w {
                        chw[(c * h + y) * w + x] = ((x * 7 + y * 3 + c * 50) % 255) as f32 / 127.5 - 1.0;
                    }
                }
            }
            let a = cpu.encode(&chw, h, w).unwrap();
            let b = gpu.encode(&chw, h, w).unwrap();
            assert_eq!(a.grid, b.grid);
            assert!(cos(&a.main, &b.main) > 0.9995, "{p:?} {h}x{w} main {}", cos(&a.main, &b.main));
            for (i, (x, y)) in a.deepstack.iter().zip(&b.deepstack).enumerate() {
                assert!(cos(x, y) > 0.9995, "{p:?} {h}x{w} deepstack {i}: {}", cos(x, y));
            }
        }
    }
}

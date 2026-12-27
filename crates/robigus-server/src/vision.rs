//! Image and audio input for chat requests: finds the image parts of OpenAI / Anthropic messages and the OpenAI
//! `input_audio` parts, decodes them (base64 `data:` URLs / Anthropic base64 sources / base64 audio files: the server
//! never fetches URLs on a client's behalf) and marks their place in the rendered prompt.
use base64::Engine as _;
use serde_json::Value;

/// What goes where an image is (the layout of llama.cpp `mtmd`); the engine expands the pad token
/// (`robigus_engine::engine::image_pad_token`) to one token per image embedding.
pub(crate) fn image_marker(arch: &str) -> &'static str {
    match arch {
        "gemma4" => "<|image><|image|><image|>",
        "gemma3" => "<start_of_image><image_soft_token><end_of_image>",
        "lfm3" => "<|vision_start|><|image|><|vision_end|>",
        "muse-glimmer" => "<|image_start|><|patch|><|image_end|>",
        _ => "<|vision_start|><|image_pad|><|vision_end|>",
    }
}
/// Stands for an image in message text until the prompt is rendered. Message text is fenced against special
/// tokens (`LITERAL_OPEN`..`LITERAL_CLOSE`), so the real marker has to be spliced in outside the fence; this
/// private-use character survives the fencing, and is stripped from client text so it cannot be forged.
pub(crate) const IMAGE_PLACEHOLDER: char = '\u{E002}';
/// The same for an audio clip.
pub(crate) const AUDIO_PLACEHOLDER: char = '\u{E003}';

/// What goes where an audio clip is (Gemma 4); the engine expands `<|audio|>` to one token per 40 ms.
pub(crate) fn audio_marker() -> &'static str {
    "<|audio><|audio|><audio|>"
}

/// Replaces the placeholders of a rendered prompt by the real image markers (closing and reopening the
/// literal fence around them).
pub(crate) fn splice_markers(prompt: &str, arch: &str) -> String {
    use robigus_tok::tokenizer::{LITERAL_CLOSE, LITERAL_OPEN};
    prompt
        .replace(IMAGE_PLACEHOLDER, &format!("{LITERAL_CLOSE}{}{LITERAL_OPEN}", image_marker(arch)))
        .replace(AUDIO_PLACEHOLDER, &format!("{LITERAL_CLOSE}{}{LITERAL_OPEN}", audio_marker()))
}

/// Placeholders for the tool tags the server writes into messages (Hermes / Qwen XML dialects). Message text is
/// fenced so nothing in it tokenizes as a special token, but these tags are added tokens the model generates as single
/// ids: `splice_tool_tags` puts them back outside the fence after rendering.
pub(crate) const TOOL_CALL_OPEN: char = '\u{E010}';
pub(crate) const TOOL_CALL_CLOSE: char = '\u{E011}';
pub(crate) const TOOL_RESPONSE_OPEN: char = '\u{E012}';
pub(crate) const TOOL_RESPONSE_CLOSE: char = '\u{E013}';
/// Reasoning tags of earlier assistant turns (Qwen3.5 history layout), also added tokens.
pub(crate) const THINK_OPEN: char = '\u{E014}';
pub(crate) const THINK_CLOSE: char = '\u{E015}';
const TOOL_TAGS: [(char, &str); 6] = [
    (TOOL_CALL_OPEN, "<tool_call>"),
    (TOOL_CALL_CLOSE, "</tool_call>"),
    (TOOL_RESPONSE_OPEN, "<tool_response>"),
    (TOOL_RESPONSE_CLOSE, "</tool_response>"),
    (THINK_OPEN, "<think>"),
    (THINK_CLOSE, "</think>"),
];

fn is_placeholder(c: char) -> bool {
    c == IMAGE_PLACEHOLDER || c == AUDIO_PLACEHOLDER || TOOL_TAGS.iter().any(|(p, _)| *p == c)
}

/// Replaces the tool-tag placeholders of a rendered prompt by the tags, closing and reopening the literal fence around
/// them.
pub(crate) fn splice_tool_tags(prompt: &str) -> String {
    use robigus_tok::tokenizer::{LITERAL_CLOSE, LITERAL_OPEN};
    if !prompt.chars().any(|c| TOOL_TAGS.iter().any(|(p, _)| *p == c)) {
        return prompt.to_string();
    }
    let mut out = String::with_capacity(prompt.len() + 64);
    for c in prompt.chars() {
        match TOOL_TAGS.iter().find(|(p, _)| *p == c) {
            Some((_, tag)) => {
                out.push(LITERAL_CLOSE);
                out.push_str(tag);
                out.push(LITERAL_OPEN);
            }
            None => out.push(c),
        }
    }
    out
}

/// The tool-tag placeholders of message text replaced by the plain tags (for token counting).
pub(crate) fn plain_tool_tags(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 64);
    for c in text.chars() {
        match TOOL_TAGS.iter().find(|(p, _)| *p == c) {
            Some((_, tag)) => out.push_str(tag),
            None => out.push(c),
        }
    }
    out
}

/// Client text with the placeholder characters removed.
pub(crate) fn clean_text(s: &str) -> String {
    s.chars().filter(|&c| !is_placeholder(c)).collect()
}

pub(crate) const MAX_IMAGES: usize = 8;
const MAX_ENCODED_BYTES: usize = 32 << 20;
const MAX_PIXELS: u64 = 64 << 20;
/// Longest side. A 1 x 20,000,000 image is within the pixel cap but its resize intermediates are gigabytes.
const MAX_SIDE: u32 = 16384;

pub(crate) fn is_image_part(p: &Value) -> bool {
    matches!(p.get("type").and_then(|t| t.as_str()), Some("image_url" | "image" | "input_image"))
}

/// OpenAI `{"type": "input_audio", "input_audio": {"data": <base64>, "format": "wav" | "mp3" | "flac" | "ogg"}}`.
pub(crate) fn is_audio_part(p: &Value) -> bool {
    p.get("type").and_then(|t| t.as_str()) == Some("input_audio")
}

fn is_media_part(p: &Value) -> bool {
    is_image_part(p) || is_audio_part(p)
}

const MAX_AUDIO_SECONDS: usize = 300;

/// One image or audio clip of a request, still encoded.
pub(crate) enum Media {
    Image(Vec<u8>),
    /// A WAV, MP3, FLAC, Ogg Vorbis / Opus, AAC-LC / M4A, ALAC or WebM file.
    Audio(Vec<u8>),
}

impl Media {
    pub(crate) fn bytes(&self) -> &[u8] {
        match self {
            Media::Image(b) | Media::Audio(b) => b,
        }
    }
}

/// The file bytes of an `input_audio` part (the container is recognised from the content; `format` is only checked
/// against the supported names).
/// Names accepted for `input_audio.format`. Only a guard: the container is recognised from the content.
const AUDIO_FORMATS: &[&str] = &[
    "wav", "mp3", "flac", "ogg", "oga", "opus", "aac", "m4a", "mp4", "alac", "webm", "weba", "mka",
];

fn audio_part_bytes(p: &Value) -> Result<Vec<u8>, String> {
    let data = p
        .pointer("/input_audio/data")
        .and_then(|d| d.as_str())
        .ok_or("input_audio part without data")?;
    let format = p.pointer("/input_audio/format").and_then(|f| f.as_str()).unwrap_or("wav");
    if !AUDIO_FORMATS.iter().any(|f| format.eq_ignore_ascii_case(f)) {
        return Err(format!(
            "unsupported audio format {format:?}: send WAV, MP3, FLAC, Ogg (Vorbis / Opus), AAC-LC (aac, m4a), ALAC or WebM"
        ));
    }
    decode_b64(&base64::engine::general_purpose::STANDARD, data)
}

/// Decodes an audio file (WAV, MP3, FLAC, Ogg Vorbis / Opus, AAC-LC, ALAC, WebM) to 16 kHz mono samples, at most `MAX_AUDIO_SECONDS` long.
pub(crate) fn decode_audio(bytes: &[u8]) -> Result<Vec<f32>, String> {
    let pcm = robigus_engine::asr::decode_audio_mono_16k(bytes).map_err(|e| e.to_string())?;
    if pcm.is_empty() {
        return Err("empty audio clip".into());
    }
    if pcm.len() > MAX_AUDIO_SECONDS * robigus_engine::audio_gemma::SAMPLE_RATE {
        return Err(format!("audio clips are limited to {MAX_AUDIO_SECONDS} s"));
    }
    Ok(pcm)
}

/// The raw (still encoded) bytes of one image part.
fn part_bytes(p: &Value) -> Result<Vec<u8>, String> {
    let b64_engine = base64::engine::general_purpose::STANDARD;
    let from_data_url = |url: &str| -> Result<Vec<u8>, String> {
        let rest = url
            .strip_prefix("data:")
            .ok_or_else(|| "only base64 data: URLs are accepted for images (the server does not fetch remote URLs)".to_string())?;
        let (meta, data) = rest.split_once(',').ok_or("malformed data: URL")?;
        if !meta.ends_with(";base64") {
            return Err("image data: URLs must be base64 encoded".into());
        }
        decode_b64(&b64_engine, data)
    };
    match p.get("type").and_then(|t| t.as_str()) {
        Some("image_url") => {
            let url = p
                .pointer("/image_url/url")
                .or_else(|| p.get("image_url"))
                .and_then(|u| u.as_str())
                .ok_or("image_url part without a url")?;
            from_data_url(url)
        }
        Some("input_image") => from_data_url(
            p.get("image_url")
                .and_then(|u| u.as_str())
                .ok_or("input_image part without image_url")?,
        ),
        _ => match p.pointer("/source/type").and_then(|t| t.as_str()) {
            Some("base64") => decode_b64(
                &b64_engine,
                p.pointer("/source/data")
                    .and_then(|d| d.as_str())
                    .ok_or("image source without data")?,
            ),
            _ => Err("only base64 image sources are accepted (the server does not fetch remote URLs)".into()),
        },
    }
}

fn decode_b64(e: &base64::engine::GeneralPurpose, data: &str) -> Result<Vec<u8>, String> {
    if data.len() / 4 * 3 > MAX_ENCODED_BYTES {
        return Err(format!("image larger than {} MiB", MAX_ENCODED_BYTES >> 20));
    }
    e.decode(data.trim()).map_err(|_| "image data is not valid base64".to_string())
}

fn collect<'a>(content: &'a Value, out: &mut Vec<&'a Value>) {
    if let Some(parts) = content.as_array() {
        for p in parts {
            if is_media_part(p) {
                out.push(p);
            } else if let Some(inner) = p.get("content") {
                collect(inner, out); // Anthropic tool_result blocks
            }
        }
    }
}

/// Like `collect`, but the images inside `tool_result` blocks first: structured tool dialects render a message's
/// tool results ahead of its own text (see `anthropic_messages_to_chat`), and the image order must follow the markers.
fn collect_results_first<'a>(content: &'a Value, out: &mut Vec<&'a Value>) {
    let Some(parts) = content.as_array() else { return };
    let is_result = |p: &Value| p.get("type").and_then(|t| t.as_str()) == Some("tool_result");
    for p in parts.iter().filter(|p| is_result(p)) {
        if let Some(inner) = p.get("content") {
            collect(inner, out);
        }
    }
    for p in parts.iter().filter(|p| !is_result(p)) {
        if is_media_part(p) {
            out.push(p);
        } else if let Some(inner) = p.get("content") {
            collect(inner, out);
        }
    }
}

/// How many images and audio clips the messages carry (they share the per-request limit).
pub(crate) fn count_media(messages: &[Value]) -> usize {
    let mut parts = Vec::new();
    for m in messages {
        if let Some(c) = m.get("content") {
            collect(c, &mut parts);
        }
    }
    parts.len()
}

/// Encoded images and audio clips of all messages, in the order their markers appear in the rendered prompt
/// (`tool_results_first`: the Anthropic route with a structured tool dialect, which moves tool results ahead of the
/// message text).
pub(crate) fn extract_media(messages: &[Value], tool_results_first: bool) -> Result<Vec<Media>, String> {
    let mut parts = Vec::new();
    for m in messages {
        if let Some(c) = m.get("content") {
            if tool_results_first {
                collect_results_first(c, &mut parts);
            } else {
                collect(c, &mut parts);
            }
            if parts.len() > MAX_IMAGES {
                break; // already over the cap: stop before walking the rest of a hostile request
            }
        }
    }
    if parts.len() > MAX_IMAGES {
        return Err(format!("at most {MAX_IMAGES} images and audio clips per request"));
    }
    parts
        .into_iter()
        .map(|p| {
            if is_audio_part(p) {
                audio_part_bytes(p).map(Media::Audio)
            } else {
                part_bytes(p).map(Media::Image)
            }
        })
        .collect()
}

/// Encoded images of all messages (see `extract_media`).
#[cfg(test)]
pub(crate) fn extract_images(messages: &[Value], tool_results_first: bool) -> Result<Vec<Vec<u8>>, String> {
    Ok(extract_media(messages, tool_results_first)?
        .into_iter()
        .map(|m| m.bytes().to_vec())
        .collect())
}

/// Decodes PNG / JPEG into interleaved RGB8 after checking the dimensions, so a small file cannot
/// claim a huge canvas.
pub(crate) fn decode_rgb(bytes: &[u8]) -> Result<(Vec<u8>, usize, usize), String> {
    let reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    let (w, h) = reader.into_dimensions().map_err(|e| format!("unsupported or corrupt image: {e}"))?;
    if w == 0 || h == 0 || w as u64 * h as u64 > MAX_PIXELS || w.max(h) > MAX_SIDE {
        return Err(format!("image of {w}x{h} pixels is out of range (at most {MAX_SIDE} on a side)"));
    }
    let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(512 << 20);
    reader.limits(limits);
    let img = reader.decode().map_err(|e| format!("unsupported or corrupt image: {e}"))?;
    let rgb = img.to_rgb8();
    Ok((rgb.to_vec(), w as usize, h as usize))
}

/// Fewest decoder tokens an image is scaled down to for lack of video memory; below that it is refused. A 256 x 256
/// picture already takes 64 tokens: less would describe a thumbnail.
pub(crate) const MIN_IMAGE_TOKENS: usize = 64;

/// An image the image encoder cannot hold with the video memory it has, even scaled down (see `encode_image`).
pub(crate) struct TooLargeImage {
    pub width: usize,
    pub height: usize,
    /// Decoder tokens the encoder could still hold: the smallest size an image is tried at.
    pub cap: usize,
    /// Video memory the encoder could still get, and what the image needed at that size.
    pub free: Option<u64>,
    pub need: Option<u64>,
}

impl TooLargeImage {
    /// The client's error message.
    pub(crate) fn message(&self, model: &str) -> String {
        let (w, h) = robigus_engine::vision::fit_size(self.width, self.height, self.cap.max(1));
        let memory = match (self.free, self.need) {
            (Some(f), Some(n)) => format!(
                " with {} MiB of video memory left for it (the image needed {} MiB)",
                f >> 20,
                n >> 20
            ),
            (Some(f), None) => format!(" with {} MiB of video memory left for it", f >> 20),
            _ => String::new(),
        };
        format!(
            "image {}x{} is too large for model {model}: its image encoder cannot hold it, not even at {} tokens (about \
             {w}x{h} for this shape){memory}. Send a smaller image, or retry when the card is used less.",
            self.width, self.height, self.cap
        )
    }
}

/// Why an image could not be encoded.
pub(crate) enum ImageFailure {
    /// The image itself is unusable (not an image, more pixels or a longer side than any model takes).
    Bad(String),
    TooLarge(TooLargeImage),
    Engine {
        error: robigus_engine::EngineError,
        width: usize,
        height: usize,
    },
}

impl ImageFailure {
    fn engine(error: robigus_engine::EngineError, width: usize, height: usize) -> Self {
        Self::Engine { error, width, height }
    }

    /// The HTTP error for the client, once what happened to the image is in the log.
    pub(crate) fn response(self, model: &str, device_lost: &std::sync::atomic::AtomicBool) -> (axum::http::StatusCode, String) {
        use axum::http::StatusCode;
        match self {
            Self::Bad(e) => (StatusCode::BAD_REQUEST, e),
            Self::TooLarge(t) => {
                tracing::warn!(
                    model,
                    image = %format_args!("{}x{}", t.width, t.height),
                    tokens = t.cap,
                    vram_free = ?t.free,
                    vram_need = ?t.need,
                    "image refused: not enough video memory for the image encoder"
                );
                (StatusCode::PAYLOAD_TOO_LARGE, t.message(model))
            }
            Self::Engine { error, width, height } => {
                if error.is_device_lost() {
                    device_lost.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                tracing::error!(
                    model,
                    image = %format_args!("{width}x{height}"),
                    error = %error,
                    "the image encoder failed"
                );
                (StatusCode::INTERNAL_SERVER_ERROR, error.to_string())
            }
        }
    }
}

/// Cache key of one image for one model and the token cap the encode actually used (a video-memory downgrade
/// encodes a smaller grid than the configured limit, and its embeddings must not serve for a full-size request).
pub(crate) fn image_key(model: &str, max_tokens: usize, bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(model.as_bytes());
    h.update(max_tokens.to_le_bytes());
    h.update(bytes);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Recent encoder outputs by image content, so a multi-turn chat does not re-encode the same picture. Bounded: a
/// few recent pictures are enough for a conversation, and the embeddings of big images are tens of MB. A lookup
/// refreshes recency (LRU), so a picture a conversation keeps re-sending is not dropped for newer ones. Lives
/// beside the encoder: a model change drops it (another model's embeddings of the same picture differ).
pub(crate) struct ImageCache {
    entries: Vec<(String, std::sync::Arc<robigus_engine::vision::VisionEmbeds>)>,
}

impl ImageCache {
    const CAP: usize = 4;

    pub(crate) fn new() -> Self {
        Self { entries: Vec::new() }
    }

    /// The embeddings for `key`, moved to the most recent position.
    pub(crate) fn get(&mut self, key: &str) -> Option<std::sync::Arc<robigus_engine::vision::VisionEmbeds>> {
        let i = self.entries.iter().position(|(k, _)| k == key)?;
        let (_, emb) = self.entries.remove(i);
        self.entries.push((key.to_string(), std::sync::Arc::clone(&emb)));
        Some(emb)
    }

    /// Inserts (or replaces) `key`, dropping the oldest entries past `CAP`.
    pub(crate) fn put(&mut self, key: String, emb: std::sync::Arc<robigus_engine::vision::VisionEmbeds>) {
        self.entries.retain(|(k, _)| *k != key);
        self.entries.push((key, emb));
        while self.entries.len() > Self::CAP {
            self.entries.remove(0);
        }
    }
}

/// Decodes and encodes one image at most `cap` decoder tokens (`configured`: the server's own limit, to tell a reduction
/// forced by video memory). Buffers refused after all (the free figure moved between the sizing and the allocation) are
/// retried with half the tokens, down to `MIN_IMAGE_TOKENS`. Returns the embeddings and their cache key (it carries the
/// cap the encode actually used, not `configured`).
pub(crate) fn encode_image(
    enc: &robigus_engine::vision::VisionEncoder,
    bytes: &[u8],
    cap: usize,
    configured: usize,
    model: &str,
) -> Result<(std::sync::Arc<robigus_engine::vision::VisionEmbeds>, String), ImageFailure> {
    use robigus_engine::vision::fit_size;
    let (rgb, w, h) = decode_rgb(bytes).map_err(ImageFailure::Bad)?;
    let mut cap = cap;
    loop {
        let (chw, ph, pw) = enc.preprocess(&rgb, w, h, cap).map_err(|e| ImageFailure::Bad(e.to_string()))?;
        match enc.encode(&chw, ph, pw) {
            Ok(emb) => {
                let (cw, ch) = fit_size(w, h, configured);
                if cap < configured && ph * pw < cw * ch {
                    tracing::info!(
                        model,
                        image = %format_args!("{w}x{h}"),
                        encoded = %format_args!("{pw}x{ph}"),
                        tokens = ph * pw / 1024,
                        vram_free = ?enc.vram().1,
                        "image scaled down to the video memory left for the image encoder"
                    );
                }
                return Ok((std::sync::Arc::new(emb), image_key(model, cap, bytes)));
            }
            Err(e) if e.is_out_of_memory() && cap / 2 >= MIN_IMAGE_TOKENS => cap /= 2,
            Err(e) if e.is_out_of_memory() => {
                return Err(ImageFailure::TooLarge(TooLargeImage {
                    width: w,
                    height: h,
                    cap,
                    free: enc.vram().1,
                    need: enc.work_bytes(cap),
                }));
            }
            Err(e) => return Err(ImageFailure::engine(e, w, h)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::StatusCode;
    use serde_json::json;

    fn png_data_url() -> String {
        let img = image::RgbImage::from_fn(40, 24, |x, y| image::Rgb([x as u8 * 5, y as u8 * 9, 7]));
        let mut buf = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png).unwrap();
        format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(buf))
    }

    /// A 16-bit mono WAV of `n` samples at `rate`.
    fn wav(rate: u32, n: usize) -> Vec<u8> {
        let mut b = Vec::new();
        let data = (n * 2) as u32;
        b.extend_from_slice(b"RIFF");
        b.extend_from_slice(&(36 + data).to_le_bytes());
        b.extend_from_slice(b"WAVEfmt ");
        b.extend_from_slice(&16u32.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&rate.to_le_bytes());
        b.extend_from_slice(&(rate * 2).to_le_bytes());
        b.extend_from_slice(&2u16.to_le_bytes());
        b.extend_from_slice(&16u16.to_le_bytes());
        b.extend_from_slice(b"data");
        b.extend_from_slice(&data.to_le_bytes());
        for i in 0..n {
            b.extend_from_slice(&(((i as f32 * 0.05).sin() * 8000.0) as i16).to_le_bytes());
        }
        b
    }

    #[test]
    fn audio_parts_keep_their_place_among_images() {
        let b64 = |b: &[u8]| base64::engine::general_purpose::STANDARD.encode(b);
        let clip = wav(16000, 1600);
        let msgs = vec![json!({"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"data": b64(&clip), "format": "wav"}},
            {"type": "text", "text": "and this picture"},
            {"type": "image_url", "image_url": {"url": png_data_url()}},
        ]})];
        let media = extract_media(&msgs, false).unwrap();
        assert!(matches!(&media[..], [Media::Audio(a), Media::Image(_)] if *a == clip));
        assert_eq!(decode_audio(&clip).unwrap().len(), 1600);
        // 48 kHz is resampled to 16 kHz.
        assert_eq!(decode_audio(&wav(48000, 4800)).unwrap().len(), 1600);
        // The placeholder becomes the Gemma 4 audio marker outside the literal fence, and cannot be forged.
        let spliced = splice_markers(&format!("a{AUDIO_PLACEHOLDER}b"), "gemma4");
        assert!(spliced.contains("<|audio><|audio|><audio|>"));
        assert_eq!(clean_text(&format!("x{AUDIO_PLACEHOLDER}y")), "xy");
    }

    #[test]
    fn rejects_unknown_and_unreadable_audio() {
        let b64 = |b: &[u8]| base64::engine::general_purpose::STANDARD.encode(b);
        let part = |data: String, format: &str| {
            vec![json!({"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"data": data, "format": format}}]})]
        };
        let unknown = extract_media(&part(b64(b"rest"), "wma"), false).err().unwrap();
        assert!(unknown.contains("unsupported audio format"), "{unknown}");
        for f in ["aac", "m4a", "opus", "webm", "AAC"] {
            assert!(extract_media(&part(b64(b"rest"), f), false).is_ok(), "{f}");
        }
        let mut media = extract_media(&part(b64(b"not an audio file at all"), "mp3"), false).unwrap();
        let Media::Audio(fake) = media.remove(0) else {
            panic!("audio part")
        };
        let e = decode_audio(&fake).unwrap_err();
        assert!(e.contains("unreadable audio"), "{e}");
        let long = decode_audio(&wav(16000, 301 * 16000)).unwrap_err();
        assert!(long.contains("300 s"), "{long}");
    }

    #[test]
    fn extracts_and_decodes_openai_and_anthropic_images() {
        let url = png_data_url();
        let b64 = url.split_once(',').unwrap().1.to_string();
        let msgs = vec![
            json!({"role": "user", "content": [
                {"type": "text", "text": "hi"},
                {"type": "image_url", "image_url": {"url": url}},
            ]}),
            json!({"role": "user", "content": [
                {"type": "tool_result", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}}]},
            ]}),
        ];
        let imgs = extract_images(&msgs, false).unwrap();
        assert_eq!(imgs.len(), 2);
        let (rgb, w, h) = decode_rgb(&imgs[0]).unwrap();
        assert_eq!((w, h, rgb.len()), (40, 24, 40 * 24 * 3));
        assert_eq!(&rgb[..3], &[0, 0, 7]);
    }

    /// Structured tool dialects move a message's tool results ahead of its text: the images follow that order.
    #[test]
    fn tool_result_images_come_first_when_results_lead() {
        let a = base64::engine::general_purpose::STANDARD.encode(b"AAAA");
        let b = base64::engine::general_purpose::STANDARD.encode(b"BBBB");
        let img = |d: &str| json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": d}});
        let msgs = vec![json!({"role": "user", "content": [
            img(&a),
            {"type": "tool_result", "tool_use_id": "t1", "content": [img(&b)]},
        ]})];
        assert_eq!(extract_images(&msgs, false).unwrap(), vec![b"AAAA".to_vec(), b"BBBB".to_vec()]);
        assert_eq!(extract_images(&msgs, true).unwrap(), vec![b"BBBB".to_vec(), b"AAAA".to_vec()]);
    }

    #[test]
    fn image_cache_is_lru_bounded_and_replaces_its_own_keys() {
        let emb = |n: usize| std::sync::Arc::new(robigus_engine::vision::VisionEmbeds::new((1, n), vec![vec![0.0; n]], Vec::new()));
        let mut c = ImageCache::new();
        for i in 0..4 {
            c.put(format!("k{i}"), emb(i + 1));
        }
        // A lookup refreshes recency: k0 survives the next insert, the untouched k1 goes.
        assert!(c.get("k0").is_some());
        c.put("k4".into(), emb(5));
        assert!(c.get("k0").is_some(), "the most recently used entry survives");
        assert!(c.get("k1").is_none(), "the least recently used entry is evicted");
        // Re-putting an existing key replaces it instead of holding two copies.
        c.put("k0".into(), emb(9));
        for k in ["k5", "k6", "k7"] {
            c.put(k.into(), emb(6));
        }
        let held = ["k0", "k1", "k2", "k3", "k4", "k5", "k6", "k7"]
            .iter()
            .filter(|k| c.get(k).is_some())
            .count();
        assert_eq!(held, 4, "the cache never holds more than its capacity");
    }

    #[test]
    fn image_key_separates_model_cap_and_content() {
        let png = b"png".to_vec();
        assert_ne!(
            image_key("m1", 1024, &png),
            image_key("m2", 1024, &png),
            "another model's embeddings differ"
        );
        assert_ne!(
            image_key("m1", 1024, &png),
            image_key("m1", 512, &png),
            "a downgraded encode is a smaller grid"
        );
        assert_eq!(
            image_key("m1", 1024, &png),
            image_key("m1", 1024, &png),
            "the same picture and cap hit"
        );
        assert_ne!(image_key("m1", 1024, &png), image_key("m1", 1024, b"other"));
    }

    #[test]
    fn rejects_remote_urls_bad_data_and_garbage() {
        let remote = vec![json!({"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://127.0.0.1/x.png"}}]})];
        assert!(extract_images(&remote, false).unwrap_err().contains("data: URLs"));
        let bad = vec![json!({"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,@@@"}}]})];
        assert!(extract_images(&bad, false).is_err());
        assert!(decode_rgb(b"not an image").is_err());
        // A needle of an image is within the pixel cap but its resize intermediates are huge: refused by side length.
        let mut png = Vec::new();
        image::DynamicImage::new_rgb8(1, MAX_SIDE + 1)
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        assert!(png.len() < 1 << 20);
        let e = decode_rgb(&png).unwrap_err();
        assert!(e.contains("on a side"), "{e}");
        let mut ok = Vec::new();
        image::DynamicImage::new_rgb8(1, MAX_SIDE)
            .write_to(&mut std::io::Cursor::new(&mut ok), image::ImageFormat::Png)
            .unwrap();
        assert!(decode_rgb(&ok).is_ok());
    }

    /// The 413 says what was received, what the encoder can take, and what memory it had: enough to pre-reduce the image
    /// or to understand the refusal without probing.
    #[test]
    fn a_refused_image_tells_the_limit_and_the_memory() {
        let t = TooLargeImage {
            width: 1912,
            height: 914,
            cap: 64,
            free: Some(12 << 20),
            need: Some(31 << 20),
        };
        let m = t.message("molmoweb2-27b");
        for part in ["1912x914", "molmoweb2-27b", "64 tokens", "352x160", "12 MiB", "31 MiB"] {
            assert!(m.contains(part), "{part:?} missing from {m}");
        }
        assert!(!m.contains("unknown"), "{m}");
        let (code, _) = ImageFailure::TooLarge(t).response("molmoweb2-27b", &Default::default());
        assert_eq!(code, StatusCode::PAYLOAD_TOO_LARGE);
        let unknown = TooLargeImage {
            width: 10,
            height: 10,
            cap: 64,
            free: None,
            need: None,
        }
        .message("m");
        // Without the figures (a driver that reports no budget) the message still tells the size that fits.
        assert!(!unknown.contains("MiB") && unknown.contains("64 tokens"), "{unknown}");
    }

    /// A malformed image stays a 400, and an encoder that fails is a 500 that marks the device lost when the engine says so.
    #[test]
    fn other_image_failures_keep_their_status() {
        let lost = std::sync::atomic::AtomicBool::new(false);
        let (code, msg) = ImageFailure::Bad("unsupported or corrupt image".into()).response("m", &lost);
        assert_eq!((code, msg.as_str()), (StatusCode::BAD_REQUEST, "unsupported or corrupt image"));
        let e = |m: &str| robigus_engine::EngineError::Backend(m.to_string());
        let (code, _) = ImageFailure::engine(e("vulkan error: ERROR_DEVICE_LOST"), 4, 4).response("m", &lost);
        assert_eq!(code, StatusCode::INTERNAL_SERVER_ERROR);
        assert!(lost.load(std::sync::atomic::Ordering::Relaxed));
        let (code, _) = ImageFailure::engine(e("vulkan error: ERROR_OUT_OF_DEVICE_MEMORY"), 4, 4).response("m", &lost);
        assert_eq!(code, StatusCode::INTERNAL_SERVER_ERROR);
    }

    /// The size a picture is scaled to: the user's own bissection matrix, where 1440 x 810 loses less than 1536 x 768
    /// takes (810 rounds down to 800, so the picture has 1125 tokens against 1152 for 1536 x 768).
    #[test]
    fn fit_size_rounds_each_side_to_32_pixels() {
        let fit = |w: usize, h: usize| robigus_engine::vision::fit_size(w, h, 2048);
        // A tiny picture is enlarged to the smallest size the encoder takes (8 tokens).
        assert_eq!(fit(4, 4), (96, 96));
        assert_eq!(fit(1440, 810), (1440, 800));
        assert_eq!(fit(1536, 768), (1536, 768));
        assert_eq!(fit(1912, 914), (1920, 928));
        // Over the token budget: scaled down to it, the aspect ratio kept.
        let (w, h) = fit(4000, 3000);
        assert!(w * h <= 2048 * 32 * 32 && w % 32 == 0 && h % 32 == 0, "{w}x{h}");
        assert!((w as f64 / h as f64 - 4.0 / 3.0).abs() < 0.03, "{w}x{h}");
    }
}

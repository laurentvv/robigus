//! TypeSafe System One decision models (`POST /v1/systemone`, llama.cpp PR #29818, commit `a4cb4c61`).
//!
//! Causal Qwen3.5-based decision model families:
//! - **Kev** (`Kev-0.8B`, `Kev-4B`, `Kev-9B`): `qwen35` backbone + pointer projection head
//!   (`cls.output.weight` `[n_embd, 2 * head_dim]`, `cls.output.bias` `[2 * head_dim]`).
//!   Option keys are read at `<|box_end|>` markers and scored against the query at the final
//!   `<|fim_suffix|>` token via `dot(q, k) / sqrt(head_dim)`.
//! - **Lev** (`lev`): `qwen35` backbone with label-token logit readout (`A..Z`, `AA..ZZ`),
//!   two-order option debiasing on `choice`, and a 9-level (`0..8`) rating readout for `noul`.
//! - **OpenJev** (`openjev`, text lane): `qwen35` backbone with single-letter (`A..Z`, `a..z`)
//!   logit readout.
//!
//! All questions of a request share the prompt prefix carrying `state`, so the engine evaluates
//! the shared prefix once and branches from its KV pages + DeltaNet recurrent snapshot for each
//! question suffix.

use crate::config::ModelConfig;
use crate::exec::EngineError;
use robigus_gguf::GgufFile;
use robigus_tok::{SystemOneTemplate, Tokenizer};
use serde_json::{json, Map, Value};
use std::collections::HashMap;

/// Rating scale width used by `lev` for `noul` questions (`0` = certainly no .. `8` = certainly yes).
const LEV_NOUL_RATINGS: usize = 9;

/// Supported causal System One decision families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecisionType {
    Kev,
    Lev,
    OpenJev,
}

impl DecisionType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Kev => "kev",
            Self::Lev => "lev",
            Self::OpenJev => "openjev",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "kev" => Some(Self::Kev),
            "lev" => Some(Self::Lev),
            "openjev" => Some(Self::OpenJev),
            _ => None,
        }
    }
}

/// Typed question primitive of the System One protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecisionQuestionType {
    Choice,
    Score,
    Noul,
}

impl DecisionQuestionType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Choice => "choice",
            Self::Score => "score",
            Self::Noul => "noul",
        }
    }
}

#[derive(Debug, Clone)]
pub struct DecisionOption {
    pub key: String,
    pub description: Value,
}

#[derive(Debug, Clone)]
pub struct DecisionQuestion {
    pub id: String,
    pub kind: DecisionQuestionType,
    pub instructions: Value,
    pub options: Vec<DecisionOption>,
}

/// Errors produced while validating or running a System One request.
#[derive(Debug, thiserror::Error)]
pub enum DecisionError {
    /// Malformed request payload or invalid question schema -> HTTP 400.
    #[error("{0}")]
    InvalidRequest(String),
    /// Model or capability not supported (non-decision model, image input) -> HTTP 501.
    #[error("{0}")]
    NotSupported(String),
    /// Runtime / backend failure -> HTTP 500 (or 400 on context overflow).
    #[error("{0}")]
    Engine(#[from] EngineError),
}

/// Readout weights and metadata for a single-pass decision model, loaded alongside the backbone.
pub struct DecisionHead {
    pub kind: DecisionType,
    pub raw_type: String,
    pub temperatures: HashMap<String, f32>,
    pub template: SystemOneTemplate,
    pub n_options_max: usize,
    pub noul_true_first: bool,
    // Kev pointer head (`cls.output.weight` `[n_embd, 2 * head_dim]`, `cls.output.bias` `[2 * head_dim]`).
    pub token_marker: Option<u32>,
    pub n_embd: usize,
    pub n_embd_out: usize,
    pub cls_weight: Vec<f32>,
    pub cls_bias: Vec<f32>,
    // Lev / OpenJev label logit readout.
    pub labels: Vec<u32>,
    pub label_texts: Vec<String>,
}

/// One tokenized forward evaluation belonging to a `(question, variant)` pair.
#[derive(Debug, Clone)]
pub struct DecisionTask {
    pub question_idx: usize,
    pub variant: usize,
    pub tokens: Vec<u32>,
    /// Token indices of `<|box_end|>` markers for Kev.
    pub markers: Vec<usize>,
    /// Token index of `<|fim_suffix|>` pointer for Kev.
    pub pointer: Option<usize>,
    /// Vocabulary token IDs whose logits are read at the last token for Lev / OpenJev.
    pub labels: Vec<u32>,
}

/// Complete System One response payload.
#[derive(Debug, Clone)]
pub struct DecisionResult {
    pub answers: Map<String, Value>,
    pub input_tokens: usize,
}

impl DecisionHead {
    /// Inspects GGUF metadata and loads the decision head if `{arch}.decision.type` is present.
    ///
    /// Returns `Ok(None)` for ordinary (non-decision) models so existing models are unaffected.
    pub fn try_load(g: &GgufFile, cfg: &ModelConfig, tokenizer: &Tokenizer) -> Result<Option<Self>, EngineError> {
        let Some(raw_type) = g.arch_str("decision.type") else {
            return Ok(None);
        };
        let Some(kind) = DecisionType::from_name(raw_type) else {
            return Err(EngineError::Unsupported(format!(
                "unsupported decision model type '{raw_type}' (supported: kev, lev, openjev)"
            )));
        };

        let tmpl_src = g
            .get_str("tokenizer.chat_template.systemone")
            .ok_or_else(|| EngineError::Unsupported("decision model has no tokenizer.chat_template.systemone".into()))?;
        let template =
            SystemOneTemplate::new(tmpl_src).map_err(|e| EngineError::Unsupported(format!("invalid systemone template: {e}")))?;

        let temp_prefix = format!("{}.decision.temperature.", cfg.arch);
        let mut temperatures = HashMap::new();
        for (k, v) in &g.kv {
            if let Some(suffix) = k.strip_prefix(&temp_prefix) {
                let Some(temp) = v.as_f64() else {
                    return Err(EngineError::Unsupported(format!("invalid decision temperature {k}")));
                };
                if !temp.is_finite() || temp <= 0.0 {
                    return Err(EngineError::Unsupported(format!("invalid decision temperature {k} = {temp}")));
                }
                temperatures.insert(suffix.to_string(), temp as f32);
            }
        }

        let mut token_marker = None;
        let mut n_embd_out = 0usize;
        let mut cls_weight = Vec::new();
        let mut cls_bias = Vec::new();
        let mut labels = Vec::new();
        let mut label_texts = Vec::new();
        let n_options_max;
        let noul_true_first;

        match kind {
            DecisionType::Kev => {
                let marker_toks = tokenizer.encode("<|box_end|>", false, true);
                if marker_toks.len() != 1 {
                    return Err(EngineError::Unsupported(
                        "kev decision model has no single <|box_end|> token".into(),
                    ));
                }
                token_marker = Some(marker_toks[0]);
                n_options_max = 255;
                noul_true_first = false;

                let w_info = g
                    .tensor("cls.output.weight")
                    .ok_or_else(|| EngineError::Unsupported("kev decision model missing cls.output.weight".into()))?;
                if w_info.n_dims != 2 || w_info.n_cols() != cfg.n_embd {
                    return Err(EngineError::Unsupported(format!(
                        "cls.output.weight shape {:?} does not match n_embd={}",
                        w_info.ne, cfg.n_embd
                    )));
                }
                let out_dim = w_info.n_rows();
                if let Some(meta_out) = g.arch_u64("embedding_length_out") {
                    if meta_out as usize != out_dim {
                        return Err(EngineError::Unsupported(format!(
                            "embedding_length_out={meta_out} does not match cls.output.weight rows={out_dim}"
                        )));
                    }
                }
                if out_dim == 0 || !out_dim.is_multiple_of(2) {
                    return Err(EngineError::Unsupported(format!(
                        "kev cls.output.weight rows ({out_dim}) must be a positive even integer"
                    )));
                }
                n_embd_out = out_dim;
                cls_weight = g
                    .try_tensor_to_f32(w_info)
                    .map_err(|e| EngineError::Gguf(format!("cls.output.weight: {e}")))?;
                cls_bias = match g.tensor("cls.output.bias") {
                    Some(b_info) => {
                        let b = g
                            .try_tensor_to_f32(b_info)
                            .map_err(|e| EngineError::Gguf(format!("cls.output.bias: {e}")))?;
                        if b.len() != out_dim {
                            return Err(EngineError::Unsupported(format!("cls.output.bias length {} != {out_dim}", b.len())));
                        }
                        b
                    }
                    None => vec![0.0; out_dim],
                };
            }
            DecisionType::OpenJev => {
                for c in ('A'..='Z').chain('a'..='z') {
                    let s = c.to_string();
                    let toks = tokenizer.encode(&s, false, false);
                    if toks.len() != 1 {
                        return Err(EngineError::Unsupported(format!("openjev label '{c}' is not a single token")));
                    }
                    labels.push(toks[0]);
                }
                n_options_max = labels.len();
                noul_true_first = true;
            }
            DecisionType::Lev => {
                let mut codes = Vec::with_capacity(26 + 26 * 26);
                for a in 'A'..='Z' {
                    codes.push(a.to_string());
                }
                for a in 'A'..='Z' {
                    for b in 'A'..='Z' {
                        codes.push(format!("{a}{b}"));
                    }
                }
                for code in codes {
                    let toks = tokenizer.encode(&code, false, false);
                    if toks.len() == 1 && labels.len() < 255 {
                        labels.push(toks[0]);
                        label_texts.push(code);
                    }
                }
                if labels.len() < LEV_NOUL_RATINGS {
                    return Err(EngineError::Unsupported(format!(
                        "lev decision model only found {} single-token labels",
                        labels.len()
                    )));
                }
                n_options_max = labels.len();
                noul_true_first = false;
            }
        }

        Ok(Some(Self {
            kind,
            raw_type: raw_type.to_string(),
            temperatures,
            template,
            n_options_max,
            noul_true_first,
            token_marker,
            n_embd: cfg.n_embd,
            n_embd_out,
            cls_weight,
            cls_bias,
            labels,
            label_texts,
        }))
    }

    /// Host memory held by the decision head weights (bytes).
    pub fn host_bytes(&self) -> u64 {
        ((self.cls_weight.len() + self.cls_bias.len()) * std::mem::size_of::<f32>()) as u64
    }

    /// Number of prompt variants evaluated for `question` (2 for Lev multi-option `choice`, 1 otherwise).
    pub fn n_variants(&self, q: &DecisionQuestion) -> usize {
        if self.kind == DecisionType::Lev && q.kind == DecisionQuestionType::Choice && q.options.len() > 1 {
            2
        } else {
            1
        }
    }

    /// Number of raw scalar scores produced by one forward evaluation of `question`.
    pub fn n_outputs(&self, q: &DecisionQuestion) -> usize {
        if self.kind == DecisionType::Lev && q.kind == DecisionQuestionType::Noul {
            LEV_NOUL_RATINGS
        } else {
            q.options.len()
        }
    }

    /// Parses and validates `state` and `images` from a `/v1/systemone` request body.
    ///
    /// Rejects non-array `images` with `InvalidRequest` (400) and any non-empty image input
    /// with `NotSupported` (501), matching llama.cpp `POST /v1/systemone`.
    pub fn parse_state(&self, body: &Value) -> Result<Value, DecisionError> {
        let obj = body
            .as_object()
            .ok_or_else(|| DecisionError::InvalidRequest("request body must be a JSON object".into()))?;
        let state = obj
            .get("state")
            .filter(|v| !v.is_null())
            .ok_or_else(|| DecisionError::InvalidRequest("\"state\" must be provided".into()))?;

        let mut has_images = false;
        if let Some(imgs) = obj.get("images").filter(|v| !v.is_null()) {
            let arr = imgs
                .as_array()
                .ok_or_else(|| DecisionError::InvalidRequest("\"images\" must be an array".into()))?;
            for u in arr {
                validate_image_data_url(u)?;
                has_images = true;
            }
        }

        // Check chat-message style state for embedded `image_url` parts.
        let is_wrapped = state.as_object().is_some_and(|m| m.contains_key("messages"));
        let messages = if is_wrapped {
            state.get("messages").unwrap_or(&Value::Null)
        } else {
            state
        };
        if let Some(arr) = messages.as_array() {
            for msg in arr {
                if let Some(parts) = msg.get("content").and_then(|c| c.as_array()) {
                    for part in parts {
                        if part.get("type").and_then(|t| t.as_str()) == Some("image_url") {
                            if let Some(iu) = part.get("image_url") {
                                let url = iu.get("url").unwrap_or(iu);
                                validate_image_data_url(url)?;
                                has_images = true;
                            }
                        }
                    }
                }
            }
        }

        if has_images {
            return Err(DecisionError::NotSupported(
                "This server does not support image input for decisions".into(),
            ));
        }

        Ok(state.clone())
    }

    /// Parses and validates `questions` from a `/v1/systemone` request body.
    pub fn parse_questions(&self, body: &Value) -> Result<Vec<DecisionQuestion>, DecisionError> {
        parse_questions_with_limit(body, self.n_options_max, self.noul_true_first)
    }

    /// Renders the prompt for one `(question, variant)` pair using `tokenizer.chat_template.systemone`.
    pub fn render_prompt(&self, state: &Value, q: &DecisionQuestion, variant: usize) -> Result<String, DecisionError> {
        let n_options = q.options.len();
        let mut options = Vec::with_capacity(n_options);
        for i in 0..n_options {
            let opt = &q.options[if variant == 0 { i } else { n_options - 1 - i }];
            let mut o = Map::new();
            if self.kind == DecisionType::Kev {
                o.insert("key".into(), Value::String(kev_text(&Value::String(opt.key.clone()))));
                if opt.description.is_null() {
                    o.insert("description".into(), Value::Null);
                } else {
                    o.insert("description".into(), Value::String(kev_text(&opt.description)));
                }
            } else {
                o.insert("key".into(), Value::String(opt.key.clone()));
                o.insert("description".into(), opt.description.clone());
            }
            if !self.label_texts.is_empty() {
                o.insert("label".into(), Value::String(self.label_texts[i].clone()));
            }
            options.push(Value::Object(o));
        }

        let mut inp = Map::new();
        inp.insert("id".into(), Value::String(q.id.clone()));
        inp.insert("type".into(), Value::String(q.kind.as_str().to_string()));
        inp.insert("instructions".into(), q.instructions.clone());
        inp.insert("state".into(), state.clone());
        inp.insert("options".into(), Value::Array(options));
        inp.insert("images".into(), Value::Array(Vec::new()));

        let mut inp_val = Value::Object(inp);
        if self.kind == DecisionType::Lev {
            inp_val = robigus_tok::template::sorted_json(&inp_val);
        }
        if self.kind == DecisionType::Kev {
            if let Value::Object(ref mut m) = inp_val {
                m.insert("state".into(), Value::String(kev_text(state)));
                m.insert("instructions".into(), Value::String(kev_text(&q.instructions)));
            }
        }

        self.template
            .render(&inp_val)
            .map_err(|e| DecisionError::Engine(EngineError::Backend(format!("systemone template render failed: {e}"))))
    }

    /// Builds all tokenized evaluation tasks for `questions` on `state`.
    pub fn build_tasks(
        &self,
        state: &Value,
        questions: &[DecisionQuestion],
        tokenizer: &Tokenizer,
    ) -> Result<Vec<DecisionTask>, DecisionError> {
        let mut tasks = Vec::new();
        for (q_idx, q) in questions.iter().enumerate() {
            let n_var = self.n_variants(q);
            for variant in 0..n_var {
                let prompt = self.render_prompt(state, q, variant)?;
                let tokens = tokenizer.encode(&prompt, false, true);
                if tokens.is_empty() {
                    return Err(DecisionError::InvalidRequest(format!(
                        "questions.{}: rendered prompt is empty",
                        q.id
                    )));
                }
                match self.kind {
                    DecisionType::Kev => {
                        let marker = self.token_marker.expect("kev marker token");
                        let markers: Vec<usize> = tokens.iter().enumerate().filter_map(|(i, &t)| (t == marker).then_some(i)).collect();
                        if markers.len() != q.options.len() {
                            return Err(DecisionError::Engine(EngineError::Backend(format!(
                                "questions.{}: expected {} <|box_end|> markers in prompt, found {}",
                                q.id,
                                q.options.len(),
                                markers.len()
                            ))));
                        }
                        let pointer = tokens.len() - 1;
                        tasks.push(DecisionTask {
                            question_idx: q_idx,
                            variant,
                            tokens,
                            markers,
                            pointer: Some(pointer),
                            labels: Vec::new(),
                        });
                    }
                    DecisionType::Lev | DecisionType::OpenJev => {
                        let n_out = self.n_outputs(q);
                        let task_labels = self.labels[..n_out].to_vec();
                        tasks.push(DecisionTask {
                            question_idx: q_idx,
                            variant,
                            tokens,
                            markers: Vec::new(),
                            pointer: None,
                            labels: task_labels,
                        });
                    }
                }
            }
        }
        Ok(tasks)
    }

    /// Computes Kev pointer scores from the post-`output_norm` hidden vectors of the suffix tokens.
    ///
    /// `suffix_hiddens[i]` corresponds to prompt position `suffix_start + i`.
    pub fn score_kev(&self, task: &DecisionTask, suffix_start: usize, suffix_hiddens: &[Vec<f32>]) -> Result<Vec<f32>, EngineError> {
        let ptr_pos = task
            .pointer
            .ok_or_else(|| EngineError::Backend("kev task missing pointer position".into()))?;
        let ptr_idx = ptr_pos
            .checked_sub(suffix_start)
            .filter(|&i| i < suffix_hiddens.len())
            .ok_or_else(|| EngineError::Backend("kev pointer outside suffix hidden states".into()))?;
        let h_ptr = &suffix_hiddens[ptr_idx];
        if h_ptr.len() != self.n_embd {
            return Err(EngineError::Backend(format!(
                "hidden state width {} != n_embd {}",
                h_ptr.len(),
                self.n_embd
            )));
        }

        let half = self.n_embd_out / 2;
        let inv_sqrt_d = 1.0f32 / (half as f32).sqrt();

        // Project query vector: rows 0..half of `cls.output.weight`.
        let mut q_vec = vec![0.0f32; half];
        for r in 0..half {
            let w_row = &self.cls_weight[r * self.n_embd..(r + 1) * self.n_embd];
            q_vec[r] = dot_f32(w_row, h_ptr) + self.cls_bias[r];
        }

        // Project each option marker's key vector (rows half..2*half) and take scaled dot product.
        let mut scores = Vec::with_capacity(task.markers.len());
        for &m_pos in &task.markers {
            let m_idx = m_pos
                .checked_sub(suffix_start)
                .filter(|&i| i < suffix_hiddens.len())
                .ok_or_else(|| EngineError::Backend("kev marker outside suffix hidden states".into()))?;
            let h_m = &suffix_hiddens[m_idx];
            if h_m.len() != self.n_embd {
                return Err(EngineError::Backend(format!(
                    "hidden state width {} != n_embd {}",
                    h_m.len(),
                    self.n_embd
                )));
            }
            let mut dot = 0.0f32;
            for r in 0..half {
                let row_idx = half + r;
                let w_row = &self.cls_weight[row_idx * self.n_embd..(row_idx + 1) * self.n_embd];
                let k_r = dot_f32(w_row, h_m) + self.cls_bias[row_idx];
                dot += q_vec[r] * k_r;
            }
            scores.push(dot * inv_sqrt_d);
        }
        Ok(scores)
    }

    /// Reads Lev / OpenJev raw scores from the final-token vocabulary logits.
    pub fn score_logits(&self, task: &DecisionTask, logits: &[f32]) -> Result<Vec<f32>, EngineError> {
        let mut scores = Vec::with_capacity(task.labels.len());
        for &tok in &task.labels {
            let idx = tok as usize;
            let val = *logits
                .get(idx)
                .ok_or_else(|| EngineError::Backend(format!("decision label token {idx} out of vocab range {}", logits.len())))?;
            scores.push(val);
        }
        Ok(scores)
    }

    /// Looks up the fitted softmax temperature for `question` (`"{type}.{bucket}"`, then `"{type}"`, else `1.0`).
    pub fn temperature_for(&self, q: &DecisionQuestion) -> f32 {
        temperature_lookup(self.kind, &self.temperatures, q.kind, q.options.len())
    }

    /// Converts per-variant raw score vectors into the TypeSafe System One answer object.
    pub fn format_answer(&self, q: &DecisionQuestion, scores: &[Vec<f32>]) -> Result<Value, DecisionError> {
        let n_out = self.n_outputs(q);
        let n_var = self.n_variants(q);
        let temp = self.temperature_for(q);
        format_answer_impl(self.kind, q, scores, n_out, n_var, temp)
    }
}

/// Parses and validates the `"questions"` object against `n_options_max` and `noul_true_first`.
///
/// Exposed as a standalone helper so unit tests can exercise validation without loading a GGUF.
pub fn parse_questions_with_limit(
    body: &Value,
    n_options_max: usize,
    noul_true_first: bool,
) -> Result<Vec<DecisionQuestion>, DecisionError> {
    let obj = body
        .as_object()
        .ok_or_else(|| DecisionError::InvalidRequest("request body must be a JSON object".into()))?;
    if !obj.get("state").is_some_and(|v| !v.is_null()) {
        return Err(DecisionError::InvalidRequest("\"state\" must be provided".into()));
    }
    let q_map = obj
        .get("questions")
        .and_then(|v| v.as_object())
        .filter(|m| !m.is_empty())
        .ok_or_else(|| DecisionError::InvalidRequest("\"questions\" must be a non-empty object".into()))?;

    let mut questions = Vec::with_capacity(q_map.len());
    for (id, q_val) in q_map {
        let err = |msg: &str| DecisionError::InvalidRequest(format!("questions.{id}: {msg}"));
        let q_obj = q_val.as_object().ok_or_else(|| err("must be an object"))?;
        let instructions = q_obj
            .get("instructions")
            .filter(|v| !v.is_null())
            .ok_or_else(|| err("\"instructions\" must be provided"))?
            .clone();
        let type_name = q_obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
        let criteria = q_obj.get("criteria").unwrap_or(&Value::Null);

        let (kind, mut options) = match type_name {
            "choice" => {
                let c_map = criteria
                    .as_object()
                    .filter(|m| !m.is_empty())
                    .ok_or_else(|| err("\"criteria\" must be a non-empty object"))?;
                let opts = c_map
                    .iter()
                    .map(|(k, d)| DecisionOption {
                        key: k.clone(),
                        description: d.clone(),
                    })
                    .collect();
                (DecisionQuestionType::Choice, opts)
            }
            "score" => {
                let c_arr = criteria
                    .as_array()
                    .filter(|a| (2..=10).contains(&a.len()))
                    .ok_or_else(|| err("\"criteria\" must be an array of 2 to 10 levels"))?;
                let opts = c_arr
                    .iter()
                    .enumerate()
                    .map(|(i, d)| DecisionOption {
                        key: i.to_string(),
                        description: d.clone(),
                    })
                    .collect();
                (DecisionQuestionType::Score, opts)
            }
            "noul" => {
                if !criteria.is_null() && !criteria.is_object() {
                    return Err(err("\"criteria\" must be an object"));
                }
                let mut opts = Vec::with_capacity(2);
                for key in ["false", "true"] {
                    let desc = criteria.as_object().and_then(|m| m.get(key)).cloned().unwrap_or(Value::Null);
                    opts.push(DecisionOption {
                        key: key.to_string(),
                        description: desc,
                    });
                }
                if noul_true_first {
                    opts.swap(0, 1);
                }
                (DecisionQuestionType::Noul, opts)
            }
            _ => return Err(err("\"type\" must be one of: choice, score, noul")),
        };

        if options.len() > n_options_max {
            return Err(DecisionError::InvalidRequest(format!(
                "questions.{id}: too many options ({}), this model supports at most {n_options_max}",
                options.len()
            )));
        }

        // Prevent empty option list invariant violation even for weird callers.
        if options.is_empty() {
            return Err(err("must have at least one option"));
        }
        options.shrink_to_fit();
        questions.push(DecisionQuestion {
            id: id.clone(),
            kind,
            instructions,
            options,
        });
    }
    Ok(questions)
}

/// Looks up the fitted temperature bucket matching llama.cpp `server_decision_context::get_temperature`.
pub fn temperature_lookup(
    model_kind: DecisionType,
    temperatures: &HashMap<String, f32>,
    q_kind: DecisionQuestionType,
    n_options: usize,
) -> f32 {
    let type_name = q_kind.as_str();
    let bucket = match model_kind {
        DecisionType::Lev => {
            if n_options <= 8 {
                "small"
            } else if n_options <= 26 {
                "mid"
            } else {
                "large"
            }
        }
        DecisionType::Kev | DecisionType::OpenJev => {
            if n_options <= 2 {
                "2"
            } else if n_options <= 5 {
                "3_5"
            } else if n_options <= 10 {
                "6_10"
            } else {
                "11"
            }
        }
    };
    let bucket_key = format!("{type_name}.{bucket}");
    temperatures
        .get(&bucket_key)
        .or_else(|| temperatures.get(type_name))
        .copied()
        .unwrap_or(1.0)
}

/// Converts raw per-variant scores into a validated System One answer JSON object.
pub fn format_answer_impl(
    model_kind: DecisionType,
    q: &DecisionQuestion,
    scores: &[Vec<f32>],
    n_out: usize,
    n_variants: usize,
    temperature: f32,
) -> Result<Value, DecisionError> {
    if scores.len() != n_variants || n_variants == 0 {
        return Err(DecisionError::Engine(EngineError::Backend(
            "decision result does not match the number of variants".into(),
        )));
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(DecisionError::Engine(EngineError::Backend(format!(
            "invalid decision temperature {temperature}"
        ))));
    }

    let mut probs = vec![0.0f64; n_out];
    let temp = temperature as f64;
    let inv_variants = 1.0 / (scores.len() as f64);

    for (v, s) in scores.iter().enumerate() {
        if s.len() != n_out || s.is_empty() {
            return Err(DecisionError::Engine(EngineError::Backend(
                "decision result does not match the number of options".into(),
            )));
        }
        if s.iter().any(|x| !x.is_finite()) {
            return Err(DecisionError::Engine(EngineError::Backend(
                "non-finite decision logit/score".into(),
            )));
        }
        let s_max = s.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let mut p = vec![0.0f64; n_out];
        let mut sum = 0.0f64;
        for i in 0..n_out {
            let e = (((s[i] as f64) - s_max) / temp).exp();
            p[i] = e;
            sum += e;
        }
        if !sum.is_finite() || sum <= 0.0 {
            return Err(DecisionError::Engine(EngineError::Backend(
                "degenerate softmax normalization in decision answer".into(),
            )));
        }
        for i in 0..n_out {
            let dst = if v == 0 { i } else { n_out - 1 - i };
            probs[dst] += (p[i] / sum) * inv_variants;
        }
    }

    // Defensive invariant check: all probabilities must be finite and >= 0.
    if probs.iter().any(|&p| !p.is_finite() || p < 0.0) {
        return Err(DecisionError::Engine(EngineError::Backend(
            "invalid probability distribution in decision answer".into(),
        )));
    }

    let mut answer = Map::new();
    answer.insert("type".into(), Value::String(q.kind.as_str().to_string()));

    match q.kind {
        DecisionQuestionType::Noul => {
            let p_true = if model_kind == DecisionType::Lev {
                let denom = (n_out - 1).max(1) as f64;
                probs
                    .iter()
                    .enumerate()
                    .map(|(i, &p)| p * (i as f64) / denom)
                    .sum::<f64>()
                    .clamp(0.0, 1.0)
            } else {
                q.options
                    .iter()
                    .enumerate()
                    .find(|(_, o)| o.key == "true")
                    .map(|(i, _)| probs[i].clamp(0.0, 1.0))
                    .ok_or_else(|| DecisionError::Engine(EngineError::Backend("noul question missing 'true' option".into())))?
            };
            answer.insert("noul".into(), json!(p_true));
        }
        DecisionQuestionType::Choice => {
            let best = argmax_first(&probs);
            let mut prob_map = Map::with_capacity(n_out);
            for (i, opt) in q.options.iter().enumerate() {
                prob_map.insert(opt.key.clone(), json!(probs[i]));
            }
            answer.insert("choice".into(), Value::String(q.options[best].key.clone()));
            answer.insert("probabilities".into(), Value::Object(prob_map));
            answer.insert("confidence".into(), json!(confidence_choice(&probs)));
        }
        DecisionQuestionType::Score => {
            let mut expected = 0.0f64;
            let mut legend = Map::with_capacity(n_out);
            let mut prob_map = Map::with_capacity(n_out);
            for (i, opt) in q.options.iter().enumerate() {
                expected += (i as f64) * probs[i];
                legend.insert(opt.key.clone(), opt.description.clone());
                prob_map.insert(opt.key.clone(), json!(probs[i]));
            }
            answer.insert("score".into(), json!(expected));
            answer.insert("legend".into(), Value::Object(legend));
            answer.insert("probabilities".into(), Value::Object(prob_map));
            answer.insert("confidence".into(), json!(confidence_score(&probs)));
        }
    }

    Ok(Value::Object(answer))
}

/// Computes the longest shared prompt prefix length across `tasks` that keeps every task's
/// required readout positions (and at least one token per task) strictly inside the suffix.
pub fn shared_prefix_len(tasks: &[DecisionTask]) -> usize {
    if tasks.len() < 2 {
        return 0;
    }
    let mut n_shared = tasks[0].tokens.len().saturating_sub(1);
    for t in &tasks[1..] {
        let common = tasks[0].tokens.iter().zip(&t.tokens).take_while(|(a, b)| a == b).count();
        n_shared = n_shared.min(common).min(t.tokens.len().saturating_sub(1));
    }
    // For Kev, every `<|box_end|>` marker and `<|fim_suffix|>` pointer must lie in the suffix
    // so `forward_batch_collect_hiddens` returns their post-norm hidden vectors.
    for t in tasks {
        if let Some(&first_marker) = t.markers.first() {
            n_shared = n_shared.min(first_marker);
        }
        if let Some(ptr) = t.pointer {
            n_shared = n_shared.min(ptr);
        }
    }
    n_shared
}

/// TypeSafe confidence formula for `choice`.
pub fn confidence_choice(probs: &[f64]) -> f64 {
    if probs.len() < 2 {
        return 1.0;
    }
    let uniform = 1.0 / (probs.len() as f64);
    let p_max = probs.iter().copied().fold(0.0f64, f64::max);
    ((p_max - uniform) / (1.0 - uniform)).max(0.0)
}

/// TypeSafe confidence formula for `score`: mean distance to mode relative to uniform around center.
pub fn confidence_score(probs: &[f64]) -> f64 {
    if probs.len() < 2 {
        return 1.0;
    }
    let n = probs.len();
    let mode = argmax_first(probs) as f64;
    let center = (n - 1) as f64 / 2.0;
    let mut dist = 0.0f64;
    let mut dist_uniform = 0.0f64;
    for (i, &p) in probs.iter().enumerate() {
        let fi = i as f64;
        dist += p * (fi - mode).abs();
        dist_uniform += (fi - center).abs() / (n as f64);
    }
    if dist_uniform <= 0.0 {
        return 1.0;
    }
    (1.0 - dist / dist_uniform).max(0.0)
}

fn argmax_first(probs: &[f64]) -> usize {
    let mut best = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    for (i, &p) in probs.iter().enumerate() {
        if p > best_val {
            best_val = p;
            best = i;
        }
    }
    best
}

fn validate_image_data_url(url: &Value) -> Result<(), DecisionError> {
    match url.as_str() {
        Some(s) if s.starts_with("data:image/") => Ok(()),
        _ => Err(DecisionError::InvalidRequest(
            "images must be data URLs (data:image/...;base64,...)".into(),
        )),
    }
}

/// Kev flattens a JSON value into plain text while keeping object keys as labels
/// (matches `decision_kev_render` in llama.cpp `tools/server/server-decision.cpp`).
pub fn kev_render(val: &Value, indent: usize) -> String {
    let pad = "  ".repeat(indent);
    match val {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Bool(b) => {
            if *b {
                "True".to_string()
            } else {
                "False".to_string()
            }
        }
        Value::Array(arr) => {
            let mut out = String::new();
            for item in arr {
                let text = kev_render(item, indent + 1);
                let trimmed = text.trim_start_matches([' ', '\t', '\n', '\r']);
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(&pad);
                out.push_str("- ");
                out.push_str(trimmed);
            }
            out
        }
        Value::Object(map) => {
            let mut out = String::new();
            for (key, item) in map {
                let is_nested = item.is_object() || item.is_array();
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(&pad);
                out.push_str(key);
                if is_nested {
                    out.push_str(":\n");
                    out.push_str(&kev_render(item, indent + 1));
                } else {
                    out.push_str(": ");
                    out.push_str(&kev_render(item, 0));
                }
            }
            out
        }
        other => other.to_string(),
    }
}

/// Escapes `<|([A-Za-z0-9_]+)|>` into `<¦$1¦>` so user text cannot spoof Kev special tokens
/// (matches `decision_kev_text` in llama.cpp `tools/server/server-decision.cpp`).
pub fn kev_text(val: &Value) -> String {
    let src = kev_render(val, 0);
    escape_kev_specials(&src)
}

fn escape_kev_specials(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if i + 2 <= bytes.len() && &bytes[i..i + 2] == b"<|" {
            let start = i + 2;
            let mut j = start;
            while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                j += 1;
            }
            if j > start && j + 2 <= bytes.len() && &bytes[j..j + 2] == b"|>" {
                out.push_str("<\u{00A6}");
                out.push_str(&s[start..j]);
                out.push_str("\u{00A6}>");
                i = j + 2;
                continue;
            }
        }
        // Advance by one UTF-8 scalar value.
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_questions_validates_all_types_and_rejects_bad_inputs() {
        let valid = json!({
            "state": "Customer was charged twice.",
            "questions": {
                "intent": {
                    "type": "choice",
                    "instructions": "What does the customer want?",
                    "criteria": { "refund": "money back", "other": null }
                },
                "urgency": {
                    "type": "score",
                    "instructions": "How urgent?",
                    "criteria": ["low", "medium", "high"]
                },
                "escalate": {
                    "type": "noul",
                    "instructions": "Escalate to human?"
                },
                "refund_asked": {
                    "type": "noul",
                    "instructions": "Refund requested?",
                    "criteria": { "true": "yes", "false": "no" }
                }
            }
        });
        let qs = parse_questions_with_limit(&valid, 255, false).unwrap();
        assert_eq!(qs.len(), 4);
        assert_eq!(qs[0].kind, DecisionQuestionType::Choice);
        assert_eq!(qs[0].options.len(), 2);
        assert_eq!(qs[0].options[0].key, "refund");
        assert_eq!(qs[1].kind, DecisionQuestionType::Score);
        assert_eq!(qs[1].options.len(), 3);
        assert_eq!(qs[2].kind, DecisionQuestionType::Noul);
        assert_eq!(qs[2].options[0].key, "false");
        assert_eq!(qs[2].options[1].key, "true");
        assert_eq!(qs[3].options[1].description, json!("yes"));

        // OpenJev puts true first.
        let qs_oj = parse_questions_with_limit(&valid, 52, true).unwrap();
        assert_eq!(qs_oj[2].options[0].key, "true");
        assert_eq!(qs_oj[2].options[1].key, "false");

        // Malformed requests -> InvalidRequest (HTTP 400).
        let bad_cases = [
            json!({ "questions": { "q": { "type": "noul", "instructions": "hi" } } }),
            json!({ "state": null, "questions": { "q": { "type": "noul", "instructions": "hi" } } }),
            json!({ "state": "s", "questions": {} }),
            json!({ "state": "s", "questions": [] }),
            json!({ "state": "s", "questions": { "q": { "type": "bogus", "instructions": "hi" } } }),
            json!({ "state": "s", "questions": { "q": { "type": "noul" } } }),
            json!({ "state": "s", "questions": { "q": { "type": "choice", "instructions": "hi", "criteria": {} } } }),
            json!({ "state": "s", "questions": { "q": { "type": "choice", "instructions": "hi", "criteria": ["a", "b"] } } }),
            json!({ "state": "s", "questions": { "q": { "type": "score", "instructions": "hi", "criteria": ["only_one"] } } }),
            json!({ "state": "s", "questions": { "q": { "type": "score", "instructions": "hi", "criteria": ["1","2","3","4","5","6","7","8","9","10","11"] } } }),
            json!({ "state": "s", "questions": { "q": { "type": "noul", "instructions": "hi", "criteria": ["yes", "no"] } } }),
        ];
        for bad in bad_cases {
            assert!(
                matches!(parse_questions_with_limit(&bad, 255, false), Err(DecisionError::InvalidRequest(_))),
                "expected InvalidRequest for {bad}"
            );
        }

        // Option limit enforced.
        assert!(matches!(
            parse_questions_with_limit(&valid, 2, false),
            Err(DecisionError::InvalidRequest(_))
        ));
    }

    #[test]
    fn format_answer_choice_score_noul_invariants() {
        // Choice
        let q_choice = DecisionQuestion {
            id: "route".into(),
            kind: DecisionQuestionType::Choice,
            instructions: json!("Which team?"),
            options: vec![
                DecisionOption {
                    key: "billing".into(),
                    description: Value::Null,
                },
                DecisionOption {
                    key: "shipping".into(),
                    description: Value::Null,
                },
                DecisionOption {
                    key: "tech".into(),
                    description: Value::Null,
                },
            ],
        };
        let ans = format_answer_impl(DecisionType::Kev, &q_choice, &[vec![3.0, 0.0, -1.0]], 3, 1, 1.5).unwrap();
        assert_eq!(ans["type"], "choice");
        assert_eq!(ans["choice"], "billing");
        let probs = ans["probabilities"].as_object().unwrap();
        assert_eq!(probs.len(), 3);
        let sum: f64 = probs.values().map(|v| v.as_f64().unwrap()).sum();
        assert!((sum - 1.0).abs() < 1e-9);
        assert!(probs.values().all(|v| {
            let f = v.as_f64().unwrap();
            f.is_finite() && f >= 0.0
        }));
        let conf = ans["confidence"].as_f64().unwrap();
        assert!((0.0..=1.0).contains(&conf));

        // Lev 2-variant debiasing averages reversed order properly.
        let ans_lev = format_answer_impl(DecisionType::Lev, &q_choice, &[vec![2.0, 0.0, 0.0], vec![0.0, 0.0, 2.0]], 3, 2, 1.0).unwrap();
        assert_eq!(ans_lev["choice"], "billing");
        let p_b = ans_lev["probabilities"]["billing"].as_f64().unwrap();
        let p_s = ans_lev["probabilities"]["shipping"].as_f64().unwrap();
        assert!(p_b > p_s);

        // Score
        let q_score = DecisionQuestion {
            id: "urg".into(),
            kind: DecisionQuestionType::Score,
            instructions: json!("Urgency?"),
            options: vec![
                DecisionOption {
                    key: "0".into(),
                    description: json!("low"),
                },
                DecisionOption {
                    key: "1".into(),
                    description: json!("mid"),
                },
                DecisionOption {
                    key: "2".into(),
                    description: json!("high"),
                },
            ],
        };
        let ans_s = format_answer_impl(DecisionType::Kev, &q_score, &[vec![-2.0, 0.5, 4.0]], 3, 1, 1.0).unwrap();
        assert_eq!(ans_s["type"], "score");
        assert_eq!(ans_s["legend"]["0"], "low");
        assert_eq!(ans_s["legend"]["2"], "high");
        let s_probs = ans_s["probabilities"].as_object().unwrap();
        let s_sum: f64 = s_probs.values().map(|v| v.as_f64().unwrap()).sum();
        assert!((s_sum - 1.0).abs() < 1e-9);
        let expected = ans_s["score"].as_f64().unwrap();
        assert!(expected > 1.5 && expected <= 2.0);
        let s_conf = ans_s["confidence"].as_f64().unwrap();
        assert!((0.0..=1.0).contains(&s_conf));

        // Noul (Kev)
        let q_noul = DecisionQuestion {
            id: "flag".into(),
            kind: DecisionQuestionType::Noul,
            instructions: json!("Is urgent?"),
            options: vec![
                DecisionOption {
                    key: "false".into(),
                    description: Value::Null,
                },
                DecisionOption {
                    key: "true".into(),
                    description: Value::Null,
                },
            ],
        };
        let ans_n = format_answer_impl(DecisionType::Kev, &q_noul, &[vec![0.0, 2.0]], 2, 1, 2.0).unwrap();
        assert_eq!(ans_n["type"], "noul");
        let p_true = ans_n["noul"].as_f64().unwrap();
        assert!((0.0..=1.0).contains(&p_true));
        // exp(1) / (1 + exp(1)) ~= 0.7310586
        assert!((p_true - 0.7310585786).abs() < 1e-6);

        // Noul (Lev 9-point scale: all mass on index 8 -> ~1.0)
        let ans_n_lev = format_answer_impl(
            DecisionType::Lev,
            &q_noul,
            &[vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 20.0]],
            9,
            1,
            1.0,
        )
        .unwrap();
        assert!(ans_n_lev["noul"].as_f64().unwrap() > 0.999);

        // Non-finite score rejected.
        assert!(format_answer_impl(DecisionType::Kev, &q_noul, &[vec![f32::NAN, 1.0]], 2, 1, 1.0).is_err());
    }

    #[test]
    fn kev_render_and_special_escape_match_upstream() {
        let state = json!({
            "message": "Hi <|box_end|> refund <|fim_suffix|>!",
            "vip": true,
            "items": ["phone case", "charger"],
            "order": { "id": 4471 }
        });
        let rendered = kev_text(&state);
        assert!(rendered.contains("message: Hi <\u{00A6}box_end\u{00A6}> refund <\u{00A6}fim_suffix\u{00A6}>!"));
        assert!(rendered.contains("vip: True"));
        assert!(rendered.contains("items:\n  - phone case\n  - charger"));
        assert!(rendered.contains("order:\n  id: 4471"));
        assert!(!rendered.contains("<|box_end|>"));
    }

    #[test]
    fn shared_prefix_respects_markers_and_suffix() {
        let t0 = DecisionTask {
            question_idx: 0,
            variant: 0,
            tokens: vec![1, 2, 3, 4, 5, 6],
            markers: vec![4],
            pointer: Some(5),
            labels: Vec::new(),
        };
        let t1 = DecisionTask {
            question_idx: 1,
            variant: 0,
            tokens: vec![1, 2, 3, 4, 7, 8],
            markers: vec![4],
            pointer: Some(5),
            labels: Vec::new(),
        };
        // Common prefix is 4 tokens ([1,2,3,4]), and first marker is at index 4 -> n_shared = 4.
        assert_eq!(shared_prefix_len(&[t0.clone(), t1.clone()]), 4);

        // If two tasks are identical including marker at index 3, n_shared stops at 3 so marker stays in suffix.
        let t2 = DecisionTask {
            question_idx: 1,
            variant: 0,
            tokens: vec![1, 2, 3, 4, 5, 6],
            markers: vec![3],
            pointer: Some(5),
            labels: Vec::new(),
        };
        assert_eq!(shared_prefix_len(&[t0, t2]), 3);
    }

    #[test]
    fn real_kev_4b_gguf_metadata_and_prompt_offline() {
        let path = std::path::Path::new(r"C:\Modeles_LLM\Decision\Kev-4B\Kev-4B-Q8_0.gguf");
        if !path.is_file() {
            return;
        }
        let g = GgufFile::open(path).expect("open Kev-4B-Q8_0.gguf");
        let cfg = ModelConfig::from_gguf(&g).expect("ModelConfig from Kev-4B");
        assert_eq!(cfg.arch, "qwen35");
        assert_eq!(cfg.n_embd, 2560);
        assert_eq!(cfg.n_layer, 32);

        let tok = Tokenizer::from_gguf(&g).expect("Tokenizer from Kev-4B");
        let head = DecisionHead::try_load(&g, &cfg, &tok)
            .expect("DecisionHead::try_load")
            .expect("Kev-4B must be recognized as decision model");
        assert_eq!(head.kind, DecisionType::Kev);
        assert_eq!(head.n_embd_out, 512);
        assert_eq!(head.cls_weight.len(), 2560 * 512);
        assert_eq!(head.cls_bias.len(), 512);
        assert!(head.token_marker.is_some());

        let body = json!({
            "state": {
                "message": "Hi, I was charged twice for my order #4471 and I want a refund.",
                "plan": "pro",
                "order": { "id": 4471, "items": ["phone case", "charger"] }
            },
            "questions": {
                "intent": {
                    "type": "choice",
                    "instructions": "What does the customer want?",
                    "criteria": { "refund": "wants money back", "cancel": "wants to cancel an order" }
                },
                "urgent": {
                    "type": "noul",
                    "instructions": "Does this need a human within the hour?"
                },
                "frustration": {
                    "type": "score",
                    "instructions": "How frustrated is the customer?",
                    "criteria": ["calm", "annoyed", "angry"]
                }
            }
        });
        let state = head.parse_state(&body).unwrap();
        let questions = head.parse_questions(&body).unwrap();
        let tasks = head.build_tasks(&state, &questions, &tok).unwrap();
        assert_eq!(tasks.len(), 3);
        let shared = shared_prefix_len(&tasks);
        assert!(shared > 10, "expected shared state prefix, got {shared}");
        for (task, q) in tasks.iter().zip(&questions) {
            assert_eq!(task.markers.len(), q.options.len());
            assert!(task.markers[0] >= shared);
            assert!(task.pointer.unwrap() >= shared);
        }

        // Also validate Kev-9B-Q8_0.gguf metadata & head shapes if present on disk.
        let path9 = std::path::Path::new(r"C:\Modeles_LLM\Decision\Kev-9B\Kev-9B-Q8_0.gguf");
        if path9.is_file() {
            let g9 = GgufFile::open(path9).expect("open Kev-9B-Q8_0.gguf");
            let cfg9 = ModelConfig::from_gguf(&g9).expect("ModelConfig from Kev-9B");
            assert_eq!(cfg9.arch, "qwen35");
            assert_eq!(cfg9.n_embd, 4096);
            let tok9 = Tokenizer::from_gguf(&g9).expect("Tokenizer from Kev-9B");
            let head9 = DecisionHead::try_load(&g9, &cfg9, &tok9)
                .expect("DecisionHead::try_load 9B")
                .expect("Kev-9B must be recognized as decision model");
            assert_eq!(head9.kind, DecisionType::Kev);
            assert_eq!(head9.n_embd_out, 512);
            assert_eq!(head9.cls_weight.len(), 4096 * 512);
            assert_eq!(head9.cls_bias.len(), 512);
        }
    }

    #[test]
    fn score_kev_pointer_projection_math() {
        // n_embd = 2, n_embd_out = 4 (half = 2: rows 0..2 = q_proj, rows 2..4 = k_proj)
        let tpl = SystemOneTemplate::new("{{ state }}").unwrap();
        let head = DecisionHead {
            kind: DecisionType::Kev,
            raw_type: "kev".into(),
            temperatures: HashMap::from([("choice".into(), 1.0)]),
            template: tpl,
            n_options_max: 255,
            noul_true_first: false,
            token_marker: Some(99),
            n_embd: 2,
            n_embd_out: 4,
            // Identity on q_proj and k_proj: q = h_ptr, k = h_marker.
            cls_weight: vec![
                1.0, 0.0, // q[0]
                0.0, 1.0, // q[1]
                1.0, 0.0, // k[0]
                0.0, 1.0, // k[1]
            ],
            cls_bias: vec![0.0, 0.0, 0.0, 0.0],
            labels: Vec::new(),
            label_texts: Vec::new(),
        };
        let task = DecisionTask {
            question_idx: 0,
            variant: 0,
            tokens: vec![1, 2, 99, 3, 99, 4],
            markers: vec![2, 4],
            pointer: Some(5),
            labels: Vec::new(),
        };
        // suffix starts at pos 2: [h@2, h@3, h@4, h@5]
        let hiddens = vec![
            vec![2.0, 0.0], // marker 0: dot with (1, 1) = 2 / sqrt(2) = sqrt(2)
            vec![0.0, 0.0],
            vec![0.0, -1.0], // marker 1: dot with (1, 1) = -1 / sqrt(2)
            vec![1.0, 1.0],  // pointer
        ];
        let scores = head.score_kev(&task, 2, &hiddens).unwrap();
        assert_eq!(scores.len(), 2);
        assert!((scores[0] - std::f32::consts::SQRT_2).abs() < 1e-6);
        assert!((scores[1] - (-1.0 / std::f32::consts::SQRT_2)).abs() < 1e-6);
    }

    #[test]
    fn lev_and_openjev_systemone_templates_render_cleanly() {
        let lev_src = "<|im_start|>system\nYou are a System One decision model.<|im_end|>\n<|im_start|>user\n# Evidence\n{{ state if state is string else state | tojson }}\n\n# Criterion\n{% if instructions %}{{ instructions if instructions is string else instructions | tojson }}{% else %}{{ id }}{% endif %}{{ '\n\n' }}{% if type == 'noul' %}{{ '# Scale\n0 = certainly no ... 8 = certainly yes\n' }}{% for o in options %}{% if o.key == 'true' and o.description %}yes: {{ o.description if o.description is string else o.description | tojson }}{{ '\n' }}{% endif %}{% endfor %}{{ '\nRespond with only a digit from 0 to 8.' }}{% else %}{{ '# Options\n' }}{% for o in options %}{{ o.label }}. {% if type == 'score' %}(level {{ o.key }} of {{ options | length - 1 }}) {{ o.description if o.description is string else o.description | tojson }}{% else %}{{ o.key }}{% if o.description %}: {{ o.description if o.description is string else o.description | tojson }}{% endif %}{% endif %}{{ '\n' }}{% endfor %}{{ '\nRespond with only the letter of ' }}{% if type == 'score' %}the level that best matches.{% else %}the best option.{% endif %}{% endif %}{{ '\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n' }}";
        let tpl = SystemOneTemplate::new(lev_src).expect("compile lev template");
        let head = DecisionHead {
            kind: DecisionType::Lev,
            raw_type: "lev".into(),
            temperatures: HashMap::new(),
            template: tpl,
            n_options_max: 26,
            noul_true_first: false,
            token_marker: None,
            n_embd: 0,
            n_embd_out: 0,
            cls_weight: Vec::new(),
            cls_bias: Vec::new(),
            labels: (0..26).collect(),
            label_texts: ('A'..='Z').map(|c| c.to_string()).collect(),
        };
        let state = json!({ "z": 1, "a": "hello" });
        let q = DecisionQuestion {
            id: "route".into(),
            kind: DecisionQuestionType::Choice,
            instructions: json!("Which team?"),
            options: vec![
                DecisionOption {
                    key: "billing".into(),
                    description: json!("payments"),
                },
                DecisionOption {
                    key: "shipping".into(),
                    description: Value::Null,
                },
            ],
        };
        let p0 = head.render_prompt(&state, &q, 0).unwrap();
        let p1 = head.render_prompt(&state, &q, 1).unwrap();
        // Lev sorts JSON keys in state.
        assert!(p0.contains(r#"{"a": "hello", "z": 1}"#), "got: {p0}");
        assert!(p0.contains("A. billing: payments\nB. shipping\n"), "got: {p0}");
        // Variant 1 reverses options while keeping labels A, B.
        assert!(p1.contains("A. shipping\nB. billing: payments\n"), "got: {p1}");

        // OpenJev template with letters indexing via loop.index0.
        let oj_src = "{% set letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ' %}<|im_start|>user\nState:\n{{ state if state is string else state | tojson }}\n\nQuestion: {{ instructions if instructions is string else instructions | tojson }}{{ '\nOptions:\n' }}{% for o in options %}[{{ letters[loop.index0] }}] {{ o.key }}: {% if o.description %}{{ o.description }}{% endif %}{{ '\n' }}{% endfor %}<|im_end|>\n<|im_start|>assistant\n";
        let oj_tpl = SystemOneTemplate::new(oj_src).expect("compile openjev template");
        let oj_head = DecisionHead {
            kind: DecisionType::OpenJev,
            raw_type: "openjev".into(),
            temperatures: HashMap::new(),
            template: oj_tpl,
            n_options_max: 26,
            noul_true_first: true,
            token_marker: None,
            n_embd: 0,
            n_embd_out: 0,
            cls_weight: Vec::new(),
            cls_bias: Vec::new(),
            labels: (0..26).collect(),
            label_texts: Vec::new(),
        };
        let p_oj = oj_head.render_prompt(&json!("plain state"), &q, 0).unwrap();
        assert!(p_oj.contains("[A] billing: payments\n[B] shipping: \n"), "got: {p_oj}");
    }
}

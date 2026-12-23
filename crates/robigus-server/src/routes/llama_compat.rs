//! The llama-server endpoints clients use to measure a prompt before sending it: `/props`, `/tokenize` and
//! `/apply-template`. Like its router, they take the model as a parameter (default: the loaded one).
use super::*;
use crate::*;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use std::sync::Arc;

#[derive(serde::Deserialize)]
pub(crate) struct ModelQuery {
    model: Option<String>,
}

fn wanted_model(st: &AppState, name: Option<&str>) -> Result<robigus_gguf::catalog::CatalogEntry, Box<Response>> {
    let active = st.active_meta.read().unwrap().as_ref().map(|m| m.0.clone());
    let Some(id) = name.filter(|n| !n.is_empty()).map(str::to_string).or(active) else {
        return Err(Box::new(oai_error(
            StatusCode::BAD_REQUEST,
            "no model is loaded: name one with `model`",
        )));
    };
    st.find_model(&id)
        .ok_or_else(|| Box::new(oai_error(StatusCode::NOT_FOUND, format!("unknown model {id}"))))
}

/// The served context (the one it was loaded with, else the one it would be) and the modalities of a model.
pub(crate) async fn props(State(st): State<Arc<AppState>>, Query(q): Query<ModelQuery>) -> Response {
    let entry = match wanted_model(&st, q.model.as_deref()) {
        Ok(e) => e,
        Err(r) => return *r,
    };
    let n_ctx = match st.max_ctx_of(&entry.id) {
        0 => st.wanted_ctx(&entry),
        n => n,
    };
    Json(json!({
        "default_generation_settings": { "n_ctx": n_ctx },
        "total_slots": 1,
        "model_alias": entry.id,
        "model_path": entry.path.display().to_string(),
        "modalities": { "vision": st.vision_mmproj(&entry).is_some() },
    }))
    .into_response()
}

pub(crate) async fn tokenize(State(st): State<Arc<AppState>>, Json(body): Json<Value>) -> Response {
    let entry = match wanted_model(&st, body["model"].as_str()) {
        Ok(e) => e,
        Err(r) => return *r,
    };
    let Some(text) = body["content"].as_str() else {
        return oai_error(StatusCode::BAD_REQUEST, "`content` must be a string");
    };
    let flag = |k: &str, d: bool| body[k].as_bool().unwrap_or(d);
    match cached_tokens(
        entry.path.clone(),
        text.to_string(),
        flag("add_special", false),
        flag("parse_special", true),
    )
    .await
    {
        Some(tokens) => Json(json!({ "tokens": tokens })).into_response(),
        None => oai_error(StatusCode::INTERNAL_SERVER_ERROR, "the model's tokenizer could not be read"),
    }
}

/// The prompt `/v1/chat/completions` would evaluate for the same body. Loads the model, as the request itself will.
pub(crate) async fn apply_template(State(st): State<Arc<AppState>>, Json(req): Json<ChatReq>) -> Response {
    let entry = match wanted_model(&st, Some(&req.model)) {
        Ok(e) => e,
        Err(r) => return *r,
    };
    if st.engine_kind(&entry) != "native-vulkan" {
        return oai_error(StatusCode::NOT_IMPLEMENTED, "the native engine does not serve this model");
    }
    match st.ensure_native(&entry).await {
        Ok((fam, _)) => Json(json!({ "prompt": chat_prompt(&st, &entry, fam, &req, false, false).prompt })).into_response(),
        Err(e) => oai_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

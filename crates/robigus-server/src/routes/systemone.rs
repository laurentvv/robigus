//! TypeSafe-compatible `POST /v1/systemone` endpoint (llama.cpp PR #29818, commit `a4cb4c61`).
use crate::*;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use robigus_engine::decision::{parse_questions_with_limit, DecisionError, DecisionType};
use robigus_gguf::catalog::CatalogEntry;
use serde_json::{json, Value};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

/// Resolves which model serves a `/v1/systemone` request:
/// 1. Explicit `"model"` field in the JSON body (when provided).
/// 2. Currently resident native model (if any; a non-decision resident model yields HTTP 501).
/// 3. Sole decision model in the catalog (if exactly one exists).
fn resolve_decision_model(st: &AppState, body: &Value) -> Result<CatalogEntry, (StatusCode, String)> {
    if let Some(m) = body.get("model") {
        if !m.is_null() {
            let name = m
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| (StatusCode::BAD_REQUEST, "\"model\" must be a non-empty string".into()))?;
            let entry = st
                .find_model(name)
                .ok_or_else(|| (StatusCode::NOT_FOUND, format!("unknown model '{name}'")))?;
            return Ok(entry);
        }
    }

    if let Some(active_id) = st.active_meta.read().unwrap().as_ref().map(|m| m.0.clone()) {
        if let Some(entry) = st.find_model(&active_id) {
            return Ok(entry);
        }
    }

    let catalog = st.catalog();
    let decision_models: Vec<CatalogEntry> = catalog
        .iter()
        .filter(|e| !e.is_mmproj && e.decision_type.is_some())
        .cloned()
        .collect();
    match decision_models.len() {
        0 => Err((StatusCode::NOT_IMPLEMENTED, "This model is not a decision model".into())),
        1 => Ok(decision_models.into_iter().next().unwrap()),
        n => Err((
            StatusCode::BAD_REQUEST,
            format!(
                "{n} decision models are available; load one first (/v1/robigus/models/{{id}}/load) or specify \"model\" in the request"
            ),
        )),
    }
}

/// Fast schema pre-check before touching the GPU so malformed payloads always fail with HTTP 400.
fn prevalidate_body(body: &Value) -> Result<(), (StatusCode, String)> {
    let obj = body
        .as_object()
        .ok_or_else(|| (StatusCode::BAD_REQUEST, "request body must be a JSON object".into()))?;
    if !obj.get("state").is_some_and(|v| !v.is_null()) {
        return Err((StatusCode::BAD_REQUEST, "\"state\" must be provided".into()));
    }
    if let Some(imgs) = obj.get("images").filter(|v| !v.is_null()) {
        let Some(arr) = imgs.as_array() else {
            return Err((StatusCode::BAD_REQUEST, "\"images\" must be an array".into()));
        };
        for u in arr {
            if !u.as_str().is_some_and(|s| s.starts_with("data:image/")) {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "images must be data URLs (data:image/...;base64,...)".into(),
                ));
            }
        }
    }
    parse_questions_with_limit(body, 255, false).map_err(|e| match e {
        DecisionError::InvalidRequest(msg) => (StatusCode::BAD_REQUEST, msg),
        DecisionError::NotSupported(msg) => (StatusCode::NOT_IMPLEMENTED, msg),
        DecisionError::Engine(err) => (StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    })?;
    Ok(())
}

pub(crate) async fn systemone(State(st): State<Arc<AppState>>, raw_body: Bytes) -> Response {
    st.requests_total.fetch_add(1, Ordering::Relaxed);
    let t0 = Instant::now();

    let body: Value = match serde_json::from_slice(&raw_body) {
        Ok(v) => v,
        Err(e) => {
            tracing::warn!(error = %e, "systemone invalid JSON body");
            return oai_error(StatusCode::BAD_REQUEST, format!("invalid JSON body: {e}"));
        }
    };

    if let Err((code, msg)) = prevalidate_body(&body) {
        tracing::warn!(status = code.as_u16(), error = %msg, "systemone validation rejected");
        return oai_error(code, msg);
    }

    let entry = match resolve_decision_model(&st, &body) {
        Ok(e) => e,
        Err((code, msg)) => {
            tracing::warn!(status = code.as_u16(), error = %msg, "systemone model resolution failed");
            return oai_error(code, msg);
        }
    };

    let Some(ref raw_dtype) = entry.decision_type else {
        return oai_error(StatusCode::NOT_IMPLEMENTED, "This model is not a decision model");
    };
    if DecisionType::from_name(raw_dtype).is_none() || st.engine_kind(&entry) != "native-vulkan" {
        return oai_error(
            StatusCode::NOT_IMPLEMENTED,
            format!(
                "decision model '{}' (arch='{}', decision.type='{}') is not supported by the native engine",
                entry.id, entry.arch, raw_dtype
            ),
        );
    }

    if let Err(e) = st.ensure_native(&entry).await {
        tracing::error!(model = %entry.id, error = %e, "systemone model load failed");
        return oai_error(StatusCode::INTERNAL_SERVER_ERROR, e);
    }

    let st_c = Arc::clone(&st);
    let model_id = entry.id.clone();
    let res = tokio::task::spawn_blocking(move || {
        let mut guard = st_c.native.blocking_lock();
        let Some(active) = guard.as_mut() else {
            return Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                "native engine unloaded before request ran".to_string(),
            ));
        };
        if active.id != model_id {
            return Err((
                StatusCode::CONFLICT,
                format!("model mismatch: requested '{model_id}' but '{}' is loaded", active.id),
            ));
        }
        let out = match active.engine.decide(&body) {
            Ok(r) => r,
            Err(DecisionError::InvalidRequest(msg)) => return Err((StatusCode::BAD_REQUEST, msg)),
            Err(DecisionError::NotSupported(msg)) => return Err((StatusCode::NOT_IMPLEMENTED, msg)),
            Err(DecisionError::Engine(e)) => {
                let msg = e.to_string();
                let code = if matches!(e, robigus_engine::EngineError::Context(_)) {
                    StatusCode::BAD_REQUEST
                } else {
                    StatusCode::INTERNAL_SERVER_ERROR
                };
                if e.is_device_lost() {
                    st_c.forget_native_after_device_loss(&mut guard, &model_id);
                }
                return Err((code, msg));
            }
        };
        st_c.governor.blocking_lock().touch(&model_id, Instant::now());
        Ok(out)
    })
    .await;

    match res {
        Ok(Ok(out)) => {
            st.prompt_tokens_total.fetch_add(out.input_tokens as u64, Ordering::Relaxed);
            tracing::info!(
                model = %entry.id,
                questions = out.answers.len(),
                input_tokens = out.input_tokens,
                elapsed_ms = t0.elapsed().as_millis() as u64,
                "systemone completed"
            );
            Json(json!({
                "model": entry.id,
                "answers": out.answers,
                "usage": {
                    "input_tokens": out.input_tokens,
                    "output_tokens": 0,
                }
            }))
            .into_response()
        }
        Ok(Err((code, msg))) => {
            tracing::warn!(model = %entry.id, status = code.as_u16(), error = %msg, "systemone error");
            oai_error(code, msg)
        }
        Err(e) => {
            tracing::error!(model = %entry.id, error = %e, "systemone task join failed");
            oai_error(StatusCode::INTERNAL_SERVER_ERROR, format!("systemone task failed: {e}"))
        }
    }
}

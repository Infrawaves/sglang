// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Dynamic hot-reload for 429 overload admission limits from a Kubernetes
//! `ConfigMap` (API watch) or a local JSON file (e.g. mounted ConfigMap).
//!
//! Design invariants:
//! - **Master kill-switch**: `"enabled": false` immediately disables every 429
//!   overload gate (`max_prefill_queue_ms`, `spillover_prefill_queue_ms`,
//!   `max_decode_kv_usage`, `heavy_req_*`) across all replicas with zero
//!   restart.
//! - **Fail-safe validation**: malformed JSON, unknown fields, or out-of-range
//!   values are rejected cleanly; the router logs an error, increments
//!   `sgl_router_admission_config_reload_errors_total`, and keeps the last
//!   known good configuration untouched.
//! - **Fallback to startup CLI baseline**: if the ConfigMap or file is absent
//!   on startup or later deleted, the router reverts to the CLI startup limits.

use std::collections::BTreeMap;
use std::ops::Deref;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use futures::StreamExt;
use k8s_openapi::api::core::v1::ConfigMap;
use kube::runtime::watcher::{self, Event};
use kube::{Api, Client};
use parking_lot::RwLock;
use serde_json::{Map, Value};
use tokio::task::JoinHandle;

use crate::config::AdmissionConfigSource;
use crate::policies_reorg::admission::{
    AdmissionLimits, Decision, EngineAdmission, EngineMetrics, RequestAdmissionContext,
};
use crate::policies_reorg::PickError;
use crate::workers::{HeavyGateLimitsHandle, Worker};

/// Default key inside a Kubernetes `ConfigMap` holding JSON admission limits.
pub const DEFAULT_ADMISSION_CONFIGMAP_KEY: &str = "admission.json";

/// Startup initial fetch timeout so an unreachable apiserver never blocks boot.
const INITIAL_FETCH_TIMEOUT: Duration = Duration::from_secs(3);

/// Poll interval for `--admission-config-file` (mounted ConfigMap volume or local file).
const FILE_POLL_INTERVAL: Duration = Duration::from_secs(2);

/// Parsed dynamic admission configuration document.
#[derive(Debug, Clone, PartialEq)]
pub struct AdmissionConfigSpec {
    /// Master kill-switch. When `false`, all overload admission gates are turned off.
    pub enabled: bool,
    /// Validated overload limits applied when `enabled == true`.
    pub limits: AdmissionLimits,
}

impl Default for AdmissionConfigSpec {
    fn default() -> Self {
        Self {
            enabled: true,
            limits: AdmissionLimits::default(),
        }
    }
}

/// Borrowed or dynamically-owned reference to the active [`AdmissionLimits`].
pub enum AdmissionLimitsRef<'a> {
    Borrowed(&'a AdmissionLimits),
    Owned(Arc<AdmissionLimits>),
}

impl Deref for AdmissionLimitsRef<'_> {
    type Target = AdmissionLimits;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Borrowed(limits) => limits,
            Self::Owned(limits) => limits,
        }
    }
}

/// Point-in-time snapshot exported on `/metrics`.
#[derive(Debug, Clone)]
pub struct AdmissionMetricsSnapshot {
    pub enabled: bool,
    pub generation: u64,
    pub reload_errors: u64,
    pub max_prefill_queue_ms: f64,
    pub max_decode_kv_usage: f64,
}

#[derive(Debug, Clone)]
struct LiveAdmissionState {
    enabled: bool,
    /// `None` means no dynamic override is active (use startup CLI baseline).
    override_limits: Option<Arc<AdmissionLimits>>,
    generation: u64,
}

/// Thread-safe holder for hot-reloaded overload admission limits.
///
/// Shares a [`HeavyGateLimitsHandle`] with [`crate::workers::HeavyRequestGate`]
/// so concurrency caps stay synchronized atomically whenever limits change.
#[derive(Debug)]
pub struct DynamicAdmission {
    baseline: AdmissionLimits,
    state: RwLock<LiveAdmissionState>,
    reload_errors: AtomicU64,
    heavy_limits: HeavyGateLimitsHandle,
}

impl DynamicAdmission {
    pub fn new(baseline: AdmissionLimits, heavy_limits: HeavyGateLimitsHandle) -> Self {
        Self {
            baseline,
            state: RwLock::new(LiveAdmissionState {
                enabled: true,
                override_limits: None,
                generation: 0,
            }),
            reload_errors: AtomicU64::new(0),
            heavy_limits,
        }
    }

    /// Active dynamic override if one has been applied; `None` falls back to
    /// the static startup config (preserving tests that mutate
    /// `ctx.config.model.reorg_admission` directly).
    pub fn override_limits(&self) -> Option<Arc<AdmissionLimits>> {
        self.state.read().override_limits.clone()
    }

    /// Resolve effective limits using `fallback` when no dynamic override is active.
    pub fn resolve<'a>(&self, fallback: &'a AdmissionLimits) -> AdmissionLimitsRef<'a> {
        match self.override_limits() {
            Some(limits) => AdmissionLimitsRef::Owned(limits),
            None => AdmissionLimitsRef::Borrowed(fallback),
        }
    }

    /// Resolve effective limits as an owned `Arc`, falling back to startup CLI baseline.
    pub fn current_or_baseline(&self) -> Arc<AdmissionLimits> {
        self.override_limits()
            .unwrap_or_else(|| Arc::new(self.baseline.clone()))
    }

    pub fn is_enabled(&self) -> bool {
        self.state.read().enabled
    }

    pub fn generation(&self) -> u64 {
        self.state.read().generation
    }

    pub fn reload_errors(&self) -> u64 {
        self.reload_errors.load(Ordering::Relaxed)
    }

    pub fn metrics_snapshot(&self, fallback: &AdmissionLimits) -> AdmissionMetricsSnapshot {
        let guard = self.state.read();
        let active = guard.override_limits.as_deref().unwrap_or(fallback);
        AdmissionMetricsSnapshot {
            enabled: guard.enabled,
            generation: guard.generation,
            reload_errors: self.reload_errors.load(Ordering::Relaxed),
            max_prefill_queue_ms: active.max_prefill_queue_ms.unwrap_or(0.0),
            max_decode_kv_usage: active.max_decode_kv_usage.unwrap_or(0.0),
        }
    }

    /// Apply a validated dynamic spec atomically, syncing [`HeavyRequestGate`].
    /// No-ops (without bumping generation) when the effective config is identical.
    pub fn apply_spec(&self, spec: AdmissionConfigSpec, source: &str) -> Result<bool> {
        spec.limits
            .validate()
            .map_err(|e| anyhow!("invalid admission limits: {e}"))?;
        let effective = if spec.enabled {
            spec.limits
        } else {
            AdmissionLimits::default()
        };

        let mut guard = self.state.write();
        if guard.enabled == spec.enabled
            && guard
                .override_limits
                .as_deref()
                .is_some_and(|cur| cur == &effective)
        {
            return Ok(false);
        }

        self.sync_heavy_gate(&effective);
        guard.enabled = spec.enabled;
        guard.override_limits = Some(Arc::new(effective.clone()));
        guard.generation += 1;
        let generation = guard.generation;
        drop(guard);

        tracing::info!(
            source = %source,
            generation,
            enabled = spec.enabled,
            max_prefill_queue_ms = ?effective.max_prefill_queue_ms,
            spillover_prefill_queue_ms = ?effective.spillover_prefill_queue_ms,
            max_decode_kv_usage = ?effective.max_decode_kv_usage,
            min_prefill_throughput_tps = effective.effective_min_prefill_throughput_tps(),
            max_prefill_throughput_tps = effective.effective_max_prefill_throughput_tps(),
            heavy_req_min_tokens = ?effective.heavy_req_min_tokens,
            heavy_req_min_images = ?effective.heavy_req_min_images,
            heavy_req_max_per_worker = ?effective.heavy_req_max_per_worker,
            heavy_req_max_pool = ?effective.heavy_req_max_pool,
            heavy_req_min_queue_ms = ?effective.heavy_req_min_queue_ms,
            overload_retry_after_secs = effective.effective_overload_retry_after_secs(),
            "dynamic admission configuration reloaded",
        );
        Ok(true)
    }

    /// Revert to startup CLI baseline limits (e.g. when a watched ConfigMap or file is deleted).
    pub fn revert_to_baseline(&self, source: &str, reason: &str) -> bool {
        let mut guard = self.state.write();
        if guard.override_limits.is_none() && guard.enabled {
            return false;
        }
        self.sync_heavy_gate(&self.baseline);
        guard.enabled = true;
        guard.override_limits = None;
        guard.generation += 1;
        let generation = guard.generation;
        drop(guard);

        tracing::warn!(
            source = %source,
            reason = %reason,
            generation,
            max_prefill_queue_ms = ?self.baseline.max_prefill_queue_ms,
            max_decode_kv_usage = ?self.baseline.max_decode_kv_usage,
            "dynamic admission configuration reverted to startup CLI baseline",
        );
        true
    }

    /// Record a parse/validation/watch error while keeping the last known good config intact.
    pub fn record_error(&self, source: &str, error: &str) {
        let total = self.reload_errors.fetch_add(1, Ordering::Relaxed) + 1;
        tracing::error!(
            source = %source,
            reload_errors = total,
            error = %error,
            "rejected invalid dynamic admission configuration; keeping previous valid limits",
        );
    }

    fn sync_heavy_gate(&self, limits: &AdmissionLimits) {
        if limits.has_heavy_gate() {
            self.heavy_limits.update_limits(
                limits.heavy_req_max_pool.map(|n| n as usize),
                limits.heavy_req_max_per_worker.map(|n| n as usize),
            );
        } else {
            self.heavy_limits.update_limits(None, None);
        }
    }
}

/// Reorg-mode [`EngineAdmission`] adapter that evaluates live ConfigMap/file
/// updates dynamically while preserving optional per-bucket static overrides.
#[derive(Debug)]
pub struct DynamicEngineAdmission {
    dynamic: Arc<DynamicAdmission>,
    group_overrides: Option<AdmissionLimits>,
    baseline_merged: AdmissionLimits,
}

impl DynamicEngineAdmission {
    pub fn new(
        dynamic: Arc<DynamicAdmission>,
        group_overrides: Option<AdmissionLimits>,
        baseline_merged: AdmissionLimits,
    ) -> Self {
        Self {
            dynamic,
            group_overrides,
            baseline_merged,
        }
    }

    fn effective(&self) -> AdmissionLimits {
        if !self.dynamic.is_enabled() {
            return AdmissionLimits::default();
        }
        match self.dynamic.override_limits() {
            Some(live) => match &self.group_overrides {
                Some(overrides) => overrides.or(&live),
                None => (*live).clone(),
            },
            None => self.baseline_merged.clone(),
        }
    }
}

impl EngineAdmission for DynamicEngineAdmission {
    fn check(&self, engine: &Worker, metrics: &EngineMetrics) -> Result<Decision, PickError> {
        self.effective().check(engine, metrics)
    }

    fn check_with_request(
        &self,
        engine: &Worker,
        metrics: &EngineMetrics,
        request: RequestAdmissionContext,
    ) -> Result<Decision, PickError> {
        self.effective()
            .check_with_request(engine, metrics, request)
    }
}

/// Parse a JSON admission spec document.
///
/// Accepts top-level `"enabled"` (`bool`, defaults to `true`) alongside any
/// [`AdmissionLimits`] fields. Unknown fields are rejected strictly so typos
/// cannot silently fail open.
pub fn parse_admission_json(raw: &str) -> Result<AdmissionConfigSpec> {
    let value: Value = serde_json::from_str(raw).context("parse admission JSON")?;
    parse_admission_value(value)
}

fn parse_admission_value(value: Value) -> Result<AdmissionConfigSpec> {
    let mut map = match value {
        Value::Object(map) => map,
        _ => bail!("admission config must be a JSON object"),
    };
    let enabled = match map.remove("enabled") {
        None | Some(Value::Null) => true,
        Some(Value::Bool(b)) => b,
        Some(other) => bail!("field `enabled` must be a boolean, got {other}"),
    };
    let limits: AdmissionLimits =
        serde_json::from_value(Value::Object(map)).context("decode admission limits")?;
    limits
        .validate()
        .map_err(|e| anyhow!("invalid admission limits: {e}"))?;
    Ok(AdmissionConfigSpec { enabled, limits })
}

/// Parse a Kubernetes `ConfigMap.data` map into an optional [`AdmissionConfigSpec`].
///
/// - If `data` contains `key` (default `"admission.json"`): parses that entry as JSON
///   (an empty/whitespace value yields `Ok(None)` → revert to baseline).
/// - If `data` is empty: returns `Ok(None)` → revert to baseline.
/// - Otherwise: parses flat `key: value` string entries (accepting both `snake_case`
///   and `kebab-case` keys, e.g. `enabled: "false"`, `max_prefill_queue_ms: "8000"`).
pub fn parse_configmap_data(
    data: &BTreeMap<String, String>,
    key: &str,
) -> Result<Option<AdmissionConfigSpec>> {
    if let Some(raw) = data.get(key) {
        if raw.trim().is_empty() {
            return Ok(None);
        }
        return parse_admission_json(raw).map(Some);
    }
    if data.is_empty() {
        return Ok(None);
    }
    let mut map = Map::new();
    for (k, v) in data {
        let normalized_key = k.trim().replace('-', "_");
        let trimmed = v.trim();
        let parsed = if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("null") {
            Value::Null
        } else if trimmed.eq_ignore_ascii_case("true") {
            Value::Bool(true)
        } else if trimmed.eq_ignore_ascii_case("false") {
            Value::Bool(false)
        } else if let Ok(n) = trimmed.parse::<u64>() {
            Value::Number(n.into())
        } else if let Ok(f) = trimmed.parse::<f64>() {
            serde_json::Number::from_f64(f)
                .map(Value::Number)
                .ok_or_else(|| anyhow!("non-finite float for `{normalized_key}`: {trimmed}"))?
        } else {
            bail!("invalid scalar value for `{normalized_key}`: `{trimmed}`");
        };
        map.insert(normalized_key, parsed);
    }
    parse_admission_value(Value::Object(map)).map(Some)
}

fn apply_configmap(cm: &ConfigMap, key: &str, source: &str, dynamic: &DynamicAdmission) {
    let data = cm.data.as_ref();
    let result = match data {
        Some(map) => parse_configmap_data(map, key),
        None => Ok(None),
    };
    match result {
        Ok(Some(spec)) => {
            if let Err(err) = dynamic.apply_spec(spec, source) {
                dynamic.record_error(source, &err.to_string());
            }
        }
        Ok(None) => {
            dynamic.revert_to_baseline(source, "configmap data empty");
        }
        Err(err) => {
            dynamic.record_error(source, &err.to_string());
        }
    }
}

/// Start the dynamic admission config watcher (if configured) and perform one
/// synchronous best-effort initial load so the first request after `/readyz`
/// already reflects the ConfigMap or file.
pub async fn start_admission_config_watch(
    source: &AdmissionConfigSource,
    dynamic: Arc<DynamicAdmission>,
) -> Option<JoinHandle<()>> {
    match source {
        AdmissionConfigSource::K8sConfigMap {
            name,
            namespace,
            key,
        } => Some(
            spawn_k8s_configmap_watch(name.clone(), namespace.clone(), key.clone(), dynamic).await,
        ),
        AdmissionConfigSource::File { path } => Some(spawn_file_watch(path.clone(), dynamic)),
    }
}

async fn spawn_k8s_configmap_watch(
    name: String,
    namespace: String,
    key: String,
    dynamic: Arc<DynamicAdmission>,
) -> JoinHandle<()> {
    let source_label = format!("configmap:{namespace}/{name}[{key}]");
    let initial_client = tokio::time::timeout(INITIAL_FETCH_TIMEOUT, Client::try_default()).await;
    let client = match initial_client {
        Ok(Ok(client)) => {
            let api: Api<ConfigMap> = Api::namespaced(client.clone(), &namespace);
            match tokio::time::timeout(INITIAL_FETCH_TIMEOUT, api.get_opt(&name)).await {
                Ok(Ok(Some(cm))) => apply_configmap(&cm, &key, &source_label, &dynamic),
                Ok(Ok(None)) => {
                    tracing::warn!(
                        source = %source_label,
                        "admission ConfigMap not found on startup; using CLI baseline until created",
                    );
                }
                Ok(Err(err)) => {
                    tracing::warn!(
                        source = %source_label,
                        error = %err,
                        "failed initial ConfigMap fetch (check RBAC for configmaps get/list/watch); using CLI baseline and retrying in background",
                    );
                }
                Err(_) => {
                    tracing::warn!(
                        source = %source_label,
                        "timed out on initial ConfigMap fetch; using CLI baseline and continuing in background",
                    );
                }
            }
            Some(client)
        }
        Ok(Err(err)) => {
            tracing::warn!(
                source = %source_label,
                error = %err,
                "failed to create Kubernetes client for admission ConfigMap watch; retrying in background",
            );
            None
        }
        Err(_) => {
            tracing::warn!(
                source = %source_label,
                "timed out creating Kubernetes client for admission ConfigMap watch; retrying in background",
            );
            None
        }
    };

    tokio::spawn(async move {
        let mut client = client;
        loop {
            let kube_client = match client.clone() {
                Some(c) => c,
                None => match Client::try_default().await {
                    Ok(c) => {
                        client = Some(c.clone());
                        c
                    }
                    Err(err) => {
                        tracing::warn!(
                            source = %source_label,
                            error = %err,
                            "retrying Kubernetes client creation for admission ConfigMap watch",
                        );
                        tokio::time::sleep(Duration::from_secs(5)).await;
                        continue;
                    }
                },
            };

            let api: Api<ConfigMap> = Api::namespaced(kube_client, &namespace);
            let wc = watcher::Config::default().fields(&format!("metadata.name={name}"));
            let mut stream = watcher::watcher(api, wc).boxed();
            let mut saw_in_init = false;

            while let Some(event) = stream.next().await {
                match event {
                    Ok(Event::Init) => {
                        saw_in_init = false;
                    }
                    Ok(Event::InitApply(cm)) => {
                        saw_in_init = true;
                        apply_configmap(&cm, &key, &source_label, &dynamic);
                    }
                    Ok(Event::InitDone) => {
                        if !saw_in_init {
                            dynamic.revert_to_baseline(
                                &source_label,
                                "configmap absent after list/watch sync",
                            );
                        }
                    }
                    Ok(Event::Apply(cm)) => {
                        apply_configmap(&cm, &key, &source_label, &dynamic);
                    }
                    Ok(Event::Delete(_)) => {
                        dynamic.revert_to_baseline(&source_label, "configmap deleted");
                    }
                    Err(err) => {
                        tracing::warn!(
                            source = %source_label,
                            error = %err,
                            "admission ConfigMap watch error; watcher will reconnect",
                        );
                    }
                }
            }
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
    })
}

fn spawn_file_watch(path: PathBuf, dynamic: Arc<DynamicAdmission>) -> JoinHandle<()> {
    let source_label = format!("file:{}", path.display());
    let mut last_bytes: Option<Vec<u8>> = None;

    // Synchronous initial load before `/readyz` flips to 200.
    poll_file_once(&path, &source_label, &dynamic, &mut last_bytes, true);

    tokio::spawn(async move {
        let mut interval = tokio::time::interval(FILE_POLL_INTERVAL);
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        // Consume the immediate first tick since we already loaded synchronously above.
        interval.tick().await;
        loop {
            interval.tick().await;
            poll_file_once(&path, &source_label, &dynamic, &mut last_bytes, false);
        }
    })
}

fn poll_file_once(
    path: &PathBuf,
    source_label: &str,
    dynamic: &DynamicAdmission,
    last_bytes: &mut Option<Vec<u8>>,
    initial: bool,
) {
    match std::fs::read(path) {
        Ok(bytes) => {
            if last_bytes.as_deref() == Some(bytes.as_slice()) {
                return;
            }
            *last_bytes = Some(bytes.clone());
            let text = match String::from_utf8(bytes) {
                Ok(s) => s,
                Err(err) => {
                    dynamic.record_error(source_label, &format!("invalid UTF-8: {err}"));
                    return;
                }
            };
            if text.trim().is_empty() {
                dynamic.revert_to_baseline(source_label, "config file empty");
                return;
            }
            match parse_admission_json(&text) {
                Ok(spec) => {
                    if let Err(err) = dynamic.apply_spec(spec, source_label) {
                        dynamic.record_error(source_label, &err.to_string());
                    }
                }
                Err(err) => dynamic.record_error(source_label, &err.to_string()),
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            if last_bytes.is_some() {
                *last_bytes = None;
                dynamic.revert_to_baseline(source_label, "config file removed");
            } else if initial {
                tracing::warn!(
                    source = %source_label,
                    "admission config file not found on startup; using CLI baseline until created",
                );
            }
        }
        Err(err) => {
            if initial {
                tracing::warn!(
                    source = %source_label,
                    error = %err,
                    "failed to read admission config file on startup; using CLI baseline",
                );
            } else {
                dynamic.record_error(source_label, &format!("read error: {err}"));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workers::HeavyRequestGate;

    #[test]
    fn parses_json_spec_and_master_kill_switch() {
        let spec = parse_admission_json(
            r#"{
                "enabled": true,
                "max_prefill_queue_ms": 15000,
                "min_prefill_throughput_tps": 15000,
                "max_prefill_throughput_tps": 40000,
                "max_decode_kv_usage": 0.80,
                "heavy_req_min_tokens": 300000,
                "heavy_req_min_images": 30,
                "heavy_req_max_per_worker": 1,
                "heavy_req_max_pool": 1,
                "heavy_req_min_queue_ms": 2000,
                "overload_retry_after_secs": 3
            }"#,
        )
        .unwrap();
        assert!(spec.enabled);
        assert_eq!(spec.limits.max_prefill_queue_ms, Some(15000.0));
        assert_eq!(spec.limits.max_decode_kv_usage, Some(0.80));
        assert_eq!(spec.limits.heavy_req_min_queue_ms, Some(2000.0));

        // Omitting `enabled` defaults to true.
        let omitted = parse_admission_json(r#"{"max_prefill_queue_ms": 8000}"#).unwrap();
        assert!(omitted.enabled);
        assert_eq!(omitted.limits.max_prefill_queue_ms, Some(8000.0));

        // Explicit `enabled: false` parses cleanly with limits preserved for validation.
        let disabled = parse_admission_json(
            r#"{"enabled": false, "max_prefill_queue_ms": 15000, "max_decode_kv_usage": 0.8}"#,
        )
        .unwrap();
        assert!(!disabled.enabled);

        // Unknown fields (typos) are rejected strictly.
        assert!(parse_admission_json(r#"{"max_prefill_queu_ms": 15000}"#).is_err());

        // Out-of-range values fail validation.
        assert!(parse_admission_json(r#"{"max_decode_kv_usage": 1.5}"#).is_err());
        assert!(parse_admission_json(r#"{"max_prefill_queue_ms": -100}"#).is_err());
        assert!(parse_admission_json(r#"{"enabled": "yes"}"#).is_err());
    }

    #[test]
    fn parses_flat_configmap_keys_and_json_key() {
        let mut data = BTreeMap::new();
        data.insert("enabled".into(), "false".into());
        data.insert("max-prefill-queue-ms".into(), "12000".into());
        data.insert("max_decode_kv_usage".into(), "0.75".into());
        let spec = parse_configmap_data(&data, DEFAULT_ADMISSION_CONFIGMAP_KEY)
            .unwrap()
            .unwrap();
        assert!(!spec.enabled);
        assert_eq!(spec.limits.max_prefill_queue_ms, Some(12000.0));
        assert_eq!(spec.limits.max_decode_kv_usage, Some(0.75));

        // JSON key takes precedence when present.
        let mut json_data = BTreeMap::new();
        json_data.insert(
            DEFAULT_ADMISSION_CONFIGMAP_KEY.into(),
            r#"{"enabled": true, "max_prefill_queue_ms": 9000}"#.into(),
        );
        let spec2 = parse_configmap_data(&json_data, DEFAULT_ADMISSION_CONFIGMAP_KEY)
            .unwrap()
            .unwrap();
        assert!(spec2.enabled);
        assert_eq!(spec2.limits.max_prefill_queue_ms, Some(9000.0));

        // Empty ConfigMap returns None -> revert to baseline.
        assert!(parse_configmap_data(&BTreeMap::new(), DEFAULT_ADMISSION_CONFIGMAP_KEY)
            .unwrap()
            .is_none());
    }

    #[test]
    fn kill_switch_reload_invalid_rejection_and_baseline_revert() {
        let baseline = AdmissionLimits {
            max_prefill_queue_ms: Some(15_000.0),
            max_decode_kv_usage: Some(0.80),
            heavy_req_min_tokens: Some(300_000),
            heavy_req_max_pool: Some(1),
            heavy_req_max_per_worker: Some(1),
            ..Default::default()
        };
        let gate = HeavyRequestGate::new(Some(1), Some(1));
        let dynamic = DynamicAdmission::new(baseline.clone(), gate.limits_handle());

        // Initially falls back to baseline (generation 0).
        assert_eq!(dynamic.generation(), 0);
        assert!(dynamic.is_enabled());
        assert_eq!(dynamic.resolve(&baseline).max_prefill_queue_ms, Some(15_000.0));
        assert_eq!(gate.max_pool(), Some(1));

        // Hot-reload tighter thresholds + raise heavy pool cap to 2.
        let updated = parse_admission_json(
            r#"{
                "enabled": true,
                "max_prefill_queue_ms": 6000,
                "max_decode_kv_usage": 0.75,
                "heavy_req_min_tokens": 300000,
                "heavy_req_max_pool": 2,
                "heavy_req_max_per_worker": 1
            }"#,
        )
        .unwrap();
        assert!(dynamic.apply_spec(updated.clone(), "test").unwrap());
        assert_eq!(dynamic.generation(), 1);
        assert_eq!(dynamic.resolve(&baseline).max_prefill_queue_ms, Some(6000.0));
        assert_eq!(dynamic.resolve(&baseline).max_decode_kv_usage, Some(0.75));
        assert_eq!(gate.max_pool(), Some(2));

        // Re-applying the exact same config is a no-op (generation does not bump).
        assert!(!dynamic.apply_spec(updated, "test").unwrap());
        assert_eq!(dynamic.generation(), 1);

        // Invalid ConfigMap update increments reload_errors and preserves active config.
        let mut bad_cm = ConfigMap::default();
        bad_cm.data = Some(BTreeMap::from([(
            DEFAULT_ADMISSION_CONFIGMAP_KEY.into(),
            r#"{"max_decode_kv_usage": 2.5}"#.into(),
        )]));
        apply_configmap(&bad_cm, DEFAULT_ADMISSION_CONFIGMAP_KEY, "test", &dynamic);
        assert_eq!(dynamic.reload_errors(), 1);
        assert_eq!(dynamic.generation(), 1);
        assert_eq!(dynamic.resolve(&baseline).max_prefill_queue_ms, Some(6000.0));
        assert_eq!(gate.max_pool(), Some(2));

        // Master kill-switch (`enabled: false`) immediately disables every gate.
        let mut off_cm = ConfigMap::default();
        off_cm.data = Some(BTreeMap::from([(
            DEFAULT_ADMISSION_CONFIGMAP_KEY.into(),
            r#"{"enabled": false, "max_prefill_queue_ms": 6000, "max_decode_kv_usage": 0.75}"#
                .into(),
        )]));
        apply_configmap(&off_cm, DEFAULT_ADMISSION_CONFIGMAP_KEY, "test", &dynamic);
        assert_eq!(dynamic.generation(), 2);
        assert!(!dynamic.is_enabled());
        assert!(!dynamic.resolve(&baseline).has_overload_admission());
        assert!(!dynamic.resolve(&baseline).has_heavy_gate());
        assert!(!gate.is_limited());

        // Deleting ConfigMap reverts cleanly to startup CLI baseline.
        assert!(dynamic.revert_to_baseline("test", "deleted"));
        assert_eq!(dynamic.generation(), 3);
        assert!(dynamic.is_enabled());
        assert_eq!(dynamic.resolve(&baseline).max_prefill_queue_ms, Some(15_000.0));
        assert_eq!(gate.max_pool(), Some(1));
    }

    #[test]
    fn file_poll_reloads_and_handles_removal() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("admission.json");
        std::fs::write(&file, r#"{"enabled": true, "max_prefill_queue_ms": 7500}"#).unwrap();

        let baseline = AdmissionLimits {
            max_prefill_queue_ms: Some(15_000.0),
            ..Default::default()
        };
        let gate = HeavyRequestGate::new(None, None);
        let dynamic = DynamicAdmission::new(baseline.clone(), gate.limits_handle());
        let mut last = None;

        poll_file_once(&file, "file:test", &dynamic, &mut last, true);
        assert_eq!(dynamic.resolve(&baseline).max_prefill_queue_ms, Some(7500.0));
        assert_eq!(dynamic.generation(), 1);

        // Flip master switch off in file.
        std::fs::write(&file, r#"{"enabled": false}"#).unwrap();
        poll_file_once(&file, "file:test", &dynamic, &mut last, false);
        assert!(!dynamic.is_enabled());
        assert_eq!(dynamic.resolve(&baseline).max_prefill_queue_ms, None);
        assert_eq!(dynamic.generation(), 2);

        // Remove file -> reverts to baseline.
        std::fs::remove_file(&file).unwrap();
        poll_file_once(&file, "file:test", &dynamic, &mut last, false);
        assert!(dynamic.is_enabled());
        assert_eq!(dynamic.resolve(&baseline).max_prefill_queue_ms, Some(15_000.0));
        assert_eq!(dynamic.generation(), 3);
    }
}

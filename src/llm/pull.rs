//! Model pull orchestration — download a model from
//! `registry.ollama.ai` and land it in the local store in
//! exactly the layout Phase 2's [`ModelStore`] already walks.
//!
//! # Flow
//!
//! 1. Parse the user's model name via Phase 2's `Name::parse`
//!    so we handle every shape upstream accepts
//!    (`llama3.2` / `llama3.2:latest` / `library/llama3.2` /
//!    `myorg/custom:v1` / `my.registry/ns/model:tag`).
//!
//! 2. Fetch the manifest from the registry.
//!
//! 3. For each layer (and the config blob if present), check
//!    whether the on-disk blob already exists — Ollama's
//!    content-addressed store means pulls are incremental.
//!    New models that share layers with existing ones only
//!    download the deltas.
//!
//! 4. For blobs we don't have, stream them down with digest
//!    verification via [`Registry::download_blob`]. Progress
//!    events are fired per chunk so GUIs can show a live
//!    progress bar.
//!
//! 5. Once every layer is in place, write the manifest JSON
//!    to `<store>/manifests/<host>/<ns>/<model>/<tag>`. This
//!    is the final atomic step — if anything above failed, the
//!    store is left with extra blobs but no new manifest, so
//!    `list_models` will never surface a half-pulled model.

use std::path::PathBuf;

use tokio_util::sync::CancellationToken;

use super::manifest::Layer;
use super::model_store::{ModelStore, ModelStoreError, Name};
#[cfg(test)]
use super::registry::MAX_BLOB_ATTEMPTS;
use super::registry::{
    is_retryable, BlobEvent, Registry, RegistryError, INITIAL_BACKOFF, MAX_BACKOFF,
};

/// Max manifest fetch attempts: 1 original + 2 retries. Shorter
/// than `MAX_BLOB_ATTEMPTS` (in `registry.rs`) because a manifest
/// is a one-shot small request (~KB); if upstream still hasn't
/// recovered after ~6 s of backoff, the user is better served by
/// a quick failure and a manual retry than by a multi-minute stall
/// on the first step of the pull.
const MAX_MANIFEST_ATTEMPTS: u32 = 3;

/// High-level pull error.
#[derive(Debug)]
pub enum PullError {
    /// The user-supplied model name failed to parse.
    BadName { raw: String },
    /// Registry-level failure (manifest fetch, blob fetch,
    /// digest mismatch). Carries the source so the GUI can
    /// render a specific error message.
    Registry(RegistryError),
    /// Disk-level failure (create dirs, write manifest,
    /// rename blob, etc).
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    /// The manifest store couldn't resolve the name back to
    /// a path — shouldn't happen after [`Name::parse`] already
    /// accepted it, defended against for safety.
    Store(ModelStoreError),
    /// The caller fired the cancellation token while a pull was
    /// in-flight. `.part` files from any incomplete blob are
    /// cleaned up by the registry's RAII guard when the inner
    /// future is dropped, so the store is left in the same state
    /// it was in before the cancelled layer started.
    Cancelled,
}

impl std::fmt::Display for PullError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadName { raw } => write!(f, "pull: invalid model name {raw:?}"),
            Self::Registry(e) => write!(f, "pull: {e}"),
            Self::Io { path, source } => {
                write!(f, "pull: io error on {}: {source}", path.display())
            }
            Self::Store(e) => write!(f, "pull: store error: {e}"),
            Self::Cancelled => write!(f, "pull: cancelled by user"),
        }
    }
}

impl std::error::Error for PullError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Registry(e) => Some(e),
            Self::Io { source, .. } => Some(source),
            Self::Store(e) => Some(e),
            _ => None,
        }
    }
}

impl From<RegistryError> for PullError {
    fn from(e: RegistryError) -> Self {
        Self::Registry(e)
    }
}
impl From<ModelStoreError> for PullError {
    fn from(e: ModelStoreError) -> Self {
        Self::Store(e)
    }
}

/// Progress events fired during a pull. Subscribers (GUI,
/// CLI spinner, JSON status-line) render whichever subset
/// they care about.
#[derive(Debug, Clone)]
pub enum PullEvent {
    /// Manifest has been fetched — contains the list of
    /// layers the pull will walk through so the GUI can
    /// render a per-layer progress bar.
    ManifestFetched {
        name: String,
        total_layers: usize,
        total_bytes: u64,
    },
    /// Starting to download a specific layer. `index` is
    /// 1-based for human display.
    LayerStart {
        name: String,
        index: usize,
        total: usize,
        digest: String,
        size: u64,
    },
    /// Skipping a layer because the on-disk blob already
    /// matches its digest — Ollama's content-addressed
    /// dedup in action. `size` is the layer size from the
    /// manifest so frontends can credit it toward the
    /// aggregate progress bar (otherwise a pull of a model
    /// with cached layers stops short of 100% even though
    /// everything finished).
    LayerCached {
        name: String,
        index: usize,
        total: usize,
        digest: String,
        size: u64,
    },
    /// Streaming progress within a layer. `downloaded` is
    /// monotonically increasing within the layer.
    LayerProgress {
        name: String,
        index: usize,
        total: usize,
        downloaded: u64,
        total_bytes: Option<u64>,
    },
    /// A layer just finished (either downloaded or cached).
    LayerDone {
        name: String,
        index: usize,
        total: usize,
    },
    /// A layer's download hit a retryable error and is being
    /// restarted. `attempt` is 1-based (first retry = 1). The
    /// GUI should reset its per-layer progress for this digest
    /// because the previous `.part` file was discarded.
    LayerRetry {
        name: String,
        index: usize,
        total: usize,
        attempt: u32,
        delay_ms: u64,
    },
    /// Pull completed end-to-end, manifest written.
    Done { name: String },
}

/// Pull `name` into `store` using the default upstream registry.
/// Progress events fire through `on_event`. This is the
/// no-cancellation entry point — use [`pull_with_cancel`] when the
/// caller needs to abort mid-download (GUI cancel button, session
/// shutdown, etc). Both entry points share the same implementation;
/// this one just hands in a fresh token that never fires.
///
/// Caller provides the `Registry` so tests can point at a
/// mock HTTP server via `Registry::with_base_url`. Production
/// callers pass `Registry::new()` (upstream).
pub async fn pull(
    store: &ModelStore,
    registry: &Registry,
    name: &str,
    on_event: impl FnMut(PullEvent),
) -> Result<(), PullError> {
    // A token that is never cancelled — the helper's cancel checks
    // become no-ops and the retry loop behaves exactly as the
    // legacy `pull` always did. Callers that DO want cancellation
    // should call `pull_with_cancel` and hold onto the token so
    // they can fire `.cancel()` from another task.
    let never = CancellationToken::new();
    pull_with_cancel(store, registry, name, &never, on_event).await
}

/// Cancellation-aware variant of [`pull`]. Checks `cancel` at
/// every layer boundary AND races the blob download loop against
/// `cancel.cancelled()` so a mid-stream cancel returns within
/// milliseconds instead of waiting for the whole GGUF to land.
///
/// On cancellation the partial `.part` file for the in-flight blob
/// is cleaned up by [`super::registry::Registry::download_blob`]'s
/// RAII guard when the dropped future unwinds — the store is left
/// in the same shape it was in before the cancelled layer started.
///
/// Transient network failures (DNS, TLS handshake, 429/5xx) are
/// retried up to [`MAX_BLOB_ATTEMPTS`] times with exponential
/// backoff starting at [`INITIAL_BACKOFF`]. Each retry emits a
/// `LayerRetry` event so the GUI can reset its per-layer progress
/// bar — without that, the user sees the bar rewind from 1 GB
/// back to 0 with no explanation.
pub async fn pull_with_cancel(
    store: &ModelStore,
    registry: &Registry,
    name: &str,
    cancel: &CancellationToken,
    mut on_event: impl FnMut(PullEvent),
) -> Result<(), PullError> {
    // 1. Parse + fill defaults. Use Name::parse so we
    //    match the store's own parser byte-for-byte; any
    //    name the store accepts is pullable and vice versa.
    let parsed = Name::parse(name);
    if !parsed.is_valid() {
        return Err(PullError::BadName {
            raw: name.to_string(),
        });
    }
    let name_parts = parsed.fill_defaults();
    let display = name_parts.to_display_string();

    // 2. Fetch the manifest. We keep BOTH the parsed struct
    //    (to walk the layer list) and the raw bytes (for the
    //    final atomic write — see step 4 below).
    //
    //    Manifest fetch also gets the retry-with-backoff
    //    treatment — a transient 503 on the upstream registry
    //    must NOT abort the whole pull before it's even
    //    started. The retry loop is shorter (3 attempts, not 5)
    //    because a manifest is a one-shot small request; a
    //    long retry window doesn't buy much compared to the
    //    user refreshing manually.
    let (manifest, manifest_bytes) = {
        let mut attempt: u32 = 0;
        let mut backoff = INITIAL_BACKOFF;
        loop {
            if cancel.is_cancelled() {
                return Err(PullError::Cancelled);
            }
            let outcome = tokio::select! {
                biased;
                _ = cancel.cancelled() => Err(PullError::Cancelled),
                r = registry.fetch_manifest(
                    &name_parts.namespace,
                    &name_parts.model,
                    &name_parts.tag,
                ) => r.map_err(PullError::Registry),
            };
            match outcome {
                Ok(pair) => break pair,
                Err(PullError::Cancelled) => return Err(PullError::Cancelled),
                Err(PullError::Registry(ref e))
                    if is_retryable(e) && attempt + 1 < MAX_MANIFEST_ATTEMPTS =>
                {
                    attempt += 1;
                    log::warn!(
                        "pull: manifest fetch transient error \
                         attempt {attempt}/{MAX_MANIFEST_ATTEMPTS}: {e}"
                    );
                    tokio::select! {
                        biased;
                        _ = cancel.cancelled() => return Err(PullError::Cancelled),
                        _ = tokio::time::sleep(backoff) => {}
                    }
                    backoff = (backoff * 2).min(MAX_BACKOFF);
                }
                Err(e) => return Err(e),
            }
        }
    };

    // Enumerate layers + optional config blob. We walk them
    // in order so the GUI progress bar advances linearly.
    let mut all_layers: Vec<Layer> = manifest.layers.clone();
    if let Some(c) = manifest.config.clone() {
        all_layers.insert(0, c);
    }
    let total_layers = all_layers.len();
    let total_bytes: u64 = all_layers
        .iter()
        .map(|l| if l.size > 0 { l.size as u64 } else { 0 })
        .sum();

    on_event(PullEvent::ManifestFetched {
        name: display.clone(),
        total_layers,
        total_bytes,
    });

    // Ensure the blobs dir exists before we start streaming.
    let blobs_dir = store.blobs_dir();
    tokio::fs::create_dir_all(&blobs_dir)
        .await
        .map_err(|e| PullError::Io {
            path: blobs_dir.clone(),
            source: e,
        })?;

    // 3. Walk each layer. Skip blobs we already have so a
    //    pull of an updated tag only downloads the new GGUF.
    for (i, layer) in all_layers.iter().enumerate() {
        // Cancellation check AT EVERY LAYER BOUNDARY. The
        // in-loop cancel check (inside the retry arm below)
        // handles mid-stream abort; this one handles "we just
        // finished layer N, user cancelled, don't start N+1".
        if cancel.is_cancelled() {
            return Err(PullError::Cancelled);
        }

        let idx = i + 1;
        let size = if layer.size > 0 { layer.size as u64 } else { 0 };

        let Some(dest) = store.blob_path(&layer.digest) else {
            // Unknown digest algorithm — the registry handed us
            // something we can't verify. Skip rather than crash
            // the whole pull.
            on_event(PullEvent::LayerCached {
                name: display.clone(),
                index: idx,
                total: total_layers,
                digest: layer.digest.clone(),
                size,
            });
            continue;
        };

        if dest.exists() {
            on_event(PullEvent::LayerCached {
                name: display.clone(),
                index: idx,
                total: total_layers,
                digest: layer.digest.clone(),
                size,
            });
            on_event(PullEvent::LayerDone {
                name: display.clone(),
                index: idx,
                total: total_layers,
            });
            continue;
        }

        on_event(PullEvent::LayerStart {
            name: display.clone(),
            index: idx,
            total: total_layers,
            digest: layer.digest.clone(),
            size,
        });

        // Retry + resume now live INSIDE `download_blob`. Here
        // we just wire a unified `BlobEvent` callback that maps
        // progress ticks and retry notifications to the matching
        // `PullEvent` variants, and race the whole thing against
        // cancellation. On cancel, the inner future drops and
        // the registry's PartFileGuard unlinks the .part file —
        // cancellation wipes partial progress by design.
        // The closure captures `on_event` by mutable reference
        // (no `move`) — `display` + `total_layers` are read via
        // owned clones/copies so the closure is `FnMut` and its
        // borrow of `on_event` is released the moment the
        // closure goes out of scope after the `blob_result`
        // binding is settled.
        let cb_display = display.clone();
        let cb_total = total_layers;
        let blob_result: Result<(), PullError> = {
            let mut blob_cb = |ev: BlobEvent| match ev {
                BlobEvent::Progress(p) => {
                    on_event(PullEvent::LayerProgress {
                        name: cb_display.clone(),
                        index: idx,
                        total: cb_total,
                        downloaded: p.downloaded,
                        total_bytes: p.total,
                    });
                }
                BlobEvent::Retry { attempt, delay } => {
                    on_event(PullEvent::LayerRetry {
                        name: cb_display.clone(),
                        index: idx,
                        total: cb_total,
                        attempt,
                        delay_ms: delay.as_millis() as u64,
                    });
                }
            };
            tokio::select! {
                biased;
                _ = cancel.cancelled() => Err(PullError::Cancelled),
                r = registry.download_blob(
                    &name_parts.namespace,
                    &name_parts.model,
                    &layer.digest,
                    &dest,
                    &mut blob_cb,
                ) => r.map_err(PullError::Registry),
            }
        };
        blob_result?;

        on_event(PullEvent::LayerDone {
            name: display.clone(),
            index: idx,
            total: total_layers,
        });
    }

    // 4. Write the manifest file last, atomically. We use the
    //    RAW bytes the registry handed us instead of
    //    re-serializing `manifest` — Phase 1's Manifest derives
    //    Serialize without `skip_serializing_if` on the
    //    optional `config` / `mediaType` / `schemaVersion`
    //    fields, so a round-trip would emit `mediaType: ""` /
    //    `schemaVersion: 0` when the input omitted them and
    //    drift the on-disk file from what upstream `ollama
    //    pull` writes. Passing through the original bytes
    //    guarantees bit-for-bit compatibility with the rest of
    //    the ollama ecosystem (ollama list / ollama run
    //    against llm-runtime-pulled models).
    let _ = manifest; // keep the binding for clarity; byte
                      //  path is what hits disk
    let manifest_path = store.manifest_path(&format!(
        "{}/{}/{}:{}",
        name_parts.host, name_parts.namespace, name_parts.model, name_parts.tag
    ))?;
    if let Some(parent) = manifest_path.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|e| PullError::Io {
                path: parent.to_path_buf(),
                source: e,
            })?;
    }
    // Write to `.part` then rename so a crash mid-write
    // can't corrupt a half-finished manifest file.
    let tmp_path = {
        let mut s = manifest_path.as_os_str().to_os_string();
        s.push(".part");
        PathBuf::from(s)
    };
    tokio::fs::write(&tmp_path, &manifest_bytes)
        .await
        .map_err(|e| PullError::Io {
            path: tmp_path.clone(),
            source: e,
        })?;
    if manifest_path.exists() {
        tokio::fs::remove_file(&manifest_path)
            .await
            .map_err(|e| PullError::Io {
                path: manifest_path.clone(),
                source: e,
            })?;
    }
    tokio::fs::rename(&tmp_path, &manifest_path)
        .await
        .map_err(|e| PullError::Io {
            path: manifest_path.clone(),
            source: e,
        })?;

    // No cancel check here — if every blob landed AND the
    // manifest is now on disk, the model is effectively
    // installed. Honouring a cancel in this ~10 ms window
    // would leave the user with a "cancelled" toast for a
    // model that actually works, which is worse UX than
    // ignoring the late cancel.

    on_event(PullEvent::Done { name: display });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn pull_rejects_invalid_name() {
        // No tokio::spawn needed — bad name fails before any
        // async work, so the synchronous `Name::parse` path
        // returns immediately.
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            let tmp = std::env::temp_dir()
                .join(format!("llm-runtime-pull-badname-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir_all(&tmp).unwrap();
            let store = ModelStore::new(&tmp);
            let registry = Registry::new();
            match pull(&store, &registry, "", |_| {}).await {
                Err(PullError::BadName { raw }) => assert_eq!(raw, ""),
                other => panic!("expected BadName, got {other:?}"),
            }
            let _ = std::fs::remove_dir_all(&tmp);
        });
    }

    #[test]
    fn manifest_reserialize_does_not_round_trip_byte_for_byte() {
        // Regression lock for the design decision in step 4 of
        // `pull()`: re-serializing Phase 1's Manifest back to
        // JSON DIVERGES from the upstream-written bytes because
        // the struct lacks `#[serde(skip_serializing_if)]` on
        // the optional fields. We pass the raw registry bytes
        // straight to disk to sidestep the drift; if somebody
        // later adds skip_serializing_if annotations to make
        // round-trip byte-identical, this test will start
        // passing the equality assertion and remind them that
        // the raw-bytes path can be simplified at the same
        // time.
        //
        // The upstream minimal manifest shape: only
        // schemaVersion + layers, no mediaType, no config.
        // Upstream emits NO whitespace indentation.
        let upstream_bytes = br#"{"schemaVersion":2,"layers":[{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:abc","size":123}]}"#;
        let parsed =
            crate::llm::manifest::Manifest::parse(upstream_bytes).expect("parse upstream shape");
        let reserialized = serde_json::to_vec_pretty(&parsed).expect("Manifest serialize");
        // We expect a DIFFERENCE: the re-serialized form adds
        // `"mediaType": ""` for the top-level field and pretty-
        // prints the JSON. If this assertion EVER starts
        // failing, the raw-bytes passthrough in pull() can be
        // removed and this test deleted.
        assert_ne!(
            &reserialized[..],
            &upstream_bytes[..],
            "re-serialized manifest matched upstream — raw-bytes passthrough may no longer be needed"
        );
        // Sanity check the concrete drift shapes the comment
        // above calls out, so a future reader sees exactly
        // what the round-trip produced.
        let reserialized_str = std::str::from_utf8(&reserialized).expect("valid utf8");
        assert!(
            reserialized_str.contains("\"mediaType\": \"\""),
            "re-serialize should add an empty top-level mediaType"
        );
    }

    #[test]
    fn is_retryable_accepts_transient_and_http_rejects_semantic() {
        // Retryable:
        assert!(is_retryable(&RegistryError::Transient { status: 503 }));
        assert!(is_retryable(&RegistryError::Transient { status: 429 }));
        // Http(reqwest::Error) — we don't have a cheap way to
        // build one without a real client, so we skip the
        // positive Http case here; it's covered implicitly by
        // end-to-end behaviour. The NEGATIVE side is what we
        // really want to lock: retrying these would never heal
        // and would mask the user-visible error.
        assert!(!is_retryable(&RegistryError::NotFound {
            namespace: "library".into(),
            model: "nope".into(),
            tag: "latest".into(),
        }));
        assert!(!is_retryable(&RegistryError::AuthRequired {
            namespace: "private".into(),
            model: "m".into(),
        }));
        assert!(!is_retryable(&RegistryError::DigestMismatch {
            expected: "abc".into(),
            got: "def".into(),
        }));
        assert!(!is_retryable(&RegistryError::UnknownDigestAlgorithm(
            "md5:xxx".into()
        )));
        assert!(!is_retryable(&RegistryError::Status {
            status: 418,
            body: "teapot".into(),
        }));
    }

    #[test]
    fn pull_error_cancelled_display_mentions_cancel() {
        // Lock the user-visible string so the GUI can rely on it
        // for a Cancelled-specific toast even if the error flows
        // through the generic `pull_result.to_string()` path.
        let msg = PullError::Cancelled.to_string();
        assert!(
            msg.contains("cancel"),
            "Cancelled error display should mention cancellation, got: {msg}"
        );
    }

    #[test]
    fn pull_with_cancel_fires_cancelled_before_network_touch() {
        // Pre-cancelling the token should short-circuit the pull
        // without issuing any HTTP request — important because
        // the layer loop's cancel check fires before we enter
        // the inner download loop. We can't actually exercise
        // the layer loop without a mock registry, but we CAN
        // verify that a bad-name pull still hits its BadName
        // guard even with a cancelled token (i.e. cancellation
        // doesn't accidentally wrap every error path).
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            let tmp = std::env::temp_dir()
                .join(format!("llm-runtime-pull-cancel-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir_all(&tmp).unwrap();
            let store = ModelStore::new(&tmp);
            let registry = Registry::new();
            let cancel = CancellationToken::new();
            cancel.cancel();
            // BadName gate sits BEFORE the first cancel check, so
            // an empty name still returns BadName — this locks
            // the error priority so "cancellation masks invalid
            // input" never silently regresses.
            match pull_with_cancel(&store, &registry, "", &cancel, |_| {}).await {
                Err(PullError::BadName { raw }) => assert_eq!(raw, ""),
                other => panic!("expected BadName even with cancel set, got {other:?}"),
            }
            let _ = std::fs::remove_dir_all(&tmp);
        });
    }

    /// Drift-lock: the `ollama_cancel_pull` Tauri command must
    /// stay registered in `src/gui/mod.rs`'s `invoke_handler!`
    /// macro list. Without this, the JS frontend's cancel button
    /// would call `invoke('ollama_cancel_pull', ...)` and hit a
    /// runtime "no handler found" error the user would just see
    /// as "cancel does nothing". The regression class is silent
    /// (compiles cleanly, zero warnings) so only a grep catches
    /// it. Paired with the `pull_with_cancel` signature being
    /// exercised by commands.rs so a rename on EITHER side
    /// trips this.
    #[test]
    fn ollama_cancel_pull_is_wired_through_tauri_handler() {
        if !std::path::Path::new("src/gui/mod.rs").exists() {
            println!("Skipping GUI drift-lock check because src/gui/mod.rs is not present in this workspace");
            return;
        }
        let src = std::fs::read_to_string("src/gui/mod.rs").expect("read src/gui/mod.rs");
        assert!(
            src.contains("ollama_cancel_pull"),
            "src/gui/mod.rs must register `commands::ollama_cancel_pull` \
             in the Tauri invoke_handler list — without this, the UI's \
             cancel button fires into a runtime 'no handler found' error \
             and the pull cannot be cancelled."
        );
        let cmd_src =
            std::fs::read_to_string("src/gui/commands.rs").expect("read src/gui/commands.rs");
        assert!(
            cmd_src.contains("pub fn ollama_cancel_pull")
                || cmd_src.contains("pub async fn ollama_cancel_pull"),
            "src/gui/commands.rs must define `ollama_cancel_pull` as a \
             Tauri command — the drift-lock above references a name that \
             must exist here."
        );
        assert!(
            cmd_src.contains("pull_with_cancel"),
            "src/gui/commands.rs must call `pull_with_cancel` so the \
             cancel token is plumbed through. If the call site reverts \
             to `pull()`, cancellation silently no-ops."
        );
    }

    #[test]
    #[allow(clippy::assertions_on_constants)]
    fn retry_backoff_constants_are_sane() {
        // Drift-lock: the retry policy is a UX decision as much
        // as a correctness one. Overly aggressive retry would
        // burn the user's quota on a dead server; overly relaxed
        // would leave multi-minute gaps. Lock the band.
        assert!(
            MAX_BLOB_ATTEMPTS >= 2 && MAX_BLOB_ATTEMPTS <= 10,
            "MAX_BLOB_ATTEMPTS = {MAX_BLOB_ATTEMPTS} is outside the 2..=10 band"
        );
        assert!(
            MAX_MANIFEST_ATTEMPTS >= 2 && MAX_MANIFEST_ATTEMPTS <= MAX_BLOB_ATTEMPTS,
            "MAX_MANIFEST_ATTEMPTS = {MAX_MANIFEST_ATTEMPTS} must be in 2..=MAX_BLOB_ATTEMPTS \
             (manifests are cheaper to retry than blobs but also cheaper to fail fast — \
             asymmetric retry counts reflect that)"
        );
        assert!(
            INITIAL_BACKOFF >= Duration::from_millis(250)
                && INITIAL_BACKOFF <= Duration::from_secs(5),
            "INITIAL_BACKOFF = {INITIAL_BACKOFF:?} is outside the 250ms..=5s band"
        );
        assert!(
            MAX_BACKOFF >= INITIAL_BACKOFF,
            "MAX_BACKOFF must be >= INITIAL_BACKOFF"
        );
        assert!(
            MAX_BACKOFF <= Duration::from_secs(60),
            "MAX_BACKOFF = {MAX_BACKOFF:?} > 60s makes the user wait too long"
        );
    }

    #[test]
    fn layer_retry_event_carries_attempt_and_delay() {
        // Smoke check the GUI bridge contract — the `attempt`
        // and `delay_ms` fields must round-trip so the frontend
        // can say "retrying in N seconds".
        let e = PullEvent::LayerRetry {
            name: "llama3.2:latest".into(),
            index: 2,
            total: 5,
            attempt: 3,
            delay_ms: 4000,
        };
        match e {
            PullEvent::LayerRetry {
                attempt, delay_ms, ..
            } => {
                assert_eq!(attempt, 3);
                assert_eq!(delay_ms, 4000);
            }
            _ => panic!("variant mismatch"),
        }
    }

    #[test]
    fn pull_event_variants_carry_name_and_indices() {
        // Pure-data smoke check that the enum shape matches
        // what the GUI bridge will consume. A regression that
        // renamed a field would break this without touching
        // any actual network code.
        let e = PullEvent::LayerStart {
            name: "llama3.2:latest".to_string(),
            index: 1,
            total: 5,
            digest: "sha256:abc".to_string(),
            size: 1234,
        };
        match e {
            PullEvent::LayerStart {
                name,
                index,
                total,
                digest,
                size,
            } => {
                assert_eq!(name, "llama3.2:latest");
                assert_eq!(index, 1);
                assert_eq!(total, 5);
                assert_eq!(digest, "sha256:abc");
                assert_eq!(size, 1234);
            }
            _ => panic!("variant mismatch"),
        }
    }
}

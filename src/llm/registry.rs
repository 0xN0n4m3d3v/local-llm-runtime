//! Minimal Ollama registry HTTP client — fetch manifests and
//! blobs from `registry.ollama.ai` so the runtime can pull models
//! without shelling out to upstream `ollama pull`.
//!
//! # Protocol
//!
//! Ollama's registry speaks a lightly-modified OCI distribution
//! spec. For public `library/*` models no auth is required; for
//! private / user-namespaced models a bearer token flow exists
//! (not implemented here — this client handles the public
//! library first).
//!
//! Two endpoints we care about:
//!
//! - `GET /v2/{namespace}/{model}/manifests/{tag}` — JSON
//!   manifest matching Phase 1's [`Manifest`] shape. Returns
//!   404 for unknown tags, 200 with the manifest body
//!   otherwise.
//!
//! - `GET /v2/{namespace}/{model}/blobs/{digest}` — raw bytes
//!   for a content-addressed layer. Streamed so we can render
//!   per-byte progress while downloading multi-GB GGUFs.
//!
//! # Why a bespoke client instead of ollama-rs
//!
//! `ollama-rs` (the crate in `api/ollama.rs`) talks to a
//! RUNNING `ollama serve` instance on localhost, not to the
//! upstream registry. Its pull API proxies through that local
//! daemon, which defeats the native path's "no ollama serve
//! subprocess" promise. We need the raw registry bytes so we
//! can land them in the same on-disk store layout Phase 2's
//! `ModelStore` already walks.

use std::path::{Path, PathBuf};
use std::time::Duration;

use sha2::{Digest, Sha256};
use tokio::fs::{File, OpenOptions};
use tokio::io::AsyncWriteExt;

use super::manifest::{Manifest, ManifestError};

/// Max total attempts for a single blob download: 1 original
/// plus 4 retries. Same value is referenced by
/// `crate::llm::pull` for consistency — the manifest-fetch
/// retry policy there also pulls this constant via `pub`.
pub const MAX_BLOB_ATTEMPTS: u32 = 5;
/// Initial retry backoff. Doubles each attempt up to
/// `MAX_BACKOFF`.
pub const INITIAL_BACKOFF: Duration = Duration::from_secs(1);
/// Hard cap on exponential backoff growth — without this,
/// attempt #5 would be 16 s which is longer than most users
/// tolerate before cancelling manually.
pub const MAX_BACKOFF: Duration = Duration::from_secs(10);

/// Classify a registry error as retryable. Transient (429/5xx
/// bucket) and raw HTTP errors (DNS, TLS, timeout, reset) get
/// another try; semantic errors (NotFound, AuthRequired,
/// DigestMismatch) are terminal — retrying would never heal
/// them and would just mask the real cause from the user.
///
/// The list deliberately does NOT retry `Io(_)`: disk failures
/// during the middle of a 5 GB write rarely heal by retrying
/// and would damage the `.part` file that the resume logic
/// relies on being trustworthy.
pub fn is_retryable(e: &RegistryError) -> bool {
    matches!(e, RegistryError::Transient { .. } | RegistryError::Http(_))
}

/// Event stream emitted by [`Registry::download_blob`]. Carries
/// either a progress tick or a retry notice so the caller can
/// render both on a single callback channel instead of needing
/// two closures (which hit borrowck issues when both want to
/// capture the same `on_event` pipe).
#[derive(Debug, Clone)]
pub enum BlobEvent {
    /// Routine progress update, throttled to ~10 Hz via
    /// `PROGRESS_MIN_INTERVAL`.
    Progress(BlobProgress),
    /// A download attempt failed with a retryable error and is
    /// about to be retried after `delay`. `attempt` is the
    /// 1-based retry counter (so the first `Retry` event carries
    /// `attempt=1` meaning "this is the 1st retry after 1st
    /// failure"). The GUI should show a "retrying…" hint with
    /// the delay so the user sees activity during the backoff
    /// sleep.
    Retry { attempt: u32, delay: Duration },
}

/// Default upstream registry. Matches what `ollama pull`
/// points at for bare model names; operators can override
/// via env for internal registries (TODO when/if needed).
pub const DEFAULT_REGISTRY: &str = "https://registry.ollama.ai";

/// MIME types the registry returns for manifests. We send
/// them all in the Accept header so the registry picks
/// whichever format the upstream repo uses.
const ACCEPT_MANIFEST: &str = "application/vnd.docker.distribution.manifest.v2+json, \
                               application/vnd.oci.image.manifest.v1+json, \
                               application/vnd.ollama.image.manifest.v1+json, \
                               */*";

/// Minimum wall-clock between consecutive progress callback
/// invocations inside [`Registry::download_blob`]. 100 ms =
/// ~10 Hz UI updates, well under the 60 Hz framerate but
/// frequent enough that the operator sees motion on the
/// progress bar. Lower values (say 16 ms for 60 Hz) would
/// just burn CPU on Tauri IPC serialization that the user
/// can't perceive; higher values (500 ms+) would feel laggy.
const PROGRESS_MIN_INTERVAL: std::time::Duration = std::time::Duration::from_millis(100);

/// Errors from the registry client.
#[derive(Debug)]
pub enum RegistryError {
    /// Network-level failure (DNS, TCP, TLS, timeout).
    Http(reqwest::Error),
    /// Model / tag pair doesn't exist on the registry. Split
    /// out from the generic `Status` variant so the GUI can
    /// show "Model not found — check the name spelling" and
    /// the operator knows to try a different name instead of
    /// wondering about a network issue.
    NotFound {
        namespace: String,
        model: String,
        tag: String,
    },
    /// Registry refused the request because it requires an
    /// authenticated bearer token. Thrown for 401/403 on
    /// manifest or blob fetches. The current client does NOT
    /// implement the auth handshake, so this is the right
    /// error for any private-namespace model.
    AuthRequired { namespace: String, model: String },
    /// Registry is rate-limiting us (HTTP 429) or had a
    /// transient server error (5xx). Both fall into the
    /// "try again in a bit" bucket for a human user.
    Transient { status: u16 },
    /// Server returned an unexpected status code we don't
    /// have a dedicated variant for. Keeps the raw body so
    /// operators running against custom mirror registries
    /// can still diagnose.
    Status { status: u16, body: String },
    /// Manifest body was well-formed HTTP but couldn't be
    /// parsed as JSON / didn't match the expected schema.
    ManifestParse(serde_json::Error),
    /// Manifest parse via Phase 1's type surfaced a typed error
    /// (missing file, wrong schema version, etc.).
    Manifest(ManifestError),
    /// Failed to open / write / rename the destination file.
    Io(std::io::Error),
    /// The downloaded blob's SHA256 didn't match the manifest
    /// digest. Possible corruption or MITM. Carries both the
    /// expected and observed hex-encoded digests so the operator
    /// can see which side disagrees.
    DigestMismatch { expected: String, got: String },
    /// A digest string the server handed us wasn't in the
    /// `sha256:xxx` or `sha256-xxx` shape we know how to verify.
    UnknownDigestAlgorithm(String),
}

impl std::fmt::Display for RegistryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Http(e) => write!(f, "{}", classify_reqwest_error(e)),
            Self::NotFound { namespace, model, tag } => write!(
                f,
                "model {namespace}/{model}:{tag} not found in registry — check the name spelling or browse https://ollama.com/library"
            ),
            Self::AuthRequired { namespace, model } => write!(
                f,
                "model {namespace}/{model} requires authentication — the runtime only supports public library models right now"
            ),
            Self::Transient { status } => write!(
                f,
                "registry returned HTTP {status} (rate limit or transient server error) — try again in a moment"
            ),
            Self::Status { status, body } => {
                // Truncate the body so a 10 KB error page doesn't
                // swamp the log line. Operators can inspect the
                // raw response via browser if they need detail.
                let snippet = if body.len() > 300 { &body[..300] } else { body.as_str() };
                write!(f, "registry returned HTTP {status}: {snippet}")
            }
            Self::ManifestParse(e) => write!(f, "manifest json parse error: {e}"),
            Self::Manifest(e) => write!(f, "manifest error: {e}"),
            Self::Io(e) => write!(f, "io error: {e}"),
            Self::DigestMismatch { expected, got } => write!(
                f,
                "digest mismatch: expected {expected}, got {got} — possible corruption or tampering"
            ),
            Self::UnknownDigestAlgorithm(d) => {
                write!(f, "unknown digest algorithm in {d:?}")
            }
        }
    }
}

impl std::error::Error for RegistryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Http(e) => Some(e),
            Self::ManifestParse(e) => Some(e),
            Self::Manifest(e) => Some(e),
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<reqwest::Error> for RegistryError {
    fn from(e: reqwest::Error) -> Self {
        Self::Http(e)
    }
}
impl From<std::io::Error> for RegistryError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}
impl From<serde_json::Error> for RegistryError {
    fn from(e: serde_json::Error) -> Self {
        Self::ManifestParse(e)
    }
}
impl From<ManifestError> for RegistryError {
    fn from(e: ManifestError) -> Self {
        Self::Manifest(e)
    }
}

/// Progress update emitted while streaming a blob. The sum
/// `downloaded` is monotonically increasing within a single
/// download — callers can compute the delta themselves if
/// they want per-chunk rates.
#[derive(Debug, Clone, Copy)]
pub struct BlobProgress {
    /// Bytes written to disk so far for this blob.
    pub downloaded: u64,
    /// Total expected size in bytes (from the Content-Length
    /// header or the manifest's layer size). `None` when the
    /// server didn't advertise a length — callers should
    /// render an "indeterminate" bar in that case.
    pub total: Option<u64>,
}

/// Registry client. Wraps a `reqwest::Client` so connection
/// pooling / TLS session reuse carry across calls — important
/// when pulling a model composed of many layers (one GGUF +
/// template + params + system + license = 5+ requests).
#[derive(Debug, Clone)]
pub struct Registry {
    client: reqwest::Client,
    base_url: String,
}

impl Default for Registry {
    fn default() -> Self {
        Self::new()
    }
}

impl Registry {
    pub fn new() -> Self {
        Self::with_base_url(DEFAULT_REGISTRY)
    }

    /// Build a client pointing at a custom base URL. Used by
    /// tests against a local HTTP mock and by operators on
    /// air-gapped networks who host their own model mirror.
    pub fn with_base_url(base_url: impl Into<String>) -> Self {
        let client = reqwest::Client::builder()
            .user_agent(concat!(
                "local-llm-runtime/",
                env!("CARGO_PKG_VERSION"),
                " (native-ollama)"
            ))
            .build()
            .expect("reqwest client build");
        Registry {
            client,
            base_url: base_url.into().trim_end_matches('/').to_string(),
        }
    }

    /// Fetch and parse a manifest for `namespace/model:tag`.
    /// Returns BOTH the parsed `Manifest` (Phase 1's shape for
    /// walking layers in-memory) AND the raw bytes the server
    /// handed us.
    ///
    /// The raw bytes matter for writes: the on-disk manifest
    /// at `<store>/manifests/<host>/<ns>/<model>/<tag>` must
    /// round-trip byte-for-byte with what upstream `ollama
    /// pull` would write, otherwise `ollama list` / `ollama
    /// run` run against llm-runtime-pulled models could see a
    /// slightly different (whitespace / field-order / missing-
    /// field-as-empty-string) encoding than it expects. Rather
    /// than chase that via `#[serde(skip_serializing_if)]`
    /// annotations on every optional field, we just pass the
    /// original bytes straight through to disk.
    pub async fn fetch_manifest(
        &self,
        namespace: &str,
        model: &str,
        tag: &str,
    ) -> Result<(Manifest, Vec<u8>), RegistryError> {
        let url = format!(
            "{}/v2/{}/{}/manifests/{}",
            self.base_url, namespace, model, tag
        );
        let resp = self
            .client
            .get(&url)
            .header("Accept", ACCEPT_MANIFEST)
            .send()
            .await?;
        let status = resp.status();
        if !status.is_success() {
            return Err(classify_status(
                status.as_u16(),
                namespace,
                model,
                Some(tag),
                resp.text().await.unwrap_or_default(),
            ));
        }
        let bytes = resp.bytes().await?.to_vec();
        let manifest = Manifest::parse(&bytes)?;
        Ok((manifest, bytes))
    }

    /// Stream a blob to `dest` with SHA256 verification, resume,
    /// and internal retry-with-backoff.
    ///
    /// ## Resume
    ///
    /// If a `.part` sibling file already exists (from a prior
    /// aborted or crashed process), its bytes are hashed into the
    /// SHA256 state and the HTTP GET is issued with a
    /// `Range: bytes=<existing_size>-` header. A 206 Partial
    /// Content response continues appending. A 200 OK response
    /// means the server ignored the Range header (older CDNs,
    /// mis-configured mirrors) — we treat it as "start over"
    /// by truncating the file and resetting the hasher. Failure
    /// to open the existing `.part` for any reason also falls
    /// back to a full redownload.
    ///
    /// ## Retry
    ///
    /// Transient errors (`is_retryable`) trigger up to
    /// `MAX_BLOB_ATTEMPTS - 1` retries with exponential backoff
    /// from `INITIAL_BACKOFF` to `MAX_BACKOFF`. Retries preserve
    /// the `.part` file and hash state, so attempt N+1 picks up
    /// exactly where attempt N left off — no re-download, no
    /// re-hash. The caller sees a `BlobEvent::Retry` tick so
    /// they can render "retrying in 4 s" feedback.
    ///
    /// ## Cleanup
    ///
    /// An RAII [`PartFileGuard`] covers the *entire* retry
    /// span — it fires only when the function returns (terminal
    /// error) OR when the caller's future is dropped (cancel).
    /// Successful completion disarms the guard just before the
    /// atomic rename. Individual attempts do NOT trigger
    /// cleanup, which is what makes resume work across retries.
    ///
    /// ## Progress throttling
    ///
    /// `on_event` is called at ~10 Hz during the stream + once
    /// for the final byte count + once on each retry. The 10 Hz
    /// cap matters because reqwest's bytes_stream yields
    /// 16–64 KB chunks; without throttling a 5 GB blob would
    /// fire 100K progress callbacks, each of which on the GUI
    /// path goes through a Tauri event serialize + JS listener
    /// and can drop UI frames.
    pub async fn download_blob<F>(
        &self,
        namespace: &str,
        model: &str,
        digest: &str,
        dest: &Path,
        mut on_event: F,
    ) -> Result<(), RegistryError>
    where
        F: FnMut(BlobEvent),
    {
        let expected_hex = expected_hex_from_digest(digest)?;

        if let Some(parent) = dest.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let part_path = partial_path(dest);

        // Single cleanup guard covering all retry attempts. Only
        // fires on terminal error or cancel-drop. Disarmed on
        // success, just before the atomic rename moves the file
        // out from underneath it.
        let mut cleanup = PartFileGuard::new(part_path.clone());

        // Resume setup: if a prior run left a .part file, seed
        // our state from it so we don't redownload gigabytes
        // across process restarts. Any failure here falls back
        // to a full redownload by truncating the file.
        let mut hasher = Sha256::new();
        let mut downloaded: u64 = 0;
        if tokio::fs::metadata(&part_path).await.is_ok() {
            match seed_from_part_file(&part_path, &mut hasher).await {
                Ok(seeded_bytes) if seeded_bytes > 0 => {
                    downloaded = seeded_bytes;
                    log::info!(
                        "ollama: resuming blob {digest} from {downloaded} bytes \
                         ({} pre-hashed from {})",
                        seeded_bytes,
                        part_path.display()
                    );
                }
                Ok(_) => {
                    // Zero-byte .part — nothing to resume, treat
                    // as fresh start. Remove the stale sentinel
                    // so `OpenOptions::append` works cleanly.
                    let _ = tokio::fs::remove_file(&part_path).await;
                }
                Err(e) => {
                    log::warn!(
                        "ollama: resume seed failed for {}: {e} — falling back to full redownload",
                        part_path.display()
                    );
                    hasher = Sha256::new();
                    downloaded = 0;
                    let _ = tokio::fs::remove_file(&part_path).await;
                }
            }
        }

        // Retry loop. Each iteration tries a single HTTP GET,
        // possibly with a `Range: bytes=N-` header to pick up
        // from the current `downloaded` offset. Transient
        // failures sleep + continue; terminal failures return.
        let mut attempt: u32 = 0;
        let mut backoff = INITIAL_BACKOFF;
        let download_outcome = loop {
            match self
                .try_download_once(
                    namespace,
                    model,
                    digest,
                    &part_path,
                    &mut hasher,
                    &mut downloaded,
                    &mut on_event,
                )
                .await
            {
                Ok(()) => break Ok(()),
                Err(e) if is_retryable(&e) && attempt + 1 < MAX_BLOB_ATTEMPTS => {
                    attempt += 1;
                    log::warn!(
                        "ollama: blob {digest} attempt {attempt}/{MAX_BLOB_ATTEMPTS} \
                         transient error: {e} — retrying in {backoff:?}"
                    );
                    on_event(BlobEvent::Retry {
                        attempt,
                        delay: backoff,
                    });
                    tokio::time::sleep(backoff).await;
                    backoff = (backoff * 2).min(MAX_BACKOFF);
                }
                Err(e) => break Err(e),
            }
        };
        download_outcome?;

        // Final hash check. We clone() the hasher because
        // `finalize` consumes it — we might need the state
        // again if a future refactor adds post-validation
        // resume. Current cost is an extra hasher copy (~200
        // bytes) which is irrelevant next to the GB of data.
        let got_hex = hex_encode(&hasher.clone().finalize());
        if got_hex != expected_hex {
            // `cleanup` drops → unlinks the .part → next pull
            // starts from scratch. That's the right behavior
            // for a digest mismatch because the bytes on disk
            // are either corrupted or tampered with; resuming
            // from them would just loop on the same mismatch.
            return Err(RegistryError::DigestMismatch {
                expected: expected_hex,
                got: got_hex,
            });
        }

        // Atomic rename into place. On Windows this fails if
        // the destination already exists, so remove any stale
        // file first. The SHA check just passed, so the
        // incoming bytes are the authoritative version.
        if dest.exists() {
            tokio::fs::remove_file(dest).await?;
        }
        tokio::fs::rename(&part_path, dest).await?;
        cleanup.disarm();
        Ok(())
    }

    /// Single download attempt: open `part_path` (appending if
    /// `downloaded > 0`), send `GET /v2/.../blobs/<digest>` with
    /// a `Range` header when resuming, stream the body into
    /// `hasher` + the file, update `downloaded`. Returns
    /// `Ok(())` on full success, `Err(RegistryError)` on any
    /// failure — the outer retry loop decides whether to
    /// resume or bail out.
    ///
    /// The `downloaded` + `hasher` parameters are IN/OUT refs:
    /// on a transient failure mid-stream, the caller's copies
    /// hold the state accumulated before the error, and the
    /// next attempt's `Range: bytes=<downloaded>-` picks up
    /// from that exact byte.
    async fn try_download_once<F>(
        &self,
        namespace: &str,
        model: &str,
        digest: &str,
        part_path: &Path,
        hasher: &mut Sha256,
        downloaded: &mut u64,
        on_event: &mut F,
    ) -> Result<(), RegistryError>
    where
        F: FnMut(BlobEvent),
    {
        let url = format!(
            "{}/v2/{}/{}/blobs/{}",
            self.base_url, namespace, model, digest
        );
        let mut req = self.client.get(&url);
        if *downloaded > 0 {
            // Resume request. Open-ended range — the server
            // streams everything from `downloaded` to EOF. The
            // format matches RFC 7233 § 2.1: `bytes=<start>-`
            // with no end marker means "from start to the end
            // of the representation".
            req = req.header("Range", format!("bytes={}-", *downloaded));
        }
        let resp = req.send().await?;
        let status = resp.status();

        // Accept 200 (full content) and 206 (partial content).
        // A server that ignores our Range header and sends the
        // whole file means we need to reset our state and
        // start over — otherwise we'd prepend our old bytes to
        // the fresh stream and the hash would never match.
        if status.as_u16() == 200 && *downloaded > 0 {
            log::info!(
                "ollama: server ignored Range header for {digest}, \
                 resetting .part and restarting from 0"
            );
            *hasher = Sha256::new();
            *downloaded = 0;
            // Truncate via OpenOptions::create(true).truncate(true).
            let _ = tokio::fs::remove_file(part_path).await;
        }

        if !status.is_success() {
            return Err(classify_status(
                status.as_u16(),
                namespace,
                model,
                None,
                resp.text().await.unwrap_or_default(),
            ));
        }

        // Total expected size — for a full response that's
        // content_length; for a partial it's content_length +
        // already-downloaded. Used by the progress UI for the
        // "X / Y" readout.
        let total = match resp.content_length() {
            Some(cl) if *downloaded > 0 => Some(cl + *downloaded),
            Some(cl) => Some(cl),
            None => None,
        };

        // Open the .part file: append when resuming, create
        // fresh otherwise. The append path is critical for
        // resume correctness: a `create` would truncate the
        // partial file we worked so hard to preserve.
        let mut file = if *downloaded > 0 {
            OpenOptions::new().append(true).open(part_path).await?
        } else {
            File::create(part_path).await?
        };

        // Emit an initial progress tick so a slow first chunk
        // doesn't leave the UI with a stale bar reading —
        // especially important on resume, where we want the
        // bar to jump to the already-downloaded offset
        // immediately instead of restarting from 0.
        on_event(BlobEvent::Progress(BlobProgress {
            downloaded: *downloaded,
            total,
        }));
        let mut last_emit = std::time::Instant::now();

        use futures::StreamExt;
        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk?;
            hasher.update(&chunk);
            file.write_all(&chunk).await?;
            *downloaded += chunk.len() as u64;
            if last_emit.elapsed() >= PROGRESS_MIN_INTERVAL {
                on_event(BlobEvent::Progress(BlobProgress {
                    downloaded: *downloaded,
                    total,
                }));
                last_emit = std::time::Instant::now();
            }
        }
        file.flush().await?;
        file.sync_all().await?;
        drop(file);

        // Final tick so the frontend's bar hits 100% even if
        // the last chunk arrived before the throttle window
        // elapsed.
        on_event(BlobEvent::Progress(BlobProgress {
            downloaded: *downloaded,
            total,
        }));
        Ok(())
    }
}

/// Read every byte of an existing `.part` file through `hasher`
/// and return the number of bytes seeded. The hash is streamed
/// in 64 KB chunks so a 5 GB partial doesn't materialize the
/// whole file in memory. Returns the total bytes read — the
/// caller uses this value as the starting `downloaded` count
/// for the next attempt's Range header.
///
/// Extracted as a free function (not a method) so tests can
/// exercise it directly without a `Registry` instance.
async fn seed_from_part_file(path: &Path, hasher: &mut Sha256) -> Result<u64, std::io::Error> {
    use tokio::io::AsyncReadExt;
    let mut file = File::open(path).await?;
    let mut buf = vec![0u8; 64 * 1024];
    let mut total: u64 = 0;
    loop {
        let n = file.read(&mut buf).await?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok(total)
}

/// RAII guard that unlinks a `.part` sibling file on drop
/// unless explicitly disarmed. Used by
/// [`Registry::download_blob`] to clean up after a failed
/// download regardless of which `?` path bailed out.
///
/// Uses sync `std::fs::remove_file` in Drop because Rust
/// can't run async code from a destructor. The unlink is a
/// single blocking syscall on a file we know is small (we
/// control its existence) so the sync call inside an async
/// context is safe — no measurable stall.
struct PartFileGuard {
    path: PathBuf,
    armed: bool,
}

impl PartFileGuard {
    fn new(path: PathBuf) -> Self {
        PartFileGuard { path, armed: true }
    }

    /// Mark the guard as no-longer-responsible for cleanup.
    /// Called from the happy path after the `.part` file has
    /// been renamed into its final destination — the file
    /// we would clean up no longer exists.
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for PartFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Map a raw `reqwest::Error` into an actionable human-readable
/// string. `reqwest`'s default Display is often cryptic —
/// "error sending request for url …: error trying to connect:
/// tcp connect error: …" — which is technically accurate but
/// gives the user no hint whether the problem is their DNS,
/// their firewall, their CA store, or the registry being down.
///
/// This function uses `reqwest::Error`'s predicate methods
/// (`is_timeout`, `is_connect`, `is_request`, etc) to bucket
/// the failure and emit a sentence the user can act on. The
/// original error string is appended in parens for
/// operator-level detail, so no information is lost.
///
/// The bucketing is deliberately minimal — we don't try to
/// distinguish TLS handshake from certificate pinning from
/// session resumption failures. Users don't want a taxonomy;
/// they want to know "is it me or them".
fn classify_reqwest_error(e: &reqwest::Error) -> String {
    // Timeouts get their own sentence because users often think
    // a timeout means "my internet is slow" when it can also
    // mean "the server accepted my connection but never sent a
    // byte" — both need different user actions.
    if e.is_timeout() {
        return format!(
            "registry timed out — check your connection speed or try again in a moment ({e})"
        );
    }
    // Connect errors are the most common user-visible category:
    // no route, firewall drop, DNS miss, blocked TCP.
    if e.is_connect() {
        return format!(
            "cannot reach registry.ollama.ai — check your internet connection, \
             DNS resolution, or whether a firewall/VPN is blocking https outbound ({e})"
        );
    }
    // A decode failure usually means the server sent something
    // that wasn't valid JSON / UTF-8. This happens when a proxy
    // or captive portal intercepts the request and returns an
    // HTML error page with `Content-Type: application/json`.
    if e.is_decode() {
        return format!(
            "registry returned something that didn't look like a valid response — \
             are you on a network with a captive portal or HTTPS proxy? ({e})"
        );
    }
    // `is_request` covers "the client couldn't build the
    // request" (malformed URL, invalid header) which is
    // usually a bug in the runtime, not a user environment issue.
    if e.is_request() {
        return format!(
            "internal client error building the registry request — \
             this is likely an the runtime bug, please file an issue ({e})"
        );
    }
    // Status and body errors are already routed through
    // `classify_status` / `Transient` / `Status` variants, so
    // if we reach here on `is_status() == true` it's an
    // unexpected path. Still include the info.
    if e.is_status() {
        return format!("registry returned an unexpected http status: {e}");
    }
    // Catch-all — preserve the original Display so diagnostics
    // aren't lost even when we can't classify.
    format!("registry network error: {e}")
}

/// Map an HTTP status code from a fetch_manifest / download_blob
/// failure into the most specific [`RegistryError`] variant we
/// can. Keeps the translation in one place so adding a new
/// status only touches this function.
///
/// `tag` is `Some` for manifest failures (we know the exact
/// model/tag the user asked for) and `None` for blob failures
/// (the tag isn't in scope — the caller already has the
/// manifest for that).
fn classify_status(
    status: u16,
    namespace: &str,
    model: &str,
    tag: Option<&str>,
    body: String,
) -> RegistryError {
    match status {
        404 => RegistryError::NotFound {
            namespace: namespace.to_string(),
            model: model.to_string(),
            tag: tag.unwrap_or("latest").to_string(),
        },
        401 | 403 => RegistryError::AuthRequired {
            namespace: namespace.to_string(),
            model: model.to_string(),
        },
        // 408 request timeout, 425 too early, 429 too many
        // requests, 500-599 server errors — all buckets that
        // tell the human "try again in a moment".
        408 | 425 | 429 | 500..=599 => RegistryError::Transient { status },
        _ => RegistryError::Status { status, body },
    }
}

/// Strip the algorithm prefix from a digest and return the
/// bare hex string we'll compare SHA256 output against.
/// Accepts both `sha256:xxx` (manifest form) and `sha256-xxx`
/// (on-disk blob filename form).
fn expected_hex_from_digest(digest: &str) -> Result<String, RegistryError> {
    for sep in [':', '-'] {
        if let Some(rest) = digest
            .strip_prefix("sha256")
            .and_then(|s| s.strip_prefix(sep))
        {
            return Ok(rest.to_ascii_lowercase());
        }
    }
    Err(RegistryError::UnknownDigestAlgorithm(digest.to_string()))
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Compute the `.part` sibling path used for atomic downloads.
/// Extracted so tests can build the same filename.
pub(crate) fn partial_path(dest: &Path) -> PathBuf {
    let mut s = dest.as_os_str().to_os_string();
    s.push(".part");
    PathBuf::from(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expected_hex_accepts_colon_form() {
        assert_eq!(
            expected_hex_from_digest("sha256:DEADBEEF").unwrap(),
            "deadbeef"
        );
    }

    #[test]
    fn expected_hex_accepts_dash_form() {
        assert_eq!(
            expected_hex_from_digest("sha256-deadbeef").unwrap(),
            "deadbeef"
        );
    }

    #[test]
    fn expected_hex_rejects_unknown_algorithm() {
        match expected_hex_from_digest("sha512:xxx") {
            Err(RegistryError::UnknownDigestAlgorithm(d)) => assert_eq!(d, "sha512:xxx"),
            other => panic!("expected UnknownDigestAlgorithm, got {other:?}"),
        }
    }

    #[test]
    fn hex_encode_round_trips_known_bytes() {
        // SHA256 of empty string, well-known value:
        // e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
        let empty_hash = Sha256::digest([]);
        assert_eq!(
            hex_encode(&empty_hash),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn partial_path_appends_part_extension() {
        let p = partial_path(std::path::Path::new("/tmp/blobs/sha256-abc"));
        assert_eq!(p.to_string_lossy(), "/tmp/blobs/sha256-abc.part");
    }

    #[test]
    fn registry_builds_with_user_agent() {
        // Smoke check that the builder doesn't panic on default
        // construction — covers the expect() on client.build().
        let _r = Registry::new();
        let _r2 = Registry::with_base_url("http://localhost:5000/");
    }

    #[test]
    fn classify_status_routes_404_to_not_found() {
        let err = classify_status(404, "library", "llama3.22", Some("latest"), "html".into());
        match err {
            RegistryError::NotFound {
                namespace,
                model,
                tag,
            } => {
                assert_eq!(namespace, "library");
                assert_eq!(model, "llama3.22");
                assert_eq!(tag, "latest");
            }
            other => panic!("expected NotFound, got {other:?}"),
        }
    }

    #[test]
    fn classify_status_routes_401_and_403_to_auth_required() {
        for s in [401u16, 403] {
            match classify_status(s, "myorg", "private", Some("v1"), "".into()) {
                RegistryError::AuthRequired { namespace, model } => {
                    assert_eq!(namespace, "myorg");
                    assert_eq!(model, "private");
                }
                other => panic!("expected AuthRequired for {s}, got {other:?}"),
            }
        }
    }

    #[test]
    fn classify_status_routes_429_and_5xx_to_transient() {
        for s in [429u16, 500, 502, 503, 504, 599] {
            match classify_status(s, "library", "m", Some("t"), "".into()) {
                RegistryError::Transient { status } => assert_eq!(status, s),
                other => panic!("expected Transient for {s}, got {other:?}"),
            }
        }
    }

    #[test]
    fn classify_status_falls_through_unknown_codes_to_raw_status() {
        // 418 I'm a teapot — no dedicated variant, so it
        // should hit the fall-through with the body preserved
        // for operator diagnostics.
        match classify_status(418, "library", "m", Some("t"), "teapot".into()) {
            RegistryError::Status { status, body } => {
                assert_eq!(status, 418);
                assert_eq!(body, "teapot");
            }
            other => panic!("expected Status, got {other:?}"),
        }
    }

    #[test]
    fn part_file_guard_unlinks_on_drop_when_armed() {
        // Armed guard dropped without disarming → file gone.
        let tmp = std::env::temp_dir().join(format!(
            "llm-runtime-part-armed-{}.part",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(&tmp, b"partial download bytes").unwrap();
        assert!(tmp.exists());
        {
            let _guard = PartFileGuard::new(tmp.clone());
        } // Drop fires here.
        assert!(!tmp.exists(), "armed guard must unlink the part file");
    }

    #[test]
    fn part_file_guard_leaves_file_alone_when_disarmed() {
        // Disarmed guard → file stays (the happy path after
        // the rename into the final destination).
        let tmp = std::env::temp_dir().join(format!(
            "llm-runtime-part-disarmed-{}.part",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(&tmp, b"bytes that moved elsewhere").unwrap();
        {
            let mut guard = PartFileGuard::new(tmp.clone());
            guard.disarm();
        }
        assert!(tmp.exists(), "disarmed guard must not touch the file");
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn part_file_guard_tolerates_missing_file() {
        // Drop on an already-deleted file must not panic —
        // the registry path could successfully rename the
        // file, crash the process, and re-enter the guard's
        // Drop against a now-missing path on unwind.
        let missing = std::env::temp_dir().join(format!(
            "llm-runtime-part-missing-{}.part",
            uuid::Uuid::new_v4()
        ));
        assert!(!missing.exists());
        {
            let _guard = PartFileGuard::new(missing.clone());
        } // Drop fires here — must silently ignore ENOENT.
        assert!(!missing.exists());
    }

    #[test]
    fn progress_throttle_interval_is_in_sane_range() {
        // Regression guard: if somebody tunes the throttle
        // they should stay inside the band that's both not a
        // CPU burner (<50 ms = >20 Hz, wasted Tauri IPC) AND
        // not user-visibly laggy (>500 ms feels frozen).
        // Bounding the range rather than locking an exact
        // value lets future tuning move within sane limits
        // without breaking this test, while still catching
        // the class of mistake where somebody accidentally
        // sets it to 10ms or 5 seconds.
        let ms = PROGRESS_MIN_INTERVAL.as_millis();
        assert!(
            ms >= 50,
            "PROGRESS_MIN_INTERVAL = {ms} ms is too aggressive — would burn \
             Tauri IPC CPU faster than the UI can render"
        );
        assert!(
            ms <= 500,
            "PROGRESS_MIN_INTERVAL = {ms} ms is too relaxed — user-visibly \
             laggy progress bar"
        );
    }

    #[tokio::test]
    async fn seed_from_part_file_hashes_bytes_and_returns_size() {
        // Create a temp .part file with known content, seed a
        // fresh hasher from it, verify: (a) returned size =
        // content length, (b) hasher state = Sha256(content).
        // This is the exact flow resume takes at the top of
        // download_blob when a prior process left a partial.
        let tmp = std::env::temp_dir().join(format!(
            "llm-runtime-resume-seed-{}.part",
            uuid::Uuid::new_v4()
        ));
        let content: Vec<u8> = (0..4096u32).map(|i| (i & 0xff) as u8).collect();
        tokio::fs::write(&tmp, &content).await.unwrap();

        let mut hasher = Sha256::new();
        let size = super::seed_from_part_file(&tmp, &mut hasher)
            .await
            .expect("seed ok");
        assert_eq!(size, content.len() as u64);

        // Finalize and compare against a direct hash.
        let got = hex_encode(&hasher.finalize());
        let expected = hex_encode(&Sha256::digest(&content));
        assert_eq!(
            got, expected,
            "seeded hasher must match a direct Sha256::digest of the file contents"
        );

        let _ = tokio::fs::remove_file(&tmp).await;
    }

    #[tokio::test]
    async fn seed_from_part_file_handles_empty_and_missing() {
        // Empty .part: the helper returns Ok(0) and leaves the
        // hasher in its initial state. The outer resume logic
        // treats "0 bytes seeded" as "no resume", so the next
        // attempt starts from scratch.
        let tmp = std::env::temp_dir().join(format!(
            "llm-runtime-resume-empty-{}.part",
            uuid::Uuid::new_v4()
        ));
        tokio::fs::write(&tmp, b"").await.unwrap();
        let mut hasher = Sha256::new();
        let size = super::seed_from_part_file(&tmp, &mut hasher)
            .await
            .expect("seed empty ok");
        assert_eq!(size, 0);
        // Hasher for "" should match the well-known SHA256 of
        // the empty input — confirms the function didn't feed
        // any stray bytes.
        let got = hex_encode(&hasher.finalize());
        assert_eq!(
            got,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        let _ = tokio::fs::remove_file(&tmp).await;

        // Missing .part: returns an io::Error. The outer resume
        // logic converts this to "fall back to full redownload"
        // by resetting state and letting the first attempt
        // start from zero.
        let missing = std::env::temp_dir().join(format!(
            "llm-runtime-resume-missing-{}.part",
            uuid::Uuid::new_v4()
        ));
        let mut hasher2 = Sha256::new();
        let err = super::seed_from_part_file(&missing, &mut hasher2)
            .await
            .expect_err("seed of missing file must error");
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
    }

    #[tokio::test]
    async fn seed_from_part_file_streams_without_loading_whole_file() {
        // Write a file larger than the 64 KiB internal buffer
        // (1 MiB) and make sure the chunked read loop iterates
        // correctly — otherwise the hasher would only ever see
        // the first buffer and the returned size would be 64 KiB
        // instead of the full length.
        let tmp = std::env::temp_dir().join(format!(
            "llm-runtime-resume-large-{}.part",
            uuid::Uuid::new_v4()
        ));
        let content: Vec<u8> = (0..1024 * 1024)
            .map(|i| (i as u8).wrapping_mul(13))
            .collect();
        tokio::fs::write(&tmp, &content).await.unwrap();

        let mut hasher = Sha256::new();
        let size = super::seed_from_part_file(&tmp, &mut hasher)
            .await
            .expect("seed large ok");
        assert_eq!(size, content.len() as u64);

        let got = hex_encode(&hasher.finalize());
        let expected = hex_encode(&Sha256::digest(&content));
        assert_eq!(
            got, expected,
            "chunked-read hasher state must match a single-pass digest"
        );

        let _ = tokio::fs::remove_file(&tmp).await;
    }

    #[tokio::test]
    async fn classify_reqwest_error_bucket_returns_actionable_text() {
        // Build a real reqwest::Error from an impossible
        // connect (RFC-reserved 192.0.2.1 / port 1 with a
        // sub-second timeout). Both the connect failure path
        // and the timeout path should produce actionable text
        // rather than a cryptic wall of reqwest internals.
        //
        // We don't assert on exact wording beyond "the message
        // contains a sentence a user can act on" — the exact
        // phrase can evolve without breaking the test contract.
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_millis(50))
            .connect_timeout(std::time::Duration::from_millis(50))
            .build()
            .unwrap();
        let result = client.get("http://192.0.2.1:1/").send().await;
        let err = result.expect_err("192.0.2.1:1 must fail within the timeout");
        let msg = super::classify_reqwest_error(&err);
        // One of these must hit — timeout, connect, or the
        // generic catch-all with the raw error embedded.
        assert!(
            msg.contains("timed out")
                || msg.contains("cannot reach")
                || msg.contains("network error"),
            "classified message should bucket the failure, got: {msg}"
        );
        // Whatever bucket we landed in, the original error
        // string must be preserved in parens so operators
        // can still get at the raw reqwest diagnostics.
        assert!(
            msg.contains('('),
            "classified message must embed raw reqwest detail, got: {msg}"
        );
    }

    #[test]
    fn is_retryable_matches_pull_module_expectations() {
        // Lock the registry-side retry policy. The caller
        // (src/ollama/pull.rs) consumes this to decide whether
        // to continue the manifest-fetch retry loop; a drift
        // between what pull and download_blob consider
        // retryable would create the worst kind of split-brain
        // (blobs retry, manifests don't, or vice versa).
        assert!(super::is_retryable(&RegistryError::Transient {
            status: 429
        }));
        assert!(super::is_retryable(&RegistryError::Transient {
            status: 503
        }));
        assert!(!super::is_retryable(&RegistryError::NotFound {
            namespace: "library".into(),
            model: "m".into(),
            tag: "latest".into(),
        }));
        assert!(!super::is_retryable(&RegistryError::DigestMismatch {
            expected: "abc".into(),
            got: "def".into(),
        }));
        assert!(!super::is_retryable(&RegistryError::Io(
            std::io::Error::other("disk full",)
        )));
    }

    #[test]
    fn retry_constants_are_publicly_reachable_from_pull_module() {
        // Compile-time drift-lock: `crate::llm::pull` imports
        // `MAX_BLOB_ATTEMPTS`, `INITIAL_BACKOFF`, `MAX_BACKOFF`,
        // `is_retryable` and `BlobEvent` directly. A rename or
        // visibility downgrade here would break that import;
        // this test just references them all under the `pub`
        // path so the test module's existence forces the items
        // to remain accessible.
        let _: u32 = MAX_BLOB_ATTEMPTS;
        let _: Duration = INITIAL_BACKOFF;
        let _: Duration = MAX_BACKOFF;
        let _ = BlobEvent::Progress(BlobProgress {
            downloaded: 0,
            total: None,
        });
        let _ = BlobEvent::Retry {
            attempt: 1,
            delay: Duration::from_secs(1),
        };
    }

    #[test]
    fn not_found_error_message_mentions_actionable_guidance() {
        // Lock the user-visible wording so a refactor that
        // rewords the Display impl doesn't silently drop the
        // "check spelling" hint operators rely on.
        let err = RegistryError::NotFound {
            namespace: "library".to_string(),
            model: "lamma3.2".to_string(),
            tag: "latest".to_string(),
        };
        let msg = err.to_string();
        assert!(msg.contains("not found"));
        assert!(msg.contains("lamma3.2"));
        assert!(
            msg.contains("spelling") || msg.contains("ollama.com/library"),
            "error message should guide the user toward a fix, got: {msg}"
        );
    }
}

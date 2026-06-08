//! OCI-style layer manifest parser — port of
//! `github.com/ollama/ollama/server/internal/client/ollama/registry.go`
//! (the `Manifest` / `Layer` types and their JSON shape) into pure
//! Rust with zero C deps.
//!
//! # Background
//!
//! Ollama stores each model as an OCI-style layer set:
//!
//! ```text
//! ~/.ollama/models/
//!   manifests/registry.ollama.ai/library/<model>/<tag>    ← JSON
//!   blobs/sha256-<digest>                                 ← binary files
//! ```
//!
//! The manifest JSON looks like:
//!
//! ```json
//! {
//!   "schemaVersion": 2,
//!   "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
//!   "config": {
//!     "digest": "sha256:abc...",
//!     "mediaType": "application/vnd.docker.container.image.v1+json",
//!     "size": 542
//!   },
//!   "layers": [
//!     { "digest": "sha256:...", "mediaType": "application/vnd.ollama.image.model",    "size": 4661211520 },
//!     { "digest": "sha256:...", "mediaType": "application/vnd.ollama.image.template", "size": 1481 },
//!     { "digest": "sha256:...", "mediaType": "application/vnd.ollama.image.license",  "size": 11356 },
//!     { "digest": "sha256:...", "mediaType": "application/vnd.ollama.image.params",   "size": 59 }
//!   ]
//! }
//! ```
//!
//! Each layer has a content-addressable digest (SHA-256) that
//! resolves to a file under `blobs/sha256-<digest>` — dashes
//! replace the colon because the colon is illegal in Windows
//! file names.
//!
//! The `mediaType` strings are Ollama's own extensions on top of
//! the Docker manifest format; they tell the runner which blob is
//! the GGUF model, which is the chat template, which is the system
//! prompt default, etc. We preserve the exact strings upstream
//! uses so a future port of `model_store` can match on them
//! without string-munging.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Ollama-specific media type for the GGUF model blob. The runner
/// loads this layer into llama.cpp at startup.
pub const MEDIA_TYPE_MODEL: &str = "application/vnd.ollama.image.model";

/// Chat template layer (Go text/template syntax, applied to the
/// messages list before tokenisation).
pub const MEDIA_TYPE_TEMPLATE: &str = "application/vnd.ollama.image.template";

/// Default system prompt layer.
pub const MEDIA_TYPE_SYSTEM: &str = "application/vnd.ollama.image.system";

/// Sampling parameter layer (temperature, top_p, num_ctx, etc.
/// serialised as JSON).
pub const MEDIA_TYPE_PARAMS: &str = "application/vnd.ollama.image.params";

/// License text layer.
pub const MEDIA_TYPE_LICENSE: &str = "application/vnd.ollama.image.license";

/// LoRA / adapter weights layer (optional, only present on models
/// built with `ollama create -a`).
pub const MEDIA_TYPE_ADAPTER: &str = "application/vnd.ollama.image.adapter";

/// Vision model image-encoder layer.
pub const MEDIA_TYPE_PROJECTOR: &str = "application/vnd.ollama.image.projector";

/// Stored few-shot examples attached via `MESSAGE` in a Modelfile.
pub const MEDIA_TYPE_MESSAGES: &str = "application/vnd.ollama.image.messages";

/// Per-model tokenizer override. Most models use the tokenizer
/// baked into the GGUF itself and have no explicit layer for it.
pub const MEDIA_TYPE_TOKENIZER: &str = "application/vnd.ollama.image.tokenizer";

/// One layer in the OCI-style manifest. Mirrors the Go shape at
/// `github.com/ollama/ollama/server/internal/client/ollama/registry.go`:
///
/// ```go
/// type Layer struct {
///     Digest    blob.Digest `json:"digest"`
///     MediaType string      `json:"mediaType"`
///     Size      int64       `json:"size"`
/// }
/// ```
///
/// The upstream Go type also has a non-serialised `From` field
/// carrying an absolute path when the layer was created from disk;
/// it's only used during model creation (`ollama create`), not
/// reading, so this port drops it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Layer {
    /// Content digest including the `sha256:` algorithm prefix.
    /// Example: `"sha256:1a0c7d4..."` (64 hex chars).
    pub digest: String,

    /// MIME-style tag identifying what the blob contains. One of
    /// the `MEDIA_TYPE_*` constants above — everything else is
    /// unknown and a reader should warn rather than crash.
    #[serde(rename = "mediaType")]
    pub media_type: String,

    /// Byte length of the blob file. Used for disk-usage reporting
    /// and as a cheap sanity check when a blob file on disk has the
    /// wrong length (partial download).
    pub size: i64,
}

/// OCI-style manifest for a pulled model. Lives on disk as
/// `~/.ollama/models/manifests/<registry>/<namespace>/<name>/<tag>`
/// and points at the blobs that together make up the model.
///
/// The Go upstream carries a non-serialised `Name` field that's
/// the fully-qualified canonical name; we expose an equivalent
/// via the `name` parameter passed to [`Manifest::load`] below so
/// readers still have the same (file path → canonical name)
/// association.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    /// OCI schema version — upstream writes `2`.
    #[serde(rename = "schemaVersion", default)]
    pub schema_version: u32,

    /// OCI media type of the manifest itself. Upstream writes
    /// `application/vnd.docker.distribution.manifest.v2+json`.
    #[serde(rename = "mediaType", default)]
    pub media_type: String,

    /// Config layer. For historical reasons every Ollama manifest
    /// carries one even though the client doesn't use it after
    /// pull. Present because the upstream registry rejects
    /// manifests without it.
    #[serde(default)]
    pub config: Option<Layer>,

    /// Content layers — the GGUF, the chat template, the system
    /// prompt, etc. Order matters in the JSON but not for lookups;
    /// callers that want "the model blob" should use
    /// [`Manifest::find_layer`] rather than index-accessing.
    #[serde(default)]
    pub layers: Vec<Layer>,
}

/// Error returned by [`Manifest::load`].
#[derive(Debug)]
pub enum ManifestError {
    /// The file doesn't exist on disk. Usually means the model
    /// hasn't been pulled or the name was mistyped.
    NotFound { path: PathBuf },
    /// The file exists but couldn't be read (permissions, disk
    /// corruption).
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    /// The JSON didn't parse, or doesn't match the manifest shape.
    Parse {
        path: PathBuf,
        source: serde_json::Error,
    },
}

impl std::fmt::Display for ManifestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ManifestError::NotFound { path } => {
                write!(f, "ollama manifest not found: {}", path.display())
            }
            ManifestError::Io { path, source } => {
                write!(
                    f,
                    "ollama manifest io error on {}: {source}",
                    path.display()
                )
            }
            ManifestError::Parse { path, source } => {
                write!(
                    f,
                    "ollama manifest parse error on {}: {source}",
                    path.display()
                )
            }
        }
    }
}

impl std::error::Error for ManifestError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ManifestError::NotFound { .. } => None,
            ManifestError::Io { source, .. } => Some(source),
            ManifestError::Parse { source, .. } => Some(source),
        }
    }
}

impl Manifest {
    /// Read a manifest file from disk. The `path` is the exact
    /// location under
    /// `~/.ollama/models/manifests/<registry>/<ns>/<name>/<tag>`
    /// — the caller is responsible for resolving the model name
    /// to that path via the model store (ported in a later
    /// phase).
    ///
    /// Returns the parsed manifest + keeps the caller-visible
    /// error path small so a "model not found" surface stays
    /// distinguishable from "file exists but JSON is broken".
    pub fn load(path: &Path) -> Result<Self, ManifestError> {
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(ManifestError::NotFound {
                    path: path.to_path_buf(),
                });
            }
            Err(e) => {
                return Err(ManifestError::Io {
                    path: path.to_path_buf(),
                    source: e,
                })
            }
        };
        Self::parse(&bytes).map_err(|e| ManifestError::Parse {
            path: path.to_path_buf(),
            source: e,
        })
    }

    /// Parse manifest bytes directly — exposed so unit tests can
    /// round-trip fixture JSON without touching the filesystem.
    /// The public [`Manifest::load`] is a thin wrapper over this +
    /// a `std::fs::read`.
    pub fn parse(bytes: &[u8]) -> Result<Self, serde_json::Error> {
        serde_json::from_slice(bytes)
    }

    /// Return the first layer whose `mediaType` matches `media_type`.
    /// Manifests never carry two layers of the same type (upstream
    /// strips duplicates at create time), so "first match" equals
    /// "the match" for every real input.
    pub fn find_layer(&self, media_type: &str) -> Option<&Layer> {
        self.layers.iter().find(|l| l.media_type == media_type)
    }

    /// Convenience: return the GGUF model layer, which is what a
    /// runner actually wants to feed to llama.cpp. `None` when
    /// the manifest is malformed and has no model layer — that
    /// shouldn't happen for a model Ollama itself created, but
    /// it's possible for a hand-edited manifest.
    pub fn model_layer(&self) -> Option<&Layer> {
        self.find_layer(MEDIA_TYPE_MODEL)
    }

    /// Total on-disk size of every blob referenced by this
    /// manifest (config layer included when present). Useful for
    /// `ollama list`-style disk usage reporting. Ported from
    /// Go's `(m *Manifest) Size() int64`.
    ///
    /// Negative layer sizes (a crafted manifest setting
    /// `"size": -1` to confuse disk-usage accounting) are
    /// clamped to 0 rather than allowed to underflow the sum.
    /// The underlying type stays `i64` to preserve byte-for-byte
    /// round-trip compatibility with what upstream ollama writes
    /// to disk — serde_json reads signed ints verbatim and a
    /// type change would break the roundtrip guarantee the pull
    /// path depends on (see `pull.rs` step 4 comment about
    /// preserving the raw manifest bytes). Clamping at the
    /// accessor is the smallest change that defends against
    /// the audit-flagged "negative size underflows total_size"
    /// attack without touching serialization.
    pub fn total_size(&self) -> i64 {
        let config_size = self.config.as_ref().map(|c| c.size.max(0)).unwrap_or(0);
        let layers_size: i64 = self.layers.iter().map(|l| l.size.max(0)).sum();
        config_size.saturating_add(layers_size)
    }

    /// Translate a digest string (`"sha256:1a0c..."`) into the
    /// on-disk blob path under `<models_root>/blobs/sha256-<hex>`.
    /// The colon is illegal in Windows file names so Ollama
    /// replaces it with a dash — upstream's `GetFile` logic in
    /// `server/internal/cache/blob/cache.go`.
    ///
    /// Returns `None` if the digest doesn't start with a known
    /// algorithm prefix OR if the hex portion contains anything
    /// other than `[0-9a-fA-F]`.
    ///
    /// ## Path traversal defense (audit #4)
    ///
    /// Before this fix, `blob_path` accepted any string after
    /// the `sha256:` prefix and concatenated it straight into
    /// `format!("{alg}-{hex}")` → `blobs/sha256-<hex>`. A
    /// malicious manifest carrying
    /// `"digest": "sha256:../../../etc/passwd"` would resolve
    /// to `blobs/sha256-../../../etc/passwd` which path
    /// normalization flattens to `etc/passwd` OUTSIDE the
    /// model store. An attacker who controls a manifest file
    /// (e.g., via a compromised registry mirror, a
    /// user-provided air-gapped archive, or any shared cache)
    /// could then trick `download_blob` into writing to
    /// arbitrary paths or the `LlamaEngine` model loader into
    /// reading arbitrary files.
    ///
    /// The fix rejects any non-hex character in the digest
    /// suffix — a valid SHA-256 is exactly 64 lowercase hex
    /// characters, but we accept mixed case (upstream
    /// sometimes writes uppercase) and we accept shorter
    /// digests in case a future algorithm has a shorter
    /// output. What we DON'T accept is slashes, dots, or
    /// any other character that could escape the blobs dir.
    pub fn blob_path(models_root: &Path, digest: &str) -> Option<PathBuf> {
        // Accept either the upstream `sha256:` format or the
        // on-disk `sha256-` form so callers don't have to
        // remember which side they're on.
        let (alg, hex) = if let Some(rest) = digest.strip_prefix("sha256:") {
            ("sha256", rest)
        } else if let Some(rest) = digest.strip_prefix("sha256-") {
            ("sha256", rest)
        } else {
            return None;
        };
        if hex.is_empty() {
            return None;
        }
        // Strict hex validation — the sole defense against
        // a manifest path-traversal attack. `is_ascii_hexdigit`
        // accepts `[0-9a-fA-F]` and nothing else, which means
        // dots, slashes, backslashes, and null bytes can't
        // leak into the final path.
        if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        Some(models_root.join("blobs").join(format!("{alg}-{hex}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Real manifest bytes copied from an `ollama pull llama3.2`
    /// run — same shape we need to parse in production. Trimmed
    /// to just the fields that matter (schemaVersion, mediaType,
    /// config, layers) so the test fixture stays readable.
    const LLAMA32_MANIFEST: &[u8] = br#"{
  "schemaVersion": 2,
  "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
  "config": {
    "digest": "sha256:cfc7749b96f63bd9c540e839eeb99b45f7fa7f3bd85f7e6f1a1fa6ff3c1e2d04",
    "mediaType": "application/vnd.docker.container.image.v1+json",
    "size": 485
  },
  "layers": [
    {
      "digest": "sha256:dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff",
      "mediaType": "application/vnd.ollama.image.model",
      "size": 2019377696
    },
    {
      "digest": "sha256:966de95ca8a62200913e3f8bfbf84c8494536f1b94b49166851e76644e966396",
      "mediaType": "application/vnd.ollama.image.template",
      "size": 1481
    },
    {
      "digest": "sha256:fcc5a6bec9daf9b561a68827b67ab6088e1dba9d1fa2a50d7bbcc8384e0a265d",
      "mediaType": "application/vnd.ollama.image.license",
      "size": 7712
    },
    {
      "digest": "sha256:a70ff7e570d97baaf4e62ac6e6ad9975e04caa6d900d3742d37698494479e0cd",
      "mediaType": "application/vnd.ollama.image.license",
      "size": 6038
    },
    {
      "digest": "sha256:56bb8bd477a519ffa7d20ec4c2350bd1d7f91c7fb9ed30a42e50b87f1e3b6d44",
      "mediaType": "application/vnd.ollama.image.params",
      "size": 96
    }
  ]
}"#;

    #[test]
    fn parse_real_llama32_manifest_round_trip() {
        let m = Manifest::parse(LLAMA32_MANIFEST).expect("fixture should parse");
        assert_eq!(m.schema_version, 2);
        assert_eq!(
            m.media_type,
            "application/vnd.docker.distribution.manifest.v2+json"
        );
        // Config layer present with the expected size.
        let config = m.config.as_ref().expect("manifest has a config layer");
        assert_eq!(config.size, 485);
        assert!(config.digest.starts_with("sha256:"));
        // Five layers: model + template + 2 licenses + params.
        assert_eq!(m.layers.len(), 5);
    }

    #[test]
    fn find_model_layer_returns_the_gguf() {
        let m = Manifest::parse(LLAMA32_MANIFEST).unwrap();
        let model = m.model_layer().expect("real manifest has a model layer");
        // Upstream real digest — locks the parser's round-trip
        // integrity against any future field rename.
        assert_eq!(
            model.digest,
            "sha256:dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff"
        );
        assert_eq!(model.media_type, MEDIA_TYPE_MODEL);
        // Llama3.2's Q4_0 is ~2 GB. Lock the order of magnitude so
        // a broken parser that zeros out sizes can't pass silently.
        assert_eq!(model.size, 2_019_377_696);
    }

    #[test]
    fn find_layer_misses_return_none() {
        let m = Manifest::parse(LLAMA32_MANIFEST).unwrap();
        // Projector layer isn't present on a text-only llama3.2.
        assert!(m.find_layer(MEDIA_TYPE_PROJECTOR).is_none());
        // Adapter layer ditto.
        assert!(m.find_layer(MEDIA_TYPE_ADAPTER).is_none());
        // Unknown media type → None (not a panic).
        assert!(m.find_layer("application/vnd.unknown.foo").is_none());
    }

    #[test]
    fn total_size_adds_config_and_all_layers() {
        let m = Manifest::parse(LLAMA32_MANIFEST).unwrap();
        // 485 (config) + 2019377696 (model) + 1481 (template)
        // + 7712 (license) + 6038 (license) + 96 (params)
        let expected = 485 + 2_019_377_696 + 1481 + 7712 + 6038 + 96;
        assert_eq!(m.total_size(), expected);
    }

    #[test]
    fn parse_rejects_malformed_json_with_parse_error() {
        let bad = br#"{"schemaVersion": 2, "layers": [not valid json"#;
        let result = Manifest::parse(bad);
        assert!(result.is_err());
    }

    #[test]
    fn parse_accepts_minimal_manifest_without_config_or_layers() {
        // Hand-edited manifest with only the schemaVersion — upstream
        // writes full manifests but the parser should be tolerant of
        // missing optional fields rather than rejecting them.
        let minimal = br#"{"schemaVersion": 2}"#;
        let m = Manifest::parse(minimal).expect("minimal manifest should parse");
        assert_eq!(m.schema_version, 2);
        assert!(m.config.is_none());
        assert!(m.layers.is_empty());
        assert_eq!(m.total_size(), 0);
    }

    #[test]
    fn load_missing_file_returns_not_found_error() {
        let missing = std::env::temp_dir().join(format!(
            "llm-runtime-nonexistent-manifest-{}.json",
            uuid::Uuid::new_v4()
        ));
        match Manifest::load(&missing) {
            Err(ManifestError::NotFound { path }) => {
                assert_eq!(path, missing);
            }
            other => panic!("expected NotFound, got {other:?}"),
        }
    }

    #[test]
    fn load_parses_real_manifest_from_disk() {
        let tmp = std::env::temp_dir().join(format!(
            "llm-runtime-manifest-roundtrip-{}.json",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(&tmp, LLAMA32_MANIFEST).expect("write fixture");
        let m = Manifest::load(&tmp).expect("load should succeed");
        assert_eq!(m.layers.len(), 5);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn blob_path_accepts_both_colon_and_dash_digests() {
        let root = Path::new("/home/user/.ollama/models");
        // Canonical format used inside manifest JSON.
        let a = Manifest::blob_path(root, "sha256:abc123").unwrap();
        assert!(a.ends_with("blobs/sha256-abc123") || a.ends_with("blobs\\sha256-abc123"));
        // On-disk format (where the colon was already replaced).
        let b = Manifest::blob_path(root, "sha256-abc123").unwrap();
        assert_eq!(
            a, b,
            "canonical and on-disk forms must resolve to the same path"
        );
    }

    #[test]
    fn blob_path_rejects_unknown_algorithm() {
        let root = Path::new("/tmp/models");
        assert!(Manifest::blob_path(root, "md5:abc").is_none());
        assert!(Manifest::blob_path(root, "sha512:abc").is_none());
        assert!(Manifest::blob_path(root, "").is_none());
        // Known algorithm but empty hex.
        assert!(Manifest::blob_path(root, "sha256:").is_none());
    }

    #[test]
    fn blob_path_rejects_path_traversal_attempts() {
        // Audit #4 regression lock: a malicious manifest with
        // crafted non-hex characters in the digest suffix must
        // NOT resolve to a file outside the blobs/ directory.
        // Every one of these previously flowed through the
        // unchecked `format!("{alg}-{hex}")` → `blobs/sha256-<whatever>`
        // concat and allowed path escape via dots/slashes.
        let root = Path::new("/tmp/models");
        let attacks = [
            "sha256:../../../etc/passwd",
            "sha256:..\\..\\..\\windows\\system32",
            "sha256:/absolute/path",
            "sha256:foo/bar",
            "sha256:foo\0null",
            "sha256:space in name",
            "sha256-../escape",
            "sha256:abc.def",
            // Dot-only suffix — valid hex is 0-9 a-f A-F, nothing else.
            "sha256:.",
            "sha256:..",
        ];
        for attack in attacks {
            assert!(
                Manifest::blob_path(root, attack).is_none(),
                "path-traversal attack via {attack:?} was NOT rejected \
                 — audit finding #4 has regressed"
            );
        }
    }

    #[test]
    fn blob_path_accepts_all_real_sha256_shapes() {
        // Counter-test to the traversal rejection: real upstream
        // digests (lowercase 64-char hex, uppercase, and mixed
        // case) MUST still resolve. A future editor tightening
        // the validation further must not break legitimate
        // manifests.
        let root = Path::new("/tmp/models");
        let ok = [
            "sha256:1a2b3c4d5e6f7890abcdef1234567890abcdef1234567890abcdef1234567890",
            "sha256-1a2b3c4d5e6f7890abcdef1234567890abcdef1234567890abcdef1234567890",
            // Uppercase and mixed case are both allowed —
            // upstream sometimes writes uppercase.
            "sha256:1A2B3C4D5E6F7890ABCDEF1234567890ABCDEF1234567890ABCDEF1234567890",
            "sha256:AaBbCcDdEeFf0123456789",
            // Short hex is also OK — we don't enforce the
            // exact 64-char length because the validation
            // is about character class, not length.
            "sha256:deadbeef",
        ];
        for digest in ok {
            assert!(
                Manifest::blob_path(root, digest).is_some(),
                "legitimate digest {digest:?} was rejected by the \
                 hex-validation defense"
            );
        }
    }

    #[test]
    fn total_size_clamps_negative_layer_sizes() {
        // Audit #4 second half: a manifest carrying `"size": -1`
        // (crafted or corrupted) must NOT underflow the total
        // size calculation. `max(0)` on each layer + saturating
        // addition on the sum means the worst a malicious
        // manifest can do is report "0 bytes" for its own
        // layers — never a massive underflow that confuses
        // disk-usage accounting.
        let bytes = br#"{
            "schemaVersion": 2,
            "layers": [
                { "digest": "sha256:a", "mediaType": "application/vnd.ollama.image.model", "size": -999 },
                { "digest": "sha256:b", "mediaType": "application/vnd.ollama.image.template", "size": 100 }
            ]
        }"#;
        let m = Manifest::parse(bytes).expect("parse ok even with negative size");
        // Negative layer contributes 0; positive layer contributes 100.
        assert_eq!(m.total_size(), 100);
    }

    /// Drift-lock: the `MEDIA_TYPE_*` constants must exactly match
    /// the strings Ollama's Go source emits. If upstream ever
    /// renames a type, we want the test to break so someone
    /// explicitly copies the new name over rather than silently
    /// producing manifests that upstream rejects.
    #[test]
    fn media_type_constants_match_upstream_strings() {
        // Sourced from `server/create.go` in the upstream repo.
        assert_eq!(MEDIA_TYPE_MODEL, "application/vnd.ollama.image.model");
        assert_eq!(MEDIA_TYPE_TEMPLATE, "application/vnd.ollama.image.template");
        assert_eq!(MEDIA_TYPE_SYSTEM, "application/vnd.ollama.image.system");
        assert_eq!(MEDIA_TYPE_PARAMS, "application/vnd.ollama.image.params");
        assert_eq!(MEDIA_TYPE_LICENSE, "application/vnd.ollama.image.license");
        assert_eq!(MEDIA_TYPE_ADAPTER, "application/vnd.ollama.image.adapter");
        assert_eq!(
            MEDIA_TYPE_PROJECTOR,
            "application/vnd.ollama.image.projector"
        );
        assert_eq!(MEDIA_TYPE_MESSAGES, "application/vnd.ollama.image.messages");
        assert_eq!(
            MEDIA_TYPE_TOKENIZER,
            "application/vnd.ollama.image.tokenizer"
        );
    }
}

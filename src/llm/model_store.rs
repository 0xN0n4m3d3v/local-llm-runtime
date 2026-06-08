//! Local model store — port of
//! `server/internal/internal/names/name.go` (name parser) +
//! `server/internal/client/ollama/registry.go` (local-cache resolver)
//! into pure Rust with zero C deps.
//!
//! This is phase 2 of making the runtime a native Ollama client. Given a
//! user-visible model name like `llama3.2` or `qwen2.5-coder:7b`,
//! we need to:
//!
//!   1. Parse the name into its four parts (host / namespace /
//!      model / tag) — Ollama's upstream `Name` type.
//!   2. Fill in defaults for missing parts (`registry.ollama.ai`,
//!      `library`, `latest`) so a bare `llama3.2` becomes
//!      `registry.ollama.ai/library/llama3.2:latest`.
//!   3. Map the fully-qualified name to a file path under
//!      `<models_root>/manifests/<host>/<namespace>/<model>/<tag>`.
//!   4. Load the resulting manifest file via [`super::manifest::Manifest::load`].
//!
//! The on-disk layout matches what `ollama pull llama3.2` writes,
//! so an existing Ollama installation Just Works — the runtime reads the
//! same blobs the CLI already downloaded.
//!
//! # Models root resolution
//!
//! Upstream respects `OLLAMA_MODELS` env var → `~/.ollama/models`
//! → platform default. We follow the same order so users who
//! moved their models to an external SSD (`OLLAMA_MODELS=/mnt/llm`)
//! keep working without reconfiguring the runtime.

use super::manifest::{Manifest, ManifestError};
use std::path::{Path, PathBuf};

/// Default host segment when a model name doesn't include one.
/// Matches upstream's `defaultHost` constant.
pub const DEFAULT_HOST: &str = "registry.ollama.ai";

/// Default namespace segment. Matches upstream's `defaultNamespace`.
/// Every official model lives under `library/`, e.g. `library/llama3.2`.
pub const DEFAULT_NAMESPACE: &str = "library";

/// Default tag when one isn't specified. Matches upstream's
/// `defaultTag` — `ollama pull llama3.2` resolves the same way.
pub const DEFAULT_TAG: &str = "latest";

/// Max length of the model + tag + namespace + host segments,
/// matching upstream's `MaxNameLength = 350+1+80+1+80+1+80 = 513`.
/// Hard cap to stop pathologically long names from turning into
/// arbitrary filesystem paths.
pub const MAX_NAME_LENGTH: usize = 350 + 1 + 80 + 1 + 80 + 1 + 80;

const MAX_PART_LENGTH: usize = 80;
const MAX_HOST_LENGTH: usize = 350;

/// A parsed model name — mirror of upstream's `Name` struct.
///
/// Each segment is kept separately instead of a single string so
/// filesystem path construction + equality checks don't have to
/// re-parse. An empty segment means "not specified in the input";
/// [`Name::fill_defaults`] substitutes the upstream defaults.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Name {
    pub host: String,
    pub namespace: String,
    pub model: String,
    pub tag: String,
}

impl Name {
    /// Parse a user-visible model name. Returns a `Name` even on
    /// partial inputs — use [`Name::is_valid`] afterward to check
    /// whether the parts make sense. Empty input or a name longer
    /// than `MAX_NAME_LENGTH` returns an empty Name that
    /// `is_valid()` will reject.
    ///
    /// The format grammar (from upstream's docstring):
    ///
    /// ```text
    /// { host } "/" { namespace } "/" { model } ":" { tag }
    /// { host } "/" { namespace } "/" { model }
    /// { namespace } "/" { model } ":" { tag }
    /// { namespace } "/" { model }
    /// { model } ":" { tag }
    /// { model }
    /// ```
    ///
    /// Ported from upstream's `Parse` function, which works
    /// backwards from the end of the string cutting on `/` and
    /// `:` separators.
    pub fn parse(s: &str) -> Self {
        if s.is_empty() || s.len() > MAX_NAME_LENGTH {
            return Name::empty();
        }

        let mut n = Name::empty();
        let mut remaining = s;

        // Pass 1: look for the trailing `:tag` segment.
        if let Some(idx) = remaining.rfind(':') {
            // The colon might be inside the host segment (e.g.
            // "my.registry:8080/library/model"). Colon is only
            // valid as a tag separator when it comes after a `/`
            // OR when there's no `/` at all. If the last `/`
            // appears after the last `:`, the colon belongs to
            // the host.
            let colon_is_tag_sep = match remaining.rfind('/') {
                Some(slash_idx) => idx > slash_idx,
                None => true,
            };
            if colon_is_tag_sep {
                n.tag = remaining[idx + 1..].to_string();
                remaining = &remaining[..idx];
            }
        }

        // Pass 2: the trailing segment is the model name. Any
        // slashes before it split host/namespace.
        if let Some(last_slash) = remaining.rfind('/') {
            n.model = remaining[last_slash + 1..].to_string();
            let before = &remaining[..last_slash];
            if let Some(first_slash) = before.find('/') {
                // host / namespace / model : tag
                n.host = before[..first_slash].to_string();
                n.namespace = before[first_slash + 1..].to_string();
            } else {
                // namespace / model : tag
                n.namespace = before.to_string();
            }
        } else {
            // Bare model (or model:tag).
            n.model = remaining.to_string();
        }

        n
    }

    /// An empty Name — all segments blank. `is_valid()` returns
    /// false on this value. Useful as a fallback for malformed
    /// input without introducing a separate Option layer.
    pub fn empty() -> Self {
        Name {
            host: String::new(),
            namespace: String::new(),
            model: String::new(),
            tag: String::new(),
        }
    }

    /// Return a copy with `host`, `namespace`, and `tag`
    /// populated from the defaults where this name had empty
    /// strings. `model` is never touched — a nameless model is
    /// invalid and stays invalid after filling.
    pub fn fill_defaults(&self) -> Self {
        Name {
            host: if self.host.is_empty() {
                DEFAULT_HOST.to_string()
            } else {
                self.host.clone()
            },
            namespace: if self.namespace.is_empty() {
                DEFAULT_NAMESPACE.to_string()
            } else {
                self.namespace.clone()
            },
            model: self.model.clone(),
            tag: if self.tag.is_empty() {
                DEFAULT_TAG.to_string()
            } else {
                self.tag.clone()
            },
        }
    }

    /// True if every populated segment passes upstream's
    /// per-part character rules AND the model segment is
    /// populated (model is the one required part).
    pub fn is_valid(&self) -> bool {
        if !self.host.is_empty() && !is_valid_part(PartKind::Host, &self.host) {
            return false;
        }
        if !self.namespace.is_empty() && !is_valid_part(PartKind::Namespace, &self.namespace) {
            return false;
        }
        if !self.tag.is_empty() && !is_valid_part(PartKind::Tag, &self.tag) {
            return false;
        }
        !self.model.is_empty() && is_valid_part(PartKind::Model, &self.model)
    }

    /// True when every segment is non-empty AND the name is
    /// valid. Required for filesystem resolution — a partially
    /// filled name would produce a garbage path.
    pub fn is_fully_qualified(&self) -> bool {
        self.is_valid()
            && !self.host.is_empty()
            && !self.namespace.is_empty()
            && !self.model.is_empty()
            && !self.tag.is_empty()
    }

    /// Render the name as `<host>/<namespace>/<model>:<tag>`,
    /// omitting empty segments. Matches upstream's `String()` method
    /// for compat with any existing log / event that might
    /// reference a Name.
    pub fn to_display_string(&self) -> String {
        let mut out = String::new();
        if !self.host.is_empty() {
            out.push_str(&self.host);
            out.push('/');
        }
        if !self.namespace.is_empty() {
            out.push_str(&self.namespace);
            out.push('/');
        }
        out.push_str(&self.model);
        if !self.tag.is_empty() {
            out.push(':');
            out.push_str(&self.tag);
        }
        out
    }
}

#[derive(Copy, Clone)]
enum PartKind {
    Host,
    Namespace,
    Model,
    Tag,
}

/// Validate a single segment against upstream's character rules.
/// Ported from `isValidPart` in `name.go` — the allowed character
/// sets differ per segment (namespace can't contain `.`, only
/// host can contain `:`, etc.).
fn is_valid_part(kind: PartKind, s: &str) -> bool {
    let maxlen = match kind {
        PartKind::Host => MAX_HOST_LENGTH,
        _ => MAX_PART_LENGTH,
    };
    if s.is_empty() || s.len() > maxlen {
        return false;
    }
    for (i, b) in s.bytes().enumerate() {
        if i == 0 {
            if !is_alnum_or_underscore(b) {
                return false;
            }
            continue;
        }
        match b {
            b'_' | b'-' => {}
            b'.' => {
                // Upstream forbids `.` inside the namespace
                // segment.
                if matches!(kind, PartKind::Namespace) {
                    return false;
                }
            }
            b':' => {
                // Colon is only valid inside the host segment
                // (port numbers).
                if !matches!(kind, PartKind::Host) {
                    return false;
                }
            }
            c => {
                if !is_alnum_or_underscore(c) {
                    return false;
                }
            }
        }
    }
    true
}

fn is_alnum_or_underscore(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Local model store rooted at a `<models_root>` directory.
/// Mirrors upstream's `ResolveLocal` entry point from
/// `server/internal/client/ollama/registry.go`.
#[derive(Debug, Clone)]
pub struct ModelStore {
    root: PathBuf,
}

impl ModelStore {
    /// Construct a store at an explicit root. Used by tests and
    /// by callers that know the exact directory (e.g. a unit test
    /// pointing at a fixture tree).
    pub fn new(root: impl Into<PathBuf>) -> Self {
        ModelStore { root: root.into() }
    }

    /// Build the default store from the environment, following
    /// upstream's resolution order:
    ///
    ///   1. `OLLAMA_MODELS` env var (absolute path), or
    ///   2. `$HOME/.ollama/models` (platform home dir).
    ///
    /// Returns `None` only when neither is resolvable — which
    /// means we can't call `dirs::home_dir()` AND the env var
    /// is unset. That's the case on a minimal Docker container
    /// with no `HOME`. Callers should fall back to a config-
    /// supplied path or surface the error.
    pub fn default_from_env() -> Option<Self> {
        if let Ok(explicit) = std::env::var("OLLAMA_MODELS") {
            // `trim().is_empty()` — a var set to `" "` or `"\n"`
            // would otherwise construct a bogus store rooted at a
            // whitespace path and every downstream `manifests/` /
            // `blobs/` lookup would fail with a confusing "path
            // not found" instead of falling back to `$HOME/.ollama/models`.
            let explicit = explicit.trim();
            if !explicit.is_empty() {
                return Some(ModelStore::new(PathBuf::from(explicit)));
            }
        }
        let home = dirs::home_dir()?;
        Some(ModelStore::new(home.join(".ollama").join("models")))
    }

    /// The root directory this store reads from.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The manifests subdirectory
    /// (`<root>/manifests`). Every model name maps to a file
    /// under this path.
    pub fn manifests_dir(&self) -> PathBuf {
        self.root.join("manifests")
    }

    /// The blobs subdirectory (`<root>/blobs`). Individual
    /// content-addressable files live here as
    /// `sha256-<hex>`.
    pub fn blobs_dir(&self) -> PathBuf {
        self.root.join("blobs")
    }

    /// Resolve a user-visible model name to its manifest file
    /// path on disk. Fills defaults (`registry.ollama.ai`,
    /// `library`, `latest`) and validates the result before
    /// touching the filesystem.
    ///
    /// Returns an error on invalid names BEFORE any io —
    /// catches typos early and avoids the filesystem walking a
    /// garbage path that happens to also not exist.
    pub fn manifest_path(&self, name: &str) -> Result<PathBuf, ModelStoreError> {
        let parsed = Name::parse(name).fill_defaults();
        if !parsed.is_fully_qualified() {
            return Err(ModelStoreError::InvalidName {
                raw: name.to_string(),
            });
        }
        let path = self
            .manifests_dir()
            .join(&parsed.host)
            .join(&parsed.namespace)
            .join(&parsed.model)
            .join(&parsed.tag);
        Ok(path)
    }

    /// Load the manifest for a model name. Combines
    /// [`Self::manifest_path`] with [`Manifest::load`] so the
    /// caller gets one error type back — either the name was
    /// bad, or the file couldn't be read, or the JSON was
    /// broken.
    pub fn load_manifest(&self, name: &str) -> Result<Manifest, ModelStoreError> {
        let path = self.manifest_path(name)?;
        Manifest::load(&path).map_err(|e| match e {
            ManifestError::NotFound { path } => ModelStoreError::ManifestNotFound {
                name: name.to_string(),
                path,
            },
            ManifestError::Io { path, source } => ModelStoreError::Io {
                name: name.to_string(),
                path,
                source,
            },
            ManifestError::Parse { path, source } => ModelStoreError::Parse {
                name: name.to_string(),
                path,
                source,
            },
        })
    }

    /// Resolve a digest from inside a loaded manifest to the
    /// blob file path under `<root>/blobs/sha256-<hex>`. Thin
    /// convenience wrapper over [`Manifest::blob_path`] that
    /// carries the store's root so callers don't have to pass
    /// it twice.
    pub fn blob_path(&self, digest: &str) -> Option<PathBuf> {
        Manifest::blob_path(&self.root, digest)
    }
}

/// Errors returned by [`ModelStore::manifest_path`] and
/// [`ModelStore::load_manifest`].
#[derive(Debug)]
pub enum ModelStoreError {
    InvalidName {
        raw: String,
    },
    ManifestNotFound {
        name: String,
        path: PathBuf,
    },
    Io {
        name: String,
        path: PathBuf,
        source: std::io::Error,
    },
    Parse {
        name: String,
        path: PathBuf,
        source: serde_json::Error,
    },
}

impl std::fmt::Display for ModelStoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidName { raw } => {
                write!(f, "invalid ollama model name: {raw:?}")
            }
            Self::ManifestNotFound { name, path } => {
                write!(
                    f,
                    "model {name:?} not found in local cache (expected manifest at {})",
                    path.display()
                )
            }
            Self::Io { name, path, source } => {
                write!(
                    f,
                    "io error reading model {name:?} manifest at {}: {source}",
                    path.display()
                )
            }
            Self::Parse { name, path, source } => {
                write!(
                    f,
                    "failed to parse model {name:?} manifest at {}: {source}",
                    path.display()
                )
            }
        }
    }
}

impl std::error::Error for ModelStoreError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidName { .. } | Self::ManifestNotFound { .. } => None,
            Self::Io { source, .. } => Some(source),
            Self::Parse { source, .. } => Some(source),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Serialise every test in this module that mutates the
    /// process-wide `OLLAMA_MODELS` env var. Cargo runs tests
    /// in parallel by default, so without this lock two mutators
    /// race — the first sets `/custom/models/path`, the second
    /// immediately overwrites with `"\n"`, and the first test's
    /// readback asserts against a blank root it didn't write.
    /// The flakiness surfaces only on busy CPUs; on developer
    /// machines with `--test-threads=1` the tests pass cleanly.
    fn ollama_models_env_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
        LOCK.get_or_init(|| std::sync::Mutex::new(()))
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    // ─── Name parser ───

    #[test]
    fn parse_bare_model() {
        let n = Name::parse("llama3.2");
        assert_eq!(n.host, "");
        assert_eq!(n.namespace, "");
        assert_eq!(n.model, "llama3.2");
        assert_eq!(n.tag, "");
        assert!(n.is_valid());
        assert!(!n.is_fully_qualified());
    }

    #[test]
    fn parse_model_with_tag() {
        let n = Name::parse("llama3.2:latest");
        assert_eq!(n.model, "llama3.2");
        assert_eq!(n.tag, "latest");
    }

    #[test]
    fn parse_namespace_model_tag() {
        let n = Name::parse("library/llama3.2:latest");
        assert_eq!(n.host, "");
        assert_eq!(n.namespace, "library");
        assert_eq!(n.model, "llama3.2");
        assert_eq!(n.tag, "latest");
    }

    #[test]
    fn parse_full_name() {
        let n = Name::parse("registry.ollama.ai/library/llama3.2:latest");
        assert_eq!(n.host, "registry.ollama.ai");
        assert_eq!(n.namespace, "library");
        assert_eq!(n.model, "llama3.2");
        assert_eq!(n.tag, "latest");
        assert!(n.is_fully_qualified());
    }

    #[test]
    fn parse_qwen_with_colon_tag() {
        // Real-world tag shape: `qwen2.5-coder:7b`
        let n = Name::parse("qwen2.5-coder:7b");
        assert_eq!(n.model, "qwen2.5-coder");
        assert_eq!(n.tag, "7b");
    }

    #[test]
    fn parse_host_with_port_does_not_steal_tag() {
        // A registry running on a non-standard port has a colon
        // INSIDE the host segment (`my.registry:8080`). That
        // colon must NOT be interpreted as a tag separator
        // because a slash comes after it in the full name.
        let n = Name::parse("my.registry:8080/library/llama3.2:latest");
        assert_eq!(n.host, "my.registry:8080");
        assert_eq!(n.namespace, "library");
        assert_eq!(n.model, "llama3.2");
        assert_eq!(n.tag, "latest");
    }

    #[test]
    fn parse_empty_string_is_invalid() {
        let n = Name::parse("");
        assert_eq!(n.model, "");
        assert!(!n.is_valid());
    }

    #[test]
    fn parse_too_long_is_empty() {
        let oversized = "a".repeat(MAX_NAME_LENGTH + 1);
        let n = Name::parse(&oversized);
        assert_eq!(n.model, "");
        assert!(!n.is_valid());
    }

    #[test]
    fn fill_defaults_on_bare_model() {
        let n = Name::parse("llama3.2").fill_defaults();
        assert_eq!(n.host, DEFAULT_HOST);
        assert_eq!(n.namespace, DEFAULT_NAMESPACE);
        assert_eq!(n.model, "llama3.2");
        assert_eq!(n.tag, DEFAULT_TAG);
        assert!(n.is_fully_qualified());
    }

    #[test]
    fn fill_defaults_preserves_explicit_parts() {
        let n = Name::parse("custom.registry/myorg/foo:v1").fill_defaults();
        assert_eq!(n.host, "custom.registry");
        assert_eq!(n.namespace, "myorg");
        assert_eq!(n.model, "foo");
        assert_eq!(n.tag, "v1");
    }

    #[test]
    fn display_string_round_trips_fully_qualified_name() {
        let input = "registry.ollama.ai/library/llama3.2:latest";
        let rendered = Name::parse(input).to_display_string();
        assert_eq!(rendered, input);
    }

    #[test]
    fn display_string_omits_empty_segments() {
        assert_eq!(Name::parse("llama3.2").to_display_string(), "llama3.2");
        assert_eq!(
            Name::parse("llama3.2:latest").to_display_string(),
            "llama3.2:latest"
        );
    }

    #[test]
    fn is_valid_rejects_leading_dash() {
        // First char must be alnum or underscore.
        let n = Name::parse("-llama");
        assert!(!n.is_valid());
    }

    #[test]
    fn is_valid_rejects_dot_in_namespace() {
        // Namespace segment can't contain `.` (upstream rule).
        // Build the Name directly since `parse` might assign
        // the dot somewhere else depending on structure.
        let n = Name {
            host: "".into(),
            namespace: "my.ns".into(),
            model: "foo".into(),
            tag: "".into(),
        };
        assert!(!n.is_valid());
    }

    #[test]
    fn is_valid_allows_dot_in_model() {
        let n = Name {
            host: "".into(),
            namespace: "library".into(),
            model: "llama3.2".into(),
            tag: "latest".into(),
        };
        assert!(n.is_valid());
    }

    // ─── ModelStore path resolution ───

    #[test]
    fn manifest_path_builds_full_segment_layout() {
        let store = ModelStore::new("/tmp/models");
        let path = store.manifest_path("llama3.2").expect("should resolve");
        // Expect: /tmp/models/manifests/registry.ollama.ai/library/llama3.2/latest
        assert!(path.ends_with(
            PathBuf::from("manifests")
                .join("registry.ollama.ai")
                .join("library")
                .join("llama3.2")
                .join("latest")
        ));
    }

    #[test]
    fn manifest_path_respects_explicit_host_and_tag() {
        let store = ModelStore::new("/tmp/models");
        let path = store
            .manifest_path("custom.registry/myorg/foo:v1")
            .expect("should resolve");
        assert!(path.ends_with(
            PathBuf::from("manifests")
                .join("custom.registry")
                .join("myorg")
                .join("foo")
                .join("v1")
        ));
    }

    #[test]
    fn manifest_path_rejects_empty_name() {
        let store = ModelStore::new("/tmp/models");
        match store.manifest_path("") {
            Err(ModelStoreError::InvalidName { raw }) => assert_eq!(raw, ""),
            other => panic!("expected InvalidName, got {other:?}"),
        }
    }

    #[test]
    fn manifest_path_rejects_leading_dash() {
        let store = ModelStore::new("/tmp/models");
        assert!(matches!(
            store.manifest_path("-badname"),
            Err(ModelStoreError::InvalidName { .. })
        ));
    }

    #[test]
    fn load_manifest_returns_manifest_not_found_for_missing() {
        let tmp = std::env::temp_dir().join(format!(
            "llm-runtime-modelstore-miss-{}",
            uuid::Uuid::new_v4()
        ));
        let store = ModelStore::new(&tmp);
        match store.load_manifest("llama3.2") {
            Err(ModelStoreError::ManifestNotFound { name, .. }) => {
                assert_eq!(name, "llama3.2");
            }
            other => panic!("expected ManifestNotFound, got {other:?}"),
        }
    }

    #[test]
    fn load_manifest_reads_a_real_manifest_from_disk() {
        // Build a realistic Ollama layout under a temp directory
        // and resolve + load a llama3.2 manifest end-to-end.
        let tmp = std::env::temp_dir().join(format!(
            "llm-runtime-modelstore-hit-{}",
            uuid::Uuid::new_v4()
        ));
        let manifest_path = tmp
            .join("manifests")
            .join("registry.ollama.ai")
            .join("library")
            .join("llama3.2")
            .join("latest");
        std::fs::create_dir_all(manifest_path.parent().unwrap()).unwrap();
        std::fs::write(
            &manifest_path,
            br#"{"schemaVersion":2,"layers":[{"digest":"sha256:aaa","mediaType":"application/vnd.ollama.image.model","size":100}]}"#,
        )
        .unwrap();

        let store = ModelStore::new(&tmp);
        let m = store.load_manifest("llama3.2").expect("should load");
        assert_eq!(m.schema_version, 2);
        assert_eq!(m.layers.len(), 1);
        assert_eq!(m.layers[0].size, 100);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn blob_path_uses_store_root() {
        let store = ModelStore::new("/tmp/models");
        let path = store.blob_path("sha256:abc123").unwrap();
        assert!(path.ends_with(PathBuf::from("blobs").join("sha256-abc123")));
    }

    #[test]
    fn default_from_env_respects_ollama_models_var() {
        // Serialise with `ollama_models_env_lock` so
        // `default_from_env_rejects_whitespace_only_ollama_models_var`
        // doesn't race us and overwrite `OLLAMA_MODELS` between
        // our `set_var` and the readback below.
        let _guard = ollama_models_env_lock();
        let original = std::env::var("OLLAMA_MODELS").ok();
        // SAFETY: env var mutation during tests is inherently
        // thread-unsafe on POSIX but we accept the risk for a
        // narrow test here.
        unsafe {
            std::env::set_var("OLLAMA_MODELS", "/custom/models/path");
        }
        let store = ModelStore::default_from_env().expect("env var should produce a store");
        assert_eq!(store.root(), Path::new("/custom/models/path"));

        // Restore original value.
        unsafe {
            match original {
                Some(v) => std::env::set_var("OLLAMA_MODELS", v),
                None => std::env::remove_var("OLLAMA_MODELS"),
            }
        }
    }

    #[test]
    fn default_from_env_rejects_whitespace_only_ollama_models_var() {
        // A var set to `"\n"` or `"   "` — e.g. from a mis-copied
        // `.env` file or a shell export that lost its value —
        // must fall through to `$HOME/.ollama/models` rather than
        // constructing a bogus store rooted at the whitespace.
        // Without this guard every downstream manifests/blobs
        // lookup fails with "path not found" and the operator
        // has no signal about why.
        //
        // Serialise via `ollama_models_env_lock` so we don't race
        // `default_from_env_respects_ollama_models_var` on
        // `OLLAMA_MODELS`.
        let _guard = ollama_models_env_lock();
        let original = std::env::var("OLLAMA_MODELS").ok();
        for blank in [" ", "\n", "  \t  ", "\r\n"] {
            unsafe {
                std::env::set_var("OLLAMA_MODELS", blank);
            }
            let store = ModelStore::default_from_env();
            // Either falls back to $HOME/.ollama/models (on a host
            // with HOME set) or returns None (minimal containers).
            // Either way, the store's root MUST NOT be the
            // whitespace string itself.
            if let Some(s) = store {
                assert_ne!(
                    s.root(),
                    Path::new(blank),
                    "whitespace OLLAMA_MODELS={blank:?} must not produce bogus store root"
                );
            }
        }
        unsafe {
            match original {
                Some(v) => std::env::set_var("OLLAMA_MODELS", v),
                None => std::env::remove_var("OLLAMA_MODELS"),
            }
        }
    }

    // ─── Drift-lock: defaults must match upstream ───

    #[test]
    fn default_constants_match_upstream() {
        // Sourced from upstream's `defaultHost` / `defaultNamespace` /
        // `defaultTag` constants. Locking these prevents a future
        // typo rebasing against the wrong registry.
        assert_eq!(DEFAULT_HOST, "registry.ollama.ai");
        assert_eq!(DEFAULT_NAMESPACE, "library");
        assert_eq!(DEFAULT_TAG, "latest");
        // MaxNameLength = 350 + 1 + 80 + 1 + 80 + 1 + 80 = 593
        assert_eq!(MAX_NAME_LENGTH, 593);
    }
}

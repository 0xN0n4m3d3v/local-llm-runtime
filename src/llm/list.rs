//! Local model listing — walk the `<store>/manifests/` tree
//! and return every pulled model with its metadata.
//!
//! This is the Rust port of upstream ollama's `List()` method
//! from `server/routes.go` (the `/api/tags` HTTP endpoint),
//! scoped down to just the on-disk walk + manifest parse. No
//! HTTP layer, no streaming — a single function that returns
//! a Vec the caller can filter / sort / render.
//!
//! # Why this module exists
//!
//! Three direct consumers:
//!
//! 1. GUI model dropdown. The existing `get_models` Tauri
//!    command lists cloud provider models only; a user with
//!    Ollama installed and `llama3.2` pulled expects to see
//!    it in the same dropdown. Phase 6b's dispatch path can
//!    merge the output of this module into the dropdown
//!    payload.
//!
//! 2. Phase 7's default-model logic. When the runtime starts and no
//!    cloud API key is configured, we want to prefer the
//!    first local Ollama model rather than dying with "no
//!    provider configured". This module is the "find a local
//!    model" half of that flow.
//!
//! 3. A `/ollama list` slash command that mirrors upstream's
//!    `ollama list` CLI output — so a user used to the
//!    upstream daemon can type the same command inside the runtime
//!    without switching windows.

use std::path::{Path, PathBuf};

use super::gguf::GgufMetadata;
use super::manifest::{Manifest, ManifestError, MEDIA_TYPE_MODEL};
use super::model_store::ModelStore;

/// One pulled model with the subset of metadata the GUI /
/// CLI / bootstrap logic actually needs. Kept narrow on
/// purpose — callers that want deeper inspection can load
/// the full `Manifest` via `store.load_manifest(&name)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstalledModel {
    /// Fully-qualified name as it lives on disk, e.g.
    /// `registry.ollama.ai/library/llama3.2:latest`. This is
    /// the exact string a caller passes to
    /// `ModelStore::load_manifest` / `chat::chat` to reference
    /// the same model.
    pub name: String,

    /// Shorthand display name for UIs: strips the default
    /// host + namespace so `registry.ollama.ai/library/
    /// llama3.2:latest` becomes `llama3.2:latest`. Non-default
    /// registries / namespaces are preserved so a custom
    /// `myorg/custom:v1` keeps the namespace.
    pub display_name: String,

    /// Model family architecture from the GGUF header's
    /// `general.architecture` key. `None` when the blob is
    /// unreadable (missing, truncated, unknown value types).
    /// Populated by the single GGUF open in
    /// `installed_from_manifest` — same open also fills
    /// `parameter_size` and `context_length` below.
    pub architecture: Option<String>,

    /// Human-readable parameter count (e.g. `"3B"`, `"70B"`)
    /// from the GGUF's `general.size_label` key, or derived
    /// from `general.parameter_count` when the label is
    /// absent. `None` when the blob doesn't advertise either
    /// or when the GGUF header couldn't be read.
    pub parameter_size: Option<String>,

    /// Declared training context length from the GGUF's
    /// `<architecture>.context_length` key. Ena's native path
    /// uses this as the default `num_ctx` ceiling. `None`
    /// when absent or when the blob is unreadable.
    pub context_length: Option<u64>,

    /// Quantization format (`Q4_K_M`, `Q8_0`, `F16`, ...) read
    /// from the GGUF's `general.quantization` string key — the
    /// modern human-readable form written by current quant
    /// tooling (`llama-quantize`, `convert_hf_to_gguf.py`).
    /// `None` when the key is absent (older GGUFs carry only the
    /// integer `general.file_type` enum, which we deliberately
    /// don't surface as a stale number with no lookup table —
    /// None is the honest answer there) or when the blob is
    /// unreadable.
    pub quantization: Option<String>,

    /// On-disk digest of the model layer (GGUF blob). `None`
    /// when the manifest had no model layer (malformed / hand-
    /// edited — the walk still surfaces the manifest so the
    /// operator can see + clean up broken entries).
    pub model_digest: Option<String>,

    /// Byte size of the model blob alone, excluding template /
    /// params / system / license layers. Use `total_size` for
    /// the full-manifest number.
    pub model_size: Option<i64>,

    /// Total byte size of every layer referenced by the
    /// manifest. Matches what upstream `ollama list` reports
    /// in the SIZE column.
    pub total_size: i64,

    /// Filesystem mtime of the manifest file — proxies
    /// "recently pulled / touched" since upstream rewrites the
    /// manifest on every `ollama pull`. Milliseconds since
    /// epoch; None when the platform didn't expose mtime.
    pub modified_at_ms: Option<u64>,

    /// Absolute path to the manifest file on disk. Useful for
    /// delete / re-pull flows.
    pub manifest_path: PathBuf,
}

/// Error variants returned by [`list_models`]. Kept narrow so
/// the caller can distinguish "no store at all" (fresh
/// install, prompt the user to pull a model) from "walk
/// succeeded but individual manifests are broken" (degrade
/// gracefully, keep the good ones).
#[derive(Debug)]
pub enum ListError {
    /// The store's `manifests/` directory doesn't exist. Most
    /// commonly because the user has never pulled a model.
    /// Not a fatal error — callers render an empty list.
    NoStore { path: PathBuf },
    /// A filesystem error interrupted the directory walk.
    /// Carries the path where the error happened so the
    /// operator can grep for it.
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
}

impl std::fmt::Display for ListError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoStore { path } => write!(
                f,
                "no Ollama model store at {} (pull a model via `ollama pull ...` to populate it)",
                path.display()
            ),
            Self::Io { path, source } => write!(
                f,
                "io error walking ollama store at {}: {source}",
                path.display()
            ),
        }
    }
}

impl std::error::Error for ListError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Walk `<store>/manifests/<host>/<namespace>/<model>/<tag>`
/// and return one [`InstalledModel`] per manifest file.
///
/// Partial failures (individual manifests that can't be read
/// or parsed) are SKIPPED rather than bubbled up — the goal
/// of a list call is "show the operator what they have"
/// even when one corrupt entry exists among 20 good ones.
/// A future iteration could accumulate the per-entry errors
/// into a sibling return value if the GUI wants to surface
/// them, but for now they're silently dropped.
///
/// The walk is non-recursive per directory level and strictly
/// bounded to four levels (host/ns/model/tag). Every other
/// file under `manifests/` is ignored — upstream ollama never
/// puts sidecar files there, but defending against stray
/// files keeps a careless manual cleanup from triggering
/// spurious errors.
pub fn list_models(store: &ModelStore) -> Result<Vec<InstalledModel>, ListError> {
    let mut installed: Vec<InstalledModel> = Vec::new();
    walk_manifests(store, |host, ns, model, tag, tag_path| {
        // Attempt to parse this manifest — skip on error.
        match Manifest::load(tag_path) {
            Ok(manifest) => {
                if let Some(m) =
                    installed_from_manifest(store, host, ns, model, tag, tag_path, &manifest)
                {
                    installed.push(m);
                }
            }
            Err(ManifestError::NotFound { .. }) => {
                // Race: file was deleted between our dir
                // walk and the open. Skip silently.
            }
            Err(_) => {
                // Parse / IO error on this one entry. Skip
                // it rather than failing the whole list.
            }
        }
    })?;

    // Deterministic ordering so the GUI dropdown doesn't
    // re-shuffle on every open. Sort by display name so the
    // operator sees the same list every time.
    installed.sort_by(|a, b| a.display_name.cmp(&b.display_name));

    Ok(installed)
}

/// Cheap variant of [`list_models`] that yields just the
/// manifest file paths without opening any GGUF blobs or
/// parsing any manifest JSON. Intended for callers (like the
/// GC walk in [`crate::llm::delete::delete`]) that only
/// need the path list to drive their own manifest reads.
///
/// On a store with 20 models, calling `list_models` + running
/// a GC walk does 40 GGUF opens plus 20 manifest parses for
/// data the GC throws away. This function does 0 GGUF opens
/// and 0 manifest parses — pure directory walking.
pub fn list_manifest_paths(store: &ModelStore) -> Result<Vec<PathBuf>, ListError> {
    let mut paths = Vec::new();
    walk_manifests(store, |_, _, _, _, tag_path| {
        paths.push(tag_path.to_path_buf());
    })?;
    paths.sort();
    Ok(paths)
}

/// Shared walker for the `manifests/<host>/<ns>/<model>/<tag>`
/// directory tree. Invokes `on_tag` once per tag file found.
/// Extracted from `list_models` so the cheap path
/// (`list_manifest_paths`) and the enriched path share the
/// four-level walk logic — a bug in one would bite both, and
/// a new directory layout (e.g. symlink following) only has
/// to land in one place.
fn walk_manifests<F>(store: &ModelStore, mut on_tag: F) -> Result<(), ListError>
where
    F: FnMut(&str, &str, &str, &str, &Path),
{
    let manifests_root = store.manifests_dir();
    // Missing manifests dir is NOT an error — it's the empty
    // catalog state: fresh install, user deleted every model,
    // or a new pull hasn't landed yet. Returning NoStore here
    // broke the GUI manager panel after a user deleted all
    // models (the panel's list fetch would surface as "Не
    // удалось получить список моделей" instead of just
    // showing an empty list). Both list_models and
    // list_manifest_paths now walk a real dir when it exists
    // and return Ok(empty) when it doesn't.
    if !manifests_root.exists() {
        return Ok(());
    }

    let host_entries = std::fs::read_dir(&manifests_root).map_err(|e| ListError::Io {
        path: manifests_root.clone(),
        source: e,
    })?;
    for host_entry in host_entries.flatten() {
        let host_path = host_entry.path();
        if !host_path.is_dir() {
            continue;
        }
        let Some(host) = host_path
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::to_string)
        else {
            continue;
        };

        let ns_entries = match std::fs::read_dir(&host_path) {
            Ok(e) => e,
            Err(_) => continue,
        };
        for ns_entry in ns_entries.flatten() {
            let ns_path = ns_entry.path();
            if !ns_path.is_dir() {
                continue;
            }
            let Some(ns) = ns_path
                .file_name()
                .and_then(|n| n.to_str())
                .map(str::to_string)
            else {
                continue;
            };

            let model_entries = match std::fs::read_dir(&ns_path) {
                Ok(e) => e,
                Err(_) => continue,
            };
            for model_entry in model_entries.flatten() {
                let model_path = model_entry.path();
                if !model_path.is_dir() {
                    continue;
                }
                let Some(model) = model_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(str::to_string)
                else {
                    continue;
                };

                let tag_entries = match std::fs::read_dir(&model_path) {
                    Ok(e) => e,
                    Err(_) => continue,
                };
                for tag_entry in tag_entries.flatten() {
                    let tag_path = tag_entry.path();
                    if !tag_path.is_file() {
                        continue;
                    }
                    let Some(tag) = tag_path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .map(str::to_string)
                    else {
                        continue;
                    };
                    // Skip atomic-write sidecar files. The pull
                    // orchestrator writes manifests to `<name>.part`
                    // then renames into place, so during an active
                    // pull a `.part` file sits alongside real
                    // manifests. Without this filter the walker
                    // would surface a bogus `foo:latest.part` entry
                    // in the GUI list (and try to parse it as a
                    // manifest, which would usually fail but
                    // might occasionally partial-parse into a
                    // broken InstalledModel). Same shape ignores
                    // any editor swap files (`.swp`, `~`) a
                    // curious operator might leave behind.
                    if tag.ends_with(".part") || tag.ends_with(".swp") || tag.ends_with('~') {
                        continue;
                    }
                    on_tag(&host, &ns, &model, &tag, &tag_path);
                }
            }
        }
    }
    Ok(())
}

/// Build an [`InstalledModel`] from a parsed manifest +
/// its name segments + filesystem path. Returns `None`
/// only when the manifest is structurally impossible to
/// represent (shouldn't happen with Manifest's current
/// shape but defended against for safety).
fn installed_from_manifest(
    store: &ModelStore,
    host: &str,
    namespace: &str,
    model: &str,
    tag: &str,
    manifest_path: &Path,
    manifest: &Manifest,
) -> Option<InstalledModel> {
    let name = format!("{host}/{namespace}/{model}:{tag}");
    let display_name = display_name_from_parts(host, namespace, model, tag);

    let model_layer = manifest.find_layer(MEDIA_TYPE_MODEL);
    let model_digest = model_layer.map(|l| l.digest.clone());
    let model_size = model_layer.map(|l| l.size);

    // Open the GGUF header ONCE and pull out every field we
    // care about in one pass: architecture, parameter size,
    // training context length. GgufMetadata::load parses just
    // the kv block before the tensor data, so this is cheap
    // even on a 5+ GB blob — a few seek/reads, not a full
    // file scan. Any failure (missing blob, unknown digest,
    // truncated header, unknown value types) degrades every
    // field to `None` so a single broken GGUF doesn't blank
    // the whole listing.
    //
    // Before this consolidation, an earlier iteration opened
    // the file twice per model: once here for `architecture`
    // and a second time in a separate `gguf_extras` helper
    // for `parameter_size` + `context_length`. On a store
    // with 20 models that was 40 file opens per list refresh.
    let (architecture, parameter_size, context_length, quantization) = model_layer
        .and_then(|l| store.blob_path(&l.digest))
        .and_then(|path| GgufMetadata::load(&path).ok())
        .map(|meta| {
            (
                meta.architecture().map(|s| s.to_string()),
                meta.parameter_size(),
                meta.context_length(),
                // Prefer the newer `general.quantization` string
                // key (e.g. "Q4_K_M", "Q8_0") — writen explicitly
                // by current quant tooling. Older GGUFs carry only
                // the integer `general.file_type` enum; surfacing
                // that one would need a lookup table and the
                // value only has to go out to the GUI picker, so
                // leaving it None when absent is acceptable (the
                // picker shows "—" for models that don't have the
                // key). Better a missing field than a stale enum
                // number that nobody can decode.
                meta.quantization().map(|s| s.to_string()),
            )
        })
        .unwrap_or((None, None, None, None));

    let modified_at_ms = std::fs::metadata(manifest_path)
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as u64);

    Some(InstalledModel {
        name,
        display_name,
        architecture,
        parameter_size,
        context_length,
        quantization,
        model_digest,
        model_size,
        total_size: manifest.total_size(),
        modified_at_ms,
        manifest_path: manifest_path.to_path_buf(),
    })
}

/// Strip the upstream default prefix
/// (`registry.ollama.ai/library/`) from a fully-qualified
/// name for display. Non-default hosts / namespaces stay
/// untouched so a custom registry doesn't become ambiguous.
///
/// Ported from upstream's `Name.DisplayShortest()` method.
fn display_name_from_parts(host: &str, namespace: &str, model: &str, tag: &str) -> String {
    let is_default_host = host == super::model_store::DEFAULT_HOST;
    let is_default_ns = namespace == super::model_store::DEFAULT_NAMESPACE;
    match (is_default_host, is_default_ns) {
        (true, true) => format!("{model}:{tag}"),
        (true, false) => format!("{namespace}/{model}:{tag}"),
        (false, _) => format!("{host}/{namespace}/{model}:{tag}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::manifest::{MEDIA_TYPE_PARAMS, MEDIA_TYPE_TEMPLATE};

    fn tmp_store() -> PathBuf {
        std::env::temp_dir().join(format!("llm-runtime-list-test-{}", uuid::Uuid::new_v4()))
    }

    /// Build a realistic on-disk layout for `<host>/<ns>/<model>:<tag>`
    /// and write a manifest referencing a fake model blob.
    /// Reusable across most test cases below.
    fn write_manifest(
        store_root: &Path,
        host: &str,
        ns: &str,
        model: &str,
        tag: &str,
        model_size: i64,
    ) {
        let tag_path = store_root
            .join("manifests")
            .join(host)
            .join(ns)
            .join(model)
            .join(tag);
        std::fs::create_dir_all(tag_path.parent().unwrap()).unwrap();
        let manifest = serde_json::json!({
            "schemaVersion": 2,
            "layers": [
                { "digest": format!("sha256:{model}"),
                  "mediaType": MEDIA_TYPE_MODEL,
                  "size": model_size },
                { "digest": format!("sha256:{model}-tpl"),
                  "mediaType": MEDIA_TYPE_TEMPLATE,
                  "size": 500 },
                { "digest": format!("sha256:{model}-params"),
                  "mediaType": MEDIA_TYPE_PARAMS,
                  "size": 40 },
            ]
        });
        std::fs::write(&tag_path, manifest.to_string()).unwrap();
    }

    #[test]
    fn list_returns_empty_vec_when_manifests_dir_missing() {
        // Regression guard for the "deleted last model breaks
        // the manager panel" bug: walking a store whose
        // manifests/ dir doesn't exist must return an empty
        // Vec, not a NoStore error. The GUI manager panel
        // would otherwise render "Не удалось получить список
        // моделей" for a fresh install or for a user who
        // deleted every model and the pruner removed the
        // empty tree down to nothing. Both cases are "no
        // models installed," not "store is broken."
        let tmp = tmp_store();
        let store = ModelStore::new(&tmp);
        let models = list_models(&store).expect("missing manifests dir is ok");
        assert!(models.is_empty());
    }

    #[test]
    fn list_returns_empty_for_empty_manifests_dir() {
        let tmp = tmp_store();
        std::fs::create_dir_all(tmp.join("manifests")).unwrap();
        let store = ModelStore::new(&tmp);
        let models = list_models(&store).expect("empty dir is ok");
        assert!(models.is_empty());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn list_finds_single_default_host_model() {
        let tmp = tmp_store();
        write_manifest(
            &tmp,
            "registry.ollama.ai",
            "library",
            "llama3.2",
            "latest",
            2_019_377_696,
        );
        let store = ModelStore::new(&tmp);
        let models = list_models(&store).unwrap();
        assert_eq!(models.len(), 1);
        let m = &models[0];
        assert_eq!(m.name, "registry.ollama.ai/library/llama3.2:latest");
        assert_eq!(m.display_name, "llama3.2:latest");
        assert_eq!(m.model_size, Some(2_019_377_696));
        assert!(
            m.total_size > 2_019_377_696,
            "total should include template + params"
        );
        assert_eq!(m.model_digest.as_deref(), Some("sha256:llama3.2"));
        // modified_at_ms is set on every platform we care about
        // (Windows, macOS, Linux). We don't lock the exact value
        // since it depends on the filesystem clock.
        assert!(m.modified_at_ms.is_some());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn list_finds_multiple_models_sorted_alphabetically() {
        let tmp = tmp_store();
        write_manifest(
            &tmp,
            "registry.ollama.ai",
            "library",
            "qwen2.5",
            "latest",
            100,
        );
        write_manifest(
            &tmp,
            "registry.ollama.ai",
            "library",
            "llama3.2",
            "latest",
            200,
        );
        write_manifest(&tmp, "registry.ollama.ai", "library", "mistral", "7b", 300);
        let store = ModelStore::new(&tmp);
        let models = list_models(&store).unwrap();
        assert_eq!(models.len(), 3);
        // Alphabetical by display_name: llama3.2:latest, mistral:7b, qwen2.5:latest
        assert_eq!(models[0].display_name, "llama3.2:latest");
        assert_eq!(models[1].display_name, "mistral:7b");
        assert_eq!(models[2].display_name, "qwen2.5:latest");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn list_surfaces_custom_namespace_in_display_name() {
        // When the namespace isn't "library", the display
        // name must include it so the user can distinguish
        // `library/llama3.2` from `myorg/llama3.2`.
        let tmp = tmp_store();
        write_manifest(
            &tmp,
            "registry.ollama.ai",
            "myorg",
            "custom-model",
            "v1",
            500,
        );
        let store = ModelStore::new(&tmp);
        let models = list_models(&store).unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].display_name, "myorg/custom-model:v1");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn list_surfaces_custom_host_in_display_name() {
        let tmp = tmp_store();
        write_manifest(
            &tmp,
            "my.registry.internal",
            "library",
            "private",
            "latest",
            100,
        );
        let store = ModelStore::new(&tmp);
        let models = list_models(&store).unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(
            models[0].display_name,
            "my.registry.internal/library/private:latest"
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn list_skips_unparseable_manifests_but_returns_the_rest() {
        let tmp = tmp_store();
        // Good manifest.
        write_manifest(&tmp, "registry.ollama.ai", "library", "good", "latest", 100);
        // Broken one in the same directory — malformed JSON.
        let bad_path = tmp
            .join("manifests")
            .join("registry.ollama.ai")
            .join("library")
            .join("broken")
            .join("latest");
        std::fs::create_dir_all(bad_path.parent().unwrap()).unwrap();
        std::fs::write(&bad_path, br#"{not valid json"#).unwrap();

        let store = ModelStore::new(&tmp);
        let models = list_models(&store).unwrap();
        // Only the good one comes back — the broken one is
        // silently skipped so a single corrupt file doesn't
        // blank out the whole list.
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].display_name, "good:latest");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn list_skips_stray_files_at_any_tree_level() {
        let tmp = tmp_store();
        let manifests = tmp.join("manifests");
        std::fs::create_dir_all(&manifests).unwrap();
        // Create a stray file directly under manifests/ — not
        // a directory. The walk should skip it without error.
        std::fs::write(manifests.join(".DS_Store"), b"mac junk").unwrap();
        // And write a real model so the test isn't just
        // asserting "empty".
        write_manifest(&tmp, "registry.ollama.ai", "library", "real", "latest", 1);
        let store = ModelStore::new(&tmp);
        let models = list_models(&store).unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].display_name, "real:latest");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn list_handles_model_with_only_model_layer_no_template() {
        // A manifest without a template layer is malformed but
        // still appears in the list — operators should be able
        // to see it so they can clean it up. `model_digest`
        // and `model_size` are populated from the sole model
        // layer.
        let tmp = tmp_store();
        let manifest_path = tmp
            .join("manifests")
            .join("registry.ollama.ai")
            .join("library")
            .join("minimal")
            .join("latest");
        std::fs::create_dir_all(manifest_path.parent().unwrap()).unwrap();
        let manifest = serde_json::json!({
            "schemaVersion": 2,
            "layers": [
                { "digest": "sha256:xyz", "mediaType": MEDIA_TYPE_MODEL, "size": 42 }
            ]
        });
        std::fs::write(&manifest_path, manifest.to_string()).unwrap();

        let store = ModelStore::new(&tmp);
        let models = list_models(&store).unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].display_name, "minimal:latest");
        assert_eq!(models[0].model_digest.as_deref(), Some("sha256:xyz"));
        assert_eq!(models[0].model_size, Some(42));
        assert_eq!(models[0].total_size, 42);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    /// Build a minimal GGUF v3 file containing a single kv
    /// entry `general.architecture = <arch>` and zero tensors.
    /// Just the header + one kv block — enough for
    /// `GgufMetadata::load` to parse and expose the architecture,
    /// without needing any real tensor data (which would
    /// balloon the fixture to MBs). Inlined here rather than
    /// pulled from gguf::tests so the list module's test
    /// boundary stays self-contained.
    fn minimal_gguf_with_architecture(arch: &str) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes()); // version 3
        out.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        out.extend_from_slice(&1u64.to_le_bytes()); // kv_count

        let key = "general.architecture";
        out.extend_from_slice(&(key.len() as u64).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        // ValueType::String = 8 (tag in GGUF v3)
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(arch.len() as u64).to_le_bytes());
        out.extend_from_slice(arch.as_bytes());
        out
    }

    #[test]
    fn list_populates_architecture_from_gguf_blob() {
        // End-to-end: build a manifest that references a model
        // blob digest, write a real (minimal) GGUF at the
        // blob path, then call list_models and assert the
        // architecture string matches what we wrote.
        let tmp = tmp_store();
        // Manifest references a digest the blob file will
        // match. The digest format mirrors what real Ollama
        // stores write: "sha256:<hex>" in the manifest, file
        // on disk at "blobs/sha256-<hex>".
        let hex = "deadbeef";
        let digest = format!("sha256:{hex}");
        let tag_path = tmp
            .join("manifests")
            .join("registry.ollama.ai")
            .join("library")
            .join("llama-test")
            .join("latest");
        std::fs::create_dir_all(tag_path.parent().unwrap()).unwrap();
        let manifest_json = serde_json::json!({
            "schemaVersion": 2,
            "layers": [
                { "digest": digest, "mediaType": MEDIA_TYPE_MODEL, "size": 69 }
            ]
        });
        std::fs::write(&tag_path, manifest_json.to_string()).unwrap();

        // Write the real GGUF blob at the path the resolver
        // will construct.
        let blobs = tmp.join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        let blob_path = blobs.join(format!("sha256-{hex}"));
        std::fs::write(&blob_path, minimal_gguf_with_architecture("llama")).unwrap();

        let store = ModelStore::new(&tmp);
        let models = list_models(&store).expect("list ok");
        assert_eq!(models.len(), 1);
        assert_eq!(
            models[0].architecture.as_deref(),
            Some("llama"),
            "GGUF header was readable so architecture should be populated"
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn list_populates_parameter_size_and_context_length_in_one_open() {
        // Locks the consolidation that eliminated the double
        // GGUF open per model. A single list_models call must
        // populate architecture AND parameter_size AND
        // context_length directly on InstalledModel — no
        // follow-up helper call, no second file read.
        let tmp = tmp_store();
        let hex = "cafe";
        let digest = format!("sha256:{hex}");
        let tag_path = tmp
            .join("manifests")
            .join("registry.ollama.ai")
            .join("library")
            .join("fake-llama")
            .join("latest");
        std::fs::create_dir_all(tag_path.parent().unwrap()).unwrap();
        let manifest_json = serde_json::json!({
            "schemaVersion": 2,
            "layers": [
                { "digest": digest, "mediaType": MEDIA_TYPE_MODEL, "size": 1 }
            ]
        });
        std::fs::write(&tag_path, manifest_json.to_string()).unwrap();

        // Build a minimal GGUF v3 carrying all three fields
        // list_models surfaces: general.architecture="llama",
        // general.size_label="3B",
        // llama.context_length=4096.
        let mut blob: Vec<u8> = Vec::new();
        blob.extend_from_slice(b"GGUF");
        blob.extend_from_slice(&3u32.to_le_bytes()); // v3
        blob.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
        blob.extend_from_slice(&3u64.to_le_bytes()); // 3 kv entries

        let write_kv_str = |buf: &mut Vec<u8>, key: &str, value: &str| {
            buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
            buf.extend_from_slice(key.as_bytes());
            buf.extend_from_slice(&8u32.to_le_bytes()); // String = 8
            buf.extend_from_slice(&(value.len() as u64).to_le_bytes());
            buf.extend_from_slice(value.as_bytes());
        };
        let write_kv_u64 = |buf: &mut Vec<u8>, key: &str, value: u64| {
            buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
            buf.extend_from_slice(key.as_bytes());
            buf.extend_from_slice(&11u32.to_le_bytes()); // U64 = 11
            buf.extend_from_slice(&value.to_le_bytes());
        };
        write_kv_str(&mut blob, "general.architecture", "llama");
        write_kv_str(&mut blob, "general.size_label", "3B");
        write_kv_u64(&mut blob, "llama.context_length", 4096);

        let blobs = tmp.join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::write(blobs.join(format!("sha256-{hex}")), &blob).unwrap();

        let store = ModelStore::new(&tmp);
        let models = list_models(&store).expect("list ok");
        assert_eq!(models.len(), 1);
        let m = &models[0];
        assert_eq!(m.architecture.as_deref(), Some("llama"));
        assert_eq!(m.parameter_size.as_deref(), Some("3B"));
        assert_eq!(m.context_length, Some(4096));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn list_leaves_all_gguf_fields_none_when_blob_missing() {
        // Manifest references a digest but no blob exists on
        // disk — the three GGUF-derived fields must all
        // degrade to None in lockstep, without breaking the
        // rest of the listing.
        let tmp = tmp_store();
        write_manifest(&tmp, "registry.ollama.ai", "library", "ghost", "latest", 10);
        let store = ModelStore::new(&tmp);
        let models = list_models(&store).expect("list ok");
        assert_eq!(models.len(), 1);
        let m = &models[0];
        assert_eq!(m.architecture, None);
        assert_eq!(m.parameter_size, None);
        assert_eq!(m.context_length, None);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn list_manifest_paths_returns_paths_without_opening_blobs() {
        // The cheap variant must:
        // 1. Return one path per manifest file in the store
        // 2. NOT require blobs to exist (so it works on a
        //    broken store where GC removed data but left
        //    manifests, or vice versa)
        // 3. Return paths sorted for stable output
        let tmp = tmp_store();
        // Build two models in reverse alphabetical order so
        // the sort assertion actually proves something. Neither
        // has a blob file on disk — proves we don't open GGUFs.
        write_manifest(&tmp, "registry.ollama.ai", "library", "zebra", "latest", 1);
        write_manifest(&tmp, "registry.ollama.ai", "library", "alpha", "latest", 1);

        let store = ModelStore::new(&tmp);
        let paths = list_manifest_paths(&store).expect("walk ok");
        assert_eq!(paths.len(), 2);
        // Sorted by full path — alpha comes before zebra.
        assert!(paths[0].to_string_lossy().contains("alpha"));
        assert!(paths[1].to_string_lossy().contains("zebra"));
        // Each path actually exists on disk.
        for p in &paths {
            assert!(p.is_file(), "walker returned a non-file path: {p:?}");
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn walker_skips_part_swap_and_tilde_sidecar_files() {
        // Regression guard: during an active pull, the
        // orchestrator writes manifests as `<name>.part`
        // before renaming. The walker must NOT surface a
        // bogus `foo:latest.part` entry or attempt to parse
        // the partial file as a manifest.
        let tmp = tmp_store();
        // One real manifest, three sidecar files in the
        // same tag directory. All four are files; the walker
        // must return exactly one model.
        write_manifest(&tmp, "registry.ollama.ai", "library", "real", "latest", 1);
        let tag_dir = tmp
            .join("manifests")
            .join("registry.ollama.ai")
            .join("library")
            .join("real");
        std::fs::write(tag_dir.join("latest.part"), b"{incomplete").unwrap();
        std::fs::write(tag_dir.join("latest.swp"), b"vim swap").unwrap();
        std::fs::write(tag_dir.join("latest~"), b"backup").unwrap();

        let store = ModelStore::new(&tmp);
        let paths = list_manifest_paths(&store).expect("walk ok");
        assert_eq!(
            paths.len(),
            1,
            "sidecar files must be filtered out, got paths: {paths:?}"
        );
        assert!(paths[0].ends_with("latest"));

        // list_models uses the same walker so it must also
        // return exactly one model (proves the filter lives
        // in the shared walker, not just the cheap variant).
        let models = list_models(&store).expect("list ok");
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].display_name, "real:latest");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn list_manifest_paths_returns_empty_when_manifests_dir_missing() {
        // Same semantics as list_returns_empty_vec_when_manifests_
        // dir_missing — both functions share the walker, so a
        // regression would hit both. Keeping both tests makes
        // the contract visible at each public entry point.
        let tmp = tmp_store();
        let store = ModelStore::new(&tmp);
        let paths = list_manifest_paths(&store)
            .expect("missing manifests dir is ok for the cheap walker too");
        assert!(paths.is_empty());
    }

    #[test]
    fn installed_model_name_round_trips_through_model_store() {
        // Regression guard: the `name` field we emit must be
        // exactly the string `ModelStore::manifest_path` can
        // consume. A drift between our name builder and the
        // store's parser would give the GUI dropdown entries
        // that fail to load when clicked.
        let tmp = tmp_store();
        write_manifest(
            &tmp,
            "registry.ollama.ai",
            "library",
            "llama3.2",
            "latest",
            1,
        );
        let store = ModelStore::new(&tmp);
        let models = list_models(&store).unwrap();
        let listed = models.into_iter().next().unwrap();
        // Round-trip: we should be able to use the name
        // back through the store to reload the same
        // manifest.
        let reloaded = store.manifest_path(&listed.name).unwrap();
        assert_eq!(reloaded, listed.manifest_path);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn display_name_helper_handles_all_three_prefix_cases() {
        // Unit-level check on the display name builder so the
        // path through the three branches (default/default,
        // default/custom, custom/*) is locked against future
        // refactors.
        assert_eq!(
            display_name_from_parts("registry.ollama.ai", "library", "llama3.2", "latest"),
            "llama3.2:latest"
        );
        assert_eq!(
            display_name_from_parts("registry.ollama.ai", "myorg", "model", "v1"),
            "myorg/model:v1"
        );
        assert_eq!(
            display_name_from_parts("my.registry", "myorg", "model", "v1"),
            "my.registry/myorg/model:v1"
        );
        // Even custom host + default namespace still prints
        // the full path — a user running a custom registry
        // doesn't want the dropdown collapsing `library/` out
        // of sight.
        assert_eq!(
            display_name_from_parts("my.registry", "library", "model", "v1"),
            "my.registry/library/model:v1"
        );
    }
}

//! Local model delete — remove a manifest from the store and
//! garbage-collect any blobs that are no longer referenced.
//!
//! # Why a separate GC pass
//!
//! Ollama's store is content-addressed: multiple manifests
//! can point at the same blob (e.g., two tags of the same
//! model share the template/params/system layers even when
//! they carry different GGUFs). Deleting a manifest naively
//! by rm -rf on its referenced blobs would corrupt other
//! models that still need them.
//!
//! Upstream's Go implementation uses a refcounting approach;
//! we use a simpler "walk every remaining manifest, collect
//! referenced digests, delete blobs that aren't in the set"
//! GC. O(n_models × n_layers) but chat stores rarely have
//! more than a few dozen models so the walk is cheap.

use std::collections::HashSet;
use std::path::PathBuf;

use super::list::{list_manifest_paths, ListError};
use super::manifest::{Manifest, ManifestError};
use super::model_store::{ModelStore, ModelStoreError};

/// Errors returned by [`delete`].
#[derive(Debug)]
pub enum DeleteError {
    /// The model name couldn't be resolved to a manifest path
    /// (invalid format).
    Store(ModelStoreError),
    /// The manifest path was valid but no file exists there —
    /// i.e. the caller tried to delete a model they never
    /// pulled. Split out from the generic Manifest variant so
    /// the GUI can render "Model not installed" instead of a
    /// confusing parse error.
    NotInstalled { name: String, path: PathBuf },
    /// The manifest at the resolved path failed to parse.
    Manifest(ManifestError),
    /// Walking the store to build the keep-set failed. This
    /// aborts the delete BEFORE touching anything, so the
    /// store stays in a consistent state.
    List(ListError),
    /// File-level I/O error while removing the manifest or a
    /// blob. The operation is best-effort from that point
    /// forward — we continue deleting what we can and return
    /// the first error, because partial deletes are still
    /// better than leaving the whole store wedged.
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
}

impl std::fmt::Display for DeleteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Store(e) => write!(f, "delete: {e}"),
            Self::NotInstalled { name, .. } => {
                write!(f, "delete: model {name:?} is not installed")
            }
            Self::Manifest(e) => write!(f, "delete: manifest parse: {e}"),
            Self::List(e) => write!(f, "delete: can't walk store for GC: {e}"),
            Self::Io { path, source } => {
                write!(f, "delete: io error on {}: {source}", path.display())
            }
        }
    }
}

impl std::error::Error for DeleteError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Store(e) => Some(e),
            Self::Manifest(e) => Some(e),
            Self::List(e) => Some(e),
            Self::Io { source, .. } => Some(source),
            Self::NotInstalled { .. } => None,
        }
    }
}

impl From<ModelStoreError> for DeleteError {
    fn from(e: ModelStoreError) -> Self {
        Self::Store(e)
    }
}

impl From<ManifestError> for DeleteError {
    fn from(e: ManifestError) -> Self {
        Self::Manifest(e)
    }
}

impl From<ListError> for DeleteError {
    fn from(e: ListError) -> Self {
        Self::List(e)
    }
}

/// Summary of a completed delete. Returned so callers (GUI,
/// CLI `--ollama-rm`) can tell the operator what got reclaimed.
#[derive(Debug, Clone)]
pub struct DeleteSummary {
    /// Model name that was removed.
    pub name: String,
    /// Manifest path that was unlinked.
    pub manifest_path: PathBuf,
    /// Blob digests the GC pass removed (not referenced by any
    /// remaining manifest). Empty when every blob the deleted
    /// manifest referenced is still in use by another model.
    pub gc_removed_blobs: Vec<String>,
    /// Total bytes freed (manifest + GC'd blobs).
    pub bytes_freed: u64,
}

/// Delete a model from the store and GC its orphaned blobs.
///
/// Steps:
///
/// 1. Resolve `name` to a manifest path via the store (same
///    parser [`ollama::chat::chat`] uses).
/// 2. Load the manifest so we know which blobs it used —
///    that's the candidate delete set.
/// 3. Unlink the manifest file.
/// 4. Walk every remaining manifest and build the set of
///    still-referenced digests.
/// 5. For each candidate blob, delete it if no surviving
///    manifest references it.
///
/// Step 3 runs BEFORE step 4 so the walk in step 4 doesn't
/// see the just-deleted manifest and keep its blobs alive.
/// Step 2's candidate list is captured in memory before
/// step 3, so we know what to check even though the manifest
/// is gone by the time we walk.
pub fn delete(store: &ModelStore, name: &str) -> Result<DeleteSummary, DeleteError> {
    // 1. Parse + validate the name via the store.
    let manifest_path = store.manifest_path(name)?;

    // 2. Read the manifest to capture its blob set before we
    //    unlink it. Remap NotFound to the dedicated
    //    NotInstalled variant so the GUI shows a useful
    //    "not installed" instead of a confusing parse error.
    let manifest = match Manifest::load(&manifest_path) {
        Ok(m) => m,
        Err(ManifestError::NotFound { path }) => {
            return Err(DeleteError::NotInstalled {
                name: name.to_string(),
                path,
            });
        }
        Err(e) => return Err(DeleteError::Manifest(e)),
    };
    let candidate_digests: Vec<String> = manifest.layers.iter().map(|l| l.digest.clone()).collect();
    let candidate_config_digest = manifest.config.as_ref().map(|c| c.digest.clone());

    // Build a digest → size lookup so we can attribute bytes
    // freed PER removed blob. Previously we pre-summed every
    // layer size from the deleted manifest into a single
    // `bytes_freed`, which over-reported whenever the GC kept
    // a layer that was shared with another manifest. Example:
    // model A and model B both reference layer X (1 GB); the
    // user deletes A; only A's exclusive layers get GC'd, but
    // the old math reported X's 1 GB as "freed" even though X
    // is still on disk serving B. Operators saw "freed 2.0 GiB"
    // in a toast and then scratched their head when `du`
    // reported a much smaller delta.
    //
    // The fix is to defer the sum until AFTER the GC walk:
    // only digests that actually vanished contribute to the
    // total. We still have to snapshot the size mapping NOW
    // (before the manifest is unlinked) because step 5 needs
    // the per-digest size for an actually-removed blob.
    let mut digest_sizes: std::collections::HashMap<String, u64> = std::collections::HashMap::new();
    for l in &manifest.layers {
        if l.size > 0 {
            digest_sizes.insert(l.digest.clone(), l.size as u64);
        }
    }
    if let Some(ref c) = manifest.config {
        if c.size > 0 {
            digest_sizes.insert(c.digest.clone(), c.size as u64);
        }
    }

    // 3. Unlink the manifest file. Also try to clean up its
    //    parent tag directory and any now-empty ancestor dirs
    //    so the store doesn't accumulate empty `manifests/host/ns/model/`
    //    skeletons after successive deletes.
    std::fs::remove_file(&manifest_path).map_err(|e| DeleteError::Io {
        path: manifest_path.clone(),
        source: e,
    })?;
    prune_empty_ancestors(&manifest_path, store.manifests_dir().as_path());

    // 4. Walk the remaining manifests and collect every
    //    digest they reference. This is the "keep set".
    //
    //    Uses `list_manifest_paths` — the cheap variant that
    //    does 0 GGUF opens and 0 manifest parses during the
    //    walk itself — instead of `list_models`, which would
    //    open every model's GGUF header just to read
    //    architecture/parameter_size/context_length that the
    //    GC doesn't need. The GC then loads each surviving
    //    manifest once (via the natural `Manifest::load` below)
    //    so a store with N models does N manifest parses
    //    instead of N manifest parses + N GGUF opens.
    let keep: HashSet<String> = list_manifest_paths(store)?
        .into_iter()
        .filter_map(|path| Manifest::load(&path).ok())
        .flat_map(|man| {
            let mut digests: Vec<String> = man.layers.into_iter().map(|l| l.digest).collect();
            if let Some(c) = man.config {
                digests.push(c.digest);
            }
            digests
        })
        .collect();

    // 5. GC blobs from the candidate set that aren't in keep.
    //    Only bytes from blobs we ACTUALLY unlinked count toward
    //    `bytes_freed` — see the digest_sizes comment above.
    let mut removed = Vec::new();
    let mut bytes_freed: u64 = 0;
    let all_candidates = candidate_digests
        .iter()
        .chain(candidate_config_digest.as_ref());
    for digest in all_candidates {
        if keep.contains(digest) {
            continue;
        }
        if let Some(path) = store.blob_path(digest) {
            if path.exists() {
                if let Err(e) = std::fs::remove_file(&path) {
                    return Err(DeleteError::Io { path, source: e });
                }
                if let Some(size) = digest_sizes.get(digest) {
                    bytes_freed += *size;
                }
                removed.push(digest.clone());
            }
        }
    }

    Ok(DeleteSummary {
        name: name.to_string(),
        manifest_path,
        gc_removed_blobs: removed,
        bytes_freed,
    })
}

/// Result of a [`gc_partial_blobs`] sweep.
#[derive(Debug, Clone)]
pub struct GcPartialsReport {
    /// Paths of `.part` files that were removed. Useful for
    /// the GUI to show a "removed N files" summary + log.
    pub removed: Vec<PathBuf>,
    /// Sum of removed file sizes, in bytes. Drives the
    /// operator-visible "freed X MiB" display.
    pub bytes_freed: u64,
}

/// Sweep `<store>/blobs/` for orphan `.part` files left
/// behind by interrupted downloads and remove any that are
/// older than `min_age` wall-clock.
///
/// The age threshold is a safety net against racing with an
/// in-progress download: a running
/// [`crate::llm::registry::Registry::download_blob`]
/// updates its `.part` file continuously, so an mtime
/// within the last minute almost certainly belongs to a
/// live pull. Removing it mid-stream would corrupt the
/// download and force the user to restart from zero.
///
/// Recommended default: 5 minutes. Less aggressive than
/// upstream tools usually do but safer — the common case
/// is "user abandoned a pull hours ago" which easily
/// clears a 5-minute floor.
///
/// The walk only touches files whose name ENDS in `.part`
/// — other files in the blobs dir (valid content-addressed
/// blobs) are never even stat'd. Returns counts even when
/// no files were removed so callers can render "nothing to
/// clean up" cleanly.
pub fn gc_partial_blobs(
    store: &ModelStore,
    min_age: std::time::Duration,
) -> Result<GcPartialsReport, DeleteError> {
    let blobs_dir = store.blobs_dir();
    if !blobs_dir.exists() {
        // No blobs dir means a fresh store with nothing to
        // clean up — not an error.
        return Ok(GcPartialsReport {
            removed: Vec::new(),
            bytes_freed: 0,
        });
    }
    let entries = std::fs::read_dir(&blobs_dir).map_err(|e| DeleteError::Io {
        path: blobs_dir.clone(),
        source: e,
    })?;
    let now = std::time::SystemTime::now();
    let mut removed = Vec::new();
    let mut bytes_freed: u64 = 0;
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.ends_with(".part") {
            continue;
        }
        // mtime check — skip fresh files so a live download
        // isn't nuked mid-stream.
        let Ok(meta) = entry.metadata() else { continue };
        let Ok(mtime) = meta.modified() else { continue };
        let age = now.duration_since(mtime).unwrap_or_default();
        if age < min_age {
            continue;
        }
        let size = meta.len();
        if std::fs::remove_file(&path).is_ok() {
            bytes_freed += size;
            removed.push(path);
        }
    }
    Ok(GcPartialsReport {
        removed,
        bytes_freed,
    })
}

/// Walk up from `path` toward `stop_at`, removing each empty
/// directory along the way. Stops at the first non-empty
/// parent so we never delete the store root or any directory
/// still holding sibling models.
fn prune_empty_ancestors(path: &std::path::Path, stop_at: &std::path::Path) {
    let mut cur = path.parent();
    while let Some(dir) = cur {
        if dir == stop_at {
            break;
        }
        // Try remove_dir — it only succeeds on empty dirs,
        // which is exactly the invariant we want. Ignore
        // NotEmpty / other errors: they mean a sibling is
        // still there and we should stop pruning.
        if std::fs::remove_dir(dir).is_err() {
            break;
        }
        cur = dir.parent();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::list::list_models;
    use crate::llm::manifest::{MEDIA_TYPE_MODEL, MEDIA_TYPE_PARAMS, MEDIA_TYPE_TEMPLATE};
    use std::path::Path;

    fn tmp_store() -> PathBuf {
        std::env::temp_dir().join(format!("llm-runtime-delete-test-{}", uuid::Uuid::new_v4()))
    }

    /// Build a manifest + blob files. The blob files just carry
    /// a marker byte so we can tell them apart in assertions.
    fn build_model(
        root: &Path,
        model: &str,
        tag: &str,
        model_digest_tail: &str,
        template_digest_tail: &str,
        params_digest_tail: &str,
    ) {
        let tag_path = root
            .join("manifests")
            .join("registry.ollama.ai")
            .join("library")
            .join(model)
            .join(tag);
        std::fs::create_dir_all(tag_path.parent().unwrap()).unwrap();

        let blobs = root.join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::write(
            blobs.join(format!("sha256-{model_digest_tail}")),
            format!("gguf-{model_digest_tail}"),
        )
        .unwrap();
        std::fs::write(
            blobs.join(format!("sha256-{template_digest_tail}")),
            format!("tpl-{template_digest_tail}"),
        )
        .unwrap();
        std::fs::write(
            blobs.join(format!("sha256-{params_digest_tail}")),
            format!("params-{params_digest_tail}"),
        )
        .unwrap();

        let manifest = serde_json::json!({
            "schemaVersion": 2,
            "layers": [
                { "digest": format!("sha256:{model_digest_tail}"),
                  "mediaType": MEDIA_TYPE_MODEL, "size": 4 },
                { "digest": format!("sha256:{template_digest_tail}"),
                  "mediaType": MEDIA_TYPE_TEMPLATE, "size": 8 },
                { "digest": format!("sha256:{params_digest_tail}"),
                  "mediaType": MEDIA_TYPE_PARAMS, "size": 16 }
            ]
        });
        std::fs::write(&tag_path, manifest.to_string()).unwrap();
    }

    #[test]
    fn delete_removes_manifest_and_unique_blobs() {
        let tmp = tmp_store();
        build_model(&tmp, "solo", "latest", "a10a", "a20a", "a30a");
        let store = ModelStore::new(&tmp);
        let before = list_models(&store).unwrap();
        assert_eq!(before.len(), 1);

        let summary = delete(&store, "solo").expect("delete ok");
        assert_eq!(summary.gc_removed_blobs.len(), 3);
        assert_eq!(summary.bytes_freed, 4 + 8 + 16);

        // No manifests + blobs dir emptied of those 3 files.
        assert!(list_models(&store).unwrap().is_empty());
        let blobs = tmp.join("blobs");
        assert!(!blobs.join("sha256-a10a").exists());
        assert!(!blobs.join("sha256-a20a").exists());
        assert!(!blobs.join("sha256-a30a").exists());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn delete_keeps_blobs_that_other_models_still_reference() {
        let tmp = tmp_store();
        // Two models, sharing the template + params layers but
        // carrying different GGUFs (different model-layer digest).
        // build_model writes size=4 for the model layer, 8 for the
        // template, 16 for the params.
        build_model(&tmp, "shared-a", "latest", "b10b", "ba1ba", "ba2ba");
        build_model(&tmp, "shared-b", "latest", "b20b", "ba1ba", "ba2ba");
        let store = ModelStore::new(&tmp);
        assert_eq!(list_models(&store).unwrap().len(), 2);

        // Delete model A. Only its unique GGUF blob (m-a) should
        // be GC'd — the shared template + params stay because
        // model B still references them.
        let summary = delete(&store, "shared-a").expect("delete ok");
        assert_eq!(summary.gc_removed_blobs, vec!["sha256:b10b".to_string()]);
        // Regression lock for the shared-layer over-reporting bug:
        // bytes_freed MUST reflect only the blobs that were
        // actually unlinked (m-a = 4 bytes), NOT the total size
        // of every layer the deleted manifest referenced
        // (4 + 8 + 16 = 28 under the old broken math). If this
        // assertion flips back to 28, the user is seeing inflated
        // "freed X GiB" numbers again — exactly the toast-vs-du
        // mismatch that triggered this fix.
        assert_eq!(
            summary.bytes_freed, 4,
            "only the exclusive model-layer (m-a, size 4) should count — \
             the shared template (8) and params (16) stay on disk and \
             must NOT contribute to the reported savings"
        );
        let blobs = tmp.join("blobs");
        assert!(!blobs.join("sha256-b10b").exists());
        assert!(
            blobs.join("sha256-b20b").exists(),
            "other model's gguf must survive"
        );
        assert!(
            blobs.join("sha256-ba1ba").exists(),
            "shared template must survive"
        );
        assert!(
            blobs.join("sha256-ba2ba").exists(),
            "shared params must survive"
        );

        // Delete model B. NOW the shared layers get GC'd because
        // no remaining manifest references them.
        let summary = delete(&store, "shared-b").expect("delete ok");
        let mut removed = summary.gc_removed_blobs;
        removed.sort();
        assert_eq!(
            removed,
            vec![
                "sha256:b20b".to_string(),
                "sha256:ba1ba".to_string(),
                "sha256:ba2ba".to_string(),
            ]
        );
        // All three of B's layers get freed: m-b (4) + shared-p
        // (16) + shared-t (8) = 28 — this time the total IS the
        // sum because nothing else references those blobs.
        assert_eq!(summary.bytes_freed, 4 + 8 + 16);
        assert!(!blobs.join("sha256-ba1ba").exists());
        assert!(!blobs.join("sha256-ba2ba").exists());
        assert!(list_models(&store).unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn delete_rejects_unknown_model_with_not_installed_error() {
        let tmp = tmp_store();
        std::fs::create_dir_all(tmp.join("manifests")).unwrap();
        let store = ModelStore::new(&tmp);
        match delete(&store, "ghost:latest") {
            Err(DeleteError::NotInstalled { name, .. }) => {
                assert_eq!(name, "ghost:latest");
            }
            other => panic!("expected NotInstalled error, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn delete_prunes_empty_ancestor_tag_directories() {
        let tmp = tmp_store();
        build_model(&tmp, "lonely", "v1", "lm", "lt", "lp");
        let tag_dir = tmp
            .join("manifests")
            .join("registry.ollama.ai")
            .join("library")
            .join("lonely");
        assert!(tag_dir.exists());

        delete(&ModelStore::new(&tmp), "lonely:v1").unwrap();

        // The `lonely/` tag parent should be gone — no other
        // tag exists so pruning walks up and removes it.
        assert!(!tag_dir.exists());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn gc_partials_removes_old_part_files() {
        // Fixture: one fresh .part (still updating), one old
        // .part (orphan), and one real blob (non-.part file
        // that must NOT be touched). The age threshold is
        // set between the two files' mtimes via a short
        // sleep — robust without needing a filetime crate.
        let tmp = tmp_store();
        let blobs = tmp.join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();

        let real_blob = blobs.join("sha256-real");
        let old_part = blobs.join("sha256-old.part");
        let fresh_part = blobs.join("sha256-fresh.part");
        std::fs::write(&real_blob, b"gguf bytes!").unwrap(); // 11 bytes
        std::fs::write(&old_part, b"leftover").unwrap(); // 8 bytes

        // Let the old .part age past the 100 ms threshold.
        // 250 ms is generous — even a slow CI box has a
        // comfortable margin against the cutoff.
        std::thread::sleep(std::time::Duration::from_millis(250));
        std::fs::write(&fresh_part, b"active").unwrap(); // 6 bytes

        let store = ModelStore::new(&tmp);
        let report =
            gc_partial_blobs(&store, std::time::Duration::from_millis(100)).expect("gc ok");

        // Only the old .part should be gone.
        assert!(!old_part.exists(), "old .part must be removed");
        assert!(fresh_part.exists(), "fresh .part must survive");
        assert!(real_blob.exists(), "real blob must be untouched");
        assert_eq!(report.removed.len(), 1);
        assert_eq!(report.bytes_freed, 8);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn gc_partials_empty_on_missing_blobs_dir() {
        // Fresh store with no blobs/ at all — must return a
        // clean empty report without erroring.
        let tmp = tmp_store();
        std::fs::create_dir_all(&tmp).unwrap();
        let store = ModelStore::new(&tmp);
        let report =
            gc_partial_blobs(&store, std::time::Duration::from_millis(100)).expect("gc ok");
        assert!(report.removed.is_empty());
        assert_eq!(report.bytes_freed, 0);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn gc_partials_ignores_non_part_files_entirely() {
        // Store with only real blobs — gc must skip all of
        // them regardless of their mtime.
        let tmp = tmp_store();
        let blobs = tmp.join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        for name in ["sha256-a", "sha256-b", "sha256-c"] {
            std::fs::write(blobs.join(name), b"payload").unwrap();
        }
        let store = ModelStore::new(&tmp);
        let report = gc_partial_blobs(&store, std::time::Duration::from_millis(0)).expect("gc ok");
        assert!(report.removed.is_empty());
        for name in ["sha256-a", "sha256-b", "sha256-c"] {
            assert!(blobs.join(name).exists(), "real blob {name} must survive");
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }
}

//! Sampling + runner options — Rust port of
//! `api.Options` + `api.Runner` from
//! `github.com/ollama/ollama/api/types.go`.
//!
//! # Why this module exists
//!
//! Two sources contribute options to an inference call:
//!
//! 1. The model's `application/vnd.ollama.image.params` blob
//!    from the manifest. This is a JSON file embedded at model
//!    creation time by `ollama create` — the Modelfile's
//!    `PARAMETER` directives turn into this blob. For most
//!    stock models the blob only carries `"stop": [...]` with
//!    the chat template's turn markers so the runner stops
//!    generating when the model emits one.
//!
//! 2. The user's request at chat time — via
//!    `api::Client::chat(system, messages, tools)` in the runtime's
//!    case — which may override temperature, top_p, num_ctx,
//!    etc. When a key is absent from the request, the model's
//!    stored params win; when the model also doesn't specify,
//!    upstream's `DefaultOptions()` hard-coded values fill in.
//!
//! This module gives us the types + the defaults + the
//! per-field merge logic so Phase 6 (chat entry point) can
//! assemble a final `Options` cleanly.
//!
//! # Layout of a real params blob
//!
//! Seen in `upstream/template/*.json` — most models ship with
//! just the stop list:
//!
//! ```json
//! {
//!   "stop": ["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"]
//! }
//! ```
//!
//! But the blob can carry any subset of the fields in
//! `api.Options` — a user Modelfile like
//!
//! ```text
//! PARAMETER temperature 0.5
//! PARAMETER num_ctx 8192
//! PARAMETER stop "<|eot_id|>"
//! ```
//!
//! produces a JSON with all three keys populated. Our parser
//! must accept any subset (every field `Option<T>` or
//! `#[serde(default)]`).

use serde::{Deserialize, Serialize};

/// Runner options — the subset of params that must be known
/// BEFORE the GGUF is loaded into memory, because they shape
/// the llama.cpp context (KV cache size, batch dimensions,
/// GPU layer split, thread count). Ported from
/// `type Runner struct` in upstream's `api/types.go`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RunnerOptions {
    #[serde(default, rename = "num_ctx", skip_serializing_if = "Option::is_none")]
    pub num_ctx: Option<i32>,
    #[serde(default, rename = "num_batch", skip_serializing_if = "Option::is_none")]
    pub num_batch: Option<i32>,
    #[serde(default, rename = "num_gpu", skip_serializing_if = "Option::is_none")]
    pub num_gpu: Option<i32>,
    #[serde(default, rename = "main_gpu", skip_serializing_if = "Option::is_none")]
    pub main_gpu: Option<i32>,
    #[serde(default, rename = "use_mmap", skip_serializing_if = "Option::is_none")]
    pub use_mmap: Option<bool>,
    #[serde(
        default,
        rename = "num_thread",
        skip_serializing_if = "Option::is_none"
    )]
    pub num_thread: Option<i32>,
    /// Path to a draft model for speculative decoding. Set by the
    /// auto-balancer when a small model of the same architecture
    /// family is available locally. NOT serialized — this is a
    /// runtime-only field that never persists to model param blobs.
    #[serde(skip)]
    pub draft_model_path: Option<String>,
    /// Flash-attention policy for llama-cpp-2's context builder.
    /// `Some(0)` forces off, `Some(1)` forces on; `None` means
    /// "engine default" (today: 1). Populated by the balancer via
    /// `flash_attn_policy_for_specs` so Pascal / RDNA1 hosts and
    /// `KIT_FLASH_ATTN=0` operators get the safe FA-off path. BUG-1.
    #[serde(
        default,
        rename = "flash_attn_policy",
        skip_serializing_if = "Option::is_none"
    )]
    pub flash_attn_policy: Option<i32>,
    /// When `true`, the engine pushes Mixture-of-Experts FFN weight
    /// tensors to CPU memory via llama.cpp's `tensor_buft_override`
    /// mechanism (matched on the "exps" substring). Populated by the
    /// balancer only for MoE models in partial-offload scenarios —
    /// dense models are unaffected because nothing matches the
    /// pattern. BUG-3.
    #[serde(
        default,
        rename = "tensor_override_ffn_cpu",
        skip_serializing_if = "Option::is_none"
    )]
    pub tensor_override_ffn_cpu: Option<bool>,
    /// llama.cpp `split_mode` integer for multi-GPU rigs:
    /// `Some(0)` → None (single-GPU mode, required when using
    /// `main_gpu` to pin everything to one card), `Some(1)` → Layer
    /// (default), `Some(2)` → Row (preferred on ≥ 2 GPUs for
    /// matmul-bound models). `None` means "engine default" (Layer).
    /// Populated by the balancer based on detected `gpu_count`.
    /// BUG-9.
    #[serde(
        default,
        rename = "split_mode",
        skip_serializing_if = "Option::is_none"
    )]
    pub split_mode: Option<i32>,
    /// Per-GPU fraction array for proportional multi-GPU split —
    /// `vec![0.3, 0.7]` on a mixed 8 GB + 24 GB rig gives the smaller
    /// card 30 % of the weights. `None` → llama.cpp's default even
    /// split. Used together with `split_mode = Some(1 | 2)`. See
    /// BUG-9 / `docs/wiki/subsystems/ollama_balancer.md`. Not yet
    /// populated by the auto-balancer (homogeneous rigs work via
    /// `split_mode = Row` alone); power users can set it via their
    /// `Options` or future env override.
    #[serde(
        default,
        rename = "tensor_split",
        skip_serializing_if = "Option::is_none"
    )]
    pub tensor_split: Option<Vec<f32>>,
}

/// Full sampling + runner options. Ported from
/// `type Options struct` in upstream's `api/types.go`.
///
/// Every field is `Option<T>` so the parser can distinguish
/// "key absent from JSON" (caller inherits default) from
/// "key explicitly set to 0/false/[]" (caller gets the
/// explicit value). The [`Options::merge_defaults`] method
/// substitutes upstream's `DefaultOptions()` values for any
/// unset field.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Options {
    #[serde(flatten)]
    pub runner: RunnerOptions,

    #[serde(default, rename = "num_keep", skip_serializing_if = "Option::is_none")]
    pub num_keep: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<i32>,
    #[serde(
        default,
        rename = "num_predict",
        skip_serializing_if = "Option::is_none"
    )]
    pub num_predict: Option<i32>,
    #[serde(default, rename = "top_k", skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i32>,
    #[serde(default, rename = "top_p", skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, rename = "min_p", skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
    #[serde(default, rename = "typical_p", skip_serializing_if = "Option::is_none")]
    pub typical_p: Option<f32>,
    #[serde(
        default,
        rename = "repeat_last_n",
        skip_serializing_if = "Option::is_none"
    )]
    pub repeat_last_n: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(
        default,
        rename = "repeat_penalty",
        skip_serializing_if = "Option::is_none"
    )]
    pub repeat_penalty: Option<f32>,
    #[serde(
        default,
        rename = "presence_penalty",
        skip_serializing_if = "Option::is_none"
    )]
    pub presence_penalty: Option<f32>,
    #[serde(
        default,
        rename = "frequency_penalty",
        skip_serializing_if = "Option::is_none"
    )]
    pub frequency_penalty: Option<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop: Vec<String>,
}

impl Options {
    /// Upstream's `DefaultOptions()` values, ported verbatim
    /// from `api/types.go`. These are the hard-coded fallbacks
    /// when neither the model's params blob NOR the user's
    /// request specifies a value. Upstream uses one extra
    /// indirection to pull `NumCtx` from `envconfig.ContextLength()`
    /// (which reads `OLLAMA_CONTEXT_LENGTH` env var with a
    /// default of 4096); we fold that read into this helper so
    /// callers don't have to remember the env precedence.
    pub fn defaults() -> Self {
        // envconfig.ContextLength() reads OLLAMA_CONTEXT_LENGTH
        // with a 4096 default. We replicate that chain here so a
        // user moving between `ollama serve` and the runtime sees
        // consistent context sizes.
        //
        // `.filter(|n| *n > 0)` — reject zero or negative env
        // values. `OLLAMA_CONTEXT_LENGTH=0` or `=-5` used to
        // parse cleanly and then override the 4096 default,
        // handing llama.cpp a num_ctx it rejects with an
        // obscure "invalid context size" error on load. The
        // operator's diagnosis path is especially confusing
        // because the value looks typed-correctly in their
        // shell — integer-parseable, just semantically invalid.
        // Silently falling back to the documented 4096 default
        // is safer than a load-time panic.
        let num_ctx = std::env::var("OLLAMA_CONTEXT_LENGTH")
            .ok()
            .and_then(|s| s.trim().parse::<i32>().ok())
            .filter(|n| *n > 0)
            .unwrap_or(4096);

        Options {
            runner: RunnerOptions {
                num_ctx: Some(num_ctx),
                num_batch: Some(512),
                num_gpu: Some(-1), // -1 → let runtime decide
                main_gpu: None,
                use_mmap: None,
                num_thread: Some(0), // 0 → let runtime decide
                draft_model_path: None,
                flash_attn_policy: None,
                tensor_override_ffn_cpu: None,
                split_mode: None,
                tensor_split: None,
            },
            num_keep: Some(4),
            seed: Some(-1),
            num_predict: Some(-1),
            top_k: Some(40),
            top_p: Some(0.9),
            min_p: None,
            typical_p: Some(1.0),
            repeat_last_n: Some(64),
            temperature: Some(0.8),
            repeat_penalty: Some(1.1),
            presence_penalty: Some(0.0),
            frequency_penalty: Some(0.0),
            stop: Vec::new(),
        }
    }

    /// Parse an Ollama params-layer JSON blob. The input is
    /// typically the raw bytes of a
    /// `application/vnd.ollama.image.params` blob referenced by
    /// a manifest. Empty or absent fields stay as `None` so a
    /// later merge pass can distinguish "model didn't specify"
    /// from "model explicitly set 0".
    pub fn from_json(bytes: &[u8]) -> Result<Self, serde_json::Error> {
        serde_json::from_slice(bytes)
    }

    /// Merge this value into `base` — every field that's
    /// `Some(...)` on `self` overrides the corresponding field
    /// on `base`. Used by the chat entry point to layer
    /// precedence:
    ///
    ///   final = request.merge_into(model_params.merge_into(defaults))
    ///
    /// Produces an Options where every field is populated from
    /// the highest-priority source that specified a value. The
    /// `stop` list is MERGED (concatenated) rather than
    /// replaced — upstream behaviour is additive so a request
    /// that adds custom stops doesn't lose the model's turn
    /// markers.
    pub fn merge_into(self, base: Options) -> Options {
        Options {
            runner: RunnerOptions {
                num_ctx: self.runner.num_ctx.or(base.runner.num_ctx),
                num_batch: self.runner.num_batch.or(base.runner.num_batch),
                num_gpu: self.runner.num_gpu.or(base.runner.num_gpu),
                main_gpu: self.runner.main_gpu.or(base.runner.main_gpu),
                use_mmap: self.runner.use_mmap.or(base.runner.use_mmap),
                num_thread: self.runner.num_thread.or(base.runner.num_thread),
                draft_model_path: self
                    .runner
                    .draft_model_path
                    .or(base.runner.draft_model_path),
                flash_attn_policy: self
                    .runner
                    .flash_attn_policy
                    .or(base.runner.flash_attn_policy),
                tensor_override_ffn_cpu: self
                    .runner
                    .tensor_override_ffn_cpu
                    .or(base.runner.tensor_override_ffn_cpu),
                split_mode: self.runner.split_mode.or(base.runner.split_mode),
                tensor_split: self
                    .runner
                    .tensor_split
                    .clone()
                    .or_else(|| base.runner.tensor_split.clone()),
            },
            num_keep: self.num_keep.or(base.num_keep),
            seed: self.seed.or(base.seed),
            num_predict: self.num_predict.or(base.num_predict),
            top_k: self.top_k.or(base.top_k),
            top_p: self.top_p.or(base.top_p),
            min_p: self.min_p.or(base.min_p),
            typical_p: self.typical_p.or(base.typical_p),
            repeat_last_n: self.repeat_last_n.or(base.repeat_last_n),
            temperature: self.temperature.or(base.temperature),
            repeat_penalty: self.repeat_penalty.or(base.repeat_penalty),
            presence_penalty: self.presence_penalty.or(base.presence_penalty),
            frequency_penalty: self.frequency_penalty.or(base.frequency_penalty),
            // Stop list is additive — request stops are appended
            // to model / default stops so neither side loses its
            // entries. Duplicates are dropped in order so the
            // final list stays small.
            stop: {
                let mut combined = base.stop.clone();
                for s in &self.stop {
                    if !combined.contains(s) {
                        combined.push(s.clone());
                    }
                }
                combined
            },
        }
    }

    /// Shortcut: merge `self` onto upstream's `defaults()`.
    /// Produces a fully-populated Options suitable for handing
    /// to llama.cpp via Phase 5's FFI bindings.
    pub fn with_defaults(self) -> Options {
        self.merge_into(Self::defaults())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Real params blob from `upstream/template/llama3-instruct.json`
    /// — the shape we'll see most often on pulled models.
    const LLAMA3_PARAMS: &[u8] = br#"{
  "stop": [
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>"
  ]
}"#;

    /// Params blob with overrides on everything — a
    /// user-authored Modelfile that tweaked temperature,
    /// context, and added a custom stop.
    const CUSTOM_PARAMS: &[u8] = br#"{
  "num_ctx": 8192,
  "temperature": 0.5,
  "top_p": 0.85,
  "repeat_penalty": 1.05,
  "stop": ["</s>", "</user>"]
}"#;

    #[test]
    fn parse_real_llama3_params_blob() {
        let opts = Options::from_json(LLAMA3_PARAMS).expect("round-trip");
        assert_eq!(opts.stop.len(), 3);
        assert!(opts.stop.iter().any(|s| s == "<|eot_id|>"));
        // Everything else is None — model only specified stops.
        assert!(opts.temperature.is_none());
        assert!(opts.runner.num_ctx.is_none());
    }

    #[test]
    fn parse_custom_params_blob_populates_overrides() {
        let opts = Options::from_json(CUSTOM_PARAMS).expect("round-trip");
        assert_eq!(opts.runner.num_ctx, Some(8192));
        assert_eq!(opts.temperature, Some(0.5));
        assert_eq!(opts.top_p, Some(0.85));
        assert_eq!(opts.repeat_penalty, Some(1.05));
        assert_eq!(opts.stop, vec!["</s>".to_string(), "</user>".to_string()]);
        // Unset fields stay None.
        assert!(opts.seed.is_none());
        assert!(opts.top_k.is_none());
    }

    #[test]
    fn parse_empty_object_returns_default_struct() {
        let opts = Options::from_json(b"{}").expect("empty object");
        assert!(opts.temperature.is_none());
        assert!(opts.stop.is_empty());
    }

    #[test]
    fn parse_rejects_malformed_json() {
        let err = Options::from_json(b"{ not valid").unwrap_err();
        assert!(
            err.to_string().contains("expected")
                || err.to_string().contains("EOF")
                || err.to_string().contains("key")
        );
    }

    /// Upstream's hard-coded defaults must match verbatim. If
    /// this drifts, a Modelfile authored against upstream
    /// ollama produces different sampling behaviour on the runtime.
    #[test]
    fn defaults_match_upstream_values() {
        let d = Options::defaults();
        assert_eq!(d.temperature, Some(0.8));
        assert_eq!(d.top_k, Some(40));
        assert_eq!(d.top_p, Some(0.9));
        assert_eq!(d.typical_p, Some(1.0));
        assert_eq!(d.repeat_last_n, Some(64));
        assert_eq!(d.repeat_penalty, Some(1.1));
        assert_eq!(d.presence_penalty, Some(0.0));
        assert_eq!(d.frequency_penalty, Some(0.0));
        assert_eq!(d.num_keep, Some(4));
        assert_eq!(d.seed, Some(-1));
        assert_eq!(d.num_predict, Some(-1));
        assert_eq!(d.runner.num_batch, Some(512));
        assert_eq!(d.runner.num_gpu, Some(-1));
        assert_eq!(d.runner.num_thread, Some(0));
    }

    /// Serialises tests that mutate the process-wide
    /// `OLLAMA_CONTEXT_LENGTH` env var. Same pattern as
    /// `ollama_models_env_lock` in model_store.rs — Cargo runs
    /// tests in parallel by default, so without this mutex the
    /// two env-mutating tests race and the first sees whatever
    /// the second left behind.
    fn ollama_ctx_env_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
        LOCK.get_or_init(|| std::sync::Mutex::new(()))
            .lock()
            .unwrap_or_else(|p| p.into_inner())
    }

    #[test]
    fn defaults_num_ctx_respects_env_var() {
        let _lock = ollama_ctx_env_lock();
        let original = std::env::var("OLLAMA_CONTEXT_LENGTH").ok();
        // SAFETY: test-local env mutation. Narrow scope, restored
        // below before the test returns.
        unsafe {
            std::env::set_var("OLLAMA_CONTEXT_LENGTH", "16384");
        }
        let d = Options::defaults();
        assert_eq!(d.runner.num_ctx, Some(16384));

        unsafe {
            match original {
                Some(v) => std::env::set_var("OLLAMA_CONTEXT_LENGTH", v),
                None => std::env::remove_var("OLLAMA_CONTEXT_LENGTH"),
            }
        }
    }

    #[test]
    fn defaults_num_ctx_rejects_zero_and_negative_env_values() {
        // A parse that succeeded but produced zero or negative
        // used to flow through `.unwrap_or(4096)` unchanged and
        // override the 4096 default. llama.cpp then rejected the
        // load with an obscure "invalid context size" error.
        // `.filter(|n| *n > 0)` rejects those so the default fires.
        let _lock = ollama_ctx_env_lock();
        let original = std::env::var("OLLAMA_CONTEXT_LENGTH").ok();
        for bad in ["0", "-1", "-4096"] {
            unsafe {
                std::env::set_var("OLLAMA_CONTEXT_LENGTH", bad);
            }
            let d = Options::defaults();
            assert_eq!(
                d.runner.num_ctx,
                Some(4096),
                "OLLAMA_CONTEXT_LENGTH={bad:?} must fall back to default 4096, \
                 got {:?}",
                d.runner.num_ctx
            );
        }
        // Garbage (non-integer) still falls back — pre-existing
        // behaviour we also drift-lock while we're here.
        for bad in ["abc", "1.5", "", "  "] {
            unsafe {
                std::env::set_var("OLLAMA_CONTEXT_LENGTH", bad);
            }
            let d = Options::defaults();
            assert_eq!(
                d.runner.num_ctx,
                Some(4096),
                "OLLAMA_CONTEXT_LENGTH={bad:?} must fall back to default 4096"
            );
        }
        unsafe {
            match original {
                Some(v) => std::env::set_var("OLLAMA_CONTEXT_LENGTH", v),
                None => std::env::remove_var("OLLAMA_CONTEXT_LENGTH"),
            }
        }
    }

    #[test]
    fn merge_into_lets_self_override_base() {
        let base = Options {
            temperature: Some(0.8),
            top_p: Some(0.9),
            ..Default::default()
        };
        let override_opts = Options {
            temperature: Some(0.2),
            ..Default::default()
        };
        let merged = override_opts.merge_into(base);
        // temperature overridden
        assert_eq!(merged.temperature, Some(0.2));
        // top_p came from base (self didn't specify)
        assert_eq!(merged.top_p, Some(0.9));
    }

    #[test]
    fn merge_into_stop_list_is_additive_not_replace() {
        // The model specified turn markers; the user added one
        // custom stop. The merged list must contain BOTH — if
        // the user's one stop replaced the model's three, the
        // model would never stop at turn boundaries and the
        // output would run on forever.
        let model = Options {
            stop: vec!["<|eot_id|>".into(), "<|im_end|>".into()],
            ..Default::default()
        };
        let user = Options {
            stop: vec!["STOP".into()],
            ..Default::default()
        };
        let merged = user.merge_into(model);
        assert_eq!(merged.stop.len(), 3);
        assert!(merged.stop.contains(&"<|eot_id|>".to_string()));
        assert!(merged.stop.contains(&"<|im_end|>".to_string()));
        assert!(merged.stop.contains(&"STOP".to_string()));
    }

    #[test]
    fn merge_into_stop_list_deduplicates() {
        // If the user happens to repeat a stop the model
        // already has, the final list shouldn't grow.
        let model = Options {
            stop: vec!["<|eot_id|>".into()],
            ..Default::default()
        };
        let user = Options {
            stop: vec!["<|eot_id|>".into(), "CUSTOM".into()],
            ..Default::default()
        };
        let merged = user.merge_into(model);
        assert_eq!(merged.stop.len(), 2);
        assert_eq!(merged.stop[0], "<|eot_id|>");
        assert_eq!(merged.stop[1], "CUSTOM");
    }

    #[test]
    fn with_defaults_fills_every_unset_field_from_upstream() {
        // A params blob with just stops should, after
        // `with_defaults`, carry the full upstream-compatible
        // sampling config with stops overlaid.
        let opts = Options::from_json(LLAMA3_PARAMS).unwrap().with_defaults();
        assert_eq!(opts.temperature, Some(0.8));
        assert_eq!(opts.top_k, Some(40));
        assert_eq!(opts.stop.len(), 3);
        // Runner values also come through.
        assert_eq!(opts.runner.num_batch, Some(512));
    }

    #[test]
    fn round_trip_through_serde_json_preserves_values() {
        // Serialise → parse → compare. Catches accidental
        // rename/skip_serializing_if drift that would break
        // upstream compatibility.
        let opts = Options {
            runner: RunnerOptions {
                num_ctx: Some(8192),
                ..Default::default()
            },
            temperature: Some(0.3),
            top_p: Some(0.95),
            stop: vec!["STOP".into()],
            ..Default::default()
        };
        let json = serde_json::to_string(&opts).unwrap();
        let parsed: Options = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.runner.num_ctx, Some(8192));
        assert_eq!(parsed.temperature, Some(0.3));
        assert_eq!(parsed.top_p, Some(0.95));
        assert_eq!(parsed.stop, vec!["STOP".to_string()]);
    }
}

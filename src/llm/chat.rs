//! Chat assembly layer — the glue that turns a user-visible
//! model name + a conversation history into a single engine
//! call.
//!
//! # Pipeline
//!
//! ```text
//!   chat(store, engine, "llama3.2", messages, user_opts)
//!     │
//!     ├── store.load_manifest("llama3.2")
//!     │     → Manifest { layers: [model, template, params, system, ...] }
//!     │
//!     ├── read template blob  →  String (Go text/template body)
//!     ├── read params blob    →  Options (sampling knobs, may be empty)
//!     ├── read system blob    →  String (default system prompt, optional)
//!     │
//!     ├── user_opts.merge_into(model_params).with_defaults()
//!     │     → fully-populated Options
//!     │
//!     ├── engine.load(model_layer_path)
//!     │     → Ok(()) on success
//!     │
//!     ├── render_prompt(GenerateRequest { template, messages, system, opts })
//!     │     (done inside engine.generate via chat_template::render)
//!     │
//!     └── engine.generate(request)
//!           → GenerateResponse { content, stop_reason, tokens }
//! ```
//!
//! Everything above the engine call is pure Rust using Phases
//! 1-4's primitives. The engine boundary is a trait, so this
//! file can run end-to-end under NullEngine in tests — no
//! llama.cpp FFI required to verify the assembly.
//!
//! Phase 6b (next commit) wires this function into the runtime's
//! `api::Client::chat()` dispatch so the main agentic loop
//! routes through it when the selected model is Ollama-backed.

use super::chat_template::ChatMessage;
use super::engine::{EngineError, GenerateRequest, GenerateResponse, ModelEngine};
use super::manifest::{
    Manifest, MEDIA_TYPE_MODEL, MEDIA_TYPE_PARAMS, MEDIA_TYPE_SYSTEM, MEDIA_TYPE_TEMPLATE,
};
use super::model_store::{ModelStore, ModelStoreError};
use super::params::Options;

/// Errors from the chat assembly layer. Wraps every failure
/// mode of the stages it stitches together so the caller
/// (Phase 6b's `api::Client::chat` dispatch) can surface a
/// typed error back to the UI instead of a soup of sibling
/// errors.
#[derive(Debug)]
pub enum ChatError {
    /// The model name couldn't be resolved to a local manifest.
    /// Usually means the model hasn't been pulled yet.
    Store(ModelStoreError),
    /// The manifest parsed fine but it's missing the required
    /// model-layer blob (`application/vnd.ollama.image.model`).
    /// Shouldn't happen on a real ollama-pulled model — upstream
    /// creates that layer on every pull — but a hand-edited
    /// manifest could trigger it.
    MissingModelLayer { model_name: String },
    /// The manifest parsed fine but it's missing the required
    /// template layer (`application/vnd.ollama.image.template`).
    /// Some models bundle the template inside the GGUF metadata
    /// instead of a separate layer — when that's the case a
    /// future iteration should fall back to reading from the
    /// GGUF, but for this phase an absent layer is an error.
    MissingTemplateLayer { model_name: String },
    /// One of the blob files referenced by the manifest isn't
    /// on disk, or couldn't be read. Carries the layer name
    /// (e.g. `"template"`) so the operator knows which blob
    /// is missing.
    BlobRead {
        model_name: String,
        layer: &'static str,
        path: std::path::PathBuf,
        source: std::io::Error,
    },
    /// The params blob (`application/vnd.ollama.image.params`)
    /// existed but couldn't be parsed as JSON. Usually means a
    /// corrupt pull or a manually-edited params file.
    ParamsParse {
        model_name: String,
        source: serde_json::Error,
    },
    /// The template blob wasn't valid UTF-8. Upstream ollama
    /// writes templates as UTF-8 text, so this shouldn't
    /// happen on real files — a diagnostic for corrupt pulls.
    TemplateNotUtf8 { model_name: String },
    /// The engine itself returned an error (missing feature,
    /// load failure, inference error). Transparent passthrough
    /// so callers can pattern-match the underlying variant
    /// via `source()`.
    Engine(EngineError),
}

impl std::fmt::Display for ChatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Store(e) => write!(f, "model store: {e}"),
            Self::MissingModelLayer { model_name } => write!(
                f,
                "model {model_name:?} manifest is missing the required model layer"
            ),
            Self::MissingTemplateLayer { model_name } => write!(
                f,
                "model {model_name:?} has no chat template — neither the Ollama \
                 manifest's template layer nor the GGUF's `tokenizer.chat_template` \
                 metadata key is populated. Re-pull via upstream `ollama pull`, or \
                 pick a model whose GGUF was produced by a recent `convert_hf_to_gguf.py`."
            ),
            Self::BlobRead {
                model_name,
                layer,
                path,
                source,
            } => write!(
                f,
                "model {model_name:?}: failed to read {layer} blob at {}: {source}",
                path.display()
            ),
            Self::ParamsParse { model_name, source } => write!(
                f,
                "model {model_name:?}: params blob JSON parse error: {source}"
            ),
            Self::TemplateNotUtf8 { model_name } => {
                write!(f, "model {model_name:?}: template blob is not valid UTF-8")
            }
            Self::Engine(e) => write!(f, "engine: {e}"),
        }
    }
}

impl std::error::Error for ChatError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Store(e) => Some(e),
            Self::BlobRead { source, .. } => Some(source),
            Self::ParamsParse { source, .. } => Some(source),
            Self::Engine(e) => Some(e),
            _ => None,
        }
    }
}

impl From<ModelStoreError> for ChatError {
    fn from(e: ModelStoreError) -> Self {
        Self::Store(e)
    }
}

impl From<EngineError> for ChatError {
    fn from(e: EngineError) -> Self {
        Self::Engine(e)
    }
}

/// Resolve a model name end-to-end: read the manifest, read
/// the template / params / system blobs, merge options,
/// load the GGUF into the engine, and run a single
/// generation.
///
/// This is the one function Phase 6b needs to call from the runtime's
/// `api::Client::chat()` dispatch. Everything upstream (model
/// discovery, conversation state, tool_use round-tripping) is
/// the caller's responsibility; everything downstream
/// (tokenization, sampling, detokenization) is the engine's.
pub fn chat(
    store: &ModelStore,
    engine: &mut dyn ModelEngine,
    model_name: &str,
    messages: Vec<ChatMessage>,
    user_options: Options,
) -> Result<GenerateResponse, ChatError> {
    chat_with_cancel(store, engine, model_name, messages, user_options, None)
}

/// Cancellation-aware entry point for the chat flow. The legacy
/// [`chat`] wraps this with `cancel = None`; new callers
/// (primarily `NativeOllamaClient::chat` in
/// `src/api/ollama_native.rs`) hand in an `Arc<AtomicBool>` so
/// the engine's per-token loop can stop mid-generation when the
/// session is torn down.
///
/// Audit finding #15 rationale: without a cancellation hook, a
/// user closing the chat tab left `LlamaEngine::generate`
/// churning out tokens until it hit a natural stop — which
/// could take tens of seconds of GPU / CPU time per orphaned
/// request. Spamming a dead-session button would wedge the
/// tokio blocking pool indefinitely.
pub fn chat_with_cancel(
    store: &ModelStore,
    engine: &mut dyn ModelEngine,
    model_name: &str,
    messages: Vec<ChatMessage>,
    user_options: Options,
    cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
) -> Result<GenerateResponse, ChatError> {
    // ── 0. "Quantization as a variable" — balancer-driven model pick.
    //
    // Before loading anything, ask the balancer what model + quant
    // fits this hardware best (POLICY_MATRIX.md) and scan the local
    // model store for an installed match. When `KIT_AUTO_MODEL=1` is
    // set AND the current `model_name` doesn't match the
    // recommendation, swap it out for the installed variant — users
    // on a freshly-pulled 14B Q4 laptop running Qwen3.5-14B when the
    // balancer said "Qwen3.5-7B Q4_K_M for your 8 GB GPU" get the
    // right fit without editing configs.
    //
    // When `KIT_AUTO_MODEL` is off (default) we only LOG the
    // suggestion so nothing unexpected happens. User-facing surprise
    // of a silent swap is a worse default than missed optimisation.
    //
    // Errors below continue to reference the post-swap model name —
    // that's what actually failed to load; the operator looks at
    // the log line to see the swap happened.
    //
    // See `docs/wiki/subsystems/ollama_balancer.md`.
    let effective_name: std::borrow::Cow<'_, str> = {
        let specs = super::balancer::discover_hardware();
        match super::balancer::recommend_model_for_specs(&specs) {
            Some(ref rec) => match super::balancer::suggest_model_switch(model_name, rec) {
                Some(resolved) => {
                    let quant_match = if resolved.exact_quant {
                        "exact"
                    } else {
                        "family-only"
                    };
                    if super::balancer::auto_model_enabled() {
                        log::warn!(
                            target: "kit::ollama::balancer",
                            "KIT_AUTO_MODEL=1: switching from '{}' to '{}' for hardware fit (recommendation: '{}', {} quant match)",
                            model_name, resolved.model.display_name, rec, quant_match,
                        );
                        std::borrow::Cow::Owned(resolved.model.name)
                    } else {
                        log::info!(
                            target: "kit::ollama::balancer",
                            "balancer recommends '{}' for this hardware; locally installed as '{}' ({} quant match). Set KIT_AUTO_MODEL=1 to auto-switch.",
                            rec, resolved.model.display_name, quant_match,
                        );
                        std::borrow::Cow::Borrowed(model_name)
                    }
                }
                None => std::borrow::Cow::Borrowed(model_name),
            },
            None => std::borrow::Cow::Borrowed(model_name),
        }
    };
    // Shadow the parameter so every downstream reference uses the
    // effective name — switched when `KIT_AUTO_MODEL=1` or unchanged
    // otherwise. `effective_name` is held above so the `&str` stays
    // valid for the rest of the function.
    let model_name: &str = &effective_name;

    // ── 1. Load the manifest. ──
    let manifest = store.load_manifest(model_name)?;

    // ── 2. Locate the model layer. ──
    let model_layer =
        manifest
            .find_layer(MEDIA_TYPE_MODEL)
            .ok_or_else(|| ChatError::MissingModelLayer {
                model_name: model_name.to_string(),
            })?;

    // ── 3. Resolve the model blob to its on-disk path. ──
    let model_path = store
        .blob_path(&model_layer.digest)
        .ok_or_else(|| ChatError::BlobRead {
            model_name: model_name.to_string(),
            layer: "model",
            path: std::path::PathBuf::from(&model_layer.digest),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "unknown digest algorithm",
            ),
        })?;

    // ── 3b. GGUF header metadata — loaded once per chat turn and
    //         shared across step 4's template-fallback branch and
    //         step 7b's balancer. Pre-fix there were TWO separate
    //         `GgufMetadata::load` calls per turn for the
    //         template-absent path (one inside the fallback branch,
    //         one further down for the balancer) — the file is small
    //         (header only, a few KiB via BufReader) but the second
    //         open-read-parse was unambiguously wasted work.
    //         `None` on load failure; step 4's fallback branch and
    //         step 7b's balancer each gate on `Some(..)` before using
    //         any field, so a corrupt / unreadable GGUF degrades to
    //         the same error surfaces that the pre-refactor code
    //         produced (MissingTemplateLayer in step 4, skipped
    //         balancer tuning in step 7b).
    let metadata_opt = super::gguf::GgufMetadata::load(&model_path).ok();

    // ── 4. Obtain the chat template. Multi-stage fallback:
    //        a) Manifest template layer (preferred — upstream Ollama
    //           pull path writes one explicitly in Go-template format
    //           that our chat_template.rs parser understands).
    //        b) Built-in arch template table keyed on the GGUF's
    //           `general.architecture` + the model-name hint. Covers
    //           llama3 / qwen2 / mistral / phi3 / gemma / deepseek /
    //           llama2. This path handles every model that has no
    //           manifest template layer BUT uses a well-known chat
    //           format — which is the common case for Huggingface
    //           imports and models installed via
    //           `ollama_install_local_gguf`.
    //        c) GGUF-embedded `tokenizer.chat_template` key — last
    //           resort. Works only when the template happens to be
    //           Go-style (rare); the HuggingFace Jinja format that
    //           `convert_hf_to_gguf.py` actually writes trips
    //           chat_template.rs's parser, so we gate this path
    //           with `!looks_like_jinja`.
    //
    //      If none of the above yields a usable template, we surface
    //      the MissingTemplateLayer error with an actionable hint. ──
    let template = match manifest.find_layer(MEDIA_TYPE_TEMPLATE) {
        Some(template_layer) => {
            let template_path =
                store
                    .blob_path(&template_layer.digest)
                    .ok_or_else(|| ChatError::BlobRead {
                        model_name: model_name.to_string(),
                        layer: "template",
                        path: std::path::PathBuf::from(&template_layer.digest),
                        source: std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "unknown digest algorithm",
                        ),
                    })?;
            let bytes = std::fs::read(&template_path).map_err(|e| ChatError::BlobRead {
                model_name: model_name.to_string(),
                layer: "template",
                path: template_path.clone(),
                source: e,
            })?;
            String::from_utf8(bytes).map_err(|_| ChatError::TemplateNotUtf8 {
                model_name: model_name.to_string(),
            })?
        }
        None => {
            // No manifest template layer. Reuse the GGUF header
            // loaded in step 3b — it feeds both the arch name and
            // the strongest family-detection signal (the Jinja body
            // tokens identify the chat format unambiguously). If
            // the header itself was unreadable, we have nothing left
            // to fall back on.
            let meta = metadata_opt
                .as_ref()
                .ok_or_else(|| ChatError::MissingTemplateLayer {
                    model_name: model_name.to_string(),
                })?;
            let arch = meta.architecture().unwrap_or("");
            let embedded_jinja = meta.chat_template();

            // b) Built-in table — Jinja body inspection wins, then
            //    name hint, then arch hint. See
            //    builtin_templates::builtin_template_for for the
            //    full decision tree.
            if let Some(builtin) = super::builtin_templates::builtin_template_for(
                arch,
                Some(model_name),
                embedded_jinja,
            ) {
                builtin.to_string()
            } else if let Some(embedded) = embedded_jinja {
                // c) GGUF-embedded template — only safe if it's NOT
                //    Jinja. Our Go-template parser will choke on
                //    `{% if %}` / bracket indexing / string-concat,
                //    so a Jinja template here means we have no way
                //    to render it and should surface a clear error.
                if !embedded.trim().is_empty()
                    && !super::builtin_templates::looks_like_jinja(embedded)
                {
                    embedded.to_string()
                } else {
                    // `trim().is_empty()` — a GGUF with
                    // `tokenizer.chat_template = "   "` would
                    // otherwise be mistaken for "has a template"
                    // and end up rendering an empty-output prompt
                    // that breaks every downstream step. Same
                    // whitespace-only edge that the system-string
                    // sweep (567803c / 479b8e3 / 8d4d15f / d86dc58 /
                    // 4ef716a / fd2a7ea) fixed elsewhere.
                    return Err(ChatError::MissingTemplateLayer {
                        model_name: model_name.to_string(),
                    });
                }
            } else {
                return Err(ChatError::MissingTemplateLayer {
                    model_name: model_name.to_string(),
                });
            }
        }
    };

    // ── 5. Read the params blob if present (optional layer). ──
    let model_params = read_optional_params(store, &manifest, model_name)?;

    // ── 6. Read the system prompt blob if present (optional). ──
    let model_default_system = read_optional_system(store, &manifest, model_name)?;

    // ── 7. Merge the three precedence layers into a fully-
    //      populated Options:
    //        user_options → model_params → upstream defaults. ──
    let mut options = user_options.merge_into(model_params).with_defaults();

    // ── 7a. (metadata_opt was loaded in step 3b and is reused by
    //         both step 4's template-fallback branch above and
    //         step 7b's balancer below — no per-turn duplicate
    //         GGUF open.) ──

    // The legacy host carried a "persona/cartridge active?" check here that
    // injected character dossier into the system prompt. local-llm-runtime is
    // host-agnostic — callers (Grinhaven, etc.) inject their own
    // system prompt via `req.system_prompt`. Persona is hardcoded
    // false; min_ctx hint below stays at the cheaper default.
    let persona_active = false;

    // When a cartridge is active, its `system_prompt.md` and
    // `character/sheet.json` become THE system prompt — that's how
    // a cartridge "plays a role" at the model layer. Without this,
    // switching cartridges only changes the CLI-agent system prompt;
    // the underlying ollama-generate request still sees the bare
    // model-layer system blob, so the model has no idea which
    // character it's meant to embody. Cartridge system_prompt.md
    // wins over the model's default_system blob (author-over-model
    // precedence); sheet.json is appended after the prompt.md body
    // as a character dossier the model uses for emotional memory.
    //
    // Stanislavski actor preamble is prepended at the engine layer
    // (`engine.rs::inject_stanislavski_preamble`) for every model,
    // so we don't duplicate it here — this block carries only the
    // role, not the acting framing.
    let default_system = model_default_system.clone();

    // ── 7b. Hardware Auto-Balancer ──
    // If the user didn't explicitly ask for a specific GPU layer count
    // (or said "all" via -1), let the balancer decide based on the
    // Enhanced auto-balancer: compute a full HardwareProfile that
    // tunes num_gpu + num_ctx + num_batch + num_thread + use_mmap
    // based on detected hardware tier. The profile is cached after
    // the first call so this is a couple of nanoseconds on
    // subsequent chat requests.
    if options.runner.num_gpu.is_none() || options.runner.num_gpu == Some(-1) {
        if let Some(ref metadata) = metadata_opt {
            let file_size = std::fs::metadata(&model_path).map(|m| m.len()).unwrap_or(0);
            // BUG-12: pass persona_active + min_ctx as hints so the
            // balancer can factor them into its budget math instead of
            // having `chat.rs` floor above the balancer's fit limit
            // and OOM at load time. See
            // `docs/wiki/subsystems/ollama_balancer.md`.
            let profile = super::balancer::compute_hardware_profile_with_hints(
                metadata,
                file_size,
                super::balancer::BalancerHints {
                    persona_active,
                    min_ctx: if persona_active { 4096 } else { 512 },
                },
            );

            // Log the full profile so the operator knows what the
            // balancer decided. Target matches the balancer module's
            // own log target so `grep "kit::ollama::balancer"` in
            // kit.jsonl catches both the per-knob decisions emitted
            // inside `compute_hardware_profile` AND these note
            // rollups emitted at the chat layer.
            //
            // Dedup per-note so a 50-turn session against the same
            // model logs each note once, not 50 times. Same
            // once-per-unique-value pattern as
            // `balancer::announce_env_override_once`. The notes
            // encode the full decision state (tier / knobs /
            // draft / kv_per_token), so identical notes from
            // repeat calls are pure redundancy.
            {
                use std::collections::HashSet;
                use std::sync::{Mutex, OnceLock};
                static LOGGED_NOTES: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
                let set = LOGGED_NOTES.get_or_init(|| Mutex::new(HashSet::new()));
                let mut guard = set.lock().unwrap_or_else(|e| e.into_inner());
                for note in &profile.notes {
                    if guard.insert(note.clone()) {
                        log::info!(target: "kit::ollama::balancer", "balancer: {note}");
                    }
                }
            }

            // Apply profile fields. The defaults from
            // Options::defaults() pre-populate num_ctx=4096,
            // num_batch=512, num_thread=0 — so is_none() never
            // fires. Instead we check against the KNOWN default
            // values: if the user/model didn't explicitly change
            // them, the balancer's adaptive value wins.
            options.runner.num_gpu = Some(profile.num_gpu);

            // num_ctx: default is 4096 or OLLAMA_CONTEXT_LENGTH.
            // If it's still at that default, the balancer's
            // budget-aware value is strictly better. `.trim()` before
            // parse so a whitespace-padded env value (common with
            // `.env` loaders or shell `export OLLAMA_CONTEXT_LENGTH=8192`
            // that accidentally picks up a trailing space) doesn't
            // silently fall back to the hardcoded 4096.
            //
            // Pre-BUG-12 this path also floored at 4096 when a persona
            // was active, which bypassed the balancer's budget and
            // OOM'd at load on Potato/Laptop hardware. The min_ctx
            // hint above lets the balancer be honest about feasibility
            // (warns + notes when persona can't fully fit); trust
            // `profile.num_ctx` directly.
            let ctx_default = std::env::var("OLLAMA_CONTEXT_LENGTH")
                .ok()
                .and_then(|s| s.trim().parse::<i32>().ok())
                .unwrap_or(4096);
            if options.runner.num_ctx == Some(ctx_default) || options.runner.num_ctx.is_none() {
                options.runner.num_ctx = Some(profile.num_ctx as i32);
            }

            // num_batch: default is 512. Replace with tier-aware.
            if options.runner.num_batch == Some(512) || options.runner.num_batch.is_none() {
                options.runner.num_batch = Some(profile.num_batch as i32);
            }

            // num_thread: default is 0 (auto). Replace with
            // tier-aware count that reserves a core on weak CPUs.
            if options.runner.num_thread == Some(0) || options.runner.num_thread.is_none() {
                options.runner.num_thread = Some(profile.num_thread as i32);
            }

            // use_mmap: default is None. Set based on tier.
            if options.runner.use_mmap.is_none() {
                options.runner.use_mmap = Some(profile.use_mmap);
            }

            // flash_attn_policy: the balancer picks 0 on CPU-only /
            // Intel-shared iGPU hosts and honours `KIT_FLASH_ATTN`
            // env overrides. Apply when the caller hasn't explicitly
            // pinned a value — a user who sets `flash_attn_policy`
            // in their Options should keep it. See BUG-1 /
            // `docs/wiki/subsystems/ollama_balancer.md`.
            if options.runner.flash_attn_policy.is_none() {
                options.runner.flash_attn_policy = Some(profile.flash_attn_policy);
            }

            // tensor_override_ffn_cpu: BUG-3. Balancer sets this only
            // for MoE models in partial-offload scenarios; dense
            // models get `false` and no-op. Caller override wins.
            if options.runner.tensor_override_ffn_cpu.is_none() {
                options.runner.tensor_override_ffn_cpu = Some(profile.tensor_override_ffn_cpu);
            }

            // split_mode + main_gpu: BUG-9. Multi-GPU: balancer sets
            // split_mode=Row + main_gpu=0 when ≥ 2 GPUs are detected
            // and the caller didn't pin their own values. Single-GPU
            // rigs get None and llama.cpp's default (Layer) applies.
            if options.runner.split_mode.is_none() {
                options.runner.split_mode = profile.split_mode;
            }
            if options.runner.main_gpu.is_none() {
                options.runner.main_gpu = profile.main_gpu;
            }

            // Draft model for speculative decoding. Only apply
            // the balancer's auto-detected choice when the caller
            // didn't supply one explicitly — a user who passed
            // `--draft-model /specific/path` on the CLI, or who
            // set `runner.draft_model_path` in their Options,
            // should keep THEIR choice intact. Pre-fix the
            // balancer's auto-detection silently overwrote
            // explicit user choice.
            if options.runner.draft_model_path.is_none() {
                if let Some(ref dp) = profile.draft_model_path {
                    options.runner.draft_model_path = Some(dp.to_string_lossy().to_string());
                }
            }
        }
    }

    // Apply roleplay-optimized inference params unconditionally.
    // Ena is a roleplay app — every backend model wants the same
    // creativity / anti-repetition knob set so that a persona reply
    // doesn't come out as vanilla-assistant prose. The helper still
    // honours explicit user overrides (fields already set to
    // non-default values pass through untouched).
    // BUG-13 (per-model sampler fine-tune): use the arch-aware
    // wrapper so Qwen3 / Llama-3 / Gemma-3 / Mistral each get their
    // model-card-recommended sampling values on top of Ena's
    // roleplay defaults. Unknown architectures pass through with
    // Ena defaults only. See `docs/wiki/subsystems/ollama_balancer.md`.
    let arch_for_presets: Option<String> = metadata_opt
        .as_ref()
        .and_then(|m| m.architecture().map(|s| s.to_string()));
    apply_roleplay_presets_with_arch(&mut options, arch_for_presets.as_deref());

    // ── 8. Load the model into the engine. ──
    engine.load(&model_path, &options.runner)?;

    // ── 9. Inject the model's bundled system prompt at the head
    //      of the message list when the caller hasn't supplied
    //      one of their own. Most modern chat templates take the
    //      `{{ range .Messages }}` branch whenever messages is
    //      non-empty and IGNORE the top-level `.System` field in
    //      that branch — so without this, a model's shipped
    //      system prompt (the `application/vnd.ollama.image.system`
    //      layer) would be silently dropped on every multi-turn
    //      call. Upstream Ollama's Go runner does the same
    //      prepend before template rendering.
    let messages = inject_default_system(messages, &default_system);

    // ── 10. Build the request and run inference. ──
    let request = GenerateRequest {
        template,
        messages,
        default_system,
        options,
        cancel,
        on_token: None,
    };
    let mut response = engine.generate(&request)?;

    // Post-process: strip <think>...</think> and <actor_mind>...</actor_mind>
    // tags from the visible output. Qwen3.5 generates <think> blocks by
    // default (thinking mode); our Stanislavski prompt also requests
    // <actor_mind> for internal character analysis. Neither should be
    // visible to the user — the actor's inner work stays backstage.
    response.content = strip_hidden_tags(&response.content);

    Ok(response)
}

/// Strip every internal-reasoning wrapper block from the model's
/// output — the user should only see the visible response, not
/// the reasoning the model did to produce it.
///
/// Covers two wrapper families:
///
///   * Qwen3-family native-thinking tags: `<think>` / `</think>`,
///     `<thinking>` / `</thinking>`, `<|think|>` / `<|/think|>`,
///     `<|thinking|>` / `<|/thinking|>`, `<|think_start|>` /
///     `<|think_end|>`, `<|thought|>` / `<|/thought|>`,
///     `<|reasoning|>` / `<|/reasoning|>`, `<|cot|>` / `<|/cot|>`,
///     `<|chain_of_thought|>` / `<|/chain_of_thought|>`. The
///     engine's sampler-level ban + close-tag stop words catch
///     these at generation time; this is belt-7 post-processing
///     for the narrow case where the bans didn't arm (non-single-
///     token vocab) and the model emitted one anyway.
///   * Stanislavski `<actor_mind>` / `</actor_mind>` — our
///     deliberate replacement wrapper for native reasoning, also
///     internal and also never shown to the user.
///
/// For each wrapper, strip matched open/close pairs. When an
/// open tag appears without a matching close (ran out of output
/// tokens mid-block), truncate the remainder so the user doesn't
/// see the half-open reasoning. Trims leading/trailing whitespace
/// at the end so the cleaned output looks natural.
pub(crate) fn strip_hidden_tags(raw: &str) -> String {
    fn looks_like_plaintext_scratchpad(text: &str) -> bool {
        let trimmed = text.trim();
        if trimmed.len() < 120 {
            return false;
        }

        let lower = trimmed.to_ascii_lowercase();
        let lines = trimmed
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .collect::<Vec<_>>();
        let bullet_lines = lines
            .iter()
            .filter(|line| {
                line.starts_with('*')
                    || line.starts_with('-')
                    || line.starts_with('+')
                    || line.chars().next().is_some_and(|ch| ch.is_ascii_digit())
                        && (line.contains(". ") || line.contains(") "))
            })
            .count();
        let labelled_meta_fields = [
            "action:",
            "dialogue:",
            "persona:",
            "narrator:",
            "hook:",
            "pressure:",
            "leverage:",
            "aftermath:",
            "response strategy:",
            "response mode:",
        ]
        .iter()
        .filter(|needle| lower.contains(**needle))
        .count();
        let meta_markers = [
            "current scene",
            "scene summary",
            "authored response anchor",
            "adventure pressure",
            "world governance",
            "runtime brief",
            "dynamic hints",
            "hero profile",
            "drafting response",
            "internal thought",
            "external response",
            "does it fit",
            "the user is",
            "the user wants",
            "the user invites",
            "i should",
            "i need to",
            "first,",
            "first i",
            "then i",
            "must keep",
            "should keep",
            "stay diegetic",
            "avoid repetition",
            "{{sticker:",
            "sticker: `",
        ]
        .iter()
        .filter(|needle| lower.contains(**needle))
        .count();

        if bullet_lines >= 3 && (meta_markers >= 2 || labelled_meta_fields >= 2) {
            return true;
        }

        meta_markers + labelled_meta_fields >= 4
    }

    // Every (open, close) pair we strip. Order matters only for
    // the "unclosed open truncates remainder" semantics — a
    // pathological output with mixed wrappers gets stripped
    // iteratively; each pass peels off one wrapper family.
    const WRAPPER_PAIRS: &[(&str, &str)] = &[
        ("<think>", "</think>"),
        ("<thinking>", "</thinking>"),
        ("<|think|>", "<|/think|>"),
        ("<|thinking|>", "<|/thinking|>"),
        ("<|think_start|>", "<|think_end|>"),
        ("<|thought|>", "<|/thought|>"),
        ("<|reasoning|>", "<|/reasoning|>"),
        ("<|cot|>", "<|/cot|>"),
        ("<|chain_of_thought|>", "<|/chain_of_thought|>"),
        ("<actor_mind>", "</actor_mind>"),
        ("<scene_state_patch>", "</scene_state_patch>"),
        ("<scene_patch>", "</scene_patch>"),
    ];

    let mut text = raw.to_string();
    if let Some(first_wrapper_start) = WRAPPER_PAIRS
        .iter()
        .filter_map(|(open, _)| text.find(open))
        .min()
    {
        let prefix = &text[..first_wrapper_start];
        if looks_like_plaintext_scratchpad(prefix) {
            text = text[first_wrapper_start..].to_string();
        }
    }
    for (open, close) in WRAPPER_PAIRS {
        while let Some(start) = text.find(open) {
            // Search for close AFTER the open, not from the text's
            // beginning — prevents mis-matching a later close that
            // belongs to a different wrapper of the same family.
            let search_from = start + open.len();
            if let Some(rel_end) = text[search_from..].find(close) {
                let end_pos = search_from + rel_end + close.len();
                text.replace_range(start..end_pos, "");
            } else {
                // Unclosed open tag → truncate the remainder so
                // partial reasoning doesn't reach the user.
                text.truncate(start);
                break;
            }
        }
    }
    text.trim().to_string()
}

/// Prepend the model's bundled system prompt to `messages` when
/// the caller didn't supply a system entry of their own. A
/// caller-supplied system always wins — upstream precedence is
/// "user > model layer > nothing", and this helper respects
/// that by NOT touching messages when they already open with a
/// system role, regardless of whether `default_system` is
/// populated.
fn inject_default_system(mut messages: Vec<ChatMessage>, default_system: &str) -> Vec<ChatMessage> {
    // `trim().is_empty()` rather than `is_empty()` so a system
    // layer that happens to contain only whitespace (stray
    // trailing newline from a YAML heredoc, a blob that ended up
    // as `"\n"` after editing, etc.) doesn't inject a useless
    // `role=system` message with blank content. That would waste
    // 2-4 tokens per turn and can confuse strict ChatML parsers
    // that treat empty system turns as a protocol violation.
    if default_system.trim().is_empty() {
        return messages;
    }
    let has_system = messages.iter().any(|m| m.role == "system");
    if has_system {
        return messages;
    }
    // Trim on emit so the same-shape trim-gate just above and the
    // payload stay consistent. A system string that's legitimate
    // content wrapped in stray whitespace ("  you are helpful  \n"
    // from a file read with a trailing newline) otherwise shipped
    // padded — wasted tokens + whitespace that slightly biases
    // sampling. Same fix pattern as the dossier / anchor / session
    // fact paths earlier this session.
    messages.insert(
        0,
        ChatMessage {
            role: "system".to_string(),
            content: default_system.trim().to_string(),
        },
    );
    messages
}

/// Apply the roleplay-optimised sampling preset to `options` for
/// every generate call — Ena is a roleplay app and every backend
/// model wants the same creativity / anti-repetition knob set so a
/// persona reply doesn't come out as vanilla-assistant prose:
///
///   temperature    0.75 (vs upstream 0.8)
///   repeat_penalty 1.08 (vs upstream 1.1)
///   top_p          0.9  — already matches upstream, kept explicit
///   top_k          30   (vs upstream 40)
///   min_p          0.02 (vs upstream 0.0)
///
/// Each override only fires when the caller left the field unset
/// OR at the known upstream-default value — explicit user
/// configuration always wins.
fn apply_roleplay_presets(options: &mut Options) {
    if options.temperature.is_none() || options.temperature == Some(0.8) {
        options.temperature = Some(0.75);
    }
    if options.repeat_penalty.is_none() || options.repeat_penalty == Some(1.1) {
        options.repeat_penalty = Some(1.08);
    }
    if options.min_p.is_none() || options.min_p == Some(0.0) {
        options.min_p = Some(0.02);
    }
    if options.top_k.is_none() || options.top_k == Some(40) {
        options.top_k = Some(30);
    }
}

/// Per-model-family roleplay preset (BUG-13). Runs `apply_roleplay_presets`
/// first to lay down Ena's standard defaults, then applies upstream
/// model-card-recommended tweaks when the architecture is known and
/// the relevant field is still at Ena's default (an explicit user
/// override keeps its value).
///
/// Values come from each model family's HF / Ollama model card:
///
/// | Family            | top_k | min_p | temperature | Source |
/// |-------------------|-------|-------|-------------|--------|
/// | Qwen3 / Qwen3.5   | 20    | 0     | 0.7         | Alibaba Qwen3 tech report §Inference |
/// | Llama-3.x         | 30    | 0.05  | 0.7         | Meta Llama-3.1 model card |
/// | Gemma-2 / Gemma-3 | 64    | 0.05  | 1.0         | Google Gemma 3 tech report |
/// | Mistral / Mixtral | 40    | 0.03  | 0.7         | Mistral AI docs |
/// | DeepSeek          | 30 (default) — Ena default is fine per DeepSeek-V3 |
/// | (unknown arch)    | Ena defaults only (no tweaks)                      |
///
/// The comparisons below check against the value `apply_roleplay_presets`
/// just assigned — a user who set their own `top_k` or `min_p` via
/// Options keeps it untouched because the per-family branch skips
/// when the field != the Ena default.
fn apply_roleplay_presets_with_arch(options: &mut Options, arch: Option<&str>) {
    apply_roleplay_presets(options);
    let Some(a) = arch.map(|s| s.to_lowercase()) else {
        return;
    };
    // Qwen3 / Qwen3.5 family — Alibaba recommends lower top_k + no
    // min_p + cooler temperature for instruct / chat modes.
    if a.starts_with("qwen3") {
        if options.top_k == Some(30) {
            options.top_k = Some(20);
        }
        if options.min_p == Some(0.02) {
            options.min_p = Some(0.0);
        }
        if options.temperature == Some(0.75) {
            options.temperature = Some(0.7);
        }
    } else if a.starts_with("llama3") || a == "llama" {
        // Llama-3.x family — Meta's card explicitly recommends min_p
        // as a substitute for top_p. Keep Ena's top_k but lift min_p.
        if options.min_p == Some(0.02) {
            options.min_p = Some(0.05);
        }
        if options.temperature == Some(0.75) {
            options.temperature = Some(0.7);
        }
    } else if a.starts_with("gemma") {
        // Gemma 2/3 — Google's card uses a much larger top_k and
        // warmer temperature. The model was trained with those
        // defaults and slot-machines without them.
        if options.top_k == Some(30) {
            options.top_k = Some(64);
        }
        if options.min_p == Some(0.02) {
            options.min_p = Some(0.05);
        }
        if options.temperature == Some(0.75) {
            options.temperature = Some(1.0);
        }
    } else if a.starts_with("mistral") {
        // Mistral / Mixtral — Mistral AI's docs use upstream top_k
        // and a slightly lower min_p.
        if options.top_k == Some(30) {
            options.top_k = Some(40);
        }
        if options.min_p == Some(0.02) {
            options.min_p = Some(0.03);
        }
        if options.temperature == Some(0.75) {
            options.temperature = Some(0.7);
        }
    }
    // DeepSeek / phi / others: Ena defaults are already close enough.
}

/// Read the params layer of a manifest when it exists,
/// otherwise return `Options::default()` so the caller's merge
/// chain degrades gracefully. Any error reading or parsing a
/// present params blob is a hard failure — the model said
/// "here are my sampling knobs" and we couldn't honour them,
/// so silently dropping them would be wrong.
fn read_optional_params(
    store: &ModelStore,
    manifest: &Manifest,
    model_name: &str,
) -> Result<Options, ChatError> {
    let Some(layer) = manifest.find_layer(MEDIA_TYPE_PARAMS) else {
        return Ok(Options::default());
    };
    let Some(path) = store.blob_path(&layer.digest) else {
        return Ok(Options::default());
    };
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            // Manifest referenced the blob but it's not on disk.
            // On a corrupt pull this blob is sometimes missing
            // while the manifest still lists it. Degrade to
            // defaults rather than blocking the chat — the
            // model will just use upstream sampling values.
            return Ok(Options::default());
        }
        Err(e) => {
            return Err(ChatError::BlobRead {
                model_name: model_name.to_string(),
                layer: "params",
                path,
                source: e,
            });
        }
    };
    Options::from_json(&bytes).map_err(|e| ChatError::ParamsParse {
        model_name: model_name.to_string(),
        source: e,
    })
}

/// Read the system prompt layer of a manifest when it exists.
/// Most stock models don't ship a default system prompt — the
/// layer is optional per upstream's create.go. Returns an
/// empty string when absent so the caller's chat template can
/// consistently reference `.System` without a None-check.
fn read_optional_system(
    store: &ModelStore,
    manifest: &Manifest,
    model_name: &str,
) -> Result<String, ChatError> {
    let Some(layer) = manifest.find_layer(MEDIA_TYPE_SYSTEM) else {
        return Ok(String::new());
    };
    let Some(path) = store.blob_path(&layer.digest) else {
        return Ok(String::new());
    };
    match std::fs::read(&path) {
        Ok(bytes) => Ok(String::from_utf8_lossy(&bytes).into_owned()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(String::new()),
        Err(e) => Err(ChatError::BlobRead {
            model_name: model_name.to_string(),
            layer: "system",
            path,
            source: e,
        }),
    }
}

/// Compose the system prompt that `engine.generate` will see, folding
/// the active cartridge's persona content in on top of the model's own
/// default system blob. Precedence:
///
///   1. Active cartridge's `system_prompt.md` body (author-authored
///      role instructions) — replaces the model's system blob when
///      present. This is the "persona" in "roleplay with persona".
///   2. Active cartridge's `character/sheet.json` — appended as a
///      compact character dossier (Name / Pronouns / Species /
///      Backstory / Worldview / Values / Mannerisms / Taboos /
///      Knowledge) so the model has the concrete facts to draw on.
///   3. Model's own default system blob — used as a fallback only
///      when no cartridge is active.
///
/// The Stanislavski actor preamble is NOT composed here; it lives in
/// `engine.rs::inject_stanislavski_preamble` and is prepended to
/// whatever this function returns, for every model.
#[cfg(test)]
#[allow(clippy::field_reassign_with_default)]
// Several roleplay-preset tests set a couple of fields on a
// freshly-defaulted Options + call `apply_roleplay_presets` + check
// the result. The "let mut opts = Options::default(); opts.x = ..;"
// pattern is clearer for this purpose than the struct-update syntax
// clippy suggests — each assignment is its own line, matching the
// field-by-field intent of the test.
mod tests {
    use super::*;
    use crate::llm::engine::NullEngine;
    use std::path::{Path, PathBuf};

    /// Build a fake on-disk Ollama model store under `base`:
    ///
    ///   base/
    ///     manifests/registry.ollama.ai/library/<model>/<tag>  (JSON)
    ///     blobs/sha256-aaaaa1  (fake GGUF bytes)
    ///     blobs/sha256-bbbbb2  (ChatML template)
    ///     blobs/sha256-ccccc3 (JSON stops)
    ///     blobs/sha256-ddddd4 (optional system prompt)
    ///
    /// Returns the store root path so the test can point a
    /// `ModelStore::new(path)` at it.
    fn build_fixture(base: &Path, model_name: &str, tag: &str, include_system: bool) {
        let manifests = base
            .join("manifests")
            .join("registry.ollama.ai")
            .join("library")
            .join(model_name)
            .join(tag);
        std::fs::create_dir_all(manifests.parent().unwrap()).unwrap();

        let blobs = base.join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();

        // Fake blob payloads. Digests are arbitrary — the test
        // cares that they're consistent between manifest +
        // filesystem, not that they're real SHA256 hashes.
        std::fs::write(blobs.join("sha256-aaaaa1"), b"fake gguf bytes").unwrap();
        std::fs::write(
            blobs.join("sha256-bbbbb2"),
            "{{- range .Messages }}<|im_start|>{{ .Role }}\n{{ .Content }}<|im_end|>\n{{ end }}<|im_start|>assistant\n",
        )
        .unwrap();
        std::fs::write(blobs.join("sha256-ccccc3"), br#"{"stop":["<|im_end|>"]}"#).unwrap();
        if include_system {
            std::fs::write(blobs.join("sha256-ddddd4"), b"You are a helpful assistant.").unwrap();
        }

        let mut manifest = serde_json::json!({
            "schemaVersion": 2,
            "layers": [
                { "digest": "sha256:aaaaa1", "mediaType": MEDIA_TYPE_MODEL, "size": 14 },
                { "digest": "sha256:bbbbb2", "mediaType": MEDIA_TYPE_TEMPLATE, "size": 80 },
                { "digest": "sha256:ccccc3", "mediaType": MEDIA_TYPE_PARAMS, "size": 22 },
            ]
        });
        if include_system {
            manifest["layers"]
                .as_array_mut()
                .unwrap()
                .push(serde_json::json!({
                    "digest": "sha256:ddddd4",
                    "mediaType": MEDIA_TYPE_SYSTEM,
                    "size": 28,
                }));
        }
        std::fs::write(&manifests, manifest.to_string()).unwrap();
    }

    fn tmp_store_dir() -> PathBuf {
        std::env::temp_dir().join(format!(
            "llm-runtime-ollama-chat-test-{}",
            uuid::Uuid::new_v4()
        ))
    }
    #[test]
    fn roleplay_presets_fill_every_default_field() {
        // Ena is a roleplay app — every backend model gets the
        // persona-optimised sampler knobs applied unconditionally,
        // regardless of arch or whether a character sheet is
        // active. Start from the upstream defaults and confirm
        // every field gets bumped to the roleplay preset.
        let mut opts = Options::default();
        opts.temperature = Some(0.8);
        opts.repeat_penalty = Some(1.1);
        opts.top_k = Some(40);
        apply_roleplay_presets(&mut opts);
        assert_eq!(opts.temperature, Some(0.75));
        assert_eq!(opts.repeat_penalty, Some(1.08));
        assert_eq!(opts.top_k, Some(30));
        assert_eq!(opts.min_p, Some(0.02));
    }

    #[test]
    fn roleplay_presets_fire_even_when_all_fields_absent() {
        // Caller passed `Options::default()` with no explicit
        // values — every preset knob must still land.
        let mut opts = Options::default();
        apply_roleplay_presets(&mut opts);
        assert_eq!(opts.temperature, Some(0.75));
        assert_eq!(opts.repeat_penalty, Some(1.08));
        assert_eq!(opts.top_k, Some(30));
        assert_eq!(opts.min_p, Some(0.02));
    }

    #[test]
    fn roleplay_presets_respect_explicit_user_overrides() {
        // User explicitly set temperature = 0.3, top_k = 10:
        // neither absent nor at the known upstream default, so
        // the preset must not clobber them.
        let mut opts = Options::default();
        opts.temperature = Some(0.3);
        opts.top_k = Some(10);
        apply_roleplay_presets(&mut opts);
        assert_eq!(opts.temperature, Some(0.3));
        assert_eq!(opts.top_k, Some(10));
    }

    #[test]
    fn roleplay_presets_leave_stop_list_untouched() {
        // The old Qwen-only implementation appended `</think>` to
        // the stop list here. After the rip-out, stop-list
        // management is entirely a caller concern — the preset
        // helper must not touch it.
        let mut opts = Options::default();
        opts.stop.push("<|im_end|>".to_string());
        apply_roleplay_presets(&mut opts);
        assert_eq!(opts.stop, vec!["<|im_end|>".to_string()]);
    }

    #[test]
    fn roleplay_presets_override_explicit_min_p_zero() {
        // min_p = 0.0 disables the filter entirely, which is the
        // upstream sampler default when unset. Treat an explicit
        // 0.0 the same as absent — a roleplay session must never
        // run with min_p off, regardless of manifest contents.
        let mut opts = Options::default();
        opts.min_p = Some(0.0);
        apply_roleplay_presets(&mut opts);
        assert_eq!(opts.min_p, Some(0.02));
    }

    #[test]
    fn roleplay_presets_respect_explicit_nonzero_min_p() {
        // Any non-zero min_p from the manifest or user override
        // signals deliberate intent — keep it. This pins the
        // asymmetry: 0.0 is "default-like", 0.05 is deliberate.
        let mut opts = Options::default();
        opts.min_p = Some(0.05);
        apply_roleplay_presets(&mut opts);
        assert_eq!(opts.min_p, Some(0.05));
    }

    #[test]
    fn chat_errors_with_feature_disabled_after_assembling_request() {
        // End-to-end happy path under NullEngine: build a
        // realistic store, call chat(), assert we get the
        // FeatureDisabled error from the engine (meaning we
        // reached step 9 — every upstream stage assembled
        // correctly). This is the one test that exercises
        // manifest → template → params → system → options
        // merge → engine.load → engine.generate in one pass.
        let tmp = tmp_store_dir();
        build_fixture(&tmp, "llama3.2", "latest", true);

        let store = ModelStore::new(&tmp);
        let mut engine = NullEngine::default();

        let result = chat(
            &store,
            &mut engine,
            "llama3.2",
            vec![ChatMessage {
                role: "user".into(),
                content: "hi".into(),
            }],
            Options::default(),
        );

        match result {
            Err(ChatError::Engine(EngineError::FeatureDisabled)) => {}
            other => panic!("expected FeatureDisabled, got {other:?}"),
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn chat_surfaces_store_error_for_unknown_model() {
        let tmp = tmp_store_dir();
        // Empty store — no models pulled.
        std::fs::create_dir_all(&tmp).unwrap();
        let store = ModelStore::new(&tmp);
        let mut engine = NullEngine::default();

        let result = chat(
            &store,
            &mut engine,
            "nonexistent",
            vec![],
            Options::default(),
        );

        match result {
            Err(ChatError::Store(_)) => {}
            other => panic!("expected Store error, got {other:?}"),
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn chat_rejects_manifest_without_model_layer() {
        let tmp = tmp_store_dir();
        let manifests = tmp
            .join("manifests")
            .join("registry.ollama.ai")
            .join("library")
            .join("broken")
            .join("latest");
        std::fs::create_dir_all(manifests.parent().unwrap()).unwrap();
        // Manifest with only a template layer — no model blob.
        std::fs::write(
            &manifests,
            br#"{"schemaVersion": 2, "layers": [
                {"digest": "sha256:eeeee5", "mediaType": "application/vnd.ollama.image.template", "size": 10}
            ]}"#,
        )
        .unwrap();

        let store = ModelStore::new(&tmp);
        let mut engine = NullEngine::default();

        let result = chat(&store, &mut engine, "broken", vec![], Options::default());
        match result {
            Err(ChatError::MissingModelLayer { model_name }) => {
                assert_eq!(model_name, "broken");
            }
            other => panic!("expected MissingModelLayer, got {other:?}"),
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn chat_rejects_manifest_without_template_layer() {
        // Neither the Ollama manifest has a template layer nor does
        // the model blob parse as a valid GGUF — the fallback reader
        // can't find `tokenizer.chat_template` either, so we still
        // get MissingTemplateLayer back. This covers the "user
        // dropped a corrupted file into the store" path.
        let tmp = tmp_store_dir();
        let manifests = tmp
            .join("manifests")
            .join("registry.ollama.ai")
            .join("library")
            .join("no-template")
            .join("latest");
        std::fs::create_dir_all(manifests.parent().unwrap()).unwrap();
        let blobs = tmp.join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::write(blobs.join("sha256-fffff6"), b"fake gguf").unwrap();
        std::fs::write(
            &manifests,
            br#"{"schemaVersion": 2, "layers": [
                {"digest": "sha256:fffff6", "mediaType": "application/vnd.ollama.image.model", "size": 9}
            ]}"#,
        )
        .unwrap();

        let store = ModelStore::new(&tmp);
        let mut engine = NullEngine::default();
        let result = chat(
            &store,
            &mut engine,
            "no-template",
            vec![],
            Options::default(),
        );
        match result {
            Err(ChatError::MissingTemplateLayer { model_name }) => {
                assert_eq!(model_name, "no-template");
            }
            other => panic!("expected MissingTemplateLayer, got {other:?}"),
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    /// Regression for the "guzesqdro/zyx-ai:latest" case reported in
    /// iter-51: a manifest with ONLY a model layer (no separate
    /// template / params / system layers), but the GGUF blob itself
    /// embeds a `tokenizer.chat_template` string. The old code
    /// errored with MissingTemplateLayer; the new code reads the
    /// template from the GGUF header and proceeds all the way to
    /// `engine.generate`, so we expect the `FeatureDisabled` error
    /// from NullEngine as proof that every upstream stage ran.
    #[test]
    fn chat_falls_back_to_gguf_embedded_template_when_layer_missing() {
        let tmp = tmp_store_dir();
        let manifests = tmp
            .join("manifests")
            .join("registry.ollama.ai")
            .join("huggingface")
            .join("zyx-ai")
            .join("latest");
        std::fs::create_dir_all(manifests.parent().unwrap()).unwrap();
        let blobs = tmp.join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();

        // Build a minimal but VALID GGUF with a non-empty
        // tokenizer.chat_template key so the fallback reader finds
        // a usable template. The GGUF writer mirrors the real
        // binary format; see build_minimal_llama_gguf for the
        // canonical shape.
        let gguf_bytes = build_gguf_with_template("{{ .Prompt }}");
        let digest = "aaaa0fe0";
        std::fs::write(blobs.join(format!("sha256-{digest}")), &gguf_bytes).unwrap();

        std::fs::write(
            &manifests,
            format!(
                r#"{{"schemaVersion": 2, "layers": [
                    {{"digest": "sha256:{digest}", "mediaType": "application/vnd.ollama.image.model", "size": {size}}}
                ]}}"#,
                size = gguf_bytes.len()
            ),
        )
        .unwrap();

        let store = ModelStore::new(&tmp);
        let mut engine = NullEngine::default();
        let result = chat(
            &store,
            &mut engine,
            "huggingface/zyx-ai",
            vec![ChatMessage {
                role: "user".into(),
                content: "hi".into(),
            }],
            Options::default(),
        );

        // Expectation: the code reached engine.generate via the
        // GGUF-embedded template fallback, and NullEngine surfaced
        // its "feature not enabled" sentinel. Any `MissingTemplateLayer`
        // result means the fallback path regressed.
        match result {
            Err(ChatError::Engine(EngineError::FeatureDisabled)) => {}
            Err(ChatError::MissingTemplateLayer { .. }) => {
                panic!("fallback to GGUF embedded template regressed: still MissingTemplateLayer");
            }
            other => panic!("expected FeatureDisabled after fallback, got {other:?}"),
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    /// Same shape as `build_minimal_llama_gguf` in gguf.rs but with
    /// an extra `tokenizer.chat_template` key. Kept local to chat.rs
    /// rather than re-exported from the gguf test module so the
    /// chat-level test doesn't have a compile-time dependency on
    /// the `cfg(test)` module of another file.
    fn build_gguf_with_template(template: &str) -> Vec<u8> {
        let mut buf = Vec::new();
        // Header: magic, version, tensor_count, kv_count
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&0u64.to_le_bytes()); // no tensors
        buf.extend_from_slice(&6u64.to_le_bytes()); // 6 KV entries

        // Helper: emit a KV string entry (key + type=String + value).
        // Matches the exact wire format GgufReader::parse expects.
        let push_str = |b: &mut Vec<u8>, key: &str, value: &str| {
            // key
            b.extend_from_slice(&(key.len() as u64).to_le_bytes());
            b.extend_from_slice(key.as_bytes());
            // type tag: ValueType::String = 8
            b.extend_from_slice(&8u32.to_le_bytes());
            // value
            b.extend_from_slice(&(value.len() as u64).to_le_bytes());
            b.extend_from_slice(value.as_bytes());
        };
        let push_u64 = |b: &mut Vec<u8>, key: &str, value: u64| {
            b.extend_from_slice(&(key.len() as u64).to_le_bytes());
            b.extend_from_slice(key.as_bytes());
            // type tag: ValueType::U64 = 10
            b.extend_from_slice(&10u32.to_le_bytes());
            b.extend_from_slice(&value.to_le_bytes());
        };

        push_str(&mut buf, "general.architecture", "llama");
        push_str(&mut buf, "general.name", "Test Model");
        push_u64(&mut buf, "llama.context_length", 4096);
        push_u64(&mut buf, "llama.embedding_length", 3072);
        push_u64(&mut buf, "llama.block_count", 32);
        push_str(&mut buf, "tokenizer.chat_template", template);

        buf
    }

    #[test]
    fn chat_fills_system_from_layer_when_present() {
        // When the manifest carries a system layer, the
        // assembly step reads it and hands it to the engine as
        // default_system. We probe this by implementing a
        // capture-engine that records the GenerateRequest
        // handed to generate() and inspects the default_system
        // field.
        struct CaptureEngine {
            captured: Option<GenerateRequest>,
        }
        impl ModelEngine for CaptureEngine {
            fn name(&self) -> &'static str {
                "capture"
            }
            fn load(
                &mut self,
                _p: &std::path::Path,
                _opts: &crate::llm::params::RunnerOptions,
            ) -> Result<(), EngineError> {
                Ok(())
            }
            fn generate(&mut self, req: &GenerateRequest) -> Result<GenerateResponse, EngineError> {
                self.captured = Some(req.clone());
                Err(EngineError::Inference("captured".into()))
            }
        }

        let tmp = tmp_store_dir();
        build_fixture(&tmp, "llama3.2", "latest", true);
        let store = ModelStore::new(&tmp);
        let mut engine = CaptureEngine { captured: None };
        let _ = chat(
            &store,
            &mut engine,
            "llama3.2",
            vec![ChatMessage {
                role: "user".into(),
                content: "hi".into(),
            }],
            Options::default(),
        );
        let captured = engine.captured.expect("engine should have been called");
        assert_eq!(captured.default_system, "You are a helpful assistant.");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn chat_defaults_system_to_empty_when_layer_absent() {
        struct CaptureEngine {
            captured: Option<GenerateRequest>,
        }
        impl ModelEngine for CaptureEngine {
            fn name(&self) -> &'static str {
                "capture"
            }
            fn load(
                &mut self,
                _p: &std::path::Path,
                _opts: &crate::llm::params::RunnerOptions,
            ) -> Result<(), EngineError> {
                Ok(())
            }
            fn generate(&mut self, req: &GenerateRequest) -> Result<GenerateResponse, EngineError> {
                self.captured = Some(req.clone());
                Err(EngineError::Inference("captured".into()))
            }
        }

        let tmp = tmp_store_dir();
        build_fixture(&tmp, "llama3.2", "latest", false);
        let store = ModelStore::new(&tmp);
        let mut engine = CaptureEngine { captured: None };
        let _ = chat(
            &store,
            &mut engine,
            "llama3.2",
            vec![ChatMessage {
                role: "user".into(),
                content: "hi".into(),
            }],
            Options::default(),
        );
        let captured = engine.captured.expect("engine should have been called");
        assert_eq!(captured.default_system, "");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn chat_merges_user_options_over_model_params_over_defaults() {
        struct CaptureEngine {
            captured: Option<GenerateRequest>,
        }
        impl ModelEngine for CaptureEngine {
            fn name(&self) -> &'static str {
                "capture"
            }
            fn load(
                &mut self,
                _p: &std::path::Path,
                _opts: &crate::llm::params::RunnerOptions,
            ) -> Result<(), EngineError> {
                Ok(())
            }
            fn generate(&mut self, req: &GenerateRequest) -> Result<GenerateResponse, EngineError> {
                self.captured = Some(req.clone());
                Err(EngineError::Inference("captured".into()))
            }
        }

        let tmp = tmp_store_dir();
        build_fixture(&tmp, "llama3.2", "latest", false);
        let store = ModelStore::new(&tmp);
        let mut engine = CaptureEngine { captured: None };

        // User asks for temperature 0.3. Model params only
        // specify stop. Upstream defaults give 0.8. The merge
        // must pick 0.3 (user wins).
        let user_opts = Options {
            temperature: Some(0.3),
            ..Default::default()
        };
        let _ = chat(
            &store,
            &mut engine,
            "llama3.2",
            vec![ChatMessage {
                role: "user".into(),
                content: "hi".into(),
            }],
            user_opts,
        );
        let captured = engine.captured.expect("engine was called");
        assert_eq!(captured.options.temperature, Some(0.3));
        // Model-layer stop propagated.
        assert!(captured.options.stop.iter().any(|s| s == "<|im_end|>"));
        // Defaults still filled everything else. top_k comes from
        // the unconditional roleplay preset (30, not upstream 40) —
        // Ena applies it to every model because the app is a
        // roleplay front-end. top_p stays at upstream 0.9.
        assert_eq!(captured.options.top_p, Some(0.9));
        assert_eq!(captured.options.top_k, Some(30));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn chat_passes_template_body_to_engine_exactly_as_stored() {
        struct CaptureEngine {
            captured: Option<GenerateRequest>,
        }
        impl ModelEngine for CaptureEngine {
            fn name(&self) -> &'static str {
                "capture"
            }
            fn load(
                &mut self,
                _p: &std::path::Path,
                _opts: &crate::llm::params::RunnerOptions,
            ) -> Result<(), EngineError> {
                Ok(())
            }
            fn generate(&mut self, req: &GenerateRequest) -> Result<GenerateResponse, EngineError> {
                self.captured = Some(req.clone());
                Err(EngineError::Inference("captured".into()))
            }
        }

        let tmp = tmp_store_dir();
        build_fixture(&tmp, "llama3.2", "latest", false);
        let store = ModelStore::new(&tmp);
        let mut engine = CaptureEngine { captured: None };
        let _ = chat(
            &store,
            &mut engine,
            "llama3.2",
            vec![ChatMessage {
                role: "user".into(),
                content: "ping".into(),
            }],
            Options::default(),
        );
        let captured = engine.captured.unwrap();
        // ChatML body from build_fixture.
        assert!(captured.template.contains("<|im_start|>"));
        assert!(captured.template.contains(".Role"));
        // Messages reach the engine as given.
        assert_eq!(captured.messages.len(), 1);
        assert_eq!(captured.messages[0].role, "user");
        assert_eq!(captured.messages[0].content, "ping");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn inject_default_system_prepends_when_no_system_in_messages() {
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: "hi".into(),
        }];
        let out = inject_default_system(msgs, "You are a helpful assistant.");
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].role, "system");
        assert_eq!(out[0].content, "You are a helpful assistant.");
        assert_eq!(out[1].role, "user");
    }

    #[test]
    fn inject_default_system_skipped_when_caller_already_has_system() {
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: "Caller override.".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "hi".into(),
            },
        ];
        let out = inject_default_system(msgs, "Model default — should NOT appear.");
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].content, "Caller override.");
    }

    #[test]
    fn inject_default_system_skipped_when_default_empty() {
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: "hi".into(),
        }];
        let out = inject_default_system(msgs, "");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].role, "user");
    }

    #[test]
    fn inject_default_system_trims_padding_on_inject() {
        // A system prompt that's legitimate content wrapped in
        // stray whitespace — `"\n\n  You are helpful.  \n"` from
        // a file read that kept a trailing blank line — must
        // emit trimmed into the message list, not padded. The
        // gate already filters wholly-whitespace; the payload
        // should use the same trimmed view.
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: "hi".into(),
        }];
        let out = inject_default_system(msgs, "\n\n  You are helpful.  \n");
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].role, "system");
        assert_eq!(
            out[0].content, "You are helpful.",
            "padding around the system prompt must not survive the inject"
        );
    }

    #[test]
    fn inject_default_system_skipped_when_default_is_whitespace_only() {
        // Stray trailing newline / editor-added padding etc. —
        // `"\n"`, `"   "`, `"\r\n\t"` must be treated the same as
        // an empty system layer, not injected as a blank-content
        // role=system message. Pre-fix the bare `is_empty()`
        // check only rejected literal empty strings, so these
        // all crept through and wasted tokens per turn plus ran
        // the risk of confusing strict ChatML parsers.
        for blank in ["\n", "   ", "\r\n\t", "  \n  "] {
            let msgs = vec![ChatMessage {
                role: "user".into(),
                content: "hi".into(),
            }];
            let out = inject_default_system(msgs, blank);
            assert_eq!(
                out.len(),
                1,
                "whitespace-only default_system={blank:?} must NOT inject"
            );
            assert_eq!(out[0].role, "user");
        }
    }

    #[test]
    fn chat_injects_model_system_into_messages_when_caller_has_none() {
        // End-to-end assertion of the bug fix: caller passes
        // messages with NO system entry, the manifest has a
        // system layer, and the engine receives a messages list
        // with the model's system prepended. Before the fix, the
        // model's system was lost for multi-turn (.Messages-branch)
        // templates.
        struct CaptureEngine {
            captured: Option<GenerateRequest>,
        }
        impl ModelEngine for CaptureEngine {
            fn name(&self) -> &'static str {
                "capture"
            }
            fn load(
                &mut self,
                _p: &std::path::Path,
                _opts: &crate::llm::params::RunnerOptions,
            ) -> Result<(), EngineError> {
                Ok(())
            }
            fn generate(&mut self, req: &GenerateRequest) -> Result<GenerateResponse, EngineError> {
                self.captured = Some(req.clone());
                Err(EngineError::Inference("captured".into()))
            }
        }

        let tmp = tmp_store_dir();
        build_fixture(&tmp, "llama3.2", "latest", true);
        let store = ModelStore::new(&tmp);
        let mut engine = CaptureEngine { captured: None };
        let _ = chat(
            &store,
            &mut engine,
            "llama3.2",
            vec![ChatMessage {
                role: "user".into(),
                content: "hi".into(),
            }],
            Options::default(),
        );
        let captured = engine.captured.unwrap();
        assert_eq!(captured.messages.len(), 2);
        assert_eq!(captured.messages[0].role, "system");
        assert_eq!(captured.messages[0].content, "You are a helpful assistant.");
        assert_eq!(captured.messages[1].role, "user");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn strip_hidden_tags_removes_canonical_think_block() {
        let out = strip_hidden_tags("<think>internal</think>Hello there");
        assert_eq!(out, "Hello there");
    }

    #[test]
    fn strip_hidden_tags_removes_actor_mind_block() {
        let out = strip_hidden_tags("<actor_mind>observing</actor_mind>\nI walked in.");
        assert_eq!(out, "I walked in.");
    }

    #[test]
    fn strip_hidden_tags_removes_every_qwen3_wrapper_family() {
        // Each open/close pair from QWEN3_THINK_TAG_CANDIDATES
        // must be recognised by the post-processor — otherwise a
        // community Qwen3 fine-tune that uses one of the alias
        // wrappers leaks its reasoning to the user even though
        // the engine's sampler ban + stop-word defenses
        // (if the vocab tokenises them) would've caught the
        // generation-time emission.
        for (open, close) in [
            ("<think>", "</think>"),
            ("<thinking>", "</thinking>"),
            ("<|think|>", "<|/think|>"),
            ("<|thinking|>", "<|/thinking|>"),
            ("<|think_start|>", "<|think_end|>"),
            ("<|thought|>", "<|/thought|>"),
            ("<|reasoning|>", "<|/reasoning|>"),
            ("<|cot|>", "<|/cot|>"),
            ("<|chain_of_thought|>", "<|/chain_of_thought|>"),
        ] {
            let input = format!("{open}hidden{close}visible");
            let out = strip_hidden_tags(&input);
            assert_eq!(
                out, "visible",
                "failed to strip wrapper {open}...{close}: {out:?}"
            );
        }
    }

    #[test]
    fn strip_hidden_tags_truncates_on_unclosed_open() {
        // An open tag with no matching close — the model ran out
        // of tokens mid-block. Truncate the remainder so the
        // half-open reasoning doesn't reach the user. Before the
        // loop's `text.truncate(start); break;` arm handled this
        // only for `<think>`; other wrappers silently leaked.
        for (open, close) in [
            ("<think>", "</think>"),
            ("<actor_mind>", "</actor_mind>"),
            ("<|reasoning|>", "<|/reasoning|>"),
        ] {
            let input = format!("visible part {open}and then the model stopped");
            let out = strip_hidden_tags(&input);
            assert_eq!(
                out, "visible part",
                "unclosed {open} should truncate (close={close}): got {out:?}"
            );
        }
    }

    #[test]
    fn strip_hidden_tags_handles_multiple_blocks_same_family() {
        // Multiple same-wrapper blocks must all get peeled off in
        // order, leaving only the visible interstitial text.
        let input = "<think>first</think>A<think>second</think>B<think>third</think>C";
        let out = strip_hidden_tags(input);
        assert_eq!(out, "ABC");
    }

    #[test]
    fn strip_hidden_tags_searches_close_after_open_position() {
        // Regression guard for the `text.find(close)` bug (pre-fix
        // searched the whole text from position 0, not from after
        // the open). With two wrapper types interleaved, searching
        // from 0 could mis-pair open/close across families.
        let input = "<think>A</think>before<actor_mind>B</actor_mind>after";
        let out = strip_hidden_tags(input);
        assert_eq!(out, "beforeafter");
    }

    #[test]
    fn strip_hidden_tags_preserves_empty_input() {
        assert_eq!(strip_hidden_tags(""), "");
    }

    #[test]
    fn strip_hidden_tags_preserves_plain_text() {
        // No wrappers → return trimmed input unchanged.
        assert_eq!(strip_hidden_tags("  just a reply  "), "just a reply");
    }

    #[test]
    fn strip_hidden_tags_drops_plaintext_scratchpad_prefix_before_actor_mind() {
        let input = r#"
* Current scene: booth negotiation
* The user wants a private booth
* I should establish the rules first
* Drafting response:
<actor_mind>internal actor work</actor_mind>
*I take the gold and pull the curtain shut.*
"Ask clean. Pay cleaner."
"#;
        let out = strip_hidden_tags(input);
        assert!(!out.contains("Current scene"));
        assert!(out.starts_with("*I take the gold"));
        assert!(out.contains("\"Ask clean. Pay cleaner.\""));
    }

    #[test]
    fn chat_flow_gates_balancer_draft_on_user_absent() {
        // Drift-lock for commit `12849e0`: the balancer's auto-
        // detected draft path MUST only apply when the caller
        // didn't set `options.runner.draft_model_path` themselves.
        // A future refactor that drops the `.is_none()` gate
        // silently clobbers `--draft-model /explicit/path`.
        //
        // Source-text check because exercising the full chat()
        // flow with a real draft-model-path + populated store is
        // complex; the guard just ensures the gate pattern stays
        // wired.
        let src = std::fs::read_to_string("src/llm/chat.rs")
            .expect("read chat.rs")
            .replace("\r\n", "\n");
        assert!(
            src.contains("if options.runner.draft_model_path.is_none() {"),
            "chat.rs must gate balancer draft_model_path assignment on \
             options.runner.draft_model_path.is_none() so a caller-supplied \
             draft survives the balancer block"
        );
    }
}

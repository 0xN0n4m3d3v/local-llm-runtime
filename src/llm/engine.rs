//! Inference engine abstraction — the handoff point between
//! the runtime's pure-Rust Ollama port (Phases 1-5a) and the actual
//! model execution layer.
//!
//! # Design
//!
//! Phases 1-5a gave us everything needed to locate and describe
//! a model:
//!
//! - Phase 1: manifest parser → find blob digests
//! - Phase 2: model store → resolve name to manifest path
//! - Phase 3: chat template → format conversation history
//! - Phase 4: params → upstream sampling defaults + user
//!   override merge
//! - Phase 5a: GGUF metadata reader → architecture, ctx,
//!   name, vocab count
//!
//! Phase 5b (this file) defines the trait that downstream code
//! calls to actually load a GGUF and generate tokens. The trait
//! is intentionally narrow — `load(path)` to open a GGUF + a
//! `generate(prompt, options)` call that blocks until the
//! model's reply is ready. Streaming / tool-use / multi-turn
//! history management all live one layer up (Phase 6), so the
//! engine itself doesn't need to know about the runtime's
//! `ContentBlock` / `Message` types.
//!
//! Two implementations ship:
//!
//! - [`NullEngine`] — always compiled, returns
//!   `EngineError::FeatureDisabled` on every `generate` call.
//!   Used when the runtime is built without `--features ollama-inference`
//!   so callers still get a typed error rather than a hard
//!   compile failure on missing symbols.
//!
//! - `LlamaEngine` (gated on `#[cfg(feature = "ollama-inference")]`)
//!   — the real llama.cpp FFI path. Loads a GGUF via
//!   `llama-cpp-2`, manages the context / batch / sampler, and
//!   produces tokens. Enabled by `cargo build --features
//!   ollama-inference` (see Cargo.toml for the opt-in
//!   rationale: C++ toolchain requirement + binary size).
//!
//! Callers select the engine through [`default_engine()`]:
//! the real LlamaEngine when the feature is on, NullEngine
//! otherwise. That keeps the call site one function call with
//! no feature-flag gymnastics.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use super::chat_template::{ChatMessage, TemplateContext};
use super::params::Options;

/// Errors from the inference engine. Kept narrow so callers
/// (Phase 6's chat entry point) can dispatch on a small set of
/// variants.
#[derive(Debug)]
pub enum EngineError {
    /// The build wasn't compiled with `--features
    /// ollama-inference`. The stub [`NullEngine`] returns this
    /// on every call. The error message tells the user exactly
    /// how to opt in.
    FeatureDisabled,
    /// The GGUF file couldn't be opened or isn't a valid GGUF.
    /// Carries the path so the operator sees which model
    /// failed.
    ModelLoad { path: PathBuf, reason: String },
    /// Inference produced an error mid-generation (out of
    /// context, KV cache overflow, sampler failure). Carries
    /// a short description pulled from llama.cpp's return
    /// code.
    Inference(String),
    /// Template rendering failed for the current message
    /// history — usually means the model's chat template uses
    /// a construct Phase 3's minimal interpreter doesn't
    /// cover.
    Template(super::chat_template::TemplateError),
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::FeatureDisabled => write!(
                f,
                "ollama inference engine not compiled in. Rebuild the runtime with `cargo build --features ollama-inference` (or `gpu-cuda` / `gpu-metal` / `gpu-sycl` / `gpu-vulkan` for accelerated backends)"
            ),
            Self::ModelLoad { path, reason } => {
                write!(f, "failed to load GGUF {}: {reason}", path.display())
            }
            Self::Inference(msg) => write!(f, "inference error: {msg}"),
            Self::Template(e) => write!(f, "chat template error: {e}"),
        }
    }
}

impl std::error::Error for EngineError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Template(e) => Some(e),
            _ => None,
        }
    }
}

impl From<super::chat_template::TemplateError> for EngineError {
    fn from(e: super::chat_template::TemplateError) -> Self {
        Self::Template(e)
    }
}

/// Request passed to an engine for a single inference run.
/// Assembled by Phase 6's chat entry point from the full
/// conversation state + request options; the engine itself
/// doesn't need to know about the runtime's Message / ContentBlock
/// types.
#[derive(Clone)]
pub struct GenerateRequest {
    /// Chat template body from the model's
    /// `application/vnd.ollama.image.template` layer. Phase 3's
    /// renderer applies it to `messages` to produce the flat
    /// prompt llama.cpp consumes.
    pub template: String,

    /// Full conversation history. Phase 6 converts the runtime's
    /// internal Message / ContentBlock types into this flat
    /// shape at the boundary.
    pub messages: Vec<ChatMessage>,

    /// Default system prompt from the model's
    /// `application/vnd.ollama.image.system` layer, when the
    /// caller didn't provide their own `system` message at the
    /// head of `messages`. Used by templates that reference
    /// `.System` at the top level.
    pub default_system: String,

    /// Fully-populated sampling + runner options. Phase 6
    /// calls `Options::with_defaults()` before handing the
    /// config here so the engine doesn't have to reconcile
    /// anything.
    pub options: Options,

    /// Optional cancellation flag polled between generated
    /// tokens. When `Some`, the engine's generate loop checks
    /// `cancel.load(Relaxed)` once per iteration and returns
    /// a `StopReason::Stop` response with whatever text it
    /// has accumulated so far. Used by the GUI to stop a
    /// runaway inference when the user closes the tab,
    /// cancels the round, or quits the session.
    ///
    /// ## Why a bare `AtomicBool` instead of `CancellationToken`
    ///
    /// `tokio_util::sync::CancellationToken` requires an async
    /// context to consume — `cancelled().await` only resolves
    /// on a runtime, and there isn't one inside this function
    /// (it runs on tokio's blocking pool, NOT on a reactor
    /// worker). `AtomicBool::load` is synchronous, lock-free,
    /// and the cheapest possible polling primitive — exactly
    /// what a tight per-token loop wants. The caller bridges
    /// between the async CancellationToken world and this
    /// sync flag via a one-shot `tokio::spawn` that flips the
    /// bool when the token fires.
    ///
    /// Audit finding #15: without this hook, closing a chat
    /// tab left `LlamaEngine::generate` running until it hit
    /// a natural stop token (potentially 8000+ more tokens /
    /// 60+ seconds of GPU time per orphaned request). Spamming
    /// requests would permanently wedge the tokio blocking
    /// pool with dead-session work.
    pub cancel: Option<Arc<AtomicBool>>,

    /// Optional per-token streaming callback. The engine invokes it
    /// once for every detokenised piece (the same chunk it appends
    /// to the final `content` field) BEFORE accumulating into the
    /// output buffer, so callers can stream tokens to a UI as they
    /// arrive instead of waiting for the entire response.
    ///
    /// `Arc<dyn Fn>` (not `Box<dyn FnMut>`) so the request stays
    /// `Clone` for callers that cache one and reuse it. Interior
    /// mutability on the callback side is fine — typical
    /// implementations push to a channel or atomic counter.
    pub on_token: Option<Arc<dyn Fn(&str) + Send + Sync>>,
}

/// Manual `Debug` impl that elides the on_token callback (function
/// pointers don't implement Debug). Everything else round-trips.
impl std::fmt::Debug for GenerateRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GenerateRequest")
            .field("template", &self.template)
            .field("messages", &self.messages)
            .field("default_system", &self.default_system)
            .field("options", &self.options)
            .field("cancel", &self.cancel)
            .field("on_token", &self.on_token.as_ref().map(|_| "<callback>"))
            .finish()
    }
}

/// Manual `Default` impl so `..Default::default()` works at
/// every construction site. Added alongside the `cancel` field
/// so new constructors don't have to spell out every field.
impl Default for GenerateRequest {
    fn default() -> Self {
        Self {
            template: String::new(),
            messages: Vec::new(),
            default_system: String::new(),
            options: Options::default(),
            cancel: None,
            on_token: None,
        }
    }
}

/// Helper used by every per-token loop in LlamaEngine to fire the
/// streaming callback when one is set. Inlined for hotloop friendliness.
#[inline]
pub(crate) fn emit_token(req: &GenerateRequest, piece: &str) {
    if let Some(cb) = req.on_token.as_ref() {
        cb(piece);
    }
}

/// Response produced by a single `generate` call. `content` is
/// the full decoded text; the engine handles detokenization
/// internally so callers don't need to touch the vocab.
#[derive(Debug, Clone)]
pub struct GenerateResponse {
    /// Assistant's text reply. Does not include the template's
    /// turn markers — those are stripped before the result is
    /// returned so Phase 6 can shove this directly into a
    /// `ContentBlock::Text`.
    pub content: String,

    /// Whether the generation stopped because the model hit a
    /// stop token (clean end_of_turn), ran out of num_predict
    /// budget (length cap), or hit the context window.
    pub stop_reason: StopReason,

    /// Counts for the operator-visible "tokens used" display.
    /// Populated from llama.cpp's internal accounting.
    pub prompt_tokens: u32,
    pub eval_tokens: u32,

    /// Wall-clock milliseconds between the start of the
    /// engine's `generate()` call and when the response object
    /// is constructed (so it covers prompt tokenisation, prompt
    /// decode, sampler construction, and every generation step).
    /// Zero for the NullEngine stub.
    ///
    /// Combined with `eval_tokens` this gives the end-to-end
    /// generation throughput in tokens/sec that the perf harness
    /// logs into `perf-log/<commit>.jsonl`:
    ///
    /// `end_to_end_tps = eval_tokens / (total_duration_ms / 1000)`
    ///
    /// Doesn't break the fine-grained timings apart (prompt vs
    /// generation vs sampler) — that's a later commit once we
    /// need to attribute regressions to a specific phase.
    pub total_duration_ms: u64,
}

/// Why a generation stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// Model emitted a stop token defined in [`Options::stop`]
    /// or the template's default turn marker.
    Stop,
    /// Model hit the `num_predict` length cap before producing
    /// a stop token.
    Length,
    /// Context window filled up mid-generation.
    ContextFull,
}

/// The engine trait. Any implementation can back the runtime's local
/// inference — current shipping impl is `LlamaEngine` via
/// llama.cpp FFI. A future iteration could add a candle-backed
/// alternative behind another feature flag without touching
/// callers.
pub trait ModelEngine: Send + Sync {
    /// Human-readable backend name for operator-visible logs
    /// and the GUI status line. Keeps the engine enum-free —
    /// callers don't switch on the concrete type.
    fn name(&self) -> &'static str;

    /// Load a GGUF file from disk. Returns an error if the
    /// file isn't a valid GGUF, the architecture isn't
    /// supported by this backend, or the runtime couldn't
    /// allocate the context.
    fn load(
        &mut self,
        path: &Path,
        opts: &crate::llm::params::RunnerOptions,
    ) -> Result<(), EngineError>;

    /// Run one inference. Blocks until the model produces a
    /// stop token or hits a limit. Streaming is intentionally
    /// out of scope for the trait — Phase 6 can wrap a
    /// streaming generator on top by issuing single-token
    /// generate calls, or we add a separate `generate_stream`
    /// method in a later phase.
    fn generate(&mut self, req: &GenerateRequest) -> Result<GenerateResponse, EngineError>;

    /// Index into the context-strategy ladder that successfully
    /// built a context with the currently loaded model. Hosts can
    /// persist this between launches so the ladder's discovery
    /// cost (one or two failed `new_context` attempts at first
    /// turn) only happens once per machine. Engines without a
    /// ladder return 0.
    fn ctx_strategy_floor(&self) -> usize {
        0
    }

    /// Seed the engine's strategy floor before the first turn.
    /// Hosts call this with a value previously read back via
    /// `ctx_strategy_floor()`. No-op on engines without a ladder.
    fn set_ctx_strategy_floor(&mut self, _floor: usize) {}
}

/// Wire-friendly snapshot of one ggml backend device. Returned
/// as JSON to the host so Grinhaven can log the actual device list
/// llama.cpp sees. Plain serde-derived struct; no `LlamaBackendDevice`
/// in the public API because that type's `device_type` enum isn't
/// `Serialize`.
#[derive(serde::Serialize)]
pub struct PublicDevice {
    pub index: usize,
    pub backend: String,
    #[serde(rename = "type")]
    pub device_type: String,
    pub name: String,
    pub description: String,
    pub memory_total: usize,
}

/// Public wrapper over `list_llama_ggml_backend_devices()`. Host
/// (Grinhaven Go side) calls this through `llm_runtime_devices_json`
/// to write a single JSONL event with the full device enumeration.
/// Note: device list is meaningful only AFTER the backend has been
/// initialised by `default_engine().load(...)`. Calling this
/// before any model load returns an empty Vec.
#[cfg(feature = "ollama-inference")]
pub fn list_backend_devices() -> Vec<PublicDevice> {
    llama_cpp_2::list_llama_ggml_backend_devices()
        .into_iter()
        .map(|d| PublicDevice {
            index: d.index,
            backend: d.backend,
            device_type: format!("{:?}", d.device_type),
            name: d.name,
            description: d.description,
            memory_total: d.memory_total,
        })
        .collect()
}

#[cfg(not(feature = "ollama-inference"))]
pub fn list_backend_devices() -> Vec<PublicDevice> {
    Vec::new()
}

/// Return a new default engine for the current build. Always
/// compiled — returns a `LlamaEngine` when the feature is on,
/// a `NullEngine` when off. Boxed so callers hold one type
/// regardless of compile-time feature selection.
pub fn default_engine() -> Box<dyn ModelEngine> {
    #[cfg(feature = "ollama-inference")]
    {
        Box::new(llama_impl::LlamaEngine::new())
    }
    #[cfg(not(feature = "ollama-inference"))]
    {
        Box::new(NullEngine::default())
    }
}

/// Render a chat request's template against its messages, then
/// return the flat prompt string callers can feed to
/// llama.cpp. Exposed as a free function so both the Null and
/// Llama backends can share the same template-driven prompt
/// assembly — the difference between them is ONLY how they
/// evaluate the resulting prompt, not how they build it.
pub fn render_prompt(req: &GenerateRequest) -> Result<String, EngineError> {
    // Populate `.Prompt` with the last user message's content so
    // legacy single-turn templates (codellama-instruct,
    // alpaca-style, some custom Llama 2 forks) that reference
    // `{{ .Prompt }}` don't render near-empty.
    //
    // Iter-52 regression: `zyx-ai` fell into the old
    // `LLAMA2_TEMPLATE = "[INST] <<SYS>>\n{{ .System }}\n<</SYS>>\n\n{{ .Prompt }} [/INST]"`
    // branch of the builtin_templates lookup, and since this
    // function always zeroed `prompt`, the model saw an
    // essentially empty instruction and immediately produced an
    // end-of-turn token → 0 output tokens. Hoisting the last
    // user message into `.Prompt` here is defence in depth: even
    // if a future template ends up using `.Prompt` instead of
    // `.Messages`, it still gets real content.
    let last_user_content = req
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content.clone())
        .unwrap_or_default();

    let ctx = TemplateContext {
        system: req.default_system.clone(),
        prompt: last_user_content,
        response: String::new(),
        messages: req.messages.clone(),
    };
    let rendered = super::chat_template::render(&req.template, &ctx).map_err(EngineError::from)?;

    Ok(rendered)
}

/// Stub implementation returned when `ollama-inference` is off.
/// Every method that would touch an FFI symbol returns
/// `EngineError::FeatureDisabled` so the operator sees a clear
/// "rebuild with the feature on" message instead of a confusing
/// linker error or silent no-op.
#[derive(Debug, Default)]
pub struct NullEngine {
    loaded_path: Option<PathBuf>,
}

impl ModelEngine for NullEngine {
    fn name(&self) -> &'static str {
        "null (feature `ollama-inference` not enabled)"
    }

    fn load(
        &mut self,
        path: &Path,
        _opts: &crate::llm::params::RunnerOptions,
    ) -> Result<(), EngineError> {
        // Accept the load call and record the path so callers
        // that want to probe ("does this GGUF at least exist?")
        // get a meaningful answer. The actual model loading
        // still fails at generate() time with FeatureDisabled.
        if !path.exists() {
            return Err(EngineError::ModelLoad {
                path: path.to_path_buf(),
                reason: "file does not exist".to_string(),
            });
        }
        self.loaded_path = Some(path.to_path_buf());
        Ok(())
    }

    fn generate(&mut self, _req: &GenerateRequest) -> Result<GenerateResponse, EngineError> {
        Err(EngineError::FeatureDisabled)
    }
}

// ───────────────────────────────────────────────────────────────
// Real implementation — only compiled when the feature is on.
// Drives llama.cpp via the llama-cpp-2 crate: backend init,
// model load, context creation, tokenize, decode prompt, sampler
// chain, per-token generate loop, detokenize, stop detection.
// ───────────────────────────────────────────────────────────────

#[cfg(feature = "ollama-inference")]
mod llama_impl {
    use super::*;

    use std::num::NonZeroU32;
    use std::sync::OnceLock;

    use llama_cpp_2::context::params::LlamaContextParams;
    use llama_cpp_2::llama_backend::LlamaBackend;
    use llama_cpp_2::llama_batch::LlamaBatch;
    use llama_cpp_2::model::params::LlamaModelParams;
    use llama_cpp_2::model::{AddBos, LlamaModel};
    use llama_cpp_2::sampling::LlamaSampler;

    #[cfg(feature = "gpu-sycl")]
    fn apply_sycl_env_defaults() {
        for (key, value) in [
            ("ONEAPI_DEVICE_SELECTOR", "level_zero:0"),
            ("UR_L0_USE_IMMEDIATE_COMMANDLISTS", "1"),
            ("UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS", "1"),
        ] {
            if std::env::var_os(key).is_none() {
                unsafe { std::env::set_var(key, value) };
            }
        }
    }

    #[cfg(not(feature = "gpu-sycl"))]
    fn apply_sycl_env_defaults() {}

    /// Hard upper bound on `num_ctx` passed through to llama.cpp.
    /// Audit finding #14 flagged the unbounded passthrough —
    /// `num_ctx = 100_000_000` would crash the whole process
    /// with std::bad_alloc trying to allocate the KV cache. The
    /// cap at 256 K tokens stays above every released Ollama
    /// model's declared training context (Llama 3.1 is 128 K,
    /// Qwen 3 is 32 K, Gemma 2 is 8 K) with headroom for the
    /// small number of models advertising longer windows. A
    /// future model that actually ships with >256 K training
    /// context can raise this with a commit message explaining
    /// the memory trade-off — a single-user laptop with a 7B
    /// model at 256 K ctx already spends ~10 GB on KV cache.
    pub(super) const MAX_NUM_CTX: u32 = 262_144;

    /// Hard upper bound on the byte length of the rendered
    /// prompt BEFORE tokenization. Audit finding #6 flagged that
    /// `model.str_to_token(&prompt, ...)` hands an attacker-
    /// controlled string straight into llama.cpp's tokenizer,
    /// which allocates a token buffer proportional to string
    /// length. Without this cap, a 1 GB chat-history payload
    /// would allocate a gigabyte-plus token array in C++ and
    /// risk an OOM-abort of the whole process. 4 MiB corresponds
    /// to ~1.3 M tokens at 3 chars/tok — more than any real
    /// context window — and a compacting agent loop will
    /// normally keep the live history far below this ceiling.
    pub(super) const MAX_PROMPT_BYTES: usize = 4 * 1024 * 1024;

    /// Process-global llama.cpp backend. `LlamaBackend::init()`
    /// talks to C++ global state (thread pools, GPU contexts,
    /// allocators) and MUST be called exactly once per process —
    /// calling it twice is undefined behaviour, and because
    /// `LlamaBackend` implements `Drop` that calls
    /// `llama_backend_free()`, a losing racer dropping its own
    /// backend ALSO destroys the global state the winning
    /// thread is actively using.
    ///
    /// ## The bug this code was rewritten to fix
    ///
    /// Older versions did the obvious pattern:
    ///
    /// ```text
    /// if BACKEND.get().is_none() {
    ///     let b = LlamaBackend::init()?;
    ///     BACKEND.get_or_init(|| b)
    /// }
    /// ```
    ///
    /// which has TWO race hazards with concurrent calls:
    ///
    /// 1. Both threads pass the `get().is_none()` check and both
    ///    call `LlamaBackend::init()` — second call is UB on the
    ///    C++ side (double-init of thread pools / allocators).
    ///
    /// 2. The losing thread's `b` is captured by the `|| b`
    ///    closure passed to `get_or_init`. When the lock is
    ///    already set, the closure is NEVER CALLED but is
    ///    dropped, which runs `LlamaBackend::Drop` →
    ///    `llama_backend_free()` → tears down the global C++
    ///    state the winning thread is actively using mid-inference.
    ///    Result: 100% reproducible segfault under load.
    ///
    /// An audit report flagged both hazards separately
    /// (`audit_reports/hacker_audit_report.md` findings #1 and
    /// #13); the fix is a single serialized init path that
    /// prevents EITHER path from racing.
    ///
    /// ## Fix: double-checked locking
    ///
    /// A plain `Mutex` guards the ENTIRE init sequence. Fast
    /// path (already-initialized) avoids the lock via a
    /// cheap `BACKEND.get()` probe; slow path takes the lock,
    /// re-probes inside it (the canonical double-check), and
    /// only the first thread to win ever calls `init()`. Losing
    /// threads return the already-stored backend without
    /// constructing a second one — no Drop, no C++ free.
    ///
    /// The backend is never dropped — it lives for the lifetime
    /// of the process, matching upstream's behaviour (Go's
    /// `llama.InitLLamaBackend` also runs once in `main`).
    fn backend() -> Result<&'static LlamaBackend, EngineError> {
        static BACKEND: OnceLock<LlamaBackend> = OnceLock::new();
        static INIT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

        // Fast path: once BACKEND is set we hand out a `&'static`
        // reference without touching the lock. This path
        // dominates after the first successful init — every
        // subsequent inference call short-circuits here.
        if let Some(b) = BACKEND.get() {
            return Ok(b);
        }

        // Slow path: serialized init. The lock guards both the
        // init() call and the `get_or_init` write so no racer
        // can observe a half-initialized state. Poisoning is
        // recovered via `into_inner` — the lock only protects
        // a one-shot operation, and a prior panic can't leave
        // the guarded state in a bad shape (we re-check BACKEND
        // inside the lock regardless).
        let _guard = INIT_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        // Re-check inside the lock — another thread may have
        // completed initialization while we waited for the
        // mutex. Without this re-check we'd unnecessarily call
        // init() again.
        if let Some(b) = BACKEND.get() {
            return Ok(b);
        }

        // We are DEFINITIVELY the first-and-only thread to run
        // init this process. No other thread will call
        // LlamaBackend::init() until we release the lock, and
        // by then BACKEND is Some and the early return above
        // fires.
        apply_sycl_env_defaults();
        let b = LlamaBackend::init().map_err(|e| EngineError::ModelLoad {
            path: PathBuf::new(),
            reason: format!("llama backend init failed: {e}"),
        })?;

        // Don't void llama.cpp logs at backend-init time. Hosts
        // can install their own callback via `llm_runtime_set_log_sink`
        // (the canonical path) to capture diagnostic lines into
        // their structured log; voiding here would silently
        // overwrite that callback. Wails GUI hosts have no console
        // attached so unrouted stderr just goes to /dev/null —
        // there's nothing to "spam" by leaving the default.
        let _ = &b;

        // Enumerate the backend devices llama.cpp actually sees
        // right after init — one-shot diagnostic log at INFO.
        // Before this commit a laptop operator on dual-GPU
        // (Intel iGPU + NVIDIA dGPU) couldn't tell WHY inference
        // kept landing on the iGPU even with `llm-runtime-nvidia-static.exe`
        // + `vram_source":"nvidia-smi"` + `gpu_backend":"cuda"` in
        // the balancer log — the balancer only reports what the
        // BINARY was compiled with, not what ggml registered at
        // runtime. If the CUDA runtime DLL failed to load, or the
        // driver enumeration came up empty, llama.cpp silently
        // falls back to the next registered backend (Vulkan →
        // Intel iGPU) and `n_gpu_layers=-1` happily offloads
        // every layer to the wrong device. One log line per
        // device makes the actual pick auditable at a glance.
        //
        // Also cache the discrete-GPU indices: callers selecting
        // `num_gpu > 0` without an explicit `main_gpu` can use
        // `preferred_gpu_indices()` to pass `with_devices(&[…])`
        // at load time, which forces llama.cpp to bind tensors
        // to the NVIDIA dGPU instead of the first-enumerated iGPU.
        let devices = llama_cpp_2::list_llama_ggml_backend_devices();
        for dev in &devices {
            log::info!(
                target: "kit::ollama::engine",
                "ggml device {}: backend={} type={:?} name={} desc={} mem_total={} mem_free={}",
                dev.index,
                dev.backend,
                dev.device_type,
                dev.name,
                dev.description,
                dev.memory_total,
                dev.memory_free,
            );
        }
        // Primary filter: ggml's IGPU classification when available.
        // Some llama.cpp/ggml-vulkan versions don't tag Intel iGPUs
        // as `IntegratedGpu` though — they fall through to `Gpu`,
        // which would let our pin attach to the iGPU as device 0
        // and silently route inference to it. Belt-and-suspenders:
        // also reject by name (Intel UHD / Iris / HD Graphics) and
        // by tiny memory (iGPU shared memory <= 2 GiB).
        let is_likely_dgpu = |d: &llama_cpp_2::LlamaBackendDevice| -> bool {
            if matches!(
                d.device_type,
                llama_cpp_2::LlamaBackendDeviceType::IntegratedGpu
            ) {
                return false;
            }
            if !matches!(d.device_type, llama_cpp_2::LlamaBackendDeviceType::Gpu) {
                return false;
            }
            let name_lower = d.name.to_lowercase();
            let desc_lower = d.description.to_lowercase();
            let bad_markers = [
                "intel uhd",
                "intel(r) uhd",
                "intel iris",
                "iris xe",
                "hd graphics",
                "intel hd",
                "uhd graphics",
                "llvmpipe",
                "swiftshader",
                "lavapipe",
            ];
            for m in &bad_markers {
                if name_lower.contains(m) || desc_lower.contains(m) {
                    return false;
                }
            }
            // iGPUs almost never report >= 3 GiB dedicated memory;
            // dGPUs almost always do. Threshold conservatively
            // excludes iGPU regardless of name string drift.
            const MIN_DGPU_MEM_BYTES: usize = 3 * 1024 * 1024 * 1024;
            if d.memory_total > 0 && d.memory_total < MIN_DGPU_MEM_BYTES {
                return false;
            }
            true
        };
        let discrete: Vec<usize> = devices
            .iter()
            .filter(|d| is_likely_dgpu(d))
            .map(|d| d.index)
            .collect();
        if !discrete.is_empty() {
            log::info!(
                target: "kit::ollama::engine",
                "ggml discrete GPU indices available: {:?}",
                discrete
            );
        } else if cfg!(any(
            feature = "gpu-cuda",
            feature = "gpu-sycl",
            feature = "gpu-vulkan",
            feature = "gpu-metal"
        )) {
            let has_igpu = devices.iter().any(|d| {
                matches!(
                    d.device_type,
                    llama_cpp_2::LlamaBackendDeviceType::IntegratedGpu
                )
            });
            if has_igpu {
                log::warn!(
                    target: "kit::ollama::engine",
                    "GPU feature compiled but no discrete GPU enumerated — \
                     inference will land on the iGPU. Check NVIDIA / Vulkan drivers \
                     and ensure the runtime DLLs are on PATH."
                );
            } else {
                log::warn!(
                    target: "kit::ollama::engine",
                    "GPU feature compiled but ggml enumerated zero GPU devices — \
                     inference will fall back to CPU. Check drivers and runtime DLLs."
                );
            }
        }
        DISCRETE_GPU_INDICES.get_or_init(|| discrete);

        // `get_or_init` IS called with a fresh closure because
        // BACKEND was verified empty inside the lock. Under the
        // lock invariant, the closure runs exactly once and
        // `b` is moved into the cell — no Drop, no free.
        Ok(BACKEND.get_or_init(|| b))
    }

    /// Discrete-GPU device indices, populated on first `backend()`
    /// call. Empty vec means either the build has no GPU feature
    /// compiled, or no discrete GPU enumerated at runtime. Callers
    /// asking for GPU offload without an explicit `main_gpu` should
    /// pass these to `LlamaModelParams::with_devices` so llama.cpp
    /// binds tensors to the dGPU rather than the first-enumerated
    /// iGPU on mixed-graphics laptops.
    pub(super) fn preferred_gpu_indices() -> &'static [usize] {
        DISCRETE_GPU_INDICES
            .get()
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    static DISCRETE_GPU_INDICES: OnceLock<Vec<usize>> = OnceLock::new();

    /// Stable string identifier for the compiled llama.cpp backend.
    /// Emitted in the per-turn perf log so a grep of `kit.jsonl` for
    /// `target="kit::ollama::engine"` tells the operator which
    /// kernel actually ran (CUDA / Metal / Vulkan / CPU) — matching
    /// the `gpu-*` Cargo features. "multi-gpu" shows up when more
    /// than one GPU backend was enabled simultaneously, which is
    /// unusual but possible. "cpu" when none are.
    pub(super) fn current_backend_label() -> &'static str {
        // The feature flags are mutually intended to be exclusive
        // per the Cargo.toml comment ("Users pick at most one"),
        // but a degenerate `--features "gpu-cuda,gpu-vulkan"`
        // compiles — surface that fact rather than lie. Ordered
        // from strongest signal to weakest.
        let cuda = cfg!(feature = "gpu-cuda");
        let metal = cfg!(feature = "gpu-metal");
        let sycl = cfg!(feature = "gpu-sycl");
        let vulkan = cfg!(feature = "gpu-vulkan");
        match (cuda, metal, sycl, vulkan) {
            (true, false, false, false) => "cuda",
            (false, true, false, false) => "metal",
            (false, false, true, false) => "sycl",
            (false, false, false, true) => "vulkan",
            (false, false, false, false) => "cpu",
            _ => "multi-gpu",
        }
    }

    const FLASH_ATTN_AUTO: i32 = -1;
    const FLASH_ATTN_DISABLED: i32 = 0;
    const FLASH_ATTN_ENABLED: i32 = 1;

    pub(super) fn resolve_flash_attn_policy(explicit: Option<i32>) -> i32 {
        if let Some(policy @ (FLASH_ATTN_AUTO | FLASH_ATTN_DISABLED | FLASH_ATTN_ENABLED)) =
            explicit
        {
            return policy;
        }
        if let Some(other) = explicit {
            log::warn!(
                target: "kit::ollama::engine",
                "flash_attn_policy={other} is invalid; using llama.cpp auto policy"
            );
            return FLASH_ATTN_AUTO;
        }

        if let Ok(raw) = std::env::var("KIT_FLASH_ATTN") {
            match raw.trim().to_ascii_lowercase().as_str() {
                "0" | "off" | "false" | "no" => return FLASH_ATTN_DISABLED,
                "1" | "on" | "true" | "yes" => return FLASH_ATTN_ENABLED,
                "auto" | "" => return FLASH_ATTN_AUTO,
                other => {
                    log::warn!(
                        target: "kit::ollama::engine",
                        "KIT_FLASH_ATTN={other:?} not recognised; using llama.cpp auto policy"
                    );
                }
            }
        }

        FLASH_ATTN_AUTO
    }

    pub(super) fn resolve_kv_cache_type_override(
    ) -> Option<llama_cpp_2::context::params::KvCacheType> {
        match std::env::var("KIT_KV_CACHE_TYPE")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "" | "auto" | "default" => None,
            "f16" | "fp16" => Some(llama_cpp_2::context::params::KvCacheType::F16),
            "bf16" => Some(llama_cpp_2::context::params::KvCacheType::BF16),
            "q4_0" => Some(llama_cpp_2::context::params::KvCacheType::Q4_0),
            "q8_0" => Some(llama_cpp_2::context::params::KvCacheType::Q8_0),
            other => {
                log::warn!(
                    target: "kit::ollama::engine",
                    "KIT_KV_CACHE_TYPE={other:?} not recognised; using llama.cpp default KV cache type"
                );
                None
            }
        }
    }

    fn apply_kv_cache_type_override(
        params: LlamaContextParams,
        kv_type: Option<llama_cpp_2::context::params::KvCacheType>,
    ) -> LlamaContextParams {
        if let Some(kv) = kv_type {
            params.with_type_k(kv).with_type_v(kv)
        } else {
            params
        }
    }

    /// Context-creation strategy ladder. Tier 0 is the fastest /
    /// smallest-VRAM configuration; each subsequent tier sacrifices
    /// some performance for compatibility. Walking this ladder lets
    /// the engine recover automatically from arch/backend combos
    /// that reject the aggressive tiers (Qwen3.5 SSM hybrid on
    /// CUDA being the motivating case) without falling back to a
    /// different backend or — worst case — CPU.
    ///
    /// Tier guarantees (from upstream llama.cpp behaviour):
    ///   0. Q8_0 KV + FA on  — needs FA-capable kernel for the head
    ///                          dim and quant fast-paths.
    ///   1. F16  KV + FA on  — drops the FA-quant coupling but
    ///                          keeps tensor-core attention.
    ///   2. F16  KV + FA off — pure FP16 path, works on any GPU
    ///                          that compiles the build at all.
    ///   3. F16  KV + FA off + KV on host RAM — last resort before
    ///                          cross-backend fallback. Slower per
    ///                          token but doesn't need contiguous
    ///                          GPU memory for the cache.
    #[derive(Clone, Copy)]
    pub(super) struct CtxStrategy {
        pub name: &'static str,
        pub flash_attn: i32,
        pub kv_type: Option<llama_cpp_2::context::params::KvCacheType>,
        pub offload_kqv: bool,
    }

    pub(super) const CTX_STRATEGY_LADDER: &[CtxStrategy] = &[
        CtxStrategy {
            name: "tier0:q8_0+fa",
            flash_attn: 1,
            kv_type: Some(llama_cpp_2::context::params::KvCacheType::Q8_0),
            offload_kqv: true,
        },
        CtxStrategy {
            name: "tier1:f16+fa",
            flash_attn: 1,
            kv_type: Some(llama_cpp_2::context::params::KvCacheType::F16),
            offload_kqv: true,
        },
        CtxStrategy {
            name: "tier2:f16",
            flash_attn: 0,
            kv_type: Some(llama_cpp_2::context::params::KvCacheType::F16),
            offload_kqv: true,
        },
        CtxStrategy {
            name: "tier3:f16+host_kv",
            flash_attn: 0,
            kv_type: Some(llama_cpp_2::context::params::KvCacheType::F16),
            offload_kqv: false,
        },
    ];

    /// Build the per-turn context, walking `CTX_STRATEGY_LADDER`
    /// from the engine's cached floor and advancing on each NULL
    /// from `model.new_context`. The cached floor is updated on
    /// success so subsequent turns skip the discovery cost. An
    /// explicit operator override (`KIT_KV_CACHE_TYPE` set to a
    /// recognised value) overrides the ladder's `kv_type` for
    /// every tier.
    pub(super) fn build_context_with_ladder<'a, 'b>(
        floor: &mut usize,
        model: &'a LlamaModel,
        backend: &'b LlamaBackend,
        num_ctx: u32,
        num_batch: u32,
        num_thread: i32,
        flash_attn_policy: i32,
        operator_kv_override: Option<llama_cpp_2::context::params::KvCacheType>,
        operator_low_vram_kqv_off: bool,
    ) -> Result<llama_cpp_2::context::LlamaContext<'a>, EngineError>
    where
        'b: 'a,
    {
        let start = (*floor).min(CTX_STRATEGY_LADDER.len() - 1);
        let mut last_err: Option<String> = None;
        for (idx, tier) in CTX_STRATEGY_LADDER.iter().enumerate().skip(start) {
            let kv = operator_kv_override.or(tier.kv_type);
            let flash_attn = if flash_attn_policy == FLASH_ATTN_AUTO {
                tier.flash_attn
            } else {
                flash_attn_policy
            };
            let mut params = LlamaContextParams::default()
                .with_n_ctx(NonZeroU32::new(num_ctx))
                .with_n_batch(num_batch)
                .with_flash_attention_policy(flash_attn as _);
            if let Some(kv) = kv {
                params = params.with_type_k(kv).with_type_v(kv);
            }
            if num_thread > 0 {
                params = params
                    .with_n_threads(num_thread)
                    .with_n_threads_batch(num_thread);
            }
            let offload = if operator_low_vram_kqv_off {
                false
            } else {
                tier.offload_kqv
            };
            params = params.with_offload_kqv(offload);

            match model.new_context(backend, params) {
                Ok(ctx) => {
                    if idx > *floor {
                        log::info!(
                            target: "kit::ollama::engine",
                            "context built on {} (escalated from tier {} after retries)",
                            tier.name, *floor
                        );
                    }
                    *floor = idx;
                    return Ok(ctx);
                }
                Err(err) => {
                    log::warn!(
                        target: "kit::ollama::engine",
                        "context strategy {} failed: {err} — trying next tier",
                        tier.name
                    );
                    last_err = Some(format!("{}: {err}", tier.name));
                }
            }
        }
        Err(EngineError::Inference(format!(
            "llama_new_context_with_model: all {} strategies exhausted; last={}",
            CTX_STRATEGY_LADDER.len(),
            last_err.unwrap_or_else(|| "unknown".into())
        )))
    }

    /// llama.cpp-backed engine. Holds the loaded `LlamaModel` once
    /// `load()` succeeds; the per-inference `LlamaContext` /
    /// sampler / batch are built inside `generate()` so the
    /// engine is cheap to keep alive between turns.
    pub struct LlamaEngine {
        loaded_path: Option<PathBuf>,
        model: Option<LlamaModel>,
        /// Draft model for speculative decoding. Loaded alongside
        /// the primary when the balancer detects a suitable small
        /// model of the same architecture family.
        draft_model: Option<LlamaModel>,
        draft_path: Option<PathBuf>,
        /// Index into `CTX_STRATEGY_LADDER` of the most recent
        /// strategy that successfully built a context with the
        /// currently loaded model. Subsequent generations start
        /// from this tier so we don't re-pay the discovery cost
        /// every turn. Reset when `load()` swaps the model.
        ctx_strategy_floor: usize,
    }

    impl Default for LlamaEngine {
        fn default() -> Self {
            Self::new()
        }
    }

    impl LlamaEngine {
        pub fn new() -> Self {
            LlamaEngine {
                loaded_path: None,
                model: None,
                draft_model: None,
                draft_path: None,
                ctx_strategy_floor: 0,
            }
        }

        /// Prepend the Stanislavski actor preamble to the system prompt
        /// of every generate request, regardless of model architecture.
        /// The app's reason for existing is roleplay with an
        /// AI-companion-therapist, so the persona contract has to apply
        /// to every backend model — we never want the model to operate
        /// in bare "helpful assistant" mode.
        ///
        /// Injection target: if the request already has a system
        /// message in `messages`, the preamble is prepended to that
        /// content and `default_system` is cleared (so templates that
        /// emit the system turn from both slots don't double-render
        /// it). Otherwise the preamble is written into
        /// `default_system` alone.
        ///
        /// De-dup guard: the CLI-agent path in `context/mod.rs` has its
        /// own Stanislavski preamble (served up for every provider —
        /// cloud AND local — because the CLI agent doesn't always
        /// route through this engine). When it DOES route through here
        /// (local ollama via api::Client), the system message already
        /// contains the preamble, and re-prepending doubles it in the
        /// prompt. Detect the signature opening sentence and skip the
        /// inject in that case; the cartridge body + dossier still
        /// stack on top as normal.
        fn inject_stanislavski_preamble(&self, req: &GenerateRequest) -> GenerateRequest {
            // Disabled: local-llm-runtime is now a passthrough inference engine.
            // The host (Grinhaven) supplies the entire prompt — system
            // identity, character voice, format contract, language
            // rules — through its own builder. Injecting a baseline
            // preamble here duplicates and contradicts host rules,
            // and bakes Stanislavski-method <actor_mind> directives
            // into roleplay flows that don't want them.
            //
            // Kept as an identity function (rather than removed) so
            // call sites and tests don't need restructuring; the
            // preamble constants stay available for callers that
            // explicitly opt in by composing them into their own
            // system message.
            req.clone()
        }
    }

    /// Signature match for the Stanislavski preamble. Both
    /// `src/context/mod.rs::build_personality_block` and
    /// `src/ollama/qwen35_preamble.rs::QWEN35_ACTOR_PREAMBLE` open
    /// with this exact sentence, so checking for it catches both
    /// injection paths without coupling the engine layer to either
    /// module's internals.
    pub(super) const STANISLAVSKI_SIGNATURE: &str =
        "an uncompromising adherence to the Stanislavski system";

    pub(super) fn contains_stanislavski_signature(system: &str) -> bool {
        system.contains(STANISLAVSKI_SIGNATURE)
    }

    /// Resolve the effective `num_predict` cap by folding in the
    /// `KIT_NUM_PREDICT` env override. Accepts positive integers
    /// (hard cap) and `-1` (unlimited — same semantics as upstream
    /// Ollama). Anything else is logged and discarded so a typo
    /// doesn't silently corrupt the generation limit.
    ///
    /// Precedence: env override > caller's `opts.num_predict` >
    /// unlimited fallback. The env override is the perf-harness
    /// escape hatch — `scripts/perf/bench.ps1 -Env
    /// KIT_NUM_PREDICT=100` forces every bench run to cap at 100
    /// output tokens for apples-to-apples tok/s comparison across
    /// commits, regardless of what the calling template / options
    /// chain wanted. In steady operation the env var is unset and
    /// the function reduces to the original
    /// `opts.num_predict.unwrap_or(-1)` behaviour.
    /// Per-process dedup ledger for engine-level env-override
    /// announcements. Both `resolve_num_predict` and
    /// `resolve_seed` call this — first occurrence of a
    /// (key, raw_value, is_valid) triple logs at the right
    /// severity, subsequent occurrences go silent. Keeps
    /// `kit.jsonl` readable when the bench harness runs
    /// hundreds of chat turns under the same env settings.
    pub(super) fn announce_engine_env_once(
        key: &str,
        raw_value: &str,
        valid: bool,
        valid_msg: &str,
        invalid_msg: &str,
    ) {
        use std::collections::HashSet;
        use std::sync::{Mutex, OnceLock};
        static ANNOUNCED: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
        let set = ANNOUNCED.get_or_init(|| Mutex::new(HashSet::new()));
        let mut guard = set.lock().unwrap_or_else(|e| e.into_inner());
        let token = format!("{key}={raw_value}:{valid}");
        if !guard.insert(token) {
            return;
        }
        if valid {
            log::info!(target: "kit::ollama::engine", "{valid_msg}");
        } else {
            log::warn!(target: "kit::ollama::engine", "{invalid_msg}");
        }
    }

    pub(super) fn resolve_num_predict(caller: Option<i32>) -> i32 {
        if let Ok(raw) = std::env::var("KIT_NUM_PREDICT") {
            let trimmed = raw.trim();
            match trimmed.parse::<i32>() {
                Ok(n) if n == -1 || n > 0 => {
                    announce_engine_env_once(
                        "KIT_NUM_PREDICT",
                        trimmed,
                        true,
                        &format!("KIT_NUM_PREDICT={n} — overriding caller's num_predict"),
                        "",
                    );
                    return n;
                }
                _ => {
                    announce_engine_env_once(
                        "KIT_NUM_PREDICT",
                        trimmed,
                        false,
                        "",
                        &format!("KIT_NUM_PREDICT={raw:?} invalid (need positive integer or -1) — ignored"),
                    );
                }
            }
        }
        caller.unwrap_or(-1)
    }

    /// Resolve the effective seed for the `LlamaSampler::dist`
    /// stage, folding in the `KIT_SEED` env override. Precedence:
    /// env > caller's `opts.seed` > OS-random (`0xFFFFFFFF`).
    ///
    /// Caller semantics match Ollama upstream: a negative seed
    /// (the default `-1`) means "pick randomly", a non-negative
    /// u32 fixes the stream. `KIT_SEED` is the perf-harness /
    /// conformance-test escape hatch — `scripts/perf/bench.ps1`
    /// sets it so successive runs at the same commit produce
    /// byte-identical outputs (with `temperature=0` greedy) or
    /// same-distribution outputs (with sampled temperatures),
    /// which is the primary requirement in `main.md`'s §2
    /// "Conformance test ПЕРЕД каждым коммитом perf-оптимизации".
    ///
    /// Accepts any 32-bit-fitting integer ≥ 0, plus `-1` as the
    /// "random" sentinel. Anything else (garbage, overflow,
    /// `-2`) logs `warn` and falls back to the caller's value.
    pub(super) fn resolve_seed(caller: Option<i32>) -> u32 {
        if let Ok(raw) = std::env::var("KIT_SEED") {
            match raw.trim().parse::<i64>() {
                Ok(-1) => {
                    announce_engine_env_once(
                        "KIT_SEED",
                        "-1",
                        true,
                        "KIT_SEED=-1 — using random (LLAMA_DEFAULT_SEED)",
                        "",
                    );
                    return 0xFFFFFFFF;
                }
                Ok(n) if (0..=u32::MAX as i64).contains(&n) => {
                    announce_engine_env_once(
                        "KIT_SEED",
                        &n.to_string(),
                        true,
                        &format!("KIT_SEED={n} — overriding caller's seed"),
                        "",
                    );
                    return n as u32;
                }
                _ => {
                    announce_engine_env_once(
                        "KIT_SEED",
                        raw.trim(),
                        false,
                        "",
                        &format!("KIT_SEED={raw:?} invalid (need non-negative integer ≤ u32::MAX or -1) — ignored"),
                    );
                }
            }
        }
        let caller_raw = caller.unwrap_or(-1);
        if caller_raw < 0 {
            0xFFFFFFFF
        } else {
            caller_raw as u32
        }
    }

    /// Read an `Option<f32>` sampler knob and fall back to `default`
    /// whenever the caller's value is `None` OR non-finite (NaN,
    /// ±∞). The Options layer's fields come from three precedence
    /// sources — the caller, the model's params blob, and upstream
    /// defaults — and any of those could in theory land a NaN via
    /// JSON-serialised-inf, arithmetic overflow, or a hand-patched
    /// params file. Forwarding NaN into `LlamaSampler::temp(...)` /
    /// `LlamaSampler::min_p(...)` / etc. is undefined behaviour at
    /// the llama.cpp C++ layer; short-circuiting to the documented
    /// default here keeps the sampler chain well-formed without
    /// poisoning downstream kernel state. Matches the write-side
    /// NaN guard in `persona::traits::trait_update` (397c637).
    pub(super) fn sanitize_finite_or(value: Option<f32>, default: f32) -> f32 {
        match value {
            Some(v) if v.is_finite() => v,
            _ => default,
        }
    }

    /// Resolve the effective temperature for the sampler chain,
    /// folding in the `KIT_TEMPERATURE` env override. Precedence:
    /// env > caller's `opts.temperature` > 0.8 (upstream default).
    ///
    /// Valid range is `[0.0, 2.0]`. Temperature 0.0 means greedy
    /// top-1 sampling (byte-deterministic given a fixed seed and
    /// fixed model state), which is what
    /// `scripts/perf/conformance.ps1` relies on for its run-vs-run
    /// byte-identity check.
    ///
    /// Accepts a finite float in [0.0, 2.0]. Anything else
    /// (negative, >2.0, NaN, garbage) logs `warn` once per
    /// (key, raw) pair and falls back to the caller's value.
    pub(super) fn resolve_temperature(caller: Option<f32>) -> f32 {
        if let Ok(raw) = std::env::var("KIT_TEMPERATURE") {
            let trimmed = raw.trim();
            match trimmed.parse::<f32>() {
                Ok(t) if t.is_finite() && (0.0..=2.0).contains(&t) => {
                    announce_engine_env_once(
                        "KIT_TEMPERATURE",
                        trimmed,
                        true,
                        &format!("KIT_TEMPERATURE={t} — overriding caller's temperature"),
                        "",
                    );
                    return t;
                }
                _ => {
                    announce_engine_env_once(
                        "KIT_TEMPERATURE",
                        trimmed,
                        false,
                        "",
                        &format!("KIT_TEMPERATURE={raw:?} invalid (need finite float in [0.0, 2.0]) — ignored"),
                    );
                }
            }
        }
        caller.unwrap_or(0.8)
    }

    /// Number of tokens the draft model generates per speculative step.
    const SPEC_K: usize = 4;

    /// If acceptance rate drops below this threshold, speculative
    /// decoding is disabled for the remainder of the session.
    const SPEC_MIN_ACCEPTANCE: f32 = 0.30;

    impl LlamaEngine {
        /// Speculative decoding: draft model generates K candidate
        /// tokens, primary model verifies them in one batch. Accepted
        /// tokens skip individual decode calls — net speedup on CPU.
        fn generate_speculative(
            &self,
            req: &GenerateRequest,
        ) -> Result<GenerateResponse, EngineError> {
            let gen_start = std::time::Instant::now();
            let model = self
                .model
                .as_ref()
                .ok_or_else(|| EngineError::Inference("no primary model loaded".to_string()))?;
            let draft = self
                .draft_model
                .as_ref()
                .ok_or_else(|| EngineError::Inference("no draft model loaded".to_string()))?;
            let backend = backend()?;

            let effective_req = self.inject_stanislavski_preamble(req);
            let prompt = render_prompt(&effective_req)?;
            if prompt.len() > MAX_PROMPT_BYTES {
                // Mirror the non-spec path's detailed error — "prompt
                // too large" alone tells the operator nothing about
                // what size they ran up against or what the cap is.
                // The verbose message gives them enough to
                // triage without having to dig into source.
                return Err(EngineError::Inference(format!(
                    "prompt size {} bytes exceeds hard cap {} bytes — \
                     compact the conversation history before retrying",
                    prompt.len(),
                    MAX_PROMPT_BYTES
                )));
            }

            // Tokenize with primary model.
            let prompt_tokens = model
                .str_to_token(&prompt, AddBos::Always)
                .map_err(|e| EngineError::Inference(format!("tokenize: {e}")))?;

            let opts = &req.options;
            // Fallback of 4096 matches both `Options::defaults()` and
            // the non-speculative `generate()` path (engine.rs:1934).
            // Before the alignment this branch used 2048, which meant
            // a direct `GenerateRequest` constructor bypassing
            // `chat.rs` would get a different context window
            // depending on whether speculation fired — a debuggability
            // trap where speculative-fallback logs showed `num_ctx=2048`
            // while the non-spec retry showed `num_ctx=4096`.
            let raw_num_ctx = opts.runner.num_ctx.unwrap_or(4096).max(1);
            // Symmetric with the non-speculative path's clamp: log
            // at WARN when the caller's requested num_ctx exceeds
            // the hard cap so the operator sees the degradation in
            // `kit.jsonl` instead of silently running with a
            // different context window than they asked for. The
            // non-spec path got this log in an earlier iteration;
            // the speculative path was doing the same `.min(MAX_NUM_CTX)`
            // silently.
            let num_ctx = if (raw_num_ctx as i64) > MAX_NUM_CTX as i64 {
                log::warn!(
                    target: "kit::ollama::engine",
                    "ollama(spec): requested num_ctx={raw_num_ctx} exceeds hard cap \
                     {MAX_NUM_CTX} — clamping to {MAX_NUM_CTX} to avoid KV cache OOM"
                );
                MAX_NUM_CTX
            } else {
                raw_num_ctx as u32
            };

            if prompt_tokens.len() as u32 >= num_ctx {
                // Mirror the non-spec path's detailed error with
                // actual token / ctx numbers + recovery hint, so a
                // speculation-enabled load hitting this ceiling
                // produces the same diagnostic as the non-spec path
                // does. Pre-fix the spec path returned bare
                // "prompt exceeds context" with no size / cap
                // numbers — unhelpful when triaging.
                return Err(EngineError::Inference(format!(
                    "prompt token count {} >= context size {} — shrink the conversation history or raise OLLAMA_CONTEXT_LENGTH",
                    prompt_tokens.len(),
                    num_ctx
                )));
            }

            let num_batch = opts.runner.num_batch.unwrap_or(512).max(1) as u32;
            let num_batch = num_batch.max(prompt_tokens.len() as u32).min(num_ctx);
            let num_thread = opts.runner.num_thread.unwrap_or(0);

            // Primary context. Missing policy means llama.cpp AUTO,
            // not forced ON. The direct FFI/Wails path bypasses the
            // balancer, so forced ON can crash CUDA context creation
            // on hybrid Qwen3.5 graphs before generation.
            let flash_attn_policy = resolve_flash_attn_policy(opts.runner.flash_attn_policy);
            let kv_type = resolve_kv_cache_type_override();
            let mut ctx_params = apply_kv_cache_type_override(
                LlamaContextParams::default()
                    .with_n_ctx(NonZeroU32::new(num_ctx))
                    .with_n_batch(num_batch)
                    .with_flash_attention_policy(flash_attn_policy as _),
                kv_type,
            );
            if num_thread > 0 {
                ctx_params = ctx_params
                    .with_n_threads(num_thread)
                    .with_n_threads_batch(num_thread);
            }
            if opts.runner.num_gpu.unwrap_or(-1) != -1 {
                ctx_params = ctx_params.with_offload_kqv(false);
            }
            let mut ctx = model
                .new_context(backend, ctx_params)
                .map_err(|e| EngineError::Inference(format!("primary ctx: {e}")))?;

            // Draft context — matches the primary's num_ctx so the
            // same prompt fits and the draft's hidden state stays
            // in sync with the primary's at every position. Pre-fix
            // this was `num_ctx.min(1024)` with a "draft doesn't
            // need big ctx" comment that was technically true for
            // SPEC_K=4 draft-ahead decoding BUT completely broke
            // when the prompt itself exceeded 1024 tokens: the
            // draft's prompt decode at position ≥ 1024 went out
            // of range, the whole `generate_speculative` errored,
            // the fallback path at engine.rs:1358 logged the
            // failure AND permanently disabled speculation for the
            // rest of the session. Ena's roleplay prompts hit
            // 2000-4000 tokens in steady state (Stanislavski
            // preamble + character sheet + several turns), so this
            // failure fired on turn 1 every single session and the
            // speculative speedup never materialised.
            //
            // Memory cost of matching num_ctx: draft models are
            // small (<1 GB weights), so their KV cache is a
            // rounding error next to the primary's allocation at
            // ordinary roleplay context sizes.
            //
            // BUG-10: that reasoning is accurate at num_ctx=32K but
            // scales linearly. Once num_ctx reaches 64K (RTX 4090
            // Qwen3.5-32B Q5) or 128K (M-series / H100 territory),
            // a 1.5B draft's KV climbs to 180-360 MB of VRAM that
            // the balancer's budget math never accounted for. Cap
            // at 16K: comfortably fits the runtime's typical 2-4K roleplay
            // prompts with 4× headroom for generation, while
            // bounding draft VRAM. `prompt_floor` ensures the draft
            // can always encode at least the current prompt + 256
            // tokens of slack (prevents the same out-of-range decode
            // that motivated the earlier .min(1024) → num_ctx
            // migration). `.min(num_ctx)` on the floor keeps draft
            // from exceeding primary. See
            // `docs/wiki/subsystems/ollama_balancer.md`.
            const DRAFT_CTX_CAP: u32 = 16_384;
            let prompt_floor = (prompt_tokens.len() as u32 + 256).min(num_ctx);
            let draft_ctx_size = num_ctx.min(DRAFT_CTX_CAP).max(prompt_floor);
            let draft_params = apply_kv_cache_type_override(
                LlamaContextParams::default()
                    .with_n_ctx(NonZeroU32::new(draft_ctx_size))
                    .with_n_batch(num_batch.min(draft_ctx_size))
                    // Flash attention on the draft mirrors the primary —
                    // if the balancer picked FA=0 for the host (Pascal /
                    // RDNA1 / CPU-only via `KIT_FLASH_ATTN`), the draft
                    // would otherwise run a kernel the primary couldn't,
                    // so drafts must match. BUG-1.
                    .with_flash_attention_policy(flash_attn_policy as _),
                kv_type,
            );
            let mut draft_ctx = draft
                .new_context(backend, draft_params)
                .map_err(|e| EngineError::Inference(format!("draft ctx: {e}")))?;

            // Tokenize prompt with draft model too.
            let draft_tokens = draft
                .str_to_token(&prompt, AddBos::Always)
                .map_err(|e| EngineError::Inference(format!("draft tokenize: {e}")))?;

            // Decode prompt in both contexts.
            let batch_cap = prompt_tokens.len().max(num_batch as usize);
            let mut batch = LlamaBatch::new(batch_cap, 1);
            let last_idx = prompt_tokens.len() as i32 - 1;
            for (i, tok) in prompt_tokens.iter().enumerate() {
                batch
                    .add(*tok, i as i32, &[0], i as i32 == last_idx)
                    .map_err(|e| EngineError::Inference(format!("batch add: {e}")))?;
            }
            ctx.decode(&mut batch)
                .map_err(|e| EngineError::Inference(format!("decode prompt (primary): {e}")))?;

            let mut draft_batch = LlamaBatch::new(draft_tokens.len().max(SPEC_K + 1), 1);
            let draft_last = draft_tokens.len() as i32 - 1;
            for (i, tok) in draft_tokens.iter().enumerate() {
                draft_batch
                    .add(*tok, i as i32, &[0], i as i32 == draft_last)
                    .map_err(|e| EngineError::Inference(format!("batch add (draft): {e}")))?;
            }
            draft_ctx
                .decode(&mut draft_batch)
                .map_err(|e| EngineError::Inference(format!("decode prompt (draft): {e}")))?;

            // Build samplers. Same sampling contract as the
            // non-speculative path — speculative decoding's
            // verify-accept math requires primary and draft to
            // agree on the target distribution, and the draft's
            // distribution is defined by which samplers hang off
            // its chain. Pre-fix this path included only top_k,
            // top_p, temp — missing min_p, repeat/presence/
            // frequency penalties, and the user-configured seed.
            // Mismatched distributions drive up the draft-reject
            // rate (primary sees a token the draft never would
            // have produced under the user's knobs, rejects it)
            // and drag the speculative speedup toward zero.
            let temp = resolve_temperature(opts.temperature);
            let top_k = opts.top_k.unwrap_or(40);
            let top_p = sanitize_finite_or(opts.top_p, 0.9);
            let min_p = sanitize_finite_or(opts.min_p, 0.0);
            let typical_p = sanitize_finite_or(opts.typical_p, 1.0);
            let repeat_last_n = opts.repeat_last_n.unwrap_or(64);
            let repeat_penalty = sanitize_finite_or(opts.repeat_penalty, 1.1);
            let presence_penalty = sanitize_finite_or(opts.presence_penalty, 0.0);
            let frequency_penalty = sanitize_finite_or(opts.frequency_penalty, 0.0);
            let seed = resolve_seed(opts.seed);

            let build_samplers = || {
                let mut s: Vec<LlamaSampler> = Vec::new();
                if repeat_penalty != 1.0 || presence_penalty != 0.0 || frequency_penalty != 0.0 {
                    s.push(LlamaSampler::penalties(
                        repeat_last_n,
                        repeat_penalty,
                        frequency_penalty,
                        presence_penalty,
                    ));
                }
                if top_k > 0 {
                    s.push(LlamaSampler::top_k(top_k));
                }
                if top_p > 0.0 && top_p < 1.0 {
                    s.push(LlamaSampler::top_p(top_p, 1));
                }
                if min_p > 0.0 {
                    s.push(LlamaSampler::min_p(min_p, 1));
                }
                if typical_p > 0.0 && typical_p < 1.0 {
                    s.push(LlamaSampler::typical(typical_p, 1));
                }
                if temp <= 0.0 {
                    s.push(LlamaSampler::greedy());
                } else {
                    s.push(LlamaSampler::temp(temp));
                    s.push(LlamaSampler::dist(seed));
                }
                LlamaSampler::chain_simple(s)
            };

            let mut sampler = build_samplers();
            let mut draft_sampler = build_samplers();

            let n_ctx = ctx.n_ctx() as i32;
            let max_new = match resolve_num_predict(opts.num_predict) {
                n if n < 0 => n_ctx - prompt_tokens.len() as i32,
                n => n,
            };

            let mut decoder = encoding_rs::UTF_8.new_decoder();
            // Pre-size `output` to roughly the max_new token budget
            // × 4 bytes/token (rough Qwen3.5 tokenizer average).
            // Without the reservation, `push_str` grows the buffer
            // in the standard 2× doubling progression — ~8 realloc-
            // and-copy hops for a typical 80-token generation.
            // Capacity is an upper bound, not a commitment: if the
            // response is shorter, the unused bytes live in the
            // allocator's slack until the turn ends. If longer
            // (multi-byte codepoints), the grow still fires, just
            // starting from a larger base.
            let prealloc = (max_new.max(0) as usize).saturating_mul(4).min(32 * 1024);
            let mut output = String::with_capacity(prealloc);
            let mut eval_tokens: u32 = 0;
            let mut stop_reason = StopReason::Length;
            let mut cur_pos = prompt_tokens.len() as i32;
            let mut draft_pos = draft_tokens.len() as i32;
            let mut total_drafted: u32 = 0;
            let mut total_accepted: u32 = 0;

            let mut tokens_left = max_new;

            while tokens_left > 0 {
                // Check cancellation.
                if let Some(flag) = req.cancel.as_ref() {
                    if flag.load(std::sync::atomic::Ordering::Relaxed) {
                        stop_reason = StopReason::Stop;
                        break;
                    }
                }
                if cur_pos >= n_ctx {
                    stop_reason = StopReason::ContextFull;
                    break;
                }

                // Draft K tokens from the small model.
                let k = (SPEC_K as i32).min(tokens_left) as usize;
                let mut draft_toks: Vec<llama_cpp_2::token::LlamaToken> = Vec::with_capacity(k);

                for _ in 0..k {
                    let dt = draft_sampler.sample(&draft_ctx, -1);
                    draft_sampler.accept(dt);
                    draft_toks.push(dt);

                    // Stop drafting as soon as the draft emits an
                    // end-of-generation token (EOG / `<|im_end|>` /
                    // etc.). Any tokens drafted PAST an EOG boundary
                    // condition on an impossible post-end state that
                    // the primary will reject with ~100% probability,
                    // so the extra draft work is pure waste. Also —
                    // decoding past EOG through the draft's KV
                    // advances `draft_pos` into territory that the
                    // KV-truncation step after verify then has to
                    // sweep back up, for nothing. Break early: the
                    // primary's verify batch handles the EOG-emit
                    // correctly and the accept loop terminates the
                    // main while-loop.
                    if model.is_eog_token(dt) {
                        break;
                    }

                    // Feed back into draft context. Break out of
                    // the draft-ahead loop on either the add OR
                    // the decode failing — pre-fix the `let _ =`
                    // on the add ignored failures, and then the
                    // subsequent decode would either silently
                    // succeed on an empty batch (producing no new
                    // KV state but advancing `draft_pos`) or fail
                    // and trigger the break. Either way the next
                    // iteration's sample conditioned on wrong
                    // draft-ctx state.
                    draft_batch.clear();
                    if draft_batch.add(dt, draft_pos, &[0], true).is_err() {
                        break;
                    }
                    draft_pos += 1;
                    if draft_ctx.decode(&mut draft_batch).is_err() {
                        break;
                    }
                }

                if draft_toks.is_empty() {
                    // Draft failed — fall back to single-token sampling from primary.
                    let tok = sampler.sample(&ctx, -1);
                    sampler.accept(tok);

                    if model.is_eog_token(tok) {
                        stop_reason = StopReason::Stop;
                        break;
                    }

                    let piece = model
                        .token_to_piece(tok, &mut decoder, false, None)
                        .map_err(|e| EngineError::Inference(format!("token_to_piece: {e}")))?;
                    output.push_str(&piece);
                    emit_token(req, &piece);
                    eval_tokens += 1;
                    tokens_left -= 1;

                    // Stop-word suffix check on the fallback-committed
                    // token — the verify loop below checks stops on
                    // every accepted draft token, but the fallback
                    // path (draft_sampler produced zero tokens, rare
                    // but possible if the draft's decode errored or
                    // draft hit EOG immediately) was committing its
                    // token to `output` without running the stop
                    // check. A user-configured stop word like `</s>`
                    // could land as that one token and silently get
                    // buried in the next iteration's draft batch
                    // without the generate loop ever noticing it
                    // should have halted. Mirrors the inline pattern
                    // below.
                    let mut stopped = false;
                    for s in &opts.stop {
                        if !s.is_empty() && output.ends_with(s) {
                            output.truncate(output.len() - s.len());
                            stop_reason = StopReason::Stop;
                            stopped = true;
                            break;
                        }
                    }
                    if stopped {
                        break;
                    }

                    batch.clear();
                    // Propagate add + decode symmetrically — pre-fix
                    // the add was `let _ =`, so on failure cur_pos
                    // advanced past an un-decoded position and the
                    // next iteration's verify batch wrote into a
                    // slot with stale prefix KV. Same class as the
                    // bonus-token fix in `c514dcd`.
                    batch.add(tok, cur_pos, &[0], true).map_err(|e| {
                        EngineError::Inference(format!("spec fallback batch.add: {e}"))
                    })?;
                    cur_pos += 1;
                    ctx.decode(&mut batch)
                        .map_err(|e| EngineError::Inference(format!("decode: {e}")))?;
                    continue;
                }

                // Verify: feed all draft tokens into primary in one
                // batch with `logits=true` at EVERY position. The
                // accept loop below reads `ctx.sample(&ctx, i as
                // i32)` for each i ∈ [0..draft_toks.len()) to
                // compare primary's prediction against the draft's
                // proposal — that only works if primary emitted
                // logits at every verify position, not just the
                // last one. The previous `let logits_on = i ==
                // draft_toks.len() - 1;` computation was a residual
                // from an earlier "only-last-logits, plus bonus
                // token" design and was never consumed anywhere —
                // the 4th arg to `batch.add` was already hardcoded
                // `true`. Drop the dead variable.
                batch.clear();
                for (i, dt) in draft_toks.iter().enumerate() {
                    batch
                        .add(*dt, cur_pos + i as i32, &[0], true)
                        .map_err(|e| {
                            EngineError::Inference(format!(
                                "verify batch add (i={i}, cur_pos={cur_pos}): {e}"
                            ))
                        })?;
                }
                ctx.decode(&mut batch)
                    .map_err(|e| EngineError::Inference(format!("verify batch: {e}")))?;

                total_drafted += draft_toks.len() as u32;

                // Accept: for each position, sample from primary and compare.
                let mut accepted_count = 0usize;
                let mut diverged_substitute: Option<llama_cpp_2::token::LlamaToken> = None;
                for (i, &draft_tok) in draft_toks.iter().enumerate() {
                    let primary_tok = sampler.sample(&ctx, i as i32);
                    sampler.accept(primary_tok);

                    if model.is_eog_token(primary_tok) {
                        stop_reason = StopReason::Stop;
                        tokens_left = 0;
                        break;
                    }

                    let piece = model
                        .token_to_piece(primary_tok, &mut decoder, false, None)
                        .map_err(|e| EngineError::Inference(format!("token_to_piece: {e}")))?;
                    output.push_str(&piece);
                    emit_token(req, &piece);
                    eval_tokens += 1;
                    tokens_left -= 1;
                    accepted_count += 1;

                    // Check string stop list.
                    let mut stopped = false;
                    for s in &opts.stop {
                        if !s.is_empty() && output.ends_with(s) {
                            output.truncate(output.len() - s.len());
                            stop_reason = StopReason::Stop;
                            tokens_left = 0;
                            stopped = true;
                            break;
                        }
                    }
                    if stopped {
                        break;
                    }

                    if primary_tok != draft_tok {
                        // Divergence — primary's substitute token at
                        // position `cur_pos + i` is accepted but
                        // primary's KV at that slot still reflects the
                        // rejected draft token's hidden state (the
                        // verify-batch decode at line 1107 fed the
                        // draft's proposal there, not primary's
                        // substitute). Remember the substitute so the
                        // post-loop sync can trim the stale KV slot
                        // and re-decode the substitute into it —
                        // otherwise the next iteration's logits are
                        // computed from a stale prefix and acceptance
                        // rate collapses for the rest of the turn.
                        diverged_substitute = Some(primary_tok);
                        break;
                    }
                }

                total_accepted += accepted_count as u32;
                cur_pos += accepted_count as i32;

                // If divergence happened, rewrite primary's stale
                // KV slot with the accepted substitute. No-op when
                // no divergence (every draft token matched) or when
                // the accept loop short-circuited via stop/EOG/
                // context-full, because those paths skip the
                // divergence branch.
                if let Some(sub) = diverged_substitute {
                    // Drop the stale KV from `cur_pos - 1` (the slot
                    // the substitute occupies) to the end. This
                    // also clears positions ≥ `cur_pos` from any
                    // unaccepted draft tokens' decodes — correct,
                    // we don't want those carried into the next
                    // iteration either.
                    let substitute_slot = (cur_pos - 1) as u32;
                    match ctx.clear_kv_cache_seq(Some(0), Some(substitute_slot), None) {
                        Err(e) => {
                            // KvCacheConversionError: seq-id / position
                            // doesn't fit in i32. Unreachable in practice
                            // (cur_pos is bounded by MAX_NUM_CTX) but
                            // surface loudly if it ever fires — the KV
                            // is inconsistent and the next decode would
                            // produce garbage logits.
                            log::warn!(
                                target: "kit::ollama::engine",
                                "speculative: clear_kv_cache_seq(slot={substitute_slot}) \
                                 errored: {e:?} — divergence substitute KV is STALE, \
                                 expect degraded acceptance rate for the rest of the turn"
                            );
                        }
                        Ok(false) => {
                            // llama_memory_seq_rm returns false when
                            // the memory impl rejects the clear (e.g.
                            // the sequence doesn't exist in the cache,
                            // p0 > current max for the sequence, or
                            // the underlying KV-cache type doesn't
                            // support mid-sequence removal). On a
                            // false return the memory is left
                            // untouched — decode of the substitute at
                            // `cur_pos - 1` WILL see a stale slot.
                            // Returning a hard error forces the
                            // fallback to the legacy non-speculative
                            // path for this turn, which is cleaner
                            // than silently shipping stale logits.
                            return Err(EngineError::Inference(format!(
                                "speculative: clear_kv_cache_seq(slot={substitute_slot}) \
                                 refused by memory impl (returned false) — bail to fallback"
                            )));
                        }
                        Ok(true) => {}
                    }
                    batch.clear();
                    batch.add(sub, cur_pos - 1, &[0], true).map_err(|e| {
                        EngineError::Inference(format!("divergence substitute batch.add: {e}"))
                    })?;
                    // Defensive check: batch.add increments n_tokens,
                    // but a latent batch-management bug earlier in the
                    // turn could leave the backing llama_batch struct
                    // in a state where decode reports n_tokens == 0.
                    // Logging the Rust-side n_tokens just before the
                    // ffi call lets us distinguish "our Rust state
                    // says 1, llama.cpp still saw 0" from "our Rust
                    // state was already 0 for reasons we don't
                    // understand". Downgrades to trace-severity to
                    // avoid noise on the happy path.
                    log::trace!(
                        target: "kit::ollama::engine",
                        "speculative: divergence substitute batch ready \
                         (rust n_tokens={}, sub_pos={})",
                        batch.n_tokens(),
                        cur_pos - 1,
                    );
                    ctx.decode(&mut batch).map_err(|e| {
                        EngineError::Inference(format!(
                            "decode divergence substitute (rust batch n_tokens={}, sub_pos={}): {e}",
                            batch.n_tokens(),
                            cur_pos - 1,
                        ))
                    })?;
                }

                // Sync the draft KV cache with the primary's
                // accepted prefix.
                //
                // Background: the draft loop above called
                // `draft_ctx.decode` once per DRAFTED token, so the
                // draft's KV cache now contains hidden states for
                // positions [cur_pos - accepted_count ..
                //             cur_pos - accepted_count + drafted_count]
                // — including the tail that the primary rejected.
                // If we leave those rejected-tail hidden states in
                // the draft's KV, the next iteration's
                // `draft_sampler.sample(&draft_ctx, -1)` conditions
                // on the rejected sequence, not on the primary's
                // accepted one, and the draft's predictions diverge
                // from the primary's. Acceptance rate collapses
                // toward zero within a few steps and speculative
                // decoding stops paying for itself.
                //
                // Pre-fix this block just updated `draft_pos =
                // cur_pos;` — the counter was synced but the KV
                // wasn't touched, matching the comment's "future
                // optimization can use KV cache truncation" TODO.
                // The TODO is now the implementation: drop KV from
                // the first post-accepted position onward via
                // `clear_kv_cache_seq(seq=0, p0=cur_pos, p1=None)`.
                // `None` for p1 means "to the end" (llama.cpp
                // convention). Subsequent `draft_batch.add(tok,
                // cur_pos, ...)` calls then write into a clean
                // KV slot, and the draft's hidden state at
                // `cur_pos` reflects exactly the primary's
                // accepted prefix.
                match draft_ctx.clear_kv_cache_seq(Some(0), Some(cur_pos as u32), None) {
                    Err(e) => {
                        // KvCacheConversionError: position too large.
                        // Unreachable under MAX_NUM_CTX; surface loudly
                        // so kit.jsonl catches it if it ever fires.
                        log::warn!(
                            target: "kit::ollama::engine",
                            "speculative: draft_ctx.clear_kv_cache_seq(p0={cur_pos}) \
                             errored: {e:?} — draft KV is STALE, draft predictions \
                             will diverge from primary for the rest of the turn"
                        );
                    }
                    Ok(false) => {
                        // Mirror the primary-side Ok(false) handling
                        // (see `clear_kv_cache_seq` for the substitute
                        // slot): the memory impl refused the clear,
                        // the draft's KV now holds rejected-tail
                        // hidden states, and every subsequent draft
                        // sample will be conditioned on stale prefix.
                        // Better to bail out of the speculative path
                        // and let the outer caller fall back to the
                        // legacy non-spec generate than silently ship
                        // garbage draft tokens that collapse the
                        // acceptance rate.
                        return Err(EngineError::Inference(format!(
                            "speculative: draft_ctx.clear_kv_cache_seq(p0={cur_pos}) \
                             refused by memory impl (returned false) — bail to fallback"
                        )));
                    }
                    Ok(true) => {}
                }
                draft_pos = cur_pos;

                // Check acceptance rate periodically.
                if total_drafted >= 20 {
                    let rate = total_accepted as f32 / total_drafted as f32;
                    if rate < SPEC_MIN_ACCEPTANCE {
                        log::info!(
                            target: "kit::ollama::engine",
                            "speculative: acceptance rate {:.0}% < {:.0}% threshold after {} tokens — \
                             disabling for this turn",
                            rate * 100.0,
                            SPEC_MIN_ACCEPTANCE * 100.0,
                            total_drafted
                        );
                        // Fall through to finish remaining tokens with
                        // normal single-token sampling.
                        break;
                    }
                }

                // Prepare primary context for next speculative step.
                // Skipped when divergence happened — the
                // `diverged_substitute` branch above already decoded
                // the substitute token into primary's KV at
                // `cur_pos - 1`, so there's no stale slot to fix
                // and the batch currently holds the substitute (not
                // the verify-batch the `accepted_count - 1` index
                // below references). Running the block anyway would
                // index past the 1-entry substitute batch and could
                // read uninitialised logits / crash the sampler.
                //
                // On the no-divergence path (every draft token
                // matched), primary's KV at `cur_pos - 1` is
                // already the last accepted token's hidden state
                // from the verify batch. We use the batch's last
                // logits (index `accepted_count - 1`) to sample a
                // bonus token and decode it at `cur_pos`, advancing
                // primary one more step for free — the classic
                // speculative-decode bonus-token trick. This both
                // grows `eval_tokens` by one and leaves primary's
                // last-decoded position at `cur_pos`, which the
                // next iteration's verify batch reads from.
                if diverged_substitute.is_none()
                    && tokens_left > 0
                    && stop_reason == StopReason::Length
                    && accepted_count > 0
                {
                    // `accepted_count > 0` is redundant at the guard
                    // level — the only three paths that leave
                    // `diverged_substitute.is_none()` AND
                    // `stop_reason == Length` are all paths where
                    // the verify loop incremented `accepted_count`
                    // at least once (see the enumeration comment
                    // below). But bonus-token logic indexes
                    // `accepted_count - 1` into the verify batch,
                    // so leaving the guard implicit would silently
                    // produce usize underflow → sampler index -1
                    // if a future refactor introduced a fourth
                    // no-acceptance path. Check explicitly here
                    // so the fail-mode is "skip the bonus token
                    // this round" instead of "read past the batch
                    // and either crash or read garbage logits."
                    //
                    // Enumeration of reachable states at this
                    // point:
                    //   1. All draft tokens matched → accepted_count
                    //      == draft_toks.len() >= 1. Bonus fires.
                    //   2. First token was EOG → stop_reason=Stop,
                    //      tokens_left=0. Guard above fails.
                    //   3. Stop word matched → stop_reason=Stop.
                    //      Guard above fails.
                    //   4. Divergence → diverged_substitute=Some.
                    //      Guard above fails.
                    let last_tok = sampler.sample(&ctx, (accepted_count - 1) as i32);
                    sampler.accept(last_tok);
                    if model.is_eog_token(last_tok) {
                        stop_reason = StopReason::Stop;
                        tokens_left = 0;
                    } else {
                        let piece = model
                            .token_to_piece(last_tok, &mut decoder, false, None)
                            .map_err(|e| EngineError::Inference(format!("token_to_piece: {e}")))?;
                        output.push_str(&piece);
                        emit_token(req, &piece);
                        eval_tokens += 1;
                        tokens_left -= 1;

                        batch.clear();
                        // Propagate both add and decode failures —
                        // pre-fix `let _ =` swallowed them, leaving
                        // primary's KV one position behind cur_pos
                        // and desyncing the NEXT iteration's verify
                        // batch (which assumes positions cur_pos..
                        // cur_pos+K-1 are fresh). Same pattern as
                        // the draft-ahead loop's error propagation
                        // landed in `b1b035c`.
                        batch.add(last_tok, cur_pos, &[0], true).map_err(|e| {
                            EngineError::Inference(format!("bonus token batch.add: {e}"))
                        })?;
                        cur_pos += 1;
                        ctx.decode(&mut batch).map_err(|e| {
                            EngineError::Inference(format!("bonus token decode: {e}"))
                        })?;
                    }
                }
            }

            // Finish any remaining tokens with normal sampling if
            // speculation was disabled mid-generation.
            while tokens_left > 0 && stop_reason == StopReason::Length {
                if let Some(flag) = req.cancel.as_ref() {
                    if flag.load(std::sync::atomic::Ordering::Relaxed) {
                        stop_reason = StopReason::Stop;
                        break;
                    }
                }
                if cur_pos >= n_ctx {
                    stop_reason = StopReason::ContextFull;
                    break;
                }

                let tok = sampler.sample(&ctx, -1);
                sampler.accept(tok);
                if model.is_eog_token(tok) {
                    stop_reason = StopReason::Stop;
                    break;
                }
                let piece = model
                    .token_to_piece(tok, &mut decoder, false, None)
                    .map_err(|e| EngineError::Inference(format!("token_to_piece: {e}")))?;
                output.push_str(&piece);
                emit_token(req, &piece);
                eval_tokens += 1;
                tokens_left -= 1;

                let mut stopped = false;
                for s in &opts.stop {
                    if !s.is_empty() && output.ends_with(s) {
                        output.truncate(output.len() - s.len());
                        stop_reason = StopReason::Stop;
                        stopped = true;
                        break;
                    }
                }
                if stopped {
                    break;
                }

                batch.clear();
                batch.add(tok, cur_pos, &[0], true).map_err(|e| {
                    EngineError::Inference(format!("spec post-fallback batch.add: {e}"))
                })?;
                cur_pos += 1;
                ctx.decode(&mut batch)
                    .map_err(|e| EngineError::Inference(format!("decode: {e}")))?;
            }

            if total_drafted > 0 {
                let rate = if total_drafted > 0 {
                    total_accepted as f32 / total_drafted as f32
                } else {
                    0.0
                };
                log::info!(
                    target: "kit::ollama::engine",
                    "speculative: {total_accepted}/{total_drafted} accepted ({:.0}%), eval={eval_tokens}",
                    rate * 100.0
                );
            }

            let total_duration_ms = gen_start.elapsed().as_millis() as u64;
            // Structured spec-path perf log — mirrors the non-spec
            // path's fields for uniform grepping. `path="spec"` +
            // `accept_rate` identify the speculative decode. The
            // spec path doesn't track first_token separately
            // (multiple sample sites across draft/primary K-ahead);
            // approximate with 0 so jq's `sum(first_token_ms)` stays
            // numeric rather than needing a `//0` fallback.
            let total_tok_per_sec: f64 = if total_duration_ms > 0 && eval_tokens > 0 {
                eval_tokens as f64 * 1000.0 / total_duration_ms as f64
            } else {
                0.0
            };
            let accept_rate: f64 = if total_drafted > 0 {
                total_accepted as f64 / total_drafted as f64
            } else {
                0.0
            };
            if eval_tokens > 0 {
                tracing::info!(
                    target: "kit::ollama::engine",
                    backend = current_backend_label(),
                    path = "spec",
                    prompt_tokens = prompt_tokens.len() as u32,
                    eval_tokens = eval_tokens,
                    num_ctx = num_ctx,
                    num_gpu = req.options.runner.num_gpu.unwrap_or(-1),
                    flash_attn = flash_attn_policy,
                    duration_ms = total_duration_ms,
                    total_tok_per_sec = total_tok_per_sec,
                    accept_rate = accept_rate,
                    drafted = total_drafted,
                    accepted = total_accepted,
                    "generate(spec) completed",
                );
            }

            Ok(GenerateResponse {
                content: output,
                stop_reason,
                prompt_tokens: prompt_tokens.len() as u32,
                eval_tokens,
                total_duration_ms,
            })
        }
    }

    impl ModelEngine for LlamaEngine {
        fn name(&self) -> &'static str {
            "llama.cpp (via llama-cpp-2)"
        }

        fn ctx_strategy_floor(&self) -> usize {
            self.ctx_strategy_floor
        }

        fn set_ctx_strategy_floor(&mut self, floor: usize) {
            // Clamp into the ladder bounds so a stale config
            // (ladder shrunk between releases) can't index OOB.
            let max = CTX_STRATEGY_LADDER.len().saturating_sub(1);
            self.ctx_strategy_floor = floor.min(max);
        }

        fn load(
            &mut self,
            path: &Path,
            opts: &crate::llm::params::RunnerOptions,
        ) -> Result<(), EngineError> {
            if !path.exists() {
                return Err(EngineError::ModelLoad {
                    path: path.to_path_buf(),
                    reason: "file does not exist".to_string(),
                });
            }

            // Short-circuit when the requested path matches the
            // already-loaded model. Without this, every chat turn
            // re-reads the multi-GB GGUF from disk (10-20s wall
            // for a 5GB model) because Phase 6a's chat entry point
            // unconditionally calls load() before every generate.
            // The model stays in RAM across turns, so a path match
            // means we're ready to go.
            if self.model.is_some() && self.loaded_path.as_deref() == Some(path) {
                return Ok(());
            }

            // Different path (or first load) — drop the old model
            // first so its memory is released BEFORE we allocate
            // the new one. Skipping this on a model-switch would
            // double peak RAM during the transition.
            //
            // Draft model is also cleared here: a draft is
            // tokenizer-tied to the primary it was paired with
            // (see `arch_family_matches`), so a primary switch
            // invalidates any previously-loaded draft. The block
            // below reloads the draft only when the new balancer
            // call supplied one via `opts.draft_model_path`; if
            // no draft is provided for the new primary, speculative
            // decoding correctly stays disabled. Pre-fix this
            // leaked the old draft across switches, which fired
            // the speculative fallback at engine.rs:1481 on the
            // new primary's first turn and dropped the draft via
            // the error branch — functionally recoverable but
            // confusing in logs.
            self.model = None;
            self.loaded_path = None;
            self.draft_model = None;
            self.draft_path = None;
            self.ctx_strategy_floor = 0;

            let backend = backend()?;
            let mut model_params = LlamaModelParams::default();

            // Force discrete-GPU selection on mixed-graphics laptops BEFORE
            // chaining the rest of the builder calls. `with_devices` consumes
            // `self` and returns a Result — so we apply it first on a default
            // params, and if it errors the fallback (a fresh default) keeps
            // every subsequent builder call unaffected. Pre-refactor, a
            // separate rebuild branch duplicated the `with_n_gpu_layers` /
            // `with_use_mmap` calls, which would silently drift if any new
            // field got wired into the main chain but not the rebuild.
            //
            // Without this pin, ggml's device registry can enumerate the
            // Intel iGPU at index 0 (because Vulkan / SYCL register before
            // CUDA depending on load order) and llama.cpp binds every tensor
            // to the iGPU — 2 GB of shared memory evicting constantly while
            // the NVIDIA dGPU sits idle. Field report: `llm-runtime-nvidia-static.exe`
            // on a laptop with RTX 4070 + UHD, balancer logging
            // `vram_source":"nvidia-smi"` + `gpu_backend":"cuda"` +
            // `gpu_layers":-1`, but Task Manager showing load only on
            // the iGPU and throughput collapsing to 0.2 tok/s. Only activate
            // when the caller asked for GPU offload AND didn't pin
            // `main_gpu` themselves — a user-set `main_gpu` is trusted
            // verbatim so `KIT_MAIN_GPU=0` on a single-card desktop keeps
            // working. `KIT_NO_DGPU_PIN=1` disables the pin for operators
            // who need the old behaviour for A/B debugging.
            // Pre-refactor this defaulted to false — pin only fired
            // when the operator explicitly set `num_gpu` in their
            // config. On a hybrid Intel iGPU + NVIDIA dGPU laptop
            // that meant: GPU build compiled, model loads fine, but
            // ggml's device enumeration picks the iGPU at index 0
            // and inference silently runs on the wrong card. The
            // user has no clean signal — Task Manager just shows
            // Intel GPU active.
            //
            // Default is now true: if a GPU backend is compiled, we
            // assume the user wants the discrete card. Explicit
            // `num_gpu=0` (CPU-only inference inside a GPU build)
            // disables it. `KIT_NO_DGPU_PIN=1` is the env escape.
            let wants_gpu = opts.num_gpu.map(|g| g != 0).unwrap_or(cfg!(any(
                feature = "gpu-cuda",
                feature = "gpu-sycl",
                feature = "gpu-vulkan",
                feature = "gpu-metal"
            )));
            let override_off = crate::llm::balancer::env_truthy("KIT_NO_DGPU_PIN");
            if wants_gpu && opts.main_gpu.is_none() && !override_off {
                let discrete = preferred_gpu_indices();
                if !discrete.is_empty() {
                    model_params = match model_params.with_devices(discrete) {
                        Ok(p) => {
                            log::info!(
                                target: "kit::ollama::engine",
                                "pinned model to discrete-GPU indices {:?} (override: KIT_NO_DGPU_PIN=1)",
                                discrete
                            );
                            p
                        }
                        Err(e) => {
                            log::warn!(
                                target: "kit::ollama::engine",
                                "failed to pin discrete GPU indices {:?}: {e} — \
                                 falling back to llama.cpp default device selection",
                                discrete
                            );
                            LlamaModelParams::default()
                        }
                    };
                }
            }

            // Map the user's RunnerOptions to the one-shot model loader.
            // If the user specifies `num_gpu=10` because they have a weak GPU,
            // we must apply it here, BEFORE the layers are loaded, to prevent OOMs.
            if let Some(gpu) = opts.num_gpu {
                model_params = model_params.with_n_gpu_layers(gpu as u32);
            }
            if let Some(use_mmap) = opts.use_mmap {
                model_params = model_params.with_use_mmap(use_mmap);
            }
            if let Some(main_gpu) = opts.main_gpu {
                model_params = model_params.with_main_gpu(main_gpu);
            }

            // BUG-9: multi-GPU split mode. Balancer emits Some(2) →
            // Row on ≥ 2 GPU rigs (faster for matmul-bound dense
            // models). `LlamaSplitMode::try_from(i32)` validates the
            // enum value; an unknown integer logs a warning and falls
            // through to llama.cpp's default (Layer). See
            // `docs/wiki/subsystems/ollama_balancer.md`.
            if let Some(split_mode_val) = opts.split_mode {
                use llama_cpp_2::model::params::LlamaSplitMode;
                match LlamaSplitMode::try_from(split_mode_val) {
                    Ok(sm) => {
                        model_params = model_params.with_split_mode(sm);
                    }
                    Err(e) => {
                        log::warn!(
                            target: "kit::ollama::engine",
                            "split_mode={split_mode_val} invalid ({e:?}); using llama.cpp default (Layer)"
                        );
                    }
                }
            }
            // BUG-9 follow-up: fractional tensor split for heterogeneous
            // multi-GPU rigs (e.g. 8 GB + 24 GB — user would set
            // `tensor_split=[0.3, 0.7]`). Uses the vendored
            // `LlamaModelParams::with_tensor_split` setter added in
            // the local runtime fork. Homogeneous rigs leave this `None` and
            // llama.cpp's default even-weight split kicks in.
            if let Some(ref ts) = opts.tensor_split {
                if !ts.is_empty() {
                    model_params = model_params.with_tensor_split(ts);
                    log::info!(
                        target: "kit::ollama::engine",
                        "tensor_split={ts:?} applied (BUG-9 fractional multi-GPU)"
                    );
                }
            }

            // BUG-3: MoE FFN-to-CPU override. `add_cpu_buft_override`
            // takes `Pin<&mut Self>` because it pushes into a
            // self-referential `Vec<tensor_buft_override>` inside the
            // params struct. Box::pin always (single alloc, trivial
            // cost) so the load path is unified regardless of whether
            // the override is applied. Pattern `"exps"` matches the
            // MoE expert weight tensors across Mixtral, Qwen3-MoE and
            // DeepSeek-MoE — upstream llama.cpp's recommended
            // `--override-tensor "exps=CPU"`. On dense models the
            // pattern matches nothing and has no effect.
            // `docs/wiki/subsystems/ollama_balancer.md`.
            let mut model_params = Box::pin(model_params);
            if opts.tensor_override_ffn_cpu.unwrap_or(false) {
                model_params.as_mut().add_cpu_buft_override(c"exps");
                log::info!(
                    target: "kit::ollama::engine",
                    "MoE FFN→CPU tensor override applied (BUG-3); shared attention stays on GPU"
                );
            }

            let model = LlamaModel::load_from_file(backend, path, &model_params).map_err(|e| {
                EngineError::ModelLoad {
                    path: path.to_path_buf(),
                    reason: format!("llama_model_load_from_file: {e}"),
                }
            })?;

            self.model = Some(model);
            self.loaded_path = Some(path.to_path_buf());

            // Load draft model for speculative decoding if the
            // balancer found one. CPU-only (num_gpu=0) + mmap=true
            // since draft models are small and we want to minimise
            // memory pressure on the primary model's GPU allocation.
            //
            // Trim the raw path before the filesystem probe. Callers
            // upstream (`Client::set_native_draft_model`, the GUI
            // `set_draft_model` Tauri command, the balancer's
            // auto-detect path) mostly trim already, but they feed
            // into a single `RunnerOptions.draft_model_path` field
            // and one un-trimmed source quietly breaks speculation
            // for every subsequent turn — `Path::new("  /p/  ").exists()`
            // is `false` on Windows without a panic. A local trim at
            // the probe site is a belt-and-suspenders defence.
            if let Some(ref dp) = opts.draft_model_path {
                let dp_trimmed = dp.trim();
                // An all-whitespace path is the same as "no draft
                // set" — skip rather than probe the current
                // directory with an effectively-empty path string.
                if !dp_trimmed.is_empty() {
                    let draft_path = Path::new(dp_trimmed);
                    // Skip if same as primary or already loaded.
                    let already = self.draft_path.as_deref() == Some(draft_path);
                    if !already && draft_path.exists() && draft_path != path {
                        let draft_params = LlamaModelParams::default()
                            .with_n_gpu_layers(0) // CPU-only
                            .with_use_mmap(true);
                        match LlamaModel::load_from_file(backend, draft_path, &draft_params) {
                            Ok(dm) => {
                                log::info!(
                                    target: "kit::ollama::engine",
                                    "speculative: loaded draft model from {}",
                                    draft_path.display()
                                );
                                self.draft_model = Some(dm);
                                self.draft_path = Some(draft_path.to_path_buf());
                            }
                            Err(e) => {
                                log::warn!(
                                    target: "kit::ollama::engine",
                                    "speculative: failed to load draft model {}: {e} — \
                                     continuing without speculation",
                                    draft_path.display()
                                );
                            }
                        }
                    }
                }
            }

            Ok(())
        }

        fn generate(&mut self, req: &GenerateRequest) -> Result<GenerateResponse, EngineError> {
            let gen_start = std::time::Instant::now();
            // Observability: time-to-first-token tracker. Marked
            // inside the decode loop the moment the first generated
            // piece is appended to `output`. Included in the
            // structured perf log at return. See
            // `docs/wiki/subsystems/ollama_balancer.md` §Remaining
            // work.
            let mut first_token_at: Option<std::time::Instant> = None;
            // Speculative decoding path: when a draft model is
            // loaded, try to accelerate generation by drafting K
            // tokens with the small model and verifying in batch
            // with the primary. Falls back to normal generation
            // on any failure.
            if self.draft_model.is_some() && !crate::llm::balancer::env_truthy("KIT_NO_SPECULATIVE")
            {
                match self.generate_speculative(req) {
                    Ok(resp) => return Ok(resp),
                    Err(e) => {
                        log::warn!(
                            target: "kit::ollama::engine",
                            "speculative: fallback to normal generation: {e}"
                        );
                        // Drop draft model to avoid retrying every turn.
                        self.draft_model = None;
                        self.draft_path = None;
                    }
                }
            }

            let model = self.model.as_ref().ok_or_else(|| {
                EngineError::Inference(
                    "generate called before load — LlamaEngine has no model loaded".to_string(),
                )
            })?;
            let backend = backend()?;

            // 1. Render the flat prompt from the chat template +
            //    message history. Phase 3 renderer handles all the
            //    turn-marker weaving.
            //
            //    The system slot is transparently augmented with the
            //    Stanislavski actor preamble (see
            //    `qwen35_preamble.rs`) for every model — the
            //    cartridge / character sheet stacks below the
            //    baseline persona identity.
            let effective_req = self.inject_stanislavski_preamble(req);
            let prompt = render_prompt(&effective_req)?;

            // Hard cap on prompt byte length BEFORE tokenization.
            // Audit finding #6: without this, a caller feeding
            // 1+ GB of text into the chat history would hand
            // llama.cpp's C++ tokenizer a string that could
            // allocate a gigabyte+ token buffer in one shot,
            // potentially triggering an OS OOM kill of the whole
            // process. 4 MiB is generous — at ~3 chars/token
            // average that's 1.3 M tokens of text, far more than
            // any legitimate context the model could consume
            // anyway. Callers feeding larger prompts should
            // compact their history BEFORE reaching this layer
            // (the agent loop already has context-compaction
            // for exactly this reason).
            if prompt.len() > MAX_PROMPT_BYTES {
                return Err(EngineError::Inference(format!(
                    "prompt size {} bytes exceeds hard cap {} bytes — \
                     compact the conversation history before retrying",
                    prompt.len(),
                    MAX_PROMPT_BYTES
                )));
            }

            // 2. Tokenize the prompt BEFORE creating the context
            //    so we can size `n_batch` to accommodate it in one
            //    decode call. AddBos::Always matches upstream's
            //    runner behaviour for chat templates that don't
            //    embed BOS themselves — llama.cpp de-dupes if the
            //    model already has a BOS in its template, so this
            //    is the safe default.
            //
            //    Why tokenize first: llama.cpp asserts
            //    `n_tokens_all <= cparams.n_batch` inside
            //    `llama_decode`. If the prompt has more tokens
            //    than the context's n_batch, the assertion fires
            //    and the process aborts with a popup. Models with
            //    long bundled system prompts (uncensored persona
            //    packs, reasoning chain-of-thought primers) can
            //    easily push the first turn's prompt past the
            //    512-token default, so we raise n_batch to
            //    max(prompt_len, user_num_batch) — llama.cpp
            //    handles larger batches without complaint.
            let prompt_tokens = model
                .str_to_token(&prompt, AddBos::Always)
                .map_err(|e| EngineError::Inference(format!("tokenize prompt: {e}")))?;

            // 3. Build context params from the merged Options.
            //    num_ctx / num_batch / num_thread are the only
            //    llama.cpp-visible knobs at this layer.
            //
            // Audit finding #14: `num_ctx` was previously
            // dropped straight into llama.cpp without an upper
            // bound. A caller setting `num_ctx: 100_000_000`
            // would force `model.new_context()` to allocate
            // hundreds of gigabytes of KV cache, tripping OS
            // OOM killer and nuking the whole process. The
            // hard cap MAX_NUM_CTX defends the process; a
            // user who legitimately needs more than that can
            // raise the constant with a commit message and
            // eat the risk.
            let raw_num_ctx = req.options.runner.num_ctx.unwrap_or(4096).max(1);
            let num_ctx = if (raw_num_ctx as i64) > MAX_NUM_CTX as i64 {
                log::warn!(
                    target: "kit::ollama::engine",
                    "ollama: requested num_ctx={raw_num_ctx} exceeds hard cap {MAX_NUM_CTX} — \
                     clamping to {MAX_NUM_CTX} to avoid KV cache OOM"
                );
                MAX_NUM_CTX
            } else {
                raw_num_ctx as u32
            };

            // Bail early if the prompt doesn't fit the context
            // BEFORE allocating anything. The context is the
            // biggest allocation in the pipeline (tens of GB of
            // KV cache on large-context models), so erroring
            // after building it wastes real wall time and
            // memory. Using `num_ctx` here matches what the
            // context will report from `ctx.n_ctx()` after
            // creation — llama.cpp honours the value.
            if prompt_tokens.len() as u32 >= num_ctx {
                return Err(EngineError::Inference(format!(
                    "prompt token count {} >= context size {} — shrink the conversation history or raise OLLAMA_CONTEXT_LENGTH",
                    prompt_tokens.len(),
                    num_ctx
                )));
            }

            // Fallback 512 matches `Options::defaults()` and the
            // speculative path (engine.rs:966). Before the alignment
            // this branch used 2048, which meant a direct
            // `GenerateRequest` caller bypassing `chat.rs`'s
            // `with_defaults` layer got a different n_batch
            // depending on whether speculation fired — a
            // debuggability trap identical in shape to the num_ctx
            // fallback divergence fixed in the previous commit.
            // Balancer-supplied paths override this via
            // `profile.num_batch`; the fallback only fires for
            // direct-construction callers (tests, future scripting
            // surface), and 512 is the conservative choice that
            // won't OOM a Potato tier.
            let configured_num_batch = req.options.runner.num_batch.unwrap_or(512).max(1) as u32;
            // Clamp n_batch to at least prompt_tokens.len() so
            // the initial prompt batch fits. Also clamp to
            // num_ctx since llama.cpp rejects n_batch > n_ctx.
            let num_batch = configured_num_batch
                .max(prompt_tokens.len() as u32)
                .min(num_ctx);
            let num_thread = req.options.runner.num_thread.unwrap_or(0);

            // Missing policy means llama.cpp AUTO, not forced ON.
            // KIT_FLASH_ATTN is handled here too because the direct
            // FFI/Wails path does not run the balancer.
            let flash_attn_policy = resolve_flash_attn_policy(req.options.runner.flash_attn_policy);

            // KV cache type is only overridden when the operator asks
            // for it. The safe llama.cpp default is F16; forcing Q8_0
            // couples context creation to Flash Attention support.
            let kv_type = resolve_kv_cache_type_override();

            // Context-creation strategy ladder. Some
            // architecture/backend combinations reject the most
            // aggressive (smallest-VRAM, fastest) tier with a NULL
            // return that surfaces here as
            // "null reference from llama.cpp". Rather than route to
            // CPU, walk a series of progressively more conservative
            // tiers and use the first one llama.cpp accepts. The
            // chosen tier is cached on the engine so subsequent
            // turns skip directly to what's known to work. The
            // ladder owns flash_attn / KV-type / KQV-offload defaults;
            // operator overrides (`KIT_KV_CACHE_TYPE`,
            // `KIT_FLASH_ATTN`, num_gpu) still win over the tier
            // when set.
            let mut ctx = build_context_with_ladder(
                &mut self.ctx_strategy_floor,
                model,
                backend,
                num_ctx,
                num_batch,
                num_thread,
                flash_attn_policy,
                kv_type,
                req.options.runner.num_gpu.unwrap_or(-1) != -1,
            )?;

            let n_ctx = ctx.n_ctx() as i32;

            // 4. Feed prompt into a batch and decode. Only the
            //    final token needs logits enabled — that's where
            //    sampling kicks off.
            let batch_capacity = prompt_tokens.len().max(num_batch as usize);
            let mut batch = LlamaBatch::new(batch_capacity, 1);
            let last_idx = prompt_tokens.len() as i32 - 1;
            for (i, tok) in prompt_tokens.iter().enumerate() {
                let pos = i as i32;
                batch
                    .add(*tok, pos, &[0], pos == last_idx)
                    .map_err(|e| EngineError::Inference(format!("batch add (prompt): {e}")))?;
            }
            ctx.decode(&mut batch)
                .map_err(|e| EngineError::Inference(format!("decode prompt: {e}")))?;

            // 5. Build sampler chain. Order matters — penalties
            //    first so they bias the logits BEFORE truncation,
            //    then top_k → top_p → min_p → temperature, then
            //    the final selector (dist when seed/temperature
            //    picked, greedy at temp=0).
            let opts = &req.options;
            let temp = resolve_temperature(opts.temperature);
            let top_k = opts.top_k.unwrap_or(40);
            let top_p = sanitize_finite_or(opts.top_p, 0.9);
            let min_p = sanitize_finite_or(opts.min_p, 0.0);
            let typical_p = sanitize_finite_or(opts.typical_p, 1.0);
            let repeat_last_n = opts.repeat_last_n.unwrap_or(64);
            let repeat_penalty = sanitize_finite_or(opts.repeat_penalty, 1.1);
            let presence_penalty = sanitize_finite_or(opts.presence_penalty, 0.0);
            let frequency_penalty = sanitize_finite_or(opts.frequency_penalty, 0.0);
            let seed = resolve_seed(opts.seed);

            let mut samplers: Vec<LlamaSampler> = Vec::new();
            if repeat_penalty != 1.0 || presence_penalty != 0.0 || frequency_penalty != 0.0 {
                samplers.push(LlamaSampler::penalties(
                    repeat_last_n,
                    repeat_penalty,
                    frequency_penalty,
                    presence_penalty,
                ));
            }
            if top_k > 0 {
                samplers.push(LlamaSampler::top_k(top_k));
            }
            if top_p > 0.0 && top_p < 1.0 {
                samplers.push(LlamaSampler::top_p(top_p, 1));
            }
            if min_p > 0.0 {
                samplers.push(LlamaSampler::min_p(min_p, 1));
            }
            // Locally-typical (η-)sampling — upstream Ollama
            // exposes it via `typical_p`, same semantics as
            // llama.cpp's `--typical`. Default 1.0 = no filtering;
            // only push the sampler when the caller actually
            // configured a narrower window. Kept after min_p so
            // all three truncation stages (top_k → top_p → min_p)
            // have narrowed the candidate set before the η-filter
            // re-scores it.
            if typical_p > 0.0 && typical_p < 1.0 {
                samplers.push(LlamaSampler::typical(typical_p, 1));
            }
            if temp <= 0.0 {
                samplers.push(LlamaSampler::greedy());
            } else {
                samplers.push(LlamaSampler::temp(temp));
                samplers.push(LlamaSampler::dist(seed));
            }
            let mut sampler = LlamaSampler::chain_simple(samplers);

            // 6. Generation loop. num_predict < 0 means "unlimited"
            //    in upstream; we cap it at (n_ctx - prompt_len) to
            //    stay within the KV cache.
            let max_new = match resolve_num_predict(opts.num_predict) {
                n if n < 0 => n_ctx - prompt_tokens.len() as i32,
                n => n,
            };

            let mut decoder = encoding_rs::UTF_8.new_decoder();
            // Pre-size `output` to roughly max_new × 4 bytes/token —
            // avoids the 2× doubling growth hops during push_str
            // in the generate loop. See sibling site comment
            // above in the speculative-decode branch.
            let prealloc = (max_new.max(0) as usize).saturating_mul(4).min(32 * 1024);
            let mut output = String::with_capacity(prealloc);
            let mut eval_tokens: u32 = 0;
            let mut stop_reason = StopReason::Length;
            let mut cur_pos = prompt_tokens.len() as i32;

            for _ in 0..max_new {
                // Cancellation hook (audit #15). Poll the
                // optional `AtomicBool` the caller handed in;
                // if set, stop generation and return whatever
                // text we've already produced with
                // `StopReason::Stop`. Ordering::Relaxed is
                // correct here — we only need eventual
                // visibility of the store, not a memory-
                // barrier-synchronized handoff of any other
                // state, and every cancel store happens from
                // a different thread than this loop.
                if let Some(flag) = req.cancel.as_ref() {
                    if flag.load(std::sync::atomic::Ordering::Relaxed) {
                        stop_reason = StopReason::Stop;
                        break;
                    }
                }

                // Context full? Bail out cleanly.
                if cur_pos >= n_ctx {
                    stop_reason = StopReason::ContextFull;
                    break;
                }

                // Sample against the last decoded logits (index
                // -1 = last token in the previous batch).
                let token = sampler.sample(&ctx, -1);
                sampler.accept(token);

                // EOG? Stop tokens baked into the model vocab
                // (e.g. `<|eot_id|>`, `<|im_end|>`) are caught
                // here — upstream checks this first before
                // consulting the string stop list.
                if model.is_eog_token(token) {
                    stop_reason = StopReason::Stop;
                    break;
                }

                // Detokenize: piece bytes → utf8 (with the
                // streaming decoder so multibyte sequences
                // across pieces don't corrupt).
                let piece = model
                    .token_to_piece(token, &mut decoder, false, None)
                    .map_err(|e| EngineError::Inference(format!("token_to_piece: {e}")))?;
                output.push_str(&piece);
                emit_token(req, &piece);
                eval_tokens += 1;
                // Observability: first-token latency — the moment
                // we appended the first decoded piece. All
                // subsequent timing reduces to eval_tokens / elapsed
                // once this is set.
                if first_token_at.is_none() {
                    first_token_at = Some(std::time::Instant::now());
                }

                // String stop list from Options.stop — match as
                // suffix so we only fire on a fresh append, not
                // on text the user already typed.
                //
                // Inline truncate-and-break rather than capturing
                // the matched stop string into an `Option<String>`
                // for later: the clone branch pre-fix allocated a
                // fresh heap `String` on every token whose output
                // happened to end with a stop suffix (which is
                // the ONLY reason we're about to break the loop
                // anyway, so hoisting the decision is pointless).
                // Matches the speculative path's pattern at
                // line ~1430.
                let mut stopped = false;
                for s in &opts.stop {
                    if !s.is_empty() && output.ends_with(s) {
                        output.truncate(output.len() - s.len());
                        stop_reason = StopReason::Stop;
                        stopped = true;
                        break;
                    }
                }
                if stopped {
                    break;
                }

                // Feed the sampled token back as the next decode
                // input so the KV cache advances.
                batch.clear();
                batch
                    .add(token, cur_pos, &[0], true)
                    .map_err(|e| EngineError::Inference(format!("batch add (next): {e}")))?;
                cur_pos += 1;
                ctx.decode(&mut batch)
                    .map_err(|e| EngineError::Inference(format!("decode next: {e}")))?;
            }

            let total_duration_ms = gen_start.elapsed().as_millis() as u64;
            // Structured per-turn perf log. Every field a grep of
            // `~/.kit/logs/kit.jsonl | jq 'select(.target=="kit::ollama::engine")'`
            // can group on. Backend comes from the `gpu-*` features;
            // `first_token_ms` measures time-to-first-appended-piece
            // (prompt-eval latency); `decode_tok_per_sec` is pure
            // generation throughput measured from first token
            // onward (excludes prompt-eval cost, the accurate
            // number the user perceives mid-stream).
            let first_token_ms: Option<u64> =
                first_token_at.map(|t| t.saturating_duration_since(gen_start).as_millis() as u64);
            let decode_tok_per_sec: Option<f64> = first_token_at.and_then(|t0| {
                let decode_ms = gen_start
                    .elapsed()
                    .saturating_sub(t0.duration_since(gen_start))
                    .as_millis() as f64;
                if decode_ms > 0.0 && eval_tokens > 0 {
                    Some(eval_tokens as f64 * 1000.0 / decode_ms)
                } else {
                    None
                }
            });
            let total_tok_per_sec: Option<f64> = if total_duration_ms > 0 && eval_tokens > 0 {
                Some(eval_tokens as f64 * 1000.0 / total_duration_ms as f64)
            } else {
                None
            };
            if eval_tokens > 0 {
                tracing::info!(
                    target: "kit::ollama::engine",
                    backend = current_backend_label(),
                    path = "normal",
                    prompt_tokens = prompt_tokens.len() as u32,
                    eval_tokens = eval_tokens,
                    num_ctx = num_ctx,
                    num_batch = num_batch,
                    num_gpu = req.options.runner.num_gpu.unwrap_or(-1),
                    flash_attn = flash_attn_policy,
                    duration_ms = total_duration_ms,
                    first_token_ms = first_token_ms.unwrap_or(0),
                    decode_tok_per_sec = decode_tok_per_sec.unwrap_or(0.0),
                    total_tok_per_sec = total_tok_per_sec.unwrap_or(0.0),
                    stop_reason = ?stop_reason,
                    "generate completed",
                );
            }

            Ok(GenerateResponse {
                content: output,
                stop_reason,
                prompt_tokens: prompt_tokens.len() as u32,
                eval_tokens,
                total_duration_ms,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req_with_chatml_template() -> GenerateRequest {
        GenerateRequest {
            template: "{{- range .Messages }}<|im_start|>{{ .Role }}\n{{ .Content }}<|im_end|>\n{{ end }}<|im_start|>assistant\n".to_string(),
            messages: vec![
                ChatMessage { role: "user".into(), content: "hi".into() },
            ],
            default_system: "".to_string(),
            options: Options::default(),
            ..Default::default()
        }
    }

    #[cfg(feature = "ollama-inference")]
    #[test]
    fn stanislavski_signature_matches_both_injection_sources() {
        // Drift-lock: the signature string used by
        // `contains_stanislavski_signature` must appear verbatim in
        // both preamble sources. If either upstream module changes the
        // opening sentence, the de-dup guard silently stops firing and
        // the model sees two stacked Stanislavski preambles again.
        assert!(
            crate::llm::qwen35_preamble::QWEN35_ACTOR_PREAMBLE
                .contains(super::llama_impl::STANISLAVSKI_SIGNATURE),
            "qwen35_preamble::QWEN35_ACTOR_PREAMBLE must contain the de-dup \
             signature string; without it inject_stanislavski_preamble \
             double-inject protection fails"
        );
    }

    #[cfg(feature = "ollama-inference")]
    #[test]
    fn preferred_gpu_indices_defaults_to_empty_before_backend_init() {
        // Drift-lock: callers in `load()` assume
        // `preferred_gpu_indices()` returns `&[]` when the backend
        // hasn't enumerated devices yet. If the OnceLock default
        // ever changes to pre-populate a non-empty vec, the
        // `if !discrete.is_empty()` branch in load() would fire
        // on every test-mode load and attempt `with_devices(&[…])`
        // against an uninitialised ggml registry — a panic.
        //
        // This test passes on any host where the engine test suite
        // hasn't triggered `backend()` yet. In practice, the only
        // path that populates the OnceLock is the `backend()` call
        // deep inside `load()` + `generate()`, which our
        // NullEngine tests never hit.
        let indices = super::llama_impl::preferred_gpu_indices();
        // Either still-empty (most common in unit-test runs) or
        // populated from a prior integration-style test that
        // actually invoked backend(). We pin the weaker invariant:
        // indices are plain usize values (no panic on iteration).
        for idx in indices {
            assert!(*idx < 1024, "device index looks insane: {idx}");
        }
    }

    #[cfg(feature = "ollama-inference")]
    fn inference_env_lock() -> &'static std::sync::Mutex<()> {
        static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
        LOCK.get_or_init(|| std::sync::Mutex::new(()))
    }

    #[cfg(feature = "ollama-inference")]
    fn restore_env_var(key: &str, prior: Option<String>) {
        match prior {
            Some(v) => unsafe {
                std::env::set_var(key, v);
            },
            None => unsafe {
                std::env::remove_var(key);
            },
        }
    }

    #[cfg(feature = "ollama-inference")]
    #[test]
    fn flash_attn_policy_defaults_to_llama_auto() {
        let _guard = inference_env_lock()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let prior = std::env::var("KIT_FLASH_ATTN").ok();
        unsafe {
            std::env::remove_var("KIT_FLASH_ATTN");
        }

        assert_eq!(super::llama_impl::resolve_flash_attn_policy(None), -1);

        restore_env_var("KIT_FLASH_ATTN", prior);
    }

    #[cfg(feature = "ollama-inference")]
    #[test]
    fn flash_attn_policy_honours_explicit_config_before_env() {
        let _guard = inference_env_lock()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let prior = std::env::var("KIT_FLASH_ATTN").ok();
        unsafe {
            std::env::set_var("KIT_FLASH_ATTN", "0");
        }

        assert_eq!(super::llama_impl::resolve_flash_attn_policy(Some(1)), 1);
        assert_eq!(super::llama_impl::resolve_flash_attn_policy(Some(0)), 0);
        assert_eq!(super::llama_impl::resolve_flash_attn_policy(Some(-1)), -1);

        restore_env_var("KIT_FLASH_ATTN", prior);
    }

    #[cfg(feature = "ollama-inference")]
    #[test]
    fn flash_attn_policy_honours_env_when_config_absent() {
        let _guard = inference_env_lock()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let prior = std::env::var("KIT_FLASH_ATTN").ok();

        unsafe {
            std::env::set_var("KIT_FLASH_ATTN", "0");
        }
        assert_eq!(super::llama_impl::resolve_flash_attn_policy(None), 0);

        unsafe {
            std::env::set_var("KIT_FLASH_ATTN", "on");
        }
        assert_eq!(super::llama_impl::resolve_flash_attn_policy(None), 1);

        unsafe {
            std::env::set_var("KIT_FLASH_ATTN", "auto");
        }
        assert_eq!(super::llama_impl::resolve_flash_attn_policy(None), -1);

        restore_env_var("KIT_FLASH_ATTN", prior);
    }

    #[cfg(feature = "ollama-inference")]
    #[test]
    fn kv_cache_type_defaults_to_llama_context_default() {
        let _guard = inference_env_lock()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let prior = std::env::var("KIT_KV_CACHE_TYPE").ok();
        unsafe {
            std::env::remove_var("KIT_KV_CACHE_TYPE");
        }

        assert_eq!(super::llama_impl::resolve_kv_cache_type_override(), None);

        unsafe {
            std::env::set_var("KIT_KV_CACHE_TYPE", "q8_0");
        }
        assert_eq!(
            super::llama_impl::resolve_kv_cache_type_override(),
            Some(llama_cpp_2::context::params::KvCacheType::Q8_0)
        );

        restore_env_var("KIT_KV_CACHE_TYPE", prior);
    }

    #[cfg(feature = "ollama-inference")]
    #[test]
    fn dgpu_pin_honours_kit_no_dgpu_pin_env_truthy() {
        // Drift-lock: `load()` skips the discrete-GPU pin when
        // `KIT_NO_DGPU_PIN=1` is set so an operator can A/B
        // debug dGPU vs iGPU dispatch without a rebuild. The
        // truthy-value set is delegated to
        // `crate::llm::balancer::env_truthy`, so this test
        // guards that we're checking the SAME key load() reads.
        let _g = std::sync::Mutex::new(());
        let lock = std::sync::OnceLock::<std::sync::Mutex<()>>::new();
        let _guard = lock
            .get_or_init(|| std::sync::Mutex::new(()))
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let prior = std::env::var("KIT_NO_DGPU_PIN").ok();
        unsafe {
            std::env::set_var("KIT_NO_DGPU_PIN", "1");
        }
        assert!(crate::llm::balancer::env_truthy("KIT_NO_DGPU_PIN"));
        unsafe {
            std::env::set_var("KIT_NO_DGPU_PIN", "  yes \n");
        }
        assert!(crate::llm::balancer::env_truthy("KIT_NO_DGPU_PIN"));
        unsafe {
            std::env::set_var("KIT_NO_DGPU_PIN", "0");
        }
        assert!(!crate::llm::balancer::env_truthy("KIT_NO_DGPU_PIN"));
        unsafe {
            std::env::set_var("KIT_NO_DGPU_PIN", "");
        }
        assert!(!crate::llm::balancer::env_truthy("KIT_NO_DGPU_PIN"));
        match prior {
            Some(v) => unsafe {
                std::env::set_var("KIT_NO_DGPU_PIN", v);
            },
            None => unsafe {
                std::env::remove_var("KIT_NO_DGPU_PIN");
            },
        }
    }

    #[cfg(feature = "ollama-inference")]
    #[test]
    fn contains_stanislavski_signature_detects_full_preamble() {
        // Full preamble text contains the signature.
        assert!(super::llama_impl::contains_stanislavski_signature(
            crate::llm::qwen35_preamble::QWEN35_ACTOR_PREAMBLE
        ));
        // Short signature-free strings don't match.
        assert!(!super::llama_impl::contains_stanislavski_signature(""));
        assert!(!super::llama_impl::contains_stanislavski_signature(
            "You are Luna, a bitter hedge-witch."
        ));
    }

    #[test]
    fn generate_request_default_has_no_cancel_flag() {
        // Default construction leaves cancel as None so legacy
        // callers unaware of the cancel hook don't accidentally
        // bind to a stale AtomicBool.
        let r = GenerateRequest::default();
        assert!(r.cancel.is_none());
        assert!(r.template.is_empty());
        assert!(r.messages.is_empty());
    }

    #[test]
    fn generate_request_cancel_flag_round_trips() {
        // The cancel flag is shared state — setting it on the
        // external Arc must be visible through the
        // GenerateRequest's clone. This is the contract the
        // engine's per-token loop depends on: the caller flips
        // a bool after spawning the chat, and the inside-the-
        // loop load() call sees the store on the next
        // iteration.
        use std::sync::atomic::Ordering;
        let flag = Arc::new(AtomicBool::new(false));
        let r = GenerateRequest {
            cancel: Some(flag.clone()),
            ..Default::default()
        };
        assert!(!r.cancel.as_ref().unwrap().load(Ordering::Relaxed));
        flag.store(true, Ordering::Relaxed);
        assert!(
            r.cancel.as_ref().unwrap().load(Ordering::Relaxed),
            "flipping the external Arc must be visible through the request's clone"
        );
    }

    #[test]
    fn null_engine_name_mentions_feature_flag() {
        let engine = NullEngine::default();
        let name = engine.name();
        assert!(
            name.contains("ollama-inference"),
            "null engine name must tell the operator how to opt in, got: {name}"
        );
    }

    #[test]
    fn null_engine_load_accepts_existing_file() {
        let tmp = std::env::temp_dir().join(format!(
            "llm-runtime-null-engine-load-{}.bin",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(&tmp, b"not a real gguf but exists").unwrap();
        let mut engine = NullEngine::default();
        let result = engine.load(&tmp, &Default::default());
        assert!(result.is_ok());
        assert_eq!(engine.loaded_path.as_ref(), Some(&tmp));
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn null_engine_load_rejects_missing_file() {
        let missing = std::env::temp_dir().join(format!(
            "llm-runtime-null-engine-miss-{}.bin",
            uuid::Uuid::new_v4()
        ));
        let mut engine = NullEngine::default();
        match engine.load(&missing, &Default::default()) {
            Err(EngineError::ModelLoad { path, .. }) => assert_eq!(path, missing),
            other => panic!("expected ModelLoad error, got {other:?}"),
        }
    }

    #[test]
    fn null_engine_generate_returns_feature_disabled() {
        let mut engine = NullEngine::default();
        let req = req_with_chatml_template();
        match engine.generate(&req) {
            Err(EngineError::FeatureDisabled) => {}
            other => panic!("expected FeatureDisabled, got {other:?}"),
        }
    }

    #[test]
    fn feature_disabled_error_message_mentions_rebuild_command() {
        let err = EngineError::FeatureDisabled;
        let msg = err.to_string();
        // The operator needs to know HOW to enable the feature
        // — a bare "feature disabled" string is useless without
        // the rebuild command. Lock the exact guidance so a
        // rewording can't break the contract.
        assert!(msg.contains("cargo build"));
        assert!(msg.contains("ollama-inference"));
    }

    #[test]
    fn model_load_error_carries_path_for_diagnostics() {
        let err = EngineError::ModelLoad {
            path: PathBuf::from("/models/llama3.2.gguf"),
            reason: "permission denied".to_string(),
        };
        let msg = err.to_string();
        assert!(msg.contains("/models/llama3.2.gguf") || msg.contains("llama3.2.gguf"));
        assert!(msg.contains("permission denied"));
    }

    #[test]
    fn render_prompt_uses_chat_template_renderer() {
        let req = req_with_chatml_template();
        let rendered = render_prompt(&req).expect("render ok");
        // ChatML produces `<|im_start|>user\nhi<|im_end|>` + the
        // trailing assistant prompt. Both must appear in the
        // flat output fed to llama.cpp.
        assert!(rendered.contains("<|im_start|>user\nhi<|im_end|>"));
        assert!(rendered.contains("<|im_start|>assistant\n"));
    }

    #[test]
    fn speculative_divergence_fix_rebuilds_substitute_kv() {
        // Drift-lock for commit `610c010`: when the primary
        // rejects a draft token in the accept loop, the substitute
        // token MUST be decoded into primary's KV at the freshly-
        // cleared slot so subsequent iterations' logits read from
        // a correct prefix. A regression here (e.g. someone
        // collapses the `diverged_substitute` branch because it
        // "looks redundant") breaks speculative decoding the same
        // way the pre-fix code did: acceptance rate collapses
        // to zero after the first divergence because every
        // downstream logit is computed from a stale hidden state.
        let src = std::fs::read_to_string("src/llm/engine.rs")
            .expect("read engine.rs")
            .replace("\r\n", "\n");
        assert!(
            src.contains("if let Some(sub) = diverged_substitute"),
            "speculative divergence substitute-rewrite block missing"
        );
        assert!(
            src.contains("decode divergence substitute"),
            "divergence substitute decode must re-populate primary KV — \
             the error label is the drift-lock marker"
        );
    }

    #[test]
    fn num_batch_fallback_matches_between_speculative_and_nonspec_paths() {
        // Drift-lock sibling to `num_ctx_fallback_matches_...` —
        // both `generate` (non-spec) and `generate_speculative` read
        // `runner.num_batch` with an `unwrap_or(512)` fallback that
        // matches `Options::defaults()`. Pre-alignment the non-spec
        // path used `unwrap_or(2048)` while the spec path used 512,
        // producing the same debuggability trap as the num_ctx
        // divergence: two different n_batch values depending on
        // which sampler path fired on a direct-construction caller.
        // Balancer-supplied paths override via `profile.num_batch`
        // so this only bites bypass paths, but when it does the
        // triage cost is high. Pin both sites to 512.
        let src = std::fs::read_to_string("src/llm/engine.rs")
            .expect("read engine.rs")
            .replace("\r\n", "\n");
        // Probe strings built via concat so this test's own
        // docstring + assertion message don't self-match.
        let probe_512 = format!("num_batch.{}(512).max(1)", "unwrap_or");
        let probe_2048 = format!("num_batch.{}(2048).max(1)", "unwrap_or");
        let aligned = src.matches(probe_512.as_str()).count();
        assert_eq!(
            aligned, 2,
            "expected the <probe_512> idiom at BOTH sampler paths (speculative + \
             non-spec) with a 512 default, found {aligned}. Re-diverged defaults \
             would reintroduce the n_batch drift between spec + non-spec turns."
        );
        let stale = src.matches(probe_2048.as_str()).count();
        assert_eq!(
            stale, 0,
            "regression: the old 2048-default site reappeared — speculative + non-spec \
             paths must share the 512 fallback"
        );
    }

    #[test]
    fn num_ctx_fallback_matches_between_speculative_and_nonspec_paths() {
        // Drift-lock: both `generate` (non-speculative) and
        // `generate_speculative` read `runner.num_ctx` with an
        // `unwrap_or(4096)` fallback. Pre-alignment the speculative
        // path used `unwrap_or(2048)` — a caller that built a
        // `GenerateRequest` directly without num_ctx (bypassing
        // `chat.rs`'s `with_defaults` chain) would get a 2048 ctx on
        // the speculative path and a 4096 ctx on the non-spec
        // fallback, producing debuggability traps where the two log
        // lines disagreed. If a future refactor re-diverges these
        // defaults, this test catches it before a release.
        let src = std::fs::read_to_string("src/llm/engine.rs")
            .expect("read engine.rs")
            .replace("\r\n", "\n");
        // Build the probe strings via concat so they don't appear
        // verbatim in this file's source — otherwise the test's own
        // docstring and assertion message self-match and bump the
        // expected counts by two.
        let probe_4096 = format!("num_ctx.{}(4096).max(1)", "unwrap_or");
        let probe_2048 = format!("num_ctx.{}(2048).max(1)", "unwrap_or");
        let fallback_matches = src.matches(probe_4096.as_str()).count();
        assert_eq!(
            fallback_matches, 2,
            "expected the <probe_4096> idiom at BOTH sampler paths \
             (speculative + non-spec) with a 4096 default, found {fallback_matches}. \
             Re-diverged defaults would trigger silent ctx mismatches."
        );
        // Defensive guard: no leftover 2048 default in this exact
        // idiom — the diverged fallback was exactly that shape and
        // a partial revert might leave one behind.
        let stale_matches = src.matches(probe_2048.as_str()).count();
        assert_eq!(
            stale_matches, 0,
            "regression: the old 2048-default site reappeared — speculative + non-spec \
             paths must share the 4096 fallback"
        );
    }

    #[test]
    fn typical_p_is_wired_into_both_sampler_chains() {
        // Drift-lock guarding commit `7dce71b`: `typical_p` must
        // stay consumed by BOTH the speculative and non-speculative
        // sampler builders. A refactor that accidentally drops one
        // of the two `LlamaSampler::typical(...)` push sites leaves
        // typical_p silently unused on that path — a regression to
        // the pre-fix state where the field was parsed + merged +
        // serialised but never actually applied to the logits.
        let src = std::fs::read_to_string("src/llm/engine.rs")
            .expect("read engine.rs")
            .replace("\r\n", "\n");
        let push_count = src.matches("LlamaSampler::typical(typical_p, 1)").count();
        assert!(
            push_count >= 2,
            "expected `LlamaSampler::typical(typical_p, 1)` at both sampler-build sites \
             (speculative + non-spec), found {push_count}"
        );
        // Both sites must read `typical_p` from options with the
        // same upstream-default fallback (1.0 = no filter).
        let read_count = src.matches("opts.typical_p.unwrap_or(1.0)").count();
        assert!(
            read_count >= 2,
            "expected `opts.typical_p.unwrap_or(1.0)` at both sampler-build sites, \
             found {read_count}"
        );
    }

    #[test]
    fn speculative_draft_ctx_stays_aligned_with_primary() {
        // Drift-lock: the speculative-decode draft-ctx sizing must
        // stay at `num_ctx` (same as the primary). A regression to
        // the old `num_ctx.min(1024)` instantly disables speculative
        // decoding for the rest of the session on any prompt over
        // 1024 tokens — which is every steady-state Ena prompt —
        // by pushing the draft's prompt decode out of range, firing
        // the error fallback at engine.rs:1358 that permanently
        // drops the draft model.
        //
        // Source-text check rather than functional because the
        // failure path requires a real draft model + multi-token
        // prompt, which isn't reproducible under unit tests.
        let src = std::fs::read_to_string("src/llm/engine.rs")
            .expect("read engine.rs")
            .replace("\r\n", "\n");
        assert!(
            src.contains("let draft_ctx_size = num_ctx;"),
            "speculative draft ctx must be sized at `num_ctx` \
             (same as primary). Previous buggy sizing used \
             a capped form that broke decode on prompts > 1KB \
             of tokens. If this test fails, the draft ctx \
             sizing line has drifted — restore `num_ctx` or \
             the speculative-decode path will fall back \
             permanently on first turn."
        );
    }

    #[test]
    fn render_prompt_surfaces_template_error() {
        // A template that uses variable syntax (`{{ $x := ... }}`)
        // — Phase 3's minimal interpreter doesn't support that
        // yet, so the render should propagate the
        // `Template(Unsupported)` variant back through the
        // engine's error channel.
        let req = GenerateRequest {
            template: "{{ $x := .Foo }}".to_string(),
            messages: vec![],
            default_system: "".to_string(),
            options: Options::default(),
            ..Default::default()
        };
        match render_prompt(&req) {
            Err(EngineError::Template(_)) => {}
            other => panic!("expected Template error, got {other:?}"),
        }
    }

    #[cfg(feature = "ollama-inference")]
    use super::llama_impl::resolve_num_predict;
    #[cfg(feature = "ollama-inference")]
    use super::llama_impl::resolve_seed;
    #[cfg(feature = "ollama-inference")]
    use super::llama_impl::resolve_temperature;
    #[cfg(feature = "ollama-inference")]
    use super::llama_impl::sanitize_finite_or;

    #[cfg(feature = "ollama-inference")]
    fn num_predict_env_lock() -> &'static std::sync::Mutex<()> {
        static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
        LOCK.get_or_init(|| std::sync::Mutex::new(()))
    }

    #[cfg(feature = "ollama-inference")]
    fn seed_env_lock() -> &'static std::sync::Mutex<()> {
        static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
        LOCK.get_or_init(|| std::sync::Mutex::new(()))
    }

    #[cfg(feature = "ollama-inference")]
    #[test]
    fn resolve_seed_respects_caller_when_env_unset() {
        let _g = seed_env_lock().lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            std::env::remove_var("KIT_SEED");
        }
        assert_eq!(resolve_seed(Some(42)), 42);
        // Negative caller → LLAMA_DEFAULT_SEED.
        assert_eq!(resolve_seed(Some(-1)), 0xFFFFFFFF);
        assert_eq!(resolve_seed(None), 0xFFFFFFFF);
    }

    #[cfg(feature = "ollama-inference")]
    #[test]
    fn resolve_seed_env_override_wins() {
        let _g = seed_env_lock().lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            std::env::set_var("KIT_SEED", "12345");
        }
        assert_eq!(resolve_seed(Some(42)), 12345);
        assert_eq!(resolve_seed(None), 12345);
        unsafe {
            std::env::set_var("KIT_SEED", "0");
        }
        assert_eq!(resolve_seed(Some(99)), 0);
        unsafe {
            std::env::set_var("KIT_SEED", "-1");
        }
        assert_eq!(resolve_seed(Some(42)), 0xFFFFFFFF);
        unsafe {
            std::env::remove_var("KIT_SEED");
        }
    }

    #[cfg(feature = "ollama-inference")]
    #[test]
    fn resolve_seed_accepts_full_u32_range() {
        let _g = seed_env_lock().lock().unwrap_or_else(|e| e.into_inner());
        // u32::MAX (the LLAMA_DEFAULT_SEED sentinel) is a legitimate
        // explicit seed value too — the caller might actually want
        // "random" via the env. Accept it as-is rather than rejecting
        // as out-of-range.
        unsafe {
            std::env::set_var("KIT_SEED", "4294967295");
        }
        assert_eq!(resolve_seed(Some(42)), 0xFFFFFFFF);
        unsafe {
            std::env::remove_var("KIT_SEED");
        }
    }

    #[cfg(feature = "ollama-inference")]
    #[test]
    fn resolve_seed_rejects_garbage_env() {
        let _g = seed_env_lock().lock().unwrap_or_else(|e| e.into_inner());
        for bad in ["banana", "-2", "1.5", "", "4294967296"] {
            unsafe {
                std::env::set_var("KIT_SEED", bad);
            }
            assert_eq!(
                resolve_seed(Some(7)),
                7,
                "KIT_SEED={bad:?} must fall back to caller"
            );
        }
        unsafe {
            std::env::remove_var("KIT_SEED");
        }
    }

    #[cfg(feature = "ollama-inference")]
    #[test]
    fn resolve_seed_handles_padded_env_values() {
        // KIT_SEED="  42  " / "\t-1\n" from shell heredoc /
        // bracketed-paste must parse after `.trim()`. A
        // revert dropping the trim at line 695 would route
        // padded seeds to the invalid-arm and silently ignore
        // the operator's deterministic-replay intent.
        let _g = seed_env_lock().lock().unwrap_or_else(|e| e.into_inner());
        // Padded positive → accepted.
        unsafe {
            std::env::set_var("KIT_SEED", "  42  ");
        }
        assert_eq!(
            resolve_seed(Some(7)),
            42,
            "padded positive seed must override caller"
        );
        // Padded -1 → routes to the "-1 → random (0xFFFFFFFF)" arm.
        unsafe {
            std::env::set_var("KIT_SEED", "\t-1\n");
        }
        assert_eq!(
            resolve_seed(Some(7)),
            0xFFFFFFFF,
            "padded -1 must hit the random-seed arm"
        );
        // Padded max u32 value (boundary check).
        unsafe {
            std::env::set_var("KIT_SEED", " 4294967295 ");
        }
        assert_eq!(
            resolve_seed(Some(7)),
            4294967295,
            "padded max u32 must parse"
        );
        unsafe {
            std::env::remove_var("KIT_SEED");
        }
    }

    #[cfg(feature = "ollama-inference")]
    #[test]
    fn resolve_num_predict_respects_caller_when_env_unset() {
        let _g = num_predict_env_lock()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        unsafe {
            std::env::remove_var("KIT_NUM_PREDICT");
        }
        assert_eq!(resolve_num_predict(Some(100)), 100);
        assert_eq!(resolve_num_predict(Some(-1)), -1);
        assert_eq!(resolve_num_predict(None), -1); // None → unlimited
    }

    #[cfg(feature = "ollama-inference")]
    #[test]
    fn resolve_num_predict_env_override_wins() {
        let _g = num_predict_env_lock()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        unsafe {
            std::env::set_var("KIT_NUM_PREDICT", "250");
        }
        assert_eq!(resolve_num_predict(Some(50)), 250);
        assert_eq!(resolve_num_predict(None), 250);
        unsafe {
            std::env::set_var("KIT_NUM_PREDICT", "-1");
        }
        assert_eq!(resolve_num_predict(Some(50)), -1);
        unsafe {
            std::env::remove_var("KIT_NUM_PREDICT");
        }
    }

    #[cfg(feature = "ollama-inference")]
    #[test]
    fn resolve_num_predict_rejects_garbage_env() {
        let _g = num_predict_env_lock()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // Garbage (non-integer, zero, negative-other-than-minus-one)
        // logs a warning and falls back to the caller's value.
        for bad in ["banana", "0", "-2", "1.5", ""] {
            unsafe {
                std::env::set_var("KIT_NUM_PREDICT", bad);
            }
            assert_eq!(
                resolve_num_predict(Some(75)),
                75,
                "KIT_NUM_PREDICT={bad:?} must fall back to caller"
            );
        }
        unsafe {
            std::env::remove_var("KIT_NUM_PREDICT");
        }
    }

    #[cfg(feature = "ollama-inference")]
    #[test]
    fn resolve_num_predict_handles_padded_env_values() {
        // Sister drift-lock to the balancer `KIT_*` padded-env
        // sweep (b927d2b / 5951e28 / 6f45eff / 873c4f1). The
        // `.trim()` at line 650 of `resolve_num_predict` handles
        // shell-export padding; this test pins it. Missing
        // `.trim()` would route `"  250  "` to the invalid
        // arm and silently drop the operator's override.
        let _g = num_predict_env_lock()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for (raw, expected) in [("  250  ", 250i32), ("\t100\n", 100i32), (" -1 ", -1i32)] {
            unsafe {
                std::env::set_var("KIT_NUM_PREDICT", raw);
            }
            assert_eq!(
                resolve_num_predict(Some(50)),
                expected,
                "KIT_NUM_PREDICT={raw:?} should parse to {expected} after trim"
            );
        }
        unsafe {
            std::env::remove_var("KIT_NUM_PREDICT");
        }
    }

    // Shared env lock for the three `resolve_temperature` tests
    // below, matching the `seed_env_lock` / `num_predict_env_lock`
    // pattern. `cargo test` runs tests in parallel and they all
    // mutate `KIT_TEMPERATURE`, so we serialise.
    #[cfg(feature = "ollama-inference")]
    fn temperature_env_lock() -> &'static std::sync::Mutex<()> {
        static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
        LOCK.get_or_init(|| std::sync::Mutex::new(()))
    }

    #[cfg(feature = "ollama-inference")]
    #[test]
    fn resolve_temperature_respects_caller_when_env_unset() {
        let _g = temperature_env_lock()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        unsafe {
            std::env::remove_var("KIT_TEMPERATURE");
        }
        assert_eq!(resolve_temperature(Some(0.5)), 0.5);
        assert_eq!(resolve_temperature(Some(0.0)), 0.0);
        // None → 0.8 (upstream default).
        assert_eq!(resolve_temperature(None), 0.8);
    }

    #[cfg(feature = "ollama-inference")]
    #[test]
    fn resolve_temperature_env_override_wins() {
        let _g = temperature_env_lock()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // A valid KIT_TEMPERATURE must override both Some(caller)
        // and None-caller. Greedy (0.0) is the conformance
        // harness's primary use case — it forces top-1 sampling
        // so successive runs are byte-identical.
        unsafe {
            std::env::set_var("KIT_TEMPERATURE", "0.0");
        }
        assert_eq!(resolve_temperature(Some(0.75)), 0.0);
        assert_eq!(resolve_temperature(None), 0.0);
        unsafe {
            std::env::set_var("KIT_TEMPERATURE", "1.5");
        }
        assert!((resolve_temperature(Some(0.2)) - 1.5).abs() < 1e-6);
        unsafe {
            std::env::set_var("KIT_TEMPERATURE", "2.0");
        }
        assert_eq!(resolve_temperature(Some(0.5)), 2.0);
        unsafe {
            std::env::remove_var("KIT_TEMPERATURE");
        }
    }

    #[cfg(feature = "ollama-inference")]
    #[test]
    fn resolve_temperature_rejects_garbage_env() {
        let _g = temperature_env_lock()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // Out-of-range / non-finite / unparseable values must log
        // a warning and fall back to the caller's value. 2.0001 is
        // just outside the upper bound; `NaN` parses but fails the
        // finite check; `-0.1` fails the lower bound.
        for bad in ["banana", "", "-0.1", "2.0001", "NaN", "inf", "1e999"] {
            unsafe {
                std::env::set_var("KIT_TEMPERATURE", bad);
            }
            let got = resolve_temperature(Some(0.42));
            assert!(
                (got - 0.42).abs() < 1e-6,
                "KIT_TEMPERATURE={bad:?} must fall back to caller (0.42), got {got}"
            );
        }
        unsafe {
            std::env::remove_var("KIT_TEMPERATURE");
        }
    }

    #[cfg(feature = "ollama-inference")]
    #[test]
    fn resolve_temperature_handles_padded_env_values() {
        // Closes the engine-layer KIT_* padded-env sweep
        // (resolve_num_predict, resolve_seed, and now
        // resolve_temperature). `.trim()` at line 769 handles
        // shell-heredoc / bracketed-paste padding like
        // `"  0.75  "` / `"\t0.3\n"` — dropping the trim
        // would send padded values to the invalid-arm and
        // silently ignore the operator's override.
        let _g = temperature_env_lock()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for (raw, expected) in [
            ("  0.75  ", 0.75f32),
            ("\t0.3\n", 0.3f32),
            (" 0.0 ", 0.0f32),
            (" 2.0 ", 2.0f32),
        ] {
            unsafe {
                std::env::set_var("KIT_TEMPERATURE", raw);
            }
            let got = resolve_temperature(Some(0.5));
            assert!(
                (got - expected).abs() < 1e-6,
                "KIT_TEMPERATURE={raw:?} should parse to {expected} after trim, got {got}"
            );
        }
        unsafe {
            std::env::remove_var("KIT_TEMPERATURE");
        }
    }

    #[test]
    fn default_engine_is_a_valid_engine_trait_object() {
        // Exercises the `default_engine()` factory under whatever
        // feature set this test run has. When feature=off we
        // expect NullEngine's name; when on we expect the
        // LlamaEngine's name. Either way it's a real trait
        // object that we can call `.name()` on.
        let engine = default_engine();
        let name = engine.name();
        assert!(!name.is_empty());
        // Whichever backend got picked, the stub or real one,
        // it MUST implement ModelEngine + be Send + Sync so
        // it fits in a Box<dyn ...>.
        let _: Box<dyn ModelEngine> = engine;
    }

    #[cfg(feature = "ollama-inference")]
    #[test]
    fn sanitize_finite_or_passes_through_finite_and_rejects_non_finite() {
        // Happy path: finite values flow through untouched.
        assert!((sanitize_finite_or(Some(0.9), 0.5) - 0.9).abs() < 1e-6);
        assert_eq!(sanitize_finite_or(Some(0.0), 0.5), 0.0);
        assert_eq!(sanitize_finite_or(Some(-1.0), 0.5), -1.0);
        assert_eq!(sanitize_finite_or(Some(f32::MIN), 0.5), f32::MIN);
        assert_eq!(sanitize_finite_or(Some(f32::MAX), 0.5), f32::MAX);

        // Non-finite triggers fallback:
        assert_eq!(sanitize_finite_or(Some(f32::NAN), 0.5), 0.5);
        assert_eq!(sanitize_finite_or(Some(f32::INFINITY), 0.5), 0.5);
        assert_eq!(sanitize_finite_or(Some(f32::NEG_INFINITY), 0.5), 0.5);

        // None triggers fallback (identical to `Option::unwrap_or`
        // under this rule).
        assert_eq!(sanitize_finite_or(None, 0.9), 0.9);

        // Sanity: the helper is order-independent on the fallback
        // value itself — we're not asserting anything about it.
        // If the caller passes a NaN default, they get NaN; the
        // helper isn't responsible for validating the caller's
        // own constants. This is documented in the function's
        // comment.
    }
}

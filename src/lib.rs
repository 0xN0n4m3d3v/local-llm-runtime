//! local-llm-runtime — extern "C" surface for Grinhaven's Go side (purego) and any
//! other host that wants in-process llama.cpp inference + hardware
//! auto-balancing without spawning Ollama.
//!
//! # Stability promise
//!
//! Every `#[no_mangle] pub extern "C"` function below is part of the
//! ABI Grinhaven dlopens. Rules:
//!
//!   * Add new functions, never re-shape existing ones (param order,
//!     count, types stay frozen). If a signature must change, ship a
//!     new name like `llm_runtime_generate_v2` and keep the old one as a
//!     thin shim until callers migrate.
//!   * All input strings are UTF-8 C strings (`*const c_char`).
//!     All output strings are heap-allocated UTF-8 C strings owned by
//!     the caller — they MUST be released via `llm_runtime_free_string`.
//!   * All handles (engine, hw profile, etc.) are opaque pointers.
//!     The caller passes them back unchanged; the Rust side owns the
//!     lifetime and exposes a `_free` function for each.
//!   * Errors flow through the `llm_runtime_last_error` thread-local. A
//!     function returning `*mut c_char` may return NULL on error;
//!     the caller then reads `llm_runtime_last_error()` for a UTF-8
//!     description.
//!
//! # Threading
//!
//! Each engine handle is `Send + Sync` and serializes generation
//! internally. Multiple engines can coexist (one per loaded GGUF).
//! The thread-local error slot is per-OS-thread; callers that bounce
//! across goroutines should read the error on the SAME thread that
//! made the failed call. Go's purego runs FFI calls on dedicated
//! goroutines pinned to OS threads via `runtime.LockOSThread()` —
//! the Go wrapper handles the pinning.

pub mod llm;

use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicPtr, Ordering};

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

/// Set the per-thread error message. The Rust side owns the buffer;
/// the C caller reads it through `llm_runtime_last_error` and must NOT
/// free it.
fn set_last_error(msg: impl Into<String>) {
    let s = msg.into();
    let cstr =
        CString::new(s.replace('\0', "?")).unwrap_or_else(|_| CString::new("error").unwrap());
    LAST_ERROR.with(|cell| *cell.borrow_mut() = Some(cstr));
}

fn clear_last_error() {
    LAST_ERROR.with(|cell| *cell.borrow_mut() = None);
}

/// Returns the last error message set on this thread, or NULL if none.
/// The returned pointer is owned by local-llm-runtime — DO NOT free it.
/// # Safety
/// The pointer is valid until the next FFI call on this thread that
/// sets or clears the error.
#[no_mangle]
pub extern "C" fn llm_runtime_last_error() -> *const c_char {
    LAST_ERROR.with(|cell| match &*cell.borrow() {
        Some(s) => s.as_ptr(),
        None => ptr::null(),
    })
}

/// Free a string previously returned from any local-llm-runtime function.
/// # Safety
/// `ptr` must come from a local-llm-runtime function and must not have been
/// freed already. NULL is a no-op.
#[no_mangle]
pub unsafe extern "C" fn llm_runtime_free_string(ptr: *mut c_char) {
    if ptr.is_null() {
        return;
    }
    drop(CString::from_raw(ptr));
}

/// Crate version string. Useful for the Go loader to assert compat.
#[no_mangle]
pub extern "C" fn llm_runtime_version() -> *const c_char {
    static VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), "\0");
    VERSION.as_ptr() as *const c_char
}

// ── Hardware probe ────────────────────────────────────────────────

/// Detect host hardware (RAM, VRAM, GPU vendor, CPU cores) and return
/// a JSON document describing it. Schema mirrors `llm::balancer::HardwareSpecs`.
/// Returns NULL on error; check `llm_runtime_last_error`.
/// # Safety
/// Caller must release the returned pointer with `llm_runtime_free_string`.
#[no_mangle]
pub extern "C" fn llm_runtime_hardware_specs_json() -> *mut c_char {
    clear_last_error();
    let specs = llm::balancer::discover_hardware();
    let payload = serde_json::json!({
        "free_system_ram":  specs.free_system_ram,
        "total_system_ram": specs.total_system_ram,
        "total_vram":       specs.total_vram,
        "vram_source":      format!("{:?}", specs.vram_source),
        "physical_cores":   specs.physical_cores,
        "compute_cap":      specs.compute_cap.map(|(a,b)| serde_json::json!([a,b])),
        "amd_gfx":          specs.amd_gfx,
        "gpu_count":        specs.gpu_count,
        "perf_cores":       specs.perf_cores,
        "eff_cores":        specs.eff_cores,
        "metal_family":     specs.metal_family,
        "on_battery":       specs.on_battery,
        "cpu_isa": {
            "avx2":        specs.cpu_isa.avx2,
            "avx512f":     specs.cpu_isa.avx512f,
            "avx512_vnni": specs.cpu_isa.avx512_vnni,
            "amx_int8":    specs.cpu_isa.amx_int8,
            "neon":        specs.cpu_isa.neon,
            "sve":         specs.cpu_isa.sve,
        },
    });
    match CString::new(payload.to_string()) {
        Ok(s) => s.into_raw(),
        Err(e) => {
            set_last_error(e.to_string());
            ptr::null_mut()
        }
    }
}

/// Compute the full model-specific hardware profile that will be
/// applied during `llm_runtime_load_model`. This includes the raw
/// hardware probe plus the runner knobs selected for this GGUF:
/// `num_gpu`, `num_ctx`, `num_batch`, `num_thread`, mmap policy,
/// flash-attention policy, and multi-GPU split hints.
///
/// # Safety
/// `path` and `options_json` must be valid UTF-8 C strings. The
/// returned pointer must be released via `llm_runtime_free_string`.
#[no_mangle]
pub unsafe extern "C" fn llm_runtime_hardware_profile_json(
    path: *const c_char,
    options_json: *const c_char,
) -> *mut c_char {
    clear_last_error();
    let path_s = match read_cstr(path, "path") {
        Ok(s) => s,
        Err(e) => {
            set_last_error(e);
            return ptr::null_mut();
        }
    };
    let opts_raw = match read_optional_cstr(options_json, "options_json", "{}") {
        Ok(s) => s,
        Err(e) => {
            set_last_error(e);
            return ptr::null_mut();
        }
    };
    let parsed = match parse_load_options(&opts_raw) {
        Ok(v) => v,
        Err(e) => {
            set_last_error(e);
            return ptr::null_mut();
        }
    };
    let raw_options = parsed.options;
    let mut applied = raw_options.clone().with_defaults();
    let computed = match compute_profile_for_model(&path_s) {
        Ok(v) => v,
        Err(e) => {
            set_last_error(e);
            return ptr::null_mut();
        }
    };
    apply_profile_to_options(&raw_options, &mut applied, &computed.profile);
    let payload = hardware_profile_payload(&path_s, &computed, &applied);
    match CString::new(payload.to_string()) {
        Ok(s) => s.into_raw(),
        Err(e) => {
            set_last_error(e.to_string());
            ptr::null_mut()
        }
    }
}

// ── Engine: load / generate / free ─────────────────────────────────

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

/// Opaque handle to a loaded llama.cpp engine. Returned from
/// `llm_runtime_load_model`, freed via `llm_runtime_free_engine`.
///
/// The engine itself is `Send + Sync` per the trait bound, but we
/// serialize generation through a `Mutex` because `generate` takes
/// `&mut self` and llama.cpp's per-context state isn't safe to drive
/// from multiple threads concurrently.
pub struct EngineHandle {
    engine: Mutex<Box<dyn llm::engine::ModelEngine>>,
    /// Cached at load time so `llm_runtime_generate` can pass
    /// it through to the engine without the caller re-supplying.
    options: llm::params::Options,
    /// Default system prompt extracted from the GGUF (if any). The
    /// caller can override via `request_json.default_system`.
    default_system: String,
    /// Default chat template extracted from the GGUF (if any).
    template: String,
    /// Per-engine cancel flag; toggled by `llm_runtime_cancel`.
    cancel: Arc<AtomicBool>,
}

#[derive(serde::Deserialize)]
struct LoadOptionsJson {
    /// `Options` blob (sampler defaults, runner config). Optional —
    /// missing means use upstream defaults.
    #[serde(default)]
    options: Option<serde_json::Value>,
    /// Override the default system prompt. Optional.
    #[serde(default)]
    default_system: Option<String>,
    /// Override the chat template. Optional. Empty means "no
    /// template" — generate() will tokenize the message contents
    /// as a flat stream (matches engine::render_prompt's no-template
    /// fallback).
    #[serde(default)]
    template: Option<String>,
}

struct ParsedLoadOptions {
    options: llm::params::Options,
    default_system: Option<String>,
    template: Option<String>,
}

struct ComputedHardwareProfile {
    specs: llm::balancer::HardwareSpecs,
    profile: llm::balancer::HardwareProfile,
}

#[derive(serde::Deserialize)]
struct GenerateRequestJson {
    #[serde(default)]
    messages: Vec<ChatMessageJson>,
    #[serde(default)]
    default_system: Option<String>,
    #[serde(default)]
    template: Option<String>,
    /// Per-call options override (merged onto the load-time options).
    #[serde(default)]
    options: Option<serde_json::Value>,
}

#[derive(serde::Deserialize)]
struct ChatMessageJson {
    role: String,
    content: String,
}

/// Load a GGUF model from disk. `path` is the absolute or relative
/// filesystem path; `options_json` carries sampler defaults, runner
/// config, default_system, and template overrides as JSON — see
/// [`LoadOptionsJson`] for the shape.
/// Returns NULL on error; check `llm_runtime_last_error`.
/// # Safety
/// `path` and `options_json` must be valid UTF-8 C strings. The
/// returned handle must be released via `llm_runtime_free_engine`.
#[no_mangle]
pub unsafe extern "C" fn llm_runtime_load_model(
    path: *const c_char,
    options_json: *const c_char,
) -> *mut EngineHandle {
    clear_last_error();
    let path_s = match read_cstr(path, "path") {
        Ok(v) => v,
        Err(e) => {
            set_last_error(e);
            return ptr::null_mut();
        }
    };
    let opts_raw = match read_optional_cstr(options_json, "options_json", "{}") {
        Ok(v) => v,
        Err(e) => {
            set_last_error(e);
            return ptr::null_mut();
        }
    };
    let parsed = match parse_load_options(&opts_raw) {
        Ok(v) => v,
        Err(e) => {
            set_last_error(e);
            return ptr::null_mut();
        }
    };
    let raw_options = parsed.options;
    let mut options = raw_options.clone().with_defaults();
    match compute_profile_for_model(&path_s) {
        Ok(computed) => apply_profile_to_options(&raw_options, &mut options, &computed.profile),
        Err(e) => {
            log::warn!(
                target: "kit::ollama::balancer",
                "hardware profile unavailable for {path_s}: {e}; using caller/default runner options"
            );
        }
    }
    let mut engine = llm::engine::default_engine();
    if let Err(e) = engine.load(Path::new(&path_s), &options.runner) {
        set_last_error(format!("engine.load({path_s}): {e}"));
        return ptr::null_mut();
    }

    // Resolve a default chat template from the GGUF when the caller
    // didn't supply one. Without a template `engine::render_prompt`
    // emits the empty string and llama.cpp refuses to decode 0 tokens.
    // Strategy: read `tokenizer.chat_template` from the GGUF, then
    // run `builtin_template_for(arch, name_hint, embedded_jinja)` to
    // pick a Go-template equivalent the engine can actually run.
    let template = match parsed.template {
        Some(t) if !t.is_empty() => t,
        _ => resolve_template_from_gguf(&path_s).unwrap_or_default(),
    };

    let handle = EngineHandle {
        engine: Mutex::new(engine),
        options,
        default_system: parsed.default_system.unwrap_or_default(),
        template,
        cancel: Arc::new(AtomicBool::new(false)),
    };
    Box::into_raw(Box::new(handle))
}

unsafe fn read_cstr(ptr: *const c_char, name: &str) -> Result<String, String> {
    if ptr.is_null() {
        return Err(format!("{name} is null"));
    }
    CStr::from_ptr(ptr)
        .to_str()
        .map(|s| s.to_string())
        .map_err(|e| format!("{name} is not utf-8: {e}"))
}

unsafe fn read_optional_cstr(
    ptr: *const c_char,
    name: &str,
    default: &str,
) -> Result<String, String> {
    if ptr.is_null() {
        Ok(default.to_string())
    } else {
        read_cstr(ptr, name)
    }
}

fn parse_load_options(raw: &str) -> Result<ParsedLoadOptions, String> {
    let parsed: LoadOptionsJson =
        serde_json::from_str(raw).map_err(|e| format!("parse options_json: {e}"))?;
    let options = match parsed.options {
        Some(v) => llm::params::Options::from_json(v.to_string().as_bytes())
            .map_err(|e| format!("parse Options blob: {e}"))?,
        None => llm::params::Options::default(),
    };
    Ok(ParsedLoadOptions {
        options,
        default_system: parsed.default_system,
        template: parsed.template,
    })
}

fn compute_profile_for_model(path: &str) -> Result<ComputedHardwareProfile, String> {
    let path = Path::new(path);
    let metadata = llm::gguf::GgufMetadata::load(path)
        .map_err(|e| format!("read GGUF metadata for hardware profile: {e}"))?;
    let model_size = std::fs::metadata(path)
        .map(|m| m.len())
        .map_err(|e| format!("stat model for hardware profile: {e}"))?;
    let specs = llm::balancer::discover_hardware();
    let profile = llm::balancer::compute_hardware_profile_with_specs(&specs, &metadata, model_size);
    Ok(ComputedHardwareProfile { specs, profile })
}

fn apply_profile_to_options(
    caller: &llm::params::Options,
    options: &mut llm::params::Options,
    profile: &llm::balancer::HardwareProfile,
) {
    if caller.runner.num_gpu.is_none() || caller.runner.num_gpu == Some(-1) {
        options.runner.num_gpu = Some(profile.num_gpu);
    }
    if caller.runner.num_ctx.is_none() {
        options.runner.num_ctx = Some(profile.num_ctx as i32);
    }
    if caller.runner.num_batch.is_none() {
        options.runner.num_batch = Some(profile.num_batch as i32);
    }
    if caller.runner.num_thread.is_none() || caller.runner.num_thread == Some(0) {
        options.runner.num_thread = Some(profile.num_thread as i32);
    }
    if caller.runner.use_mmap.is_none() {
        options.runner.use_mmap = Some(profile.use_mmap);
    }
    if caller.runner.flash_attn_policy.is_none() {
        options.runner.flash_attn_policy = Some(profile.flash_attn_policy);
    }
    if caller.runner.tensor_override_ffn_cpu.is_none() {
        options.runner.tensor_override_ffn_cpu = Some(profile.tensor_override_ffn_cpu);
    }
    if caller.runner.split_mode.is_none() {
        options.runner.split_mode = profile.split_mode;
    }
    if caller.runner.main_gpu.is_none() {
        options.runner.main_gpu = profile.main_gpu;
    }
    if caller.runner.draft_model_path.is_none() {
        if let Some(ref draft) = profile.draft_model_path {
            options.runner.draft_model_path = Some(draft.to_string_lossy().to_string());
        }
    }
}

fn hardware_profile_payload(
    path: &str,
    computed: &ComputedHardwareProfile,
    options: &llm::params::Options,
) -> serde_json::Value {
    let specs = computed.specs;
    let profile = &computed.profile;
    serde_json::json!({
        "model_path": path,
        "hardware": {
            "free_system_ram": specs.free_system_ram,
            "total_system_ram": specs.total_system_ram,
            "total_vram": specs.total_vram,
            "vram_source": format!("{:?}", specs.vram_source),
            "physical_cores": specs.physical_cores,
            "perf_cores": specs.perf_cores,
            "eff_cores": specs.eff_cores,
            "gpu_count": specs.gpu_count,
            "compute_cap": specs.compute_cap.map(|(a,b)| serde_json::json!([a,b])),
            "amd_gfx": specs.amd_gfx,
            "metal_family": specs.metal_family,
            "on_battery": specs.on_battery,
            "cpu_isa": {
                "avx2": specs.cpu_isa.avx2,
                "avx512f": specs.cpu_isa.avx512f,
                "avx512_vnni": specs.cpu_isa.avx512_vnni,
                "amx_int8": specs.cpu_isa.amx_int8,
                "neon": specs.cpu_isa.neon,
                "sve": specs.cpu_isa.sve,
            }
        },
        "profile": {
            "tier": profile.tier.to_string(),
            "num_gpu": profile.num_gpu,
            "num_ctx": profile.num_ctx,
            "num_batch": profile.num_batch,
            "num_thread": profile.num_thread,
            "use_mmap": profile.use_mmap,
            "flash_attn_policy": profile.flash_attn_policy,
            "tensor_override_ffn_cpu": profile.tensor_override_ffn_cpu,
            "split_mode": profile.split_mode,
            "main_gpu": profile.main_gpu,
            "recommended_model": profile.recommended_model.as_ref().map(|r| serde_json::json!({
                "family": &r.family,
                "size": &r.size,
                "quant": &r.quant,
                "display": r.to_string(),
            })),
            "draft_model_path": profile.draft_model_path.as_ref().map(|p| p.display().to_string()),
            "notes": &profile.notes,
        },
        "applied_runner_options": {
            "num_gpu": options.runner.num_gpu,
            "num_ctx": options.runner.num_ctx,
            "num_batch": options.runner.num_batch,
            "num_thread": options.runner.num_thread,
            "use_mmap": options.runner.use_mmap,
            "flash_attn_policy": options.runner.flash_attn_policy,
            "tensor_override_ffn_cpu": options.runner.tensor_override_ffn_cpu,
            "split_mode": options.runner.split_mode,
            "main_gpu": options.runner.main_gpu,
            "draft_model_path": options.runner.draft_model_path.as_deref(),
        }
    })
}

fn resolve_template_from_gguf(path: &str) -> Option<String> {
    let file = std::fs::File::open(path).ok()?;
    let mut reader = std::io::BufReader::new(file);
    let metadata = llm::gguf::GgufMetadata::parse(&mut reader).ok()?;
    let arch = metadata.architecture()?;
    let name_hint = metadata.get("general.name").and_then(|v| v.as_str());
    let embedded_jinja = metadata
        .get("tokenizer.chat_template")
        .and_then(|v| v.as_str());
    llm::builtin_templates::builtin_template_for(arch, name_hint, embedded_jinja)
        .map(|s| s.to_string())
}

/// Generate a model completion. `request_json` carries the message
/// history, sampling overrides, stop tokens, etc. — see
/// [`GenerateRequestJson`].
/// Returns a JSON string `{"content":..., "stop_reason":..., "prompt_tokens":..., "eval_tokens":..., "duration_ms":...}`
/// Returns NULL on error; check `llm_runtime_last_error`.
/// # Safety
/// `engine` must come from `llm_runtime_load_model` and not be freed.
/// `request_json` must be a valid UTF-8 C string. The returned
/// pointer must be released via `llm_runtime_free_string`.
#[no_mangle]
pub unsafe extern "C" fn llm_runtime_generate(
    engine: *mut EngineHandle,
    request_json: *const c_char,
) -> *mut c_char {
    clear_last_error();
    if engine.is_null() {
        set_last_error("engine handle is null");
        return ptr::null_mut();
    }
    if request_json.is_null() {
        set_last_error("request_json is null");
        return ptr::null_mut();
    }
    let req_raw = match CStr::from_ptr(request_json).to_str() {
        Ok(s) => s,
        Err(e) => {
            set_last_error(format!("request_json is not utf-8: {e}"));
            return ptr::null_mut();
        }
    };
    let parsed: GenerateRequestJson = match serde_json::from_str(req_raw) {
        Ok(v) => v,
        Err(e) => {
            set_last_error(format!("parse request_json: {e}"));
            return ptr::null_mut();
        }
    };
    let handle = &*engine;
    // Reset cancel flag for this call. The Go side calls
    // llm_runtime_cancel between turns to abort an in-flight generate;
    // we honor that by spawning the cancel watcher fresh per call.
    handle
        .cancel
        .store(false, std::sync::atomic::Ordering::SeqCst);
    let messages: Vec<llm::chat_template::ChatMessage> = parsed
        .messages
        .into_iter()
        .map(|m| llm::chat_template::ChatMessage {
            role: m.role,
            content: m.content,
        })
        .collect();
    let mut options = handle.options.clone();
    if let Some(v) = parsed.options {
        if let Ok(override_opts) = llm::params::Options::from_json(v.to_string().as_bytes()) {
            // Per-call merge: any explicit field on the override wins;
            // unset fields fall through to load-time options.
            options = merge_options(options, override_opts);
        }
    }
    let template = parsed.template.unwrap_or_else(|| handle.template.clone());
    let default_system = parsed
        .default_system
        .unwrap_or_else(|| handle.default_system.clone());
    let req = llm::engine::GenerateRequest {
        template,
        messages,
        default_system,
        options,
        cancel: Some(handle.cancel.clone()),
        on_token: None,
    };
    let mut engine_guard = match handle.engine.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    let resp = match engine_guard.generate(&req) {
        Ok(r) => r,
        Err(e) => {
            set_last_error(format!("engine.generate: {e}"));
            return ptr::null_mut();
        }
    };
    drop(engine_guard);
    let payload = serde_json::json!({
        "content":       resp.content,
        "stop_reason":   format!("{:?}", resp.stop_reason),
        "prompt_tokens": resp.prompt_tokens,
        "eval_tokens":   resp.eval_tokens,
        "duration_ms":   resp.total_duration_ms,
    });
    match CString::new(payload.to_string()) {
        Ok(s) => s.into_raw(),
        Err(e) => {
            set_last_error(e.to_string());
            ptr::null_mut()
        }
    }
}

/// Streaming variant of `llm_runtime_generate`. Identical inputs/outputs,
/// but additionally invokes `cb(user_data, token_ptr, token_len)` once
/// per detokenised piece BEFORE returning. The callback runs on the
/// engine thread; it must not block. `token_ptr` points at UTF-8 bytes
/// (NOT NUL-terminated — use the `token_len` argument).
///
/// # Safety
/// `engine` must come from `llm_runtime_load_model` and not be freed.
/// `cb` must be a valid C function pointer matching the signature
/// `extern "C" fn(*mut c_void, *const u8, usize)`. `user_data` is
/// passed back unchanged on every callback invocation; the host owns
/// its lifetime.
pub type StreamCallback =
    unsafe extern "C" fn(user_data: *mut std::ffi::c_void, token_ptr: *const u8, token_len: usize);

#[no_mangle]
pub unsafe extern "C" fn llm_runtime_generate_stream(
    engine: *mut EngineHandle,
    request_json: *const c_char,
    cb: Option<StreamCallback>,
    user_data: *mut std::ffi::c_void,
) -> *mut c_char {
    clear_last_error();
    if engine.is_null() {
        set_last_error("engine handle is null");
        return ptr::null_mut();
    }
    if request_json.is_null() {
        set_last_error("request_json is null");
        return ptr::null_mut();
    }
    let req_raw = match CStr::from_ptr(request_json).to_str() {
        Ok(s) => s,
        Err(e) => {
            set_last_error(format!("request_json is not utf-8: {e}"));
            return ptr::null_mut();
        }
    };
    let parsed: GenerateRequestJson = match serde_json::from_str(req_raw) {
        Ok(v) => v,
        Err(e) => {
            set_last_error(format!("parse request_json: {e}"));
            return ptr::null_mut();
        }
    };
    let handle = &*engine;
    handle
        .cancel
        .store(false, std::sync::atomic::Ordering::SeqCst);

    let messages: Vec<llm::chat_template::ChatMessage> = parsed
        .messages
        .into_iter()
        .map(|m| llm::chat_template::ChatMessage {
            role: m.role,
            content: m.content,
        })
        .collect();
    let mut options = handle.options.clone();
    if let Some(v) = parsed.options {
        if let Ok(override_opts) = llm::params::Options::from_json(v.to_string().as_bytes()) {
            options = merge_options(options, override_opts);
        }
    }
    let template = parsed.template.unwrap_or_else(|| handle.template.clone());
    let default_system = parsed
        .default_system
        .unwrap_or_else(|| handle.default_system.clone());

    // Build the streaming bridge: each token detokenised by the
    // engine runs through this Arc<Fn>, which forwards to the C
    // callback the host registered. The pointer is wrapped in a
    // Send/Sync newtype so the closure compiles — Rust can't prove
    // arbitrary `*mut c_void` is thread-safe, but the host's
    // contract here is "only one generation runs at a time" (we
    // hold the engine mutex), so single-threaded handoff is fine.
    struct CbPtr(Option<StreamCallback>, *mut std::ffi::c_void);
    unsafe impl Send for CbPtr {}
    unsafe impl Sync for CbPtr {}
    let cb_holder = std::sync::Arc::new(CbPtr(cb, user_data));
    let on_token: Arc<dyn Fn(&str) + Send + Sync> = {
        let cb_holder = cb_holder.clone();
        Arc::new(move |piece: &str| {
            if let Some(callback) = cb_holder.0 {
                let bytes = piece.as_bytes();
                unsafe {
                    callback(cb_holder.1, bytes.as_ptr(), bytes.len());
                }
            }
        })
    };

    let req = llm::engine::GenerateRequest {
        template,
        messages,
        default_system,
        options,
        cancel: Some(handle.cancel.clone()),
        on_token: Some(on_token),
    };
    let mut engine_guard = match handle.engine.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    let resp = match engine_guard.generate(&req) {
        Ok(r) => r,
        Err(e) => {
            set_last_error(format!("engine.generate: {e}"));
            return ptr::null_mut();
        }
    };
    drop(engine_guard);
    let payload = serde_json::json!({
        "content":       resp.content,
        "stop_reason":   format!("{:?}", resp.stop_reason),
        "prompt_tokens": resp.prompt_tokens,
        "eval_tokens":   resp.eval_tokens,
        "duration_ms":   resp.total_duration_ms,
    });
    match CString::new(payload.to_string()) {
        Ok(s) => s.into_raw(),
        Err(e) => {
            set_last_error(e.to_string());
            ptr::null_mut()
        }
    }
}

/// Signal in-flight generation on `engine` to stop at the next token.
/// Idempotent; safe to call from any thread. Has no effect after the
/// generate call has returned.
/// # Safety
/// `engine` must come from `llm_runtime_load_model` and not be freed.
#[no_mangle]
pub unsafe extern "C" fn llm_runtime_cancel(engine: *mut EngineHandle) {
    clear_last_error();
    if engine.is_null() {
        return;
    }
    let handle = &*engine;
    handle
        .cancel
        .store(true, std::sync::atomic::Ordering::SeqCst);
}

// ── Log routing ────────────────────────────────────────────────
//
// llama.cpp + ggml emit warnings / progress / error lines through
// their own log subsystem. By default those lines hit stderr,
// which is /dev/null inside a Wails GUI host (no console attached).
// Callers register a callback via `llm_runtime_set_log_sink` and we
// forward every line into it from a C trampoline. Crucial for
// diagnosing CUDA hangs — without it `llama_model_load` failures
// are completely opaque to the host.
type LogCallback = unsafe extern "C" fn(level: i32, text: *const c_char);
static LOG_SINK: AtomicPtr<()> = AtomicPtr::new(ptr::null_mut());

unsafe extern "C" fn log_trampoline(
    level: llm::ffi_log::LlamaLogLevel,
    text: *const c_char,
    _user: *mut std::os::raw::c_void,
) {
    let cb_ptr = LOG_SINK.load(Ordering::Relaxed);
    if cb_ptr.is_null() || text.is_null() {
        return;
    }
    let cb: LogCallback = std::mem::transmute(cb_ptr);
    cb(level as i32, text);
}

/// Install a host callback for llama.cpp / ggml log lines. Pass
/// NULL to remove the sink. Each line arrives as a C string with
/// its level (NONE=0, DEBUG=1, INFO=2, WARN=3, ERROR=4 — matches
/// `ggml_log_level`). Lines may not be NUL-terminated newlines
/// from llama.cpp's CONT-style logging — host should handle both.
///
/// # Safety
/// `callback`, if non-null, must remain valid for the lifetime of
/// any subsequent llama.cpp calls.
#[no_mangle]
pub unsafe extern "C" fn llm_runtime_set_log_sink(callback: Option<LogCallback>) {
    clear_last_error();
    match callback {
        Some(cb) => {
            LOG_SINK.store(cb as *mut (), Ordering::Relaxed);
            llm::ffi_log::install_trampoline(log_trampoline);
        }
        None => {
            LOG_SINK.store(ptr::null_mut(), Ordering::Relaxed);
            llm::ffi_log::install_trampoline_silent();
        }
    }
}

/// Enumerate every ggml backend device the loaded library can
/// see, returning a JSON array. Useful for the host to log a
/// machine-readable record of what backends + GPU indices llama.cpp
/// actually saw — without this, the Rust-side `log::info!` calls
/// describing the device list go to stderr and never reach the
/// host's structured logger.
///
/// The returned C string is owned by the caller; release with
/// `llm_runtime_free_string`.
///
/// JSON shape:
/// ```json
/// [
///   {"index": 0, "backend": "Vulkan", "type": "Gpu",
///    "name": "Intel(R) UHD Graphics", "description": "...",
///    "memory_total": 2147483648},
///   {"index": 1, "backend": "Vulkan", "type": "Gpu",
///    "name": "NVIDIA GeForce RTX 4070 Laptop GPU", "description": "...",
///    "memory_total": 8589934592}
/// ]
/// ```
#[no_mangle]
pub extern "C" fn llm_runtime_devices_json() -> *mut c_char {
    clear_last_error();
    let devices = llm::engine::list_backend_devices();
    match serde_json::to_string(&devices) {
        Ok(s) => match std::ffi::CString::new(s) {
            Ok(cs) => cs.into_raw(),
            Err(e) => {
                set_last_error(format!("llm_runtime_devices_json: cstring: {e}"));
                ptr::null_mut()
            }
        },
        Err(e) => {
            set_last_error(format!("llm_runtime_devices_json: serialize: {e}"));
            ptr::null_mut()
        }
    }
}

/// Read the engine's current context-strategy floor index. Hosts
/// can persist this value between launches via their config file
/// so subsequent processes start at the known-working tier
/// instead of re-running the ladder discovery on first turn.
/// Returns -1 on null handle, otherwise the floor index (≥ 0).
///
/// # Safety
/// `engine` must come from `llm_runtime_load_model` and not be freed.
#[no_mangle]
pub unsafe extern "C" fn llm_runtime_ctx_strategy_floor(engine: *mut EngineHandle) -> i32 {
    clear_last_error();
    if engine.is_null() {
        return -1;
    }
    let handle = &*engine;
    match handle.engine.lock() {
        Ok(eng) => eng.ctx_strategy_floor() as i32,
        Err(_) => -1,
    }
}

/// Seed the engine's strategy floor before the first turn from a
/// host-persisted value. Hosts call this after `llm_runtime_load_model`
/// with the value previously read from
/// `llm_runtime_ctx_strategy_floor`. No-op on engines without a
/// ladder.
///
/// # Safety
/// `engine` must come from `llm_runtime_load_model` and not be freed.
#[no_mangle]
pub unsafe extern "C" fn llm_runtime_set_ctx_strategy_floor(engine: *mut EngineHandle, floor: i32) {
    clear_last_error();
    if engine.is_null() || floor < 0 {
        return;
    }
    let handle = &*engine;
    if let Ok(mut eng) = handle.engine.lock() {
        eng.set_ctx_strategy_floor(floor as usize);
    }
}

/// Merge `override_opts` onto `base`, preferring any field on the
/// override that is `Some(...)` over the corresponding field on the
/// base. Used by `llm_runtime_generate` so per-call sampling overrides
/// don't have to repeat the load-time runner config.
fn merge_options(
    mut base: llm::params::Options,
    override_opts: llm::params::Options,
) -> llm::params::Options {
    macro_rules! pick {
        ($field:ident) => {
            if override_opts.$field.is_some() {
                base.$field = override_opts.$field;
            }
        };
    }
    pick!(num_keep);
    pick!(seed);
    pick!(num_predict);
    pick!(top_k);
    pick!(top_p);
    pick!(min_p);
    pick!(typical_p);
    pick!(repeat_last_n);
    pick!(temperature);
    pick!(repeat_penalty);
    pick!(presence_penalty);
    pick!(frequency_penalty);
    if !override_opts.stop.is_empty() {
        base.stop = override_opts.stop;
    }
    base
}

/// Free an engine handle previously returned from `llm_runtime_load_model`.
/// Drops the boxed `Box<dyn ModelEngine>` inside, which releases the
/// llama.cpp context, KV cache, and any allocated GPU memory.
/// # Safety
/// `engine` must come from `llm_runtime_load_model` and not be freed already.
#[no_mangle]
pub unsafe extern "C" fn llm_runtime_free_engine(engine: *mut EngineHandle) {
    if engine.is_null() {
        return;
    }
    drop(Box::from_raw(engine));
}

// ── GGUF metadata probe ────────────────────────────────────────────

/// Read GGUF metadata from `path` without loading the model. Returns
/// a JSON document describing architecture, n_layers, n_ctx_train,
/// vocab size, etc. — see `llm::gguf::GgufMetadata`.
/// Returns NULL on error; check `llm_runtime_last_error`.
/// # Safety
/// `path` must be a valid UTF-8 C string. The returned pointer must
/// be released via `llm_runtime_free_string`.
#[no_mangle]
pub unsafe extern "C" fn llm_runtime_gguf_metadata(path: *const c_char) -> *mut c_char {
    clear_last_error();
    if path.is_null() {
        set_last_error("path is null");
        return ptr::null_mut();
    }
    let path_s = match CStr::from_ptr(path).to_str() {
        Ok(s) => s,
        Err(e) => {
            set_last_error(format!("path is not utf-8: {e}"));
            return ptr::null_mut();
        }
    };
    let file = match std::fs::File::open(path_s) {
        Ok(f) => f,
        Err(e) => {
            set_last_error(format!("open {path_s}: {e}"));
            return ptr::null_mut();
        }
    };
    let mut reader = std::io::BufReader::new(file);
    let metadata = match llm::gguf::GgufMetadata::parse(&mut reader) {
        Ok(m) => m,
        Err(e) => {
            set_last_error(format!("parse gguf: {e}"));
            return ptr::null_mut();
        }
    };
    let payload = serde_json::json!({
        "version":      metadata.version,
        "tensor_count": metadata.tensor_count,
        "kv_count":     metadata.kv_count,
        "architecture": metadata.architecture(),
        "name":         metadata.get("general.name").and_then(|v| v.as_str()),
        "context_length": metadata
            .architecture()
            .and_then(|arch| metadata.get(&format!("{arch}.context_length")))
            .and_then(|v| v.as_u64()),
        "block_count": metadata
            .architecture()
            .and_then(|arch| metadata.get(&format!("{arch}.block_count")))
            .and_then(|v| v.as_u64()),
        "embedding_length": metadata
            .architecture()
            .and_then(|arch| metadata.get(&format!("{arch}.embedding_length")))
            .and_then(|v| v.as_u64()),
        "vocab_size": metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| match v {
                llm::gguf::Value::Array { values, .. } => Some(values.len() as u64),
                _ => None,
            }),
    });
    match CString::new(payload.to_string()) {
        Ok(s) => s.into_raw(),
        Err(e) => {
            set_last_error(e.to_string());
            ptr::null_mut()
        }
    }
}

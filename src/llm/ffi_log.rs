//! FFI-side log trampoline for routing llama.cpp + ggml output
//! into a host-supplied C callback.
//!
//! `llama_log_set` and `ggml_log_set` accept a function pointer
//! and an opaque `user_data`. We install a thin trampoline whose
//! signature matches the binding's expectations and forwards into
//! whatever the host registered via `llm_runtime_set_log_sink`.

use std::ffi::c_char;
use std::os::raw::c_void;

/// Mirrors `ggml_log_level` / `llama_log_level` — kept as plain
/// `i32` on the wire so the host doesn't depend on llama.cpp
/// header layout.
pub type LlamaLogLevel = i32;

#[cfg(feature = "ollama-inference")]
pub fn install_trampoline(cb: unsafe extern "C" fn(LlamaLogLevel, *const c_char, *mut c_void)) {
    use llama_cpp_2::send_logs_to_tracing as _;
    unsafe {
        let raw_cb: unsafe extern "C" fn(
            llama_cpp_sys_2::ggml_log_level,
            *const c_char,
            *mut c_void,
        ) = std::mem::transmute(cb);
        llama_cpp_sys_2::llama_log_set(Some(raw_cb), std::ptr::null_mut());
        llama_cpp_sys_2::ggml_log_set(Some(raw_cb), std::ptr::null_mut());
    }
}

#[cfg(feature = "ollama-inference")]
pub fn install_trampoline_silent() {
    unsafe {
        llama_cpp_sys_2::llama_log_set(None, std::ptr::null_mut());
        llama_cpp_sys_2::ggml_log_set(None, std::ptr::null_mut());
    }
}

#[cfg(not(feature = "ollama-inference"))]
pub fn install_trampoline(_cb: unsafe extern "C" fn(LlamaLogLevel, *const c_char, *mut c_void)) {}

#[cfg(not(feature = "ollama-inference"))]
pub fn install_trampoline_silent() {}

//! Native llama.cpp inference + Ollama-compatible model store.
//!
//! Host-agnostic Ollama-compatible runtime modules. Persona/cartridge hooks were
//! stripped from `chat.rs`
//! because local-llm-runtime is host-agnostic — the calling host (Grinhaven, etc.)
//! injects its own system prompt via the FFI `request_json`.
//!
//! Module map:
//!
//! - [`balancer`] — hardware auto-balancer. Detects RAM/VRAM/CPU and
//!   picks `num_gpu` / `num_ctx` / `num_batch` / `num_thread` /
//!   flash-attention policy so a model load doesn't OOM.
//! - [`builtin_templates`] — hardcoded chat templates for known model
//!   families when the GGUF doesn't carry one.
//! - [`chat`] — orchestration: resolve model name → load engine →
//!   format messages with template → run inference. The API surface
//!   the FFI's load/generate entrypoints wrap.
//! - [`chat_template`] — Jinja-ish template interpreter for Ollama's
//!   model templates.
//! - [`delete`] — remove a model from the local store.
//! - [`engine`] — `ModelEngine` trait + `LlamaEngine` (llama.cpp FFI)
//!   + `NullEngine` stub when built without `ollama-inference`.
//! - [`gguf`] — GGUF header parser. Reads architecture, n_layers,
//!   n_ctx_train, vocab size without loading the full model.
//! - [`list`] — list installed models in the local store.
//! - [`manifest`] — Ollama OCI-style layer manifest parser.
//! - [`model_store`] — resolve a model name to a manifest path on
//!   disk, walking `~/.ollama/models/manifests/`.
//! - [`params`] — sampling defaults + user-override merge.
//! - [`pull`] — download a model + its layers from the registry.
//! - [`qwen35_preamble`] — Qwen3.5-specific prompt preamble.
//! - [`registry`] — Ollama registry HTTP client.

pub mod balancer;
pub mod builtin_templates;
pub mod chat;
pub mod chat_template;
pub mod delete;
pub mod engine;
pub mod ffi_log;
pub mod gguf;
pub mod list;
pub mod manifest;
pub mod model_store;
pub mod params;
pub mod pull;
pub mod qwen35_preamble;
pub mod registry;

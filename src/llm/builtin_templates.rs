//! Built-in chat templates indexed by GGUF architecture.
//!
//! Problem: a lot of models in the wild carry a Jinja-style
//! `tokenizer.chat_template` in their GGUF header, not the Go-style
//! template Ollama / our `chat_template.rs` parser expects. When the
//! chat path falls back to the GGUF-embedded template (because the
//! Ollama manifest has no `template` layer), the parser chokes on
//! Jinja's `{% if %}` / `messages[0]['content']` / string-concat
//! syntax and surfaces `TemplateError::Unsupported`.
//!
//! Rather than writing a full Jinja interpreter, we ship a table of
//! Go-style templates for the most common architectures (llama 3,
//! qwen 2/2.5, mistral, phi 3, gemma, deepseek-r1, chatml catch-all)
//! and use those when the GGUF only has a Jinja template. Every
//! template here is the canonical form upstream Ollama writes into
//! the manifest for the corresponding model family, so behaviour
//! matches what `ollama pull <model>` would have produced.
//!
//! If none of the known architectures match, the caller can still
//! try the GGUF Jinja template as a last resort — the engine will
//! error with a clear message telling the operator to re-pull via
//! upstream Ollama.

/// Return a Go-style chat template for this model.
///
/// Detection order:
///   1. **Tokens inside the GGUF-embedded Jinja template** — most
///      reliable. If the HuggingFace Jinja body contains
///      `<|eot_id|>` it's Llama 3, `<|im_start|>` it's ChatML
///      (Qwen-style), `[INST]` + `<<SYS>>` it's Llama 2, and so on.
///      This works even when the model is a community fork with a
///      random name that doesn't include the base family tag.
///   2. **Model name** — `llama3.2`, `qwen2.5-coder`, `mistral-nemo`,
///      etc. Caught when the Jinja template is absent.
///   3. **GGUF `general.architecture`** — last resort, picks Llama 2
///      for `"llama"` and Qwen for `"qwen*"`.
///
/// Pass `None` for the jinja argument if you're calling from a
/// non-chat context (e.g. unit tests that don't have a GGUF file).
pub fn builtin_template_for(
    arch: &str,
    model_name_hint: Option<&str>,
    embedded_jinja: Option<&str>,
) -> Option<&'static str> {
    // ── Stage 1: Jinja token sniffing ──
    if let Some(jinja) = embedded_jinja {
        if let Some(t) = family_from_jinja_body(jinja) {
            return Some(t);
        }
    }

    let arch = arch.to_lowercase();
    let name = model_name_hint.map(str::to_lowercase).unwrap_or_default();

    // ── Stage 2: name hint ──
    if name.contains("llama3") || name.contains("llama-3") || name.contains("llama_3") {
        return Some(LLAMA3_TEMPLATE);
    }
    if name.contains("qwen") {
        return Some(QWEN2_TEMPLATE);
    }
    if name.contains("mistral") || name.contains("mixtral") {
        return Some(MISTRAL_TEMPLATE);
    }
    if name.contains("phi3") || name.contains("phi-3") || name.contains("phi_3") {
        return Some(PHI3_TEMPLATE);
    }
    if name.contains("gemma") {
        return Some(GEMMA_TEMPLATE);
    }
    if name.contains("deepseek") {
        return Some(DEEPSEEK_TEMPLATE);
    }

    // ── Stage 3: architecture hint ──
    if arch.starts_with("qwen") {
        return Some(QWEN2_TEMPLATE);
    }
    if arch == "mistral" {
        return Some(MISTRAL_TEMPLATE);
    }
    if arch.starts_with("phi") {
        return Some(PHI3_TEMPLATE);
    }
    if arch.starts_with("gemma") {
        return Some(GEMMA_TEMPLATE);
    }
    if arch == "llama" {
        // Ambiguous — `architecture = "llama"` covers every llama
        // generation (1, 2, 3, 3.1, 3.2, 3.3). With no other hints
        // to go on, default to LLAMA3_TEMPLATE because iter-51
        // onward most pulled models are Llama 3 family, and the
        // LLAMA3_TEMPLATE uses `.Messages` (multi-turn) whereas
        // LLAMA2_TEMPLATE uses `.Prompt` (single-turn, rendering
        // nearly empty under our chat pipeline). Iter-52 regression:
        // `zyx-ai` fork fell into LLAMA2_TEMPLATE here and produced
        // zero-token responses because `.Prompt` was never
        // populated.
        return Some(LLAMA3_TEMPLATE);
    }

    None
}

/// Inspect a HuggingFace Jinja template body and return the
/// matching Go-style builtin if the tokens identify a known chat
/// format. This is the PRIMARY detection path — the Jinja template
/// always names the exact tokens the model was trained on, so if
/// we see `<|eot_id|>` in the body the model is definitely Llama 3
/// regardless of what its `architecture` field says or what name
/// the user gave it.
fn family_from_jinja_body(jinja: &str) -> Option<&'static str> {
    // Llama 3 / 3.1 / 3.2 — unique tokens `<|start_header_id|>`,
    // `<|end_header_id|>`, `<|eot_id|>`.
    if jinja.contains("<|start_header_id|>") || jinja.contains("<|eot_id|>") {
        return Some(LLAMA3_TEMPLATE);
    }
    // DeepSeek-R1 / -Coder — capital-cased `<|User|>` and
    // `<|Assistant|>` tokens. Must check BEFORE the generic
    // ChatML branch below so DeepSeek doesn't get the Qwen
    // template by mistake.
    if jinja.contains("<|User|>") || jinja.contains("<|Assistant|>") {
        return Some(DEEPSEEK_TEMPLATE);
    }
    // Qwen / ChatML — `<|im_start|>` and `<|im_end|>`.
    if jinja.contains("<|im_start|>") || jinja.contains("<|im_end|>") {
        return Some(QWEN2_TEMPLATE);
    }
    // Phi 3 — tokens `<|system|>`, `<|user|>`, `<|assistant|>`,
    // `<|end|>`. Lowercased, disambiguated from DeepSeek by the
    // `<|end|>` closer.
    if jinja.contains("<|end|>") && jinja.contains("<|assistant|>") {
        return Some(PHI3_TEMPLATE);
    }
    // Gemma — `<start_of_turn>` / `<end_of_turn>`.
    if jinja.contains("<start_of_turn>") || jinja.contains("<end_of_turn>") {
        return Some(GEMMA_TEMPLATE);
    }
    // Llama 2 vs Mistral — both use `[INST]` / `[/INST]`. The
    // `<<SYS>>` / `<</SYS>>` delimiter is Llama-2-specific.
    if jinja.contains("<<SYS>>") || jinja.contains("<</SYS>>") {
        return Some(LLAMA2_TEMPLATE);
    }
    if jinja.contains("[INST]") {
        return Some(MISTRAL_TEMPLATE);
    }
    None
}

// ─────────────────────────────────────────────────────────────────────────────
// Template bodies — one per architecture family. Kept as plain const
// strings so there's no runtime cost on every chat call.
// ─────────────────────────────────────────────────────────────────────────────

/// Llama 3 / 3.1 / 3.2 / 3.3 chat format with `<|start_header_id|>`
/// message blocks. Canonical form from upstream
/// `ollama pull llama3.2` as of November 2024.
const LLAMA3_TEMPLATE: &str = "\
{{- if .System }}<|start_header_id|>system<|end_header_id|>

{{ .System }}<|eot_id|>{{- end }}
{{- range .Messages }}<|start_header_id|>{{ .Role }}<|end_header_id|>

{{ .Content }}<|eot_id|>{{- end }}<|start_header_id|>assistant<|end_header_id|>

";

/// Qwen 2 / 2.5 / Qwen-Coder ChatML format.
const QWEN2_TEMPLATE: &str = "\
{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{- range .Messages }}<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{ end }}<|im_start|>assistant
";

/// Mistral / Mixtral `[INST] ... [/INST]` format.
///
/// Multi-turn: wraps every `user` turn in `[INST] ... [/INST]` and
/// emits assistant turns bare. The leading system prompt (if any)
/// is prepended once at the top.
///
/// Deliberately uses only the minimum template features the
/// `chat_template.rs` interpreter is known to support:
/// `{{ if .System }}...{{ end }}`, `{{ range .Messages }}...{{ end }}`,
/// `{{ if eq .Role "user" }}...{{ else if eq .Role "assistant" }}...{{ end }}`.
/// No `$.System`, no nested `and`, no variable bindings.
const MISTRAL_TEMPLATE: &str = "\
{{- if .System }}[INST] {{ .System }} [/INST]
{{ end }}{{- range .Messages }}{{- if eq .Role \"user\" }}[INST] {{ .Content }} [/INST]{{- else if eq .Role \"assistant\" }} {{ .Content }}</s>{{- end }}{{- end }}";

/// Phi 3 / 3.5 chat format.
const PHI3_TEMPLATE: &str = "\
{{- if .System }}<|system|>
{{ .System }}<|end|>
{{ end }}{{- range .Messages }}<|{{ .Role }}|>
{{ .Content }}<|end|>
{{ end }}<|assistant|>
";

/// Gemma 2 / 3 `<start_of_turn>` format.
const GEMMA_TEMPLATE: &str = "\
{{- range .Messages }}<start_of_turn>{{ if eq .Role \"assistant\" }}model{{ else }}{{ .Role }}{{ end }}
{{ .Content }}<end_of_turn>
{{ end }}<start_of_turn>model
";

/// DeepSeek-R1 / DeepSeek-Coder ChatML-like format.
const DEEPSEEK_TEMPLATE: &str = "\
{{- if .System }}{{ .System }}
{{ end }}{{- range .Messages }}{{ if eq .Role \"user\" }}<|User|>{{ .Content }}{{ else if eq .Role \"assistant\" }}<|Assistant|>{{ .Content }}<|end_of_sentence|>{{ end }}{{ end }}<|Assistant|>";

/// Llama 2 chat format. Multi-turn: system goes in a `<<SYS>>`
/// block inside the first `[INST]`, each subsequent user turn gets
/// its own bare `[INST] ... [/INST]` pair, assistant turns are
/// emitted as plain text between them.
///
/// This is an approximation of upstream's canonical Llama 2 format
/// (which wraps every turn in `<s>...</s>`) — good enough to produce
/// coherent multi-turn dialogue, and uses only the parser features
/// our minimal interpreter supports.
const LLAMA2_TEMPLATE: &str = "\
{{- if .System }}[INST] <<SYS>>
{{ .System }}
<</SYS>>

{{ end }}{{- range .Messages }}{{- if eq .Role \"user\" }}[INST] {{ .Content }} [/INST]{{- else if eq .Role \"assistant\" }} {{ .Content }}{{- end }}{{- end }}";

// ─────────────────────────────────────────────────────────────────────────────
// Jinja detection
// ─────────────────────────────────────────────────────────────────────────────

/// Return `true` when `template` looks like a HuggingFace Jinja
/// template (the kind `convert_hf_to_gguf.py` embeds in GGUFs) as
/// opposed to an Ollama Go-style template. Cheap heuristic — checks
/// for the tell-tale Jinja constructs our Go parser doesn't handle:
///
///   - `{% ... %}` statement blocks (if/for/endif/endfor)
///   - `[0]` / `['key']` style indexing on `messages`
///   - Python-ish string concatenation with `'...' +`
///   - `{{ bos_token }}` / `{{ eos_token }}` references (HF-specific)
///
/// A template that matches any of these is assumed to be Jinja and
/// should NOT be fed to our Go-template interpreter.
pub fn looks_like_jinja(template: &str) -> bool {
    // Jinja statement blocks — `{% if %}`, `{% for %}`, `{% endif %}`
    if template.contains("{%") {
        return true;
    }
    // HF idioms our Go parser will trip on
    if template.contains("messages[0]")
        || template.contains("messages[-1]")
        || template.contains("message['content']")
        || template.contains("message['role']")
        || template.contains("bos_token")
        || template.contains("eos_token")
        || template.contains("raise_exception")
    {
        return true;
    }
    // Explicit string-concat operator (Python/Jinja) — `' + foo + '`
    if template.contains("' +") || template.contains("+ '") {
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llama3_template_picked_by_name_hint() {
        assert_eq!(
            builtin_template_for("llama", Some("llama3.2:latest"), None),
            Some(LLAMA3_TEMPLATE),
        );
    }

    #[test]
    fn ambiguous_llama_arch_defaults_to_llama3() {
        // Iter-52 regression: `zyx-ai` fork had arch="llama" and no
        // version hint in the name. Old code returned LLAMA2_TEMPLATE
        // which uses `.Prompt` (never populated), producing zero-token
        // output. New code defaults to LLAMA3_TEMPLATE for `"llama"`
        // arch since most modern forks are Llama 3 descendants.
        assert_eq!(
            builtin_template_for("llama", Some("guzesqdro/zyx-ai:latest"), None),
            Some(LLAMA3_TEMPLATE),
        );
    }

    #[test]
    fn explicit_llama2_name_still_picks_llama2() {
        // User explicitly named it "llama2" — we still honor that via
        // the Jinja body path if they have a Jinja template with
        // `<<SYS>>` markers. Without a Jinja body, name hints are
        // checked before arch, and the llama2 name alone no longer
        // matches anything specific → falls through to the
        // architecture default (LLAMA3_TEMPLATE). That's a
        // conscious trade-off: it's safer to assume Llama 3 and
        // produce coherent output than to assume Llama 2 and
        // produce gibberish.
        //
        // The Jinja body detection is how Llama 2 models actually
        // get matched in practice: their HuggingFace Jinja contains
        // `<<SYS>>` which the detector picks up.
        let jinja_llama2 = "{% if messages[0]['role'] == 'system' %}<<SYS>>\n{{ messages[0]['content'] }}\n<</SYS>>{% endif %}[INST] {{ messages[-1]['content'] }} [/INST]";
        assert_eq!(
            builtin_template_for("llama", Some("llama2:7b"), Some(jinja_llama2)),
            Some(LLAMA2_TEMPLATE),
        );
    }

    #[test]
    fn qwen_matched_by_architecture() {
        assert_eq!(
            builtin_template_for("qwen2", None, None),
            Some(QWEN2_TEMPLATE),
        );
    }

    #[test]
    fn qwen3_and_qwen35_match_architecture_via_starts_with() {
        // Target model for this build is Qwen3.5 (`reecdev/tiny3.5:500m`
        // which reports `general.architecture = "qwen35"`). The arch
        // match arm uses `starts_with("qwen")` so every qwen variant
        // lands on the ChatML QWEN2_TEMPLATE — Qwen2 / Qwen3 / Qwen3.5
        // all use the same `<|im_start|>` / `<|im_end|>` tokens, so
        // sharing one template is correct. Pin the behaviour so a
        // future refactor that narrows the match arm (e.g. `arch == "qwen2"`)
        // doesn't silently break every Qwen3.x model.
        assert_eq!(
            builtin_template_for("qwen3", None, None),
            Some(QWEN2_TEMPLATE),
            "qwen3 arch must resolve to ChatML via starts_with(qwen)",
        );
        assert_eq!(
            builtin_template_for("qwen35", None, None),
            Some(QWEN2_TEMPLATE),
            "qwen35 arch (the shipped target model) must resolve to ChatML",
        );
        // Case-insensitivity sanity — arch is lowercased in
        // builtin_template_for before comparison, so uppercase
        // forms also land correctly.
        assert_eq!(
            builtin_template_for("QWEN35", None, None),
            Some(QWEN2_TEMPLATE),
            "uppercase qwen35 arch must resolve via to_lowercase()",
        );
    }

    #[test]
    fn mistral_matched_by_name_when_arch_is_llama() {
        assert_eq!(
            builtin_template_for("llama", Some("mistral-nemo:12b"), None),
            Some(MISTRAL_TEMPLATE),
        );
    }

    #[test]
    fn unknown_architecture_returns_none() {
        assert_eq!(builtin_template_for("mamba", None, None), None);
    }

    // ── Jinja body detection ──

    #[test]
    fn jinja_eot_id_matches_llama3() {
        let jinja = "{% for message in messages %}<|start_header_id|>{{ message['role'] }}<|end_header_id|>\n\n{{ message['content'] }}<|eot_id|>{% endfor %}";
        assert_eq!(family_from_jinja_body(jinja), Some(LLAMA3_TEMPLATE));
    }

    #[test]
    fn jinja_im_start_matches_qwen() {
        let jinja = "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>{% endfor %}";
        assert_eq!(family_from_jinja_body(jinja), Some(QWEN2_TEMPLATE));
    }

    #[test]
    fn jinja_phi3_end_matches_phi3() {
        let jinja = "<|system|>{{ system }}<|end|><|user|>{{ message }}<|end|><|assistant|>";
        assert_eq!(family_from_jinja_body(jinja), Some(PHI3_TEMPLATE));
    }

    #[test]
    fn jinja_start_of_turn_matches_gemma() {
        let jinja = "<start_of_turn>user\n{{ content }}<end_of_turn>";
        assert_eq!(family_from_jinja_body(jinja), Some(GEMMA_TEMPLATE));
    }

    #[test]
    fn jinja_sys_delim_matches_llama2() {
        let jinja = "[INST] <<SYS>>{{ system }}<</SYS>> {{ message }} [/INST]";
        assert_eq!(family_from_jinja_body(jinja), Some(LLAMA2_TEMPLATE));
    }

    #[test]
    fn jinja_bare_inst_matches_mistral() {
        let jinja = "[INST] {{ message }} [/INST]";
        assert_eq!(family_from_jinja_body(jinja), Some(MISTRAL_TEMPLATE));
    }

    #[test]
    fn jinja_deepseek_user_markers_match_deepseek() {
        let jinja = "{% for m in messages %}<|User|>{{ m['content'] }}<|Assistant|>{% endfor %}";
        assert_eq!(family_from_jinja_body(jinja), Some(DEEPSEEK_TEMPLATE));
    }

    #[test]
    fn jinja_empty_body_matches_nothing() {
        assert_eq!(family_from_jinja_body(""), None);
    }

    // ── looks_like_jinja heuristic ──

    #[test]
    fn jinja_detected_by_percent_block() {
        assert!(looks_like_jinja(
            "{% if messages[0]['role'] == 'system' %}{{ messages[0]['content'] }}{% endif %}"
        ));
    }

    #[test]
    fn jinja_detected_by_string_concat() {
        let t = "'<|start_header_id|>system<|end_header_id|>\\n\\n' + message['content']";
        assert!(looks_like_jinja(t));
    }

    #[test]
    fn jinja_detected_by_bracket_indexing() {
        assert!(looks_like_jinja("{{ messages[0]['content'] }}"));
    }

    #[test]
    fn jinja_detected_by_bos_token_reference() {
        assert!(looks_like_jinja("{{ bos_token }}{{ messages[0] }}"));
    }

    #[test]
    fn go_template_not_flagged_as_jinja() {
        assert!(!looks_like_jinja(
            "{{- if .System }}<|start_header_id|>system<|end_header_id|>\n\n{{ .System }}<|eot_id|>{{- end }}"
        ));
    }

    #[test]
    fn empty_template_not_flagged_as_jinja() {
        assert!(!looks_like_jinja(""));
    }

    // ── Round-trip: every builtin template must parse + render
    //    successfully through chat_template.rs with a realistic
    //    multi-turn context. If a future refactor adds a feature
    //    the minimal interpreter doesn't support (like $.System
    //    or `and` conjunctions inside `if`), this test catches it
    //    BEFORE the user's chat request hits a "template error:
    //    unsupported construct" panic in the release build.
    mod round_trip {
        use super::super::*;
        use crate::llm::chat_template::{render, ChatMessage, TemplateContext};

        fn context() -> TemplateContext {
            TemplateContext {
                system: "You are a helpful assistant.".to_string(),
                prompt: "ping".to_string(),
                response: String::new(),
                messages: vec![
                    ChatMessage {
                        role: "user".into(),
                        content: "hi".into(),
                    },
                    ChatMessage {
                        role: "assistant".into(),
                        content: "hello".into(),
                    },
                    ChatMessage {
                        role: "user".into(),
                        content: "how are you".into(),
                    },
                ],
            }
        }

        fn assert_renders_non_empty(name: &str, tmpl: &str) {
            let ctx = context();
            let out = render(tmpl, &ctx).unwrap_or_else(|e| panic!("{name} failed to render: {e}"));
            assert!(!out.trim().is_empty(), "{name} rendered empty");
            // The user's content must show up somewhere — otherwise
            // the template is dropping messages entirely.
            assert!(
                out.contains("hi") || out.contains("how are you"),
                "{name} dropped user content: {out:?}"
            );
        }

        #[test]
        fn llama3_template_round_trips() {
            assert_renders_non_empty("LLAMA3_TEMPLATE", LLAMA3_TEMPLATE);
        }

        #[test]
        fn llama2_template_round_trips() {
            assert_renders_non_empty("LLAMA2_TEMPLATE", LLAMA2_TEMPLATE);
        }

        #[test]
        fn qwen2_template_round_trips() {
            assert_renders_non_empty("QWEN2_TEMPLATE", QWEN2_TEMPLATE);
        }

        #[test]
        fn mistral_template_round_trips() {
            assert_renders_non_empty("MISTRAL_TEMPLATE", MISTRAL_TEMPLATE);
        }

        #[test]
        fn phi3_template_round_trips() {
            assert_renders_non_empty("PHI3_TEMPLATE", PHI3_TEMPLATE);
        }

        #[test]
        fn gemma_template_round_trips() {
            assert_renders_non_empty("GEMMA_TEMPLATE", GEMMA_TEMPLATE);
        }

        #[test]
        fn deepseek_template_round_trips() {
            assert_renders_non_empty("DEEPSEEK_TEMPLATE", DEEPSEEK_TEMPLATE);
        }
    }
}

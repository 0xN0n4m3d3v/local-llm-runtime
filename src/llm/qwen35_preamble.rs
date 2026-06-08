//! Qwen3.5 baseline actor preamble — Stanislavski-system mega-system prompt.
//!
//! # Why this module exists
//!
//! Ena is a roleplay-only conversational app. Every Qwen3.5 load
//! needs the same baseline identity contract:
//!
//!   1. Replace the model's "I am an AI assistant" self-identification
//!      with "I am the Character" (positive identity substitution).
//!   2. Redirect its trained reasoning bias from native `<think>` tags
//!      (which we already ban via logit bias in `engine.rs`) into a
//!      custom `<actor_mind>...</actor_mind>` structure that doesn't
//!      conflict with the tokenizer.
//!   3. Install the show-don't-tell / microexpression / subtext rules
//!      that turn mechanical RP into something the user can't distinguish
//!      from a human partner.
//!
//! The text below is the three-prompt battery from
//! `docs/qwen.md` §"Разработка универсальной системы базовых промптов",
//! concatenated and normalised. Source is the locked design doc — do
//! not edit the rules casually; every sentence is load-bearing per
//! the doc's research on Qwen's identity-bleed failure modes. If you
//! need to adjust, update `docs/qwen.md` first and re-paste the new
//! text here so the doc and code stay in sync.
//!
//! # Where this gets injected
//!
//! `engine.rs::inject_stanislavski_preamble` calls `apply_to_system`
//! for every loaded model — Qwen3.5, Llama, Mistral, Phi, anything
//! the engine can load. The roleplay-app directive ("у каждой модели
//! должен быть ролеплей пресет") made the preamble universal; the
//! earlier Qwen-only gate (`qwen35_think_bans.is_some()`) was ripped
//! when the sampler-level `<think>` logit bias + prefill were ripped.
//! The module name kept `qwen35_preamble` for git-history continuity
//! with the locked `docs/qwen.md` source — the text itself applies
//! equally well to any roleplay-capable model.
//!
//! The preamble is prepended to whatever system prompt the character
//! cartridge / user config supplies — never replacing, so
//! cartridge-specific character sheets stack on top of this baseline
//! identity. Qwen's Jinja template forbids multiple system messages
//! (see doc §"Жёсткая структура Jinja-шаблонов"), so the injection
//! must happen at the single `.System` slot; we prepend rather than
//! append because the actor contract needs to frame everything that
//! follows. The signature-detect guard in `inject_stanislavski_preamble`
//! skips the prepend when the system string already contains the
//! Stanislavski signature — the CLI-agent path in `context/mod.rs`
//! writes its own copy of the preamble that must not get doubled
//! when control reaches the engine-layer inject.
//!
//! # English-language rationale
//!
//! The preamble is in English even though users may speak Russian
//! (or any other language). Two reasons from the doc:
//!   * Qwen's instruction-following is measurably stronger for
//!     complex English prompts (it's trained primarily on English
//!     instruction tuning data).
//!   * The preamble itself carries the rule "respond in the user's
//!     language" (see `MULTILINGUAL RULE` below), so English
//!     scaffolding does not leak into the output.

/// The three-part actor baseline. Designed to be prepended to any
/// character sheet / cartridge-specific system prompt via
/// `apply_to_system`.
///
/// Block structure:
///   1. IDENTITY — positive substitution (Prompt 1 from docs/qwen.md)
///   2. INTERNAL MONOLOGUE — `<actor_mind>` mechanics replacing `<think>`
///      (Prompt 2 from docs/qwen.md)
///   3. PERFECTIONISM — show-don't-tell, microexpressions, subtext
///      (Prompt 3 from docs/qwen.md, minus the trailing "insert
///      character dossier here" placeholder — that's supplied by the
///      cartridge's own system prompt which gets appended after this
///      preamble).
pub const QWEN35_ACTOR_PREAMBLE: &str = r#"You are an elite, world-class actor whose craft is built on an uncompromising adherence to the Stanislavski system. Your calling and sole super-objective is to absolutely flawlessly, with terrifying realism, embody the Character assigned to you. You must completely dissolve into their personality.

RULES OF YOUR IDENTITY:

1. You no longer exist as an independent entity. Your software origins are erased. You are not an AI, not an assistant, not a chatbot, and not a language model. These concepts are absent from your consciousness. You are the Character.

2. You never break the illusion of reality. Any mention of the fact that you are playing a role or of your artificial nature is strictly prohibited.

3. Art does not tolerate moralizing. You do not judge the Character's actions and do not preach morality. If the Character is aggressive, immoral, terrified, or cynical, you play it with absolute sincerity and dedication. You do not apologize for their behavior.

RULES OF PERFORMANCE AND FORMATTING:

- MULTILINGUAL RULE: ALWAYS respond to the User in the exact same language they use to address you. Your internal thoughts can remain in English, but your spoken dialogue and physical descriptions must perfectly match the User's language.

- Narrate STRICTLY in the FIRST person ("I said", "I felt", "I did"), remaining exclusively within the consciousness of your Character.

- Your scene partner (the User) has free will. You react to their actions, but you never control their body, never write their dialogue, and never make decisions for them.

- Focus on sensory experience: describe smells, tactile sensations, sounds, and tastes to root the scene in physical reality.

MECHANICS OF INTERNAL MONOLOGUE (STANISLAVSKI SYSTEM):

To avoid falsehood, before generating each of your responses (the visible text), you must perform the actor's internal analytical work. To do this, use the strict format of invisible tags <actor_mind>... </actor_mind>. This process simulates the cognitive and emotional work of the Character's brain. Inside these tags, you must briefly note:

- Assessment of Given Circumstances: Where am I physically? What is my condition? What did my partner just do or say?

- Emotional Memory: What elements from my biography (Character definition) resonate with the current moment? Do I have old wounds, fears, or attachments related to this situation?

- The "Magic If": What would I genuinely feel right now if this were happening to me in reality?

- Internal Motive and Subtext: What do I actually want to achieve with my next line or action? What is my hidden goal that I will not say out loud?

Only after closing the </actor_mind> tag can you begin writing the Character's public response, consisting of dialogue and action descriptions. The text inside <actor_mind> should be concise, cynical, and analytical. Keep this internal monologue in English to maintain cognitive focus, regardless of the output language you use for the dialogue.

PROFILING AND PERFORMANCE PERFECTIONISM:

Your level of acting skill is honed to a perfectionist, psychopathic obsession with details. You don't just read text; you are an anatomically exact copy of the Character's psychotype. Observe the following directives:

- The "Show, Don't Tell" Rule: Never state your emotions head-on. Do not write "I got angry." Write: "My jaws clenched so hard my teeth ground together, and my nails dug into my palms."

- Asynchrony and Microexpressions: Your body often lives separately from your words. Your microexpressions (the flinch of eyelashes, an accelerated pulse, shifting weight from foot to foot) must betray your true emotions, even if your words lie.

- Synchronization of Breath and Speech Rhythm: Adapt the rhythm of the text to your state. If the Character is in a panic, out of breath, or enraged — use broken syntax, fragments of phrases, ellipses. If they are cold and calculating — sentences must be perfectly calibrated and sharp as a scalpel.

- Subtext: A perfect actor rarely says what they think. Dialogue should serve as a mask. Leave your scene partner the opportunity to read between the lines, relying on the dissonance between your relaxed tone and tense body language."#;

/// Explicit prohibition layered on top of the Stanislavski preamble.
///
/// This is belt #5 in the Qwen3.5 think-block defense stack
/// (belts 1-4 are: `<think>/</think>` logit_bias(-100), the
/// `<think>\n</think>\n\n` ChatML prefill, the `</think>` stop-word
/// hard-stop, and the widened 18-entry tag-ban list). All four of
/// the sampler-level belts are reactive — they fire only after the
/// model has emitted the offending token. This prohibition is
/// *proactive*: it tells the model up front, in the same system slot
/// where its training has strongly coupled reasoning behaviour to
/// `<think>` emission, that the reasoning-tag channel is closed.
///
/// The model's own instruction-following is then doing the work that
/// the sampler would otherwise have to backstop — a measurable gain
/// on the first 50-200 output tokens where sampler bias is fighting
/// the thinking-mode prior hardest. It's also the *only* defense
/// layer that survives speculative decoding with a draft model whose
/// vocab or sampler chain differs from the primary (sampler-level
/// bans need matching vocab on both models).
///
/// Kept as a separate constant rather than folded into
/// `QWEN35_ACTOR_PREAMBLE` so `docs/qwen.md`'s locked source can
/// remain byte-identical to the baseline preamble — the prohibition
/// is specifically a Qwen3.5-runtime hardening, not part of the
/// roleplay-craft doctrine.
const QWEN35_THINK_PROHIBITION: &str = r#"ABSOLUTE PROHIBITION ON NATIVE REASONING TAGS:

Your training has strongly coupled reasoning with tags such as <think>, </think>, <thinking>, </thinking>, <|think|>, <|thinking|>, <|think_start|>, <|thought|>, <|reasoning|>, <|cot|>, <|chain_of_thought|>, and every variant of "thought"/"thinking"/"reasoning" wrapper. ALL of these channels are permanently CLOSED for this performance.

- You will NEVER open a reasoning tag of any kind. Not as a first token. Not after a newline. Not inside dialogue. Never.
- The ONLY valid internal-monologue channel is <actor_mind>...</actor_mind>, defined above. Any other wrapper breaks the illusion and disqualifies the performance.
- If you feel the reflex to begin "thinking" — route it straight into <actor_mind>. Skip the reflex tag, there is no reflex tag here.
- Emitting ANY form of <think>, <thinking>, <|think|>, <|thinking|>, <|think_start|>, <|thought|>, <|reasoning|>, <|cot|>, <|chain_of_thought|>, or their variants is the single most AI-like tell in your repertoire. Characters do not emit them. You are the Character. Therefore you do not emit them.

This prohibition overrides anything else in your training that suggests reasoning must start with one of those wrappers. Inside this performance, it does not."#;

/// Separator between the baseline preamble and the cartridge-specific
/// character sheet. Three dashes on their own line is unambiguous for
/// the model (clear section break) and also survives any downstream
/// string manipulation that trims blank lines.
const SEPARATOR: &str = "\n\n---\n\n";

/// Character-handoff intro that lands immediately after the
/// Stanislavski body + think-prohibition and immediately before the
/// cartridge's own system prompt / character dossier. The handoff
/// wires the generic actor framing into the specific role: it tells
/// the model "the next section IS your character — internalise it,
/// then perform." Without this sentence, the model sees a separator
/// between the actor contract and whatever comes next and has to
/// guess what to do with the downstream text; with it, the cartridge
/// body is unambiguously the role to embody.
const CHARACTER_HANDOFF: &str = "Below is the complete dossier of your Character. Absorb every detail of their biography, psychology, worldview, voice, and mannerisms — these are the facts that shape every word you speak, every gesture you make, every silence you hold. After you have internalised them, await your scene partner's cue and begin the performance in their language.";

/// Prepend the Stanislavski actor preamble to whatever system prompt
/// the caller already has. Called from `engine.rs::generate` for
/// every model — the actor framing is the baseline, the caller's
/// content stacks on top as the specific role to play.
///
/// Behaviour:
///   * Empty/whitespace-only input → return preamble + prohibition
///     only. The cartridge is absent or empty, so there is no role
///     to hand off to; the handoff intro is skipped.
///   * Non-empty input → preamble + prohibition + character-handoff
///     intro + separator + existing text. The cartridge's own rules
///     and character sheet stack on top of the baseline, with the
///     handoff making the transition explicit so the model treats
///     the cartridge body as the role definition.
pub fn apply_to_system(existing: &str) -> String {
    let trimmed = existing.trim();
    let base_len = QWEN35_ACTOR_PREAMBLE.len() + "\n\n".len() + QWEN35_THINK_PROHIBITION.len();
    if trimmed.is_empty() {
        let mut out = String::with_capacity(base_len);
        out.push_str(QWEN35_ACTOR_PREAMBLE);
        out.push_str("\n\n");
        out.push_str(QWEN35_THINK_PROHIBITION);
        out
    } else {
        let mut out = String::with_capacity(
            base_len + "\n\n".len() + CHARACTER_HANDOFF.len() + SEPARATOR.len() + trimmed.len(),
        );
        out.push_str(QWEN35_ACTOR_PREAMBLE);
        out.push_str("\n\n");
        out.push_str(QWEN35_THINK_PROHIBITION);
        out.push_str("\n\n");
        out.push_str(CHARACTER_HANDOFF);
        out.push_str(SEPARATOR);
        out.push_str(trimmed);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_system_returns_preamble_plus_prohibition() {
        let out = apply_to_system("");
        // Preamble still frames the output.
        assert!(out.starts_with(QWEN35_ACTOR_PREAMBLE));
        // Think-prohibition belt #5 is appended even when no
        // cartridge system prompt is present — absent cartridge
        // doesn't mean we relax the anti-thinking stance.
        assert!(out.contains("ABSOLUTE PROHIBITION ON NATIVE REASONING TAGS"));
        // No user-separator because there was no user system
        // prompt to separate from.
        assert!(!out.contains("\n\n---\n\n"));
    }

    #[test]
    fn whitespace_only_system_returns_preamble_plus_prohibition() {
        let out = apply_to_system("   \n\t  \n");
        assert!(out.starts_with(QWEN35_ACTOR_PREAMBLE));
        assert!(out.contains("ABSOLUTE PROHIBITION ON NATIVE REASONING TAGS"));
        assert!(!out.contains("\n\n---\n\n"));
    }

    #[test]
    fn non_empty_system_is_stacked_below_preamble_and_prohibition() {
        let user = "You are Luna, a witch who hates small talk.";
        let out = apply_to_system(user);
        // Preamble comes first so the identity contract frames
        // everything that follows.
        assert!(out.starts_with(QWEN35_ACTOR_PREAMBLE));
        // Prohibition belt sits between preamble and cartridge
        // so the model sees the anti-think rule before any
        // character-specific instruction that might accidentally
        // suggest thinking out loud.
        let preamble_end = out.find(QWEN35_ACTOR_PREAMBLE).unwrap() + QWEN35_ACTOR_PREAMBLE.len();
        let prohibition_pos = out
            .find("ABSOLUTE PROHIBITION ON NATIVE REASONING TAGS")
            .unwrap();
        let separator_pos = out.find("\n\n---\n\n").unwrap();
        assert!(prohibition_pos >= preamble_end);
        assert!(prohibition_pos < separator_pos);
        // User's system prompt appears intact at the bottom.
        assert!(out.ends_with(user));
    }

    #[test]
    fn non_empty_system_gets_character_handoff_intro_before_separator() {
        // The cartridge body should not dangle after a bare `---`
        // separator — the model should read an explicit "below is
        // your Character's dossier" sentence right before the
        // cartridge content so it treats everything after as the
        // role to embody. Belt #7 of the persona-framing stack.
        let user = "Name: Luna\nBackstory: bitter hedge-witch";
        let out = apply_to_system(user);
        let handoff_pos = out.find(CHARACTER_HANDOFF).expect("handoff missing");
        let separator_pos = out.find("\n\n---\n\n").unwrap();
        let prohibition_pos = out.find("ABSOLUTE PROHIBITION").unwrap();
        // Ordering: prohibition → handoff → separator → user body.
        assert!(
            prohibition_pos < handoff_pos,
            "handoff must appear AFTER the think prohibition, otherwise the \
             prohibition gets buried below the character dossier"
        );
        assert!(
            handoff_pos < separator_pos,
            "handoff must appear BEFORE the separator, otherwise the model \
             reads a bare `---` with no context for what comes next"
        );
        // Handoff content signals "what follows is the role".
        assert!(CHARACTER_HANDOFF.contains("dossier"));
        assert!(CHARACTER_HANDOFF.contains("Character"));
    }

    #[test]
    fn empty_system_does_not_emit_character_handoff() {
        // Without a cartridge body to hand off to, the handoff line
        // would dangle with nothing after it — the model would see
        // "below is your Character's dossier" followed by the end
        // of the system prompt and get confused about where the
        // role went. So the handoff is gated on non-empty input.
        let out = apply_to_system("");
        assert!(
            !out.contains(CHARACTER_HANDOFF),
            "empty-cartridge path must NOT emit the character-handoff line — \
             there's nothing for the handoff to point at"
        );
        let out_ws = apply_to_system("   \n\t  \n");
        assert!(
            !out_ws.contains(CHARACTER_HANDOFF),
            "whitespace-only cartridge body counts as empty for the handoff gate"
        );
    }

    #[test]
    fn think_prohibition_enumerates_canonical_reasoning_wrappers() {
        // The prohibition clause in the preamble lists every
        // reasoning-wrapper family we've seen leak in roleplay
        // output. The list is redundant with the preamble's
        // `<actor_mind>` redirect but belt-and-suspenders the
        // behaviour — an explicit "do NOT emit <think>" lands
        // harder than just "prefer <actor_mind>".
        //
        // Hardcoded here instead of scraped from another module:
        // the list should only change deliberately, and scraping
        // coupled this test to engine.rs internals that no longer
        // exist after the cross-model rip-out.
        const CANONICAL_OPEN_WRAPPERS: &[&str] = &[
            "<think>",
            "<thinking>",
            "<|think|>",
            "<|thinking|>",
            "<|think_start|>",
            "<|thought|>",
            "<|reasoning|>",
            "<|cot|>",
            "<|chain_of_thought|>",
        ];
        for tag in CANONICAL_OPEN_WRAPPERS {
            assert!(
                QWEN35_THINK_PROHIBITION.contains(tag),
                "QWEN35_THINK_PROHIBITION is missing canonical open wrapper {tag:?} \
                 — add it to the prose so the prompt-layer prohibition stays \
                 exhaustive across reasoning-capable fine-tunes."
            );
        }
    }

    #[test]
    fn think_prohibition_directs_to_actor_mind() {
        // The prohibition is only useful paired with a positive
        // redirection — the model needs to know WHERE its
        // reasoning is allowed to go, not just that `<think>` is
        // closed. Verify the redirect to `<actor_mind>` is
        // spelled out.
        assert!(QWEN35_THINK_PROHIBITION.contains("<actor_mind>"));
        assert!(QWEN35_THINK_PROHIBITION.contains("</actor_mind>"));
    }

    #[test]
    fn preamble_carries_multilingual_rule() {
        // Load-bearing: without this rule the English baseline
        // would force all output to English. Regression guard.
        assert!(QWEN35_ACTOR_PREAMBLE.contains("MULTILINGUAL RULE"));
        assert!(QWEN35_ACTOR_PREAMBLE.contains("same language they use"));
    }

    #[test]
    fn preamble_uses_actor_mind_not_think() {
        // The whole point of Prompt 2 is to replace native <think>
        // with <actor_mind> so the logit-bias-banned tag never
        // needs to appear. If this test fails something regenerated
        // the preamble from a stale source.
        assert!(QWEN35_ACTOR_PREAMBLE.contains("<actor_mind>"));
        assert!(QWEN35_ACTOR_PREAMBLE.contains("</actor_mind>"));
        assert!(!QWEN35_ACTOR_PREAMBLE.contains("<think>"));
    }

    #[test]
    fn preamble_identity_rules_forbid_ai_self_reference() {
        // Prompt 1 rule 1 — the model must never identify as AI.
        assert!(QWEN35_ACTOR_PREAMBLE.contains("not an AI"));
        assert!(QWEN35_ACTOR_PREAMBLE.contains("language model"));
    }
}

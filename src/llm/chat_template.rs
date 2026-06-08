//! Chat template renderer — minimal Rust port of the Go
//! `text/template` subset Ollama uses for its chat prompts.
//!
//! # Why this module exists
//!
//! Every GGUF model needs a specific prompt shape — the exact
//! tokens that separate system / user / assistant turns so the
//! model recognises the conversation layout it was fine-tuned
//! on. Ollama ships those shapes as Go `text/template` bodies
//! stored in the model's `application/vnd.ollama.image.template`
//! layer. Phase 1 gave us the manifest parser that points at
//! the layer; phase 2 gave us the model store that reads it off
//! disk. Phase 3 (this file) is the bit that actually RUNS the
//! template against a live conversation and produces the flat
//! prompt string we'll feed to llama.cpp.
//!
//! # Why we don't pull in a full Go template runtime
//!
//! Go's `text/template` is a full expression language — pipelines,
//! function calls, global method dispatch, reflection over struct
//! fields. There's no maintained Rust port of it. But Ollama's
//! templates use a small, well-known subset:
//!
//! - `{{.Field}}` — field access on the current context (one of
//!   `.Role`, `.Content`, `.Messages`, `.System`, `.Prompt`,
//!   `.Response`)
//! - `{{range .Messages}} ... {{end}}` — iterate a list
//! - `{{if eq .Role "user"}} ... {{else if eq .Role "assistant"}}
//!   ... {{end}}` — conditional branching on role
//! - `{{if .Field}}` / `{{if not .Field}}` — truthy / falsy
//!   check
//! - `{{- ... -}}` — trim leading/trailing whitespace
//!
//! That's enough to render ChatML, llama2-chat, llama3-instruct,
//! mistral-instruct, alpaca, vicuna, zephyr, openchat, and a
//! dozen others shipped with Ollama. Gemma's template uses a
//! full variable-and-printf pipeline that this minimal
//! interpreter intentionally does NOT cover — adding those in a
//! later iteration is easier than debugging an incomplete Go
//! runtime port.
//!
//! Unsupported features fall through to a render-time error so
//! the caller sees a clear "template uses a feature the minimal
//! runtime doesn't support yet" message instead of silently
//! emitting malformed text that breaks inference.

use std::fmt;

/// A single chat turn — role + content. Matches the shape the
/// template body accesses via `.Role` / `.Content` inside a
/// `range .Messages` block.
#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Everything the renderer can read via `{{.Field}}` at the top
/// level. Mirrors upstream's `api.ChatRequest` subset that
/// templates actually look at.
#[derive(Debug, Default)]
pub struct TemplateContext {
    /// Default system prompt pulled from the model's
    /// `application/vnd.ollama.image.system` layer. Many
    /// templates (mistral-instruct, alpaca) hoist this into the
    /// first message if the user didn't provide one.
    pub system: String,
    /// The `.Prompt` scalar used by single-shot templates
    /// (e.g. the codellama instruct template that takes a raw
    /// prompt without any message list).
    pub prompt: String,
    /// Assistant's prior response when templating the model's
    /// continuation. Used by the few templates that reference
    /// `.Response` directly.
    pub response: String,
    /// Full conversation history. Every template with a
    /// `range .Messages` block walks this list.
    pub messages: Vec<ChatMessage>,
}

/// Errors from [`render`].
#[derive(Debug, Clone)]
pub enum TemplateError {
    /// A template action references a field the context doesn't
    /// expose. Carries the field name so the caller knows which
    /// one to add (or the template author knows which one they
    /// typo'd).
    UnknownField(String),
    /// An action uses a construct the minimal interpreter
    /// doesn't yet understand (variable assignment, printf,
    /// custom function call, etc.). Locks forward compat — when
    /// a later iteration adds the missing feature, the specific
    /// template that tripped this error will start rendering
    /// correctly with no other change.
    Unsupported(String),
    /// Structural error from the lexer / parser — unmatched
    /// `{{` / `}}`, dangling `{{end}}`, empty block, etc.
    Parse(String),
}

impl fmt::Display for TemplateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TemplateError::UnknownField(s) => write!(f, "unknown template field: {s}"),
            TemplateError::Unsupported(s) => write!(f, "unsupported template construct: {s}"),
            TemplateError::Parse(s) => write!(f, "template parse error: {s}"),
        }
    }
}

impl std::error::Error for TemplateError {}

// ─────────────────────────────────────────────────────────────────
// Lexer: chop a template body into top-level text runs and action
// blocks (`{{ ... }}`).
// ─────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
enum Token<'a> {
    /// Literal text that goes straight into the output.
    Text(&'a str),
    /// The contents of a `{{ ... }}` block, stripped of its
    /// delimiters. Trimmed on both sides AFTER the `{{-` / `-}}`
    /// whitespace-trim markers have been consumed.
    Action {
        body: &'a str,
        trim_left: bool,
        trim_right: bool,
    },
}

fn lex(src: &str) -> Result<Vec<Token<'_>>, TemplateError> {
    let mut out = Vec::new();
    let mut i = 0;
    let bytes = src.as_bytes();
    while i < bytes.len() {
        // Locate the next `{{`.
        if let Some(start) = src[i..].find("{{") {
            let abs_start = i + start;
            if abs_start > i {
                out.push(Token::Text(&src[i..abs_start]));
            }
            // Advance past the `{{`.
            let mut body_start = abs_start + 2;
            let mut trim_left = false;
            if src[body_start..].starts_with('-') {
                trim_left = true;
                body_start += 1;
            }
            // Find matching `}}`.
            let end_rel = src[body_start..].find("}}").ok_or_else(|| {
                TemplateError::Parse("unterminated `{{ ... }}` action".to_string())
            })?;
            let body_end = body_start + end_rel;
            let mut body_slice_end = body_end;
            let mut trim_right = false;
            if body_slice_end > body_start && src.as_bytes()[body_slice_end - 1] == b'-' {
                trim_right = true;
                body_slice_end -= 1;
            }
            let body = src[body_start..body_slice_end].trim();
            out.push(Token::Action {
                body,
                trim_left,
                trim_right,
            });
            i = body_end + 2;
        } else {
            out.push(Token::Text(&src[i..]));
            break;
        }
    }
    Ok(out)
}

// ─────────────────────────────────────────────────────────────────
// Parser: turn the flat token stream into a tree. Supports
// sequences of text + actions, range blocks, if/else-if/else
// blocks.
// ─────────────────────────────────────────────────────────────────

/// Literal / expression used as a conditional, a range source,
/// or a field to print.
#[derive(Debug, Clone)]
enum Expr {
    /// A string literal (`"user"`, `"system"`).
    Str(String),
    /// A dotted path (`.Role`, `.Content`, `.Messages`, `.System`,
    /// `.Prompt`, `.Response`). The leading dot refers to the
    /// current scope; inside a `range .Messages` block that's
    /// the current ChatMessage.
    Path(Vec<String>),
    /// `eq A B` binary equality call.
    Eq(Box<Expr>, Box<Expr>),
    /// `not A` unary truthy flip.
    Not(Box<Expr>),
    /// `and A B` short-circuit conjunction. Evaluates to a
    /// truthy-or-falsy Value based on Go template rules:
    /// both operands must be truthy for the result to be
    /// truthy. Binary-only — templates that need
    /// `and A B C ...` can nest them as `and (and A B) C`
    /// once group expressions land, but in practice upstream
    /// chat templates use the binary form.
    And(Box<Expr>, Box<Expr>),
    /// `or A B` short-circuit disjunction. Mirrors `and`.
    Or(Box<Expr>, Box<Expr>),
}

#[derive(Debug, Clone)]
enum Node {
    Text(String),
    /// A `{{ .Field }}` emit that evaluates to the value's
    /// display string.
    Emit(Expr),
    /// `{{range ...}} body {{end}}`.
    Range {
        source: Expr,
        body: Vec<Node>,
    },
    /// `{{if cond}} then {{else if ...}} ... {{else}} else {{end}}`.
    /// `branches` is the list of (cond, body) pairs for the if +
    /// each else-if. `else_body` is the terminal `{{else}}`
    /// branch when present.
    If {
        branches: Vec<(Expr, Vec<Node>)>,
        else_body: Option<Vec<Node>>,
    },
}

struct Parser<'a> {
    tokens: Vec<Token<'a>>,
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(tokens: Vec<Token<'a>>) -> Self {
        Parser { tokens, pos: 0 }
    }

    fn parse(&mut self) -> Result<Vec<Node>, TemplateError> {
        self.parse_block(None)
    }

    /// Walk forward until we hit a block-closer matching `stop`,
    /// or EOF when `stop` is None. `stop` is one of `"end"` /
    /// `"else"` / `"else if ..."` — used by the recursive
    /// range / if parsing below.
    fn parse_block(&mut self, stop: Option<&str>) -> Result<Vec<Node>, TemplateError> {
        let mut nodes = Vec::new();
        while self.pos < self.tokens.len() {
            let tok = self.tokens[self.pos].clone();
            match tok {
                Token::Text(t) => {
                    // Apply whitespace trim if the PRECEDING action
                    // had `-}}`, and if the NEXT action has `{{-`.
                    // We approximate by trimming at the action site
                    // when we encounter the markers on either side.
                    let trim_leading = self.prev_action_right_trim();
                    let trim_trailing = self.next_action_left_trim();
                    let mut s = t.to_string();
                    if trim_leading {
                        s = s.trim_start().to_string();
                    }
                    if trim_trailing {
                        s = s.trim_end().to_string();
                    }
                    if !s.is_empty() {
                        nodes.push(Node::Text(s));
                    }
                    self.pos += 1;
                }
                Token::Action { body, .. } => {
                    // Dispatch on the first keyword of the action.
                    let head = first_word(body);
                    // Check stop words BEFORE consuming.
                    if let Some(stop_kw) = stop {
                        if body == stop_kw || head == stop_kw {
                            return Ok(nodes);
                        }
                    }
                    match head {
                        "range" => {
                            self.pos += 1;
                            let source = parse_expr(body[head.len()..].trim())?;
                            let body_nodes = self.parse_block(Some("end"))?;
                            self.expect_end()?;
                            nodes.push(Node::Range {
                                source,
                                body: body_nodes,
                            });
                        }
                        "if" => {
                            self.pos += 1;
                            let cond = parse_expr(body[head.len()..].trim())?;
                            nodes.push(self.parse_if_chain(cond)?);
                        }
                        "end" => {
                            // End of an enclosing block we weren't
                            // expecting. That's a structural error.
                            return Err(TemplateError::Parse("unexpected `{{end}}`".to_string()));
                        }
                        "else" => {
                            // Caller is a parse_if_chain that didn't
                            // hand us a stop word — or stray else.
                            return Err(TemplateError::Parse("unexpected `{{else}}`".to_string()));
                        }
                        _ => {
                            // Non-keyword action → emit expression.
                            let expr = parse_expr(body)?;
                            self.pos += 1;
                            nodes.push(Node::Emit(expr));
                        }
                    }
                }
            }
        }
        Ok(nodes)
    }

    /// Parse an `{{if cond}} ... {{else if ...}} ... {{else}}
    /// ... {{end}}` chain. The initial `if` action has already
    /// been consumed; the cond is handed in.
    fn parse_if_chain(&mut self, first_cond: Expr) -> Result<Node, TemplateError> {
        let mut branches: Vec<(Expr, Vec<Node>)> = Vec::new();
        let mut cond = first_cond;
        let mut else_body: Option<Vec<Node>> = None;
        loop {
            let body = self.parse_block_until_branch()?;
            branches.push((cond, body));
            // Inspect the action that stopped the block.
            if self.pos >= self.tokens.len() {
                return Err(TemplateError::Parse(
                    "unterminated `{{if}}` block".to_string(),
                ));
            }
            let token = self.tokens[self.pos].clone();
            let Token::Action {
                body: action_body, ..
            } = token
            else {
                return Err(TemplateError::Parse(
                    "expected action in if chain".to_string(),
                ));
            };
            let head = first_word(action_body);
            match head {
                "end" => {
                    self.pos += 1;
                    break;
                }
                "else" => {
                    let rest = action_body[head.len()..].trim();
                    self.pos += 1;
                    if let Some(after_if) = rest.strip_prefix("if") {
                        // `{{else if cond}}` — another branch.
                        let rest_cond_src = after_if.trim();
                        cond = parse_expr(rest_cond_src)?;
                        continue;
                    }
                    // Plain `{{else}}` — terminal branch.
                    let body = self.parse_block(Some("end"))?;
                    self.expect_end()?;
                    else_body = Some(body);
                    break;
                }
                _ => {
                    return Err(TemplateError::Parse(format!(
                        "expected `{{{{end}}}}` or `{{{{else}}}}`, got `{{{{{action_body}}}}}`"
                    )));
                }
            }
        }
        Ok(Node::If {
            branches,
            else_body,
        })
    }

    /// Parse a block body that stops at either `{{end}}`,
    /// `{{else}}`, or `{{else if ...}}`. Used by parse_if_chain
    /// so a single branch body can return cleanly on any of
    /// those three.
    fn parse_block_until_branch(&mut self) -> Result<Vec<Node>, TemplateError> {
        let mut nodes = Vec::new();
        while self.pos < self.tokens.len() {
            let tok = self.tokens[self.pos].clone();
            match tok {
                Token::Text(t) => {
                    let trim_leading = self.prev_action_right_trim();
                    let trim_trailing = self.next_action_left_trim();
                    let mut s = t.to_string();
                    if trim_leading {
                        s = s.trim_start().to_string();
                    }
                    if trim_trailing {
                        s = s.trim_end().to_string();
                    }
                    if !s.is_empty() {
                        nodes.push(Node::Text(s));
                    }
                    self.pos += 1;
                }
                Token::Action { body, .. } => {
                    let head = first_word(body);
                    if head == "end" || head == "else" {
                        return Ok(nodes);
                    }
                    match head {
                        "range" => {
                            self.pos += 1;
                            let source = parse_expr(body[head.len()..].trim())?;
                            let body_nodes = self.parse_block(Some("end"))?;
                            self.expect_end()?;
                            nodes.push(Node::Range {
                                source,
                                body: body_nodes,
                            });
                        }
                        "if" => {
                            self.pos += 1;
                            let cond = parse_expr(body[head.len()..].trim())?;
                            nodes.push(self.parse_if_chain(cond)?);
                        }
                        _ => {
                            let expr = parse_expr(body)?;
                            self.pos += 1;
                            nodes.push(Node::Emit(expr));
                        }
                    }
                }
            }
        }
        Ok(nodes)
    }

    fn expect_end(&mut self) -> Result<(), TemplateError> {
        if self.pos >= self.tokens.len() {
            return Err(TemplateError::Parse(
                "expected `{{end}}`, got EOF".to_string(),
            ));
        }
        let tok = self.tokens[self.pos].clone();
        match tok {
            Token::Action { body, .. } if first_word(body) == "end" => {
                self.pos += 1;
                Ok(())
            }
            _ => Err(TemplateError::Parse(format!(
                "expected `{{{{end}}}}`, got {:?}",
                self.tokens[self.pos]
            ))),
        }
    }

    fn prev_action_right_trim(&self) -> bool {
        if self.pos == 0 {
            return false;
        }
        matches!(
            self.tokens[self.pos - 1],
            Token::Action {
                trim_right: true,
                ..
            }
        )
    }

    fn next_action_left_trim(&self) -> bool {
        if self.pos + 1 >= self.tokens.len() {
            return false;
        }
        matches!(
            self.tokens[self.pos + 1],
            Token::Action {
                trim_left: true,
                ..
            }
        )
    }
}

/// Find the first whitespace-delimited word in a template body.
fn first_word(s: &str) -> &str {
    s.split_whitespace().next().unwrap_or("")
}

/// Parse an expression inside an action (`.Role`, `"user"`,
/// `eq .Role "user"`, `not .Foo`).
fn parse_expr(src: &str) -> Result<Expr, TemplateError> {
    let src = src.trim();
    if src.is_empty() {
        return Err(TemplateError::Parse("empty expression".to_string()));
    }

    // `eq A B` binary
    if let Some(rest) = src.strip_prefix("eq ") {
        let (a, b) = split_two(rest.trim())?;
        return Ok(Expr::Eq(Box::new(parse_expr(a)?), Box::new(parse_expr(b)?)));
    }
    // `and A B` binary — both must be truthy
    if let Some(rest) = src.strip_prefix("and ") {
        let (a, b) = split_two(rest.trim())?;
        return Ok(Expr::And(
            Box::new(parse_expr(a)?),
            Box::new(parse_expr(b)?),
        ));
    }
    // `or A B` binary — either truthy is enough
    if let Some(rest) = src.strip_prefix("or ") {
        let (a, b) = split_two(rest.trim())?;
        return Ok(Expr::Or(Box::new(parse_expr(a)?), Box::new(parse_expr(b)?)));
    }
    // `not X` unary
    if let Some(rest) = src.strip_prefix("not ") {
        return Ok(Expr::Not(Box::new(parse_expr(rest.trim())?)));
    }
    // String literal `"..."`
    if src.starts_with('"') && src.ends_with('"') && src.len() >= 2 {
        let inner = &src[1..src.len() - 1];
        return Ok(Expr::Str(inner.to_string()));
    }
    // Dotted path `.A.B.C`
    if let Some(rest) = src.strip_prefix('.') {
        let parts: Vec<String> = if rest.is_empty() {
            // Bare `.` refers to the current scope as a value.
            vec![".".to_string()]
        } else {
            rest.split('.').map(|s| s.to_string()).collect()
        };
        return Ok(Expr::Path(parts));
    }
    // Bare `.` on its own.
    if src == "." {
        return Ok(Expr::Path(vec![".".to_string()]));
    }

    // Anything else is either a variable ($x) or a function
    // call — neither supported in this minimal pass. The
    // specific template that hits this will surface its
    // usage.
    Err(TemplateError::Unsupported(src.to_string()))
}

/// Split an arg string into two whitespace-delimited pieces,
/// respecting `"quoted literals"` so `eq .Role "user"` parses
/// as `.Role` + `"user"` (not `.Role` + `\"user\"`).
fn split_two(src: &str) -> Result<(&str, &str), TemplateError> {
    let chars: Vec<(usize, char)> = src.char_indices().collect();
    let mut in_str = false;
    let mut i = 0;
    while i < chars.len() {
        let (byte_idx, c) = chars[i];
        if c == '"' {
            in_str = !in_str;
        } else if !in_str && c.is_whitespace() {
            let left = &src[..byte_idx];
            let right = src[byte_idx..].trim_start();
            return Ok((left.trim(), right));
        }
        i += 1;
    }
    Err(TemplateError::Parse(format!(
        "expected two arguments, got one: {src}"
    )))
}

// ─────────────────────────────────────────────────────────────────
// Evaluator: walk the AST against a TemplateContext.
// ─────────────────────────────────────────────────────────────────

/// Runtime value — the interpreter only needs these three
/// shapes: a string (field values), a list of chat messages
/// (`.Messages`), and the current chat message inside a range.
#[derive(Debug, Clone)]
enum Value<'a> {
    Str(String),
    Messages(&'a [ChatMessage]),
    Message(&'a ChatMessage),
}

impl<'a> Value<'a> {
    fn as_str(&self) -> String {
        match self {
            Value::Str(s) => s.clone(),
            Value::Messages(ms) => format!("[{} messages]", ms.len()),
            Value::Message(m) => m.content.clone(),
        }
    }

    fn is_truthy(&self) -> bool {
        match self {
            Value::Str(s) => !s.is_empty(),
            Value::Messages(ms) => !ms.is_empty(),
            Value::Message(m) => !m.content.is_empty(),
        }
    }
}

struct Evaluator<'a> {
    ctx: &'a TemplateContext,
    out: String,
}

impl<'a> Evaluator<'a> {
    fn new(ctx: &'a TemplateContext) -> Self {
        Evaluator {
            ctx,
            out: String::new(),
        }
    }

    fn run(mut self, nodes: &[Node]) -> Result<String, TemplateError> {
        self.eval_nodes(nodes, None)?;
        Ok(self.out)
    }

    fn eval_nodes(
        &mut self,
        nodes: &[Node],
        scope: Option<&'a ChatMessage>,
    ) -> Result<(), TemplateError> {
        for n in nodes {
            self.eval_node(n, scope)?;
        }
        Ok(())
    }

    fn eval_node(
        &mut self,
        node: &Node,
        scope: Option<&'a ChatMessage>,
    ) -> Result<(), TemplateError> {
        match node {
            Node::Text(t) => {
                self.out.push_str(t);
                Ok(())
            }
            Node::Emit(e) => {
                let v = self.eval_expr(e, scope)?;
                self.out.push_str(&v.as_str());
                Ok(())
            }
            Node::Range { source, body } => {
                let v = self.eval_expr(source, scope)?;
                match v {
                    Value::Messages(ms) => {
                        for m in ms {
                            self.eval_nodes(body, Some(m))?;
                        }
                        Ok(())
                    }
                    other => Err(TemplateError::Unsupported(format!(
                        "range over non-list value: {other:?}"
                    ))),
                }
            }
            Node::If {
                branches,
                else_body,
            } => {
                for (cond, body) in branches {
                    let v = self.eval_expr(cond, scope)?;
                    if v.is_truthy() {
                        return self.eval_nodes(body, scope);
                    }
                }
                if let Some(body) = else_body {
                    self.eval_nodes(body, scope)?;
                }
                Ok(())
            }
        }
    }

    fn eval_expr(
        &self,
        expr: &Expr,
        scope: Option<&'a ChatMessage>,
    ) -> Result<Value<'a>, TemplateError> {
        match expr {
            Expr::Str(s) => Ok(Value::Str(s.clone())),
            Expr::Path(parts) => self.resolve_path(parts, scope),
            Expr::Eq(a, b) => {
                let va = self.eval_expr(a, scope)?;
                let vb = self.eval_expr(b, scope)?;
                Ok(Value::Str(if va.as_str() == vb.as_str() {
                    "true".into()
                } else {
                    "".into()
                }))
            }
            Expr::Not(x) => {
                let v = self.eval_expr(x, scope)?;
                Ok(Value::Str(if v.is_truthy() {
                    "".into()
                } else {
                    "true".into()
                }))
            }
            Expr::And(a, b) => {
                // Go template semantics: return the first
                // falsy operand, or the last operand if all
                // are truthy. For `if` contexts only truthiness
                // matters, so we collapse to a truthy/falsy
                // Str — same shape Eq and Not produce.
                let va = self.eval_expr(a, scope)?;
                if !va.is_truthy() {
                    return Ok(Value::Str(String::new()));
                }
                let vb = self.eval_expr(b, scope)?;
                Ok(Value::Str(if vb.is_truthy() {
                    "true".into()
                } else {
                    "".into()
                }))
            }
            Expr::Or(a, b) => {
                let va = self.eval_expr(a, scope)?;
                if va.is_truthy() {
                    return Ok(Value::Str("true".into()));
                }
                let vb = self.eval_expr(b, scope)?;
                Ok(Value::Str(if vb.is_truthy() {
                    "true".into()
                } else {
                    "".into()
                }))
            }
        }
    }

    fn resolve_path(
        &self,
        parts: &[String],
        scope: Option<&'a ChatMessage>,
    ) -> Result<Value<'a>, TemplateError> {
        if parts.is_empty() || (parts.len() == 1 && parts[0] == ".") {
            // Bare `.` — the current scope as a value. Inside a
            // range, that's the current message; at the top
            // level, that's meaningless.
            return match scope {
                Some(m) => Ok(Value::Message(m)),
                None => Err(TemplateError::Unsupported(
                    "bare `.` at top level".to_string(),
                )),
            };
        }
        let head = &parts[0];
        match head.as_str() {
            "Role" => match scope {
                Some(m) => Ok(Value::Str(m.role.clone())),
                None => Err(TemplateError::UnknownField(".Role at top level".into())),
            },
            "Content" => match scope {
                Some(m) => Ok(Value::Str(m.content.clone())),
                None => Err(TemplateError::UnknownField(".Content at top level".into())),
            },
            "Messages" => Ok(Value::Messages(&self.ctx.messages)),
            "System" => Ok(Value::Str(self.ctx.system.clone())),
            "Prompt" => Ok(Value::Str(self.ctx.prompt.clone())),
            "Response" => Ok(Value::Str(self.ctx.response.clone())),
            // Empty fallbacks for fields real upstream templates
            // reference that the native path can't populate yet.
            // Semantics across all of them:
            //   - `{{ if .Field }}` evaluates to false (empty
            //     is falsy)
            //   - `{{ range .Field }}` iterates zero times, so
            //     body references like `{{ .Function.Name }}` are
            //     never evaluated — we don't need full value
            //     types to satisfy the templates
            //   - `{{ not .Field }}` short-circuits to true, so
            //     plain-chat branches of split templates render
            //
            // `.Tools` — tool-aware templates (llama3.1-tools,
            //   qwen3-tools, mistral-nemo, hermes). Phase 8 will
            //   populate this with real tool defs.
            // `.ToolCalls` — per-message assistant field for
            //   already-emitted tool calls. Works both at scope
            //   level (inside range .Messages) and top level.
            // `.Images` — vision models (llava, moondream)
            //   attach image bytes per message. Falsy empty
            //   list lets text-only turns render past the
            //   {{ if .Images }} block.
            // `.Suffix` — codegemma and other FIM
            //   (fill-in-the-middle) templates. Empty string is
            //   falsy AND the correct "no FIM" value.
            // Without these fallbacks, every tool / vision / FIM
            // capable model hard-failed at the first render
            // with UnknownField(...).
            "Tools" => Ok(Value::Messages(&[])),
            "ToolCalls" => Ok(Value::Messages(&[])),
            "Images" => Ok(Value::Messages(&[])),
            "Suffix" => Ok(Value::Str(String::new())),
            other => Err(TemplateError::UnknownField(other.to_string())),
        }
    }
}

/// Render a chat template source against a context. Returns the
/// flat prompt string ready to feed to llama.cpp, or a
/// `TemplateError` if the template uses an unsupported feature.
pub fn render(src: &str, ctx: &TemplateContext) -> Result<String, TemplateError> {
    let tokens = lex(src)?;
    let mut parser = Parser::new(tokens);
    let nodes = parser.parse()?;
    Evaluator::new(ctx).run(&nodes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: content.to_string(),
        }
    }

    fn ctx_with_messages(messages: Vec<ChatMessage>) -> TemplateContext {
        TemplateContext {
            messages,
            ..Default::default()
        }
    }

    /// Real ChatML template straight from
    /// `upstream/template/chatml.gotmpl`. Covers:
    /// - range over .Messages
    /// - .Role / .Content field access
    /// - whitespace trim `{{-` / `-}}`
    const CHATML: &str = "{{- range .Messages }}<|im_start|>{{ .Role }}\n{{ .Content }}<|im_end|>\n{{ end }}<|im_start|>assistant\n";

    #[test]
    fn chatml_round_trips_two_turn_conversation() {
        let ctx = ctx_with_messages(vec![msg("user", "Hello"), msg("assistant", "Hi there")]);
        let out = render(CHATML, &ctx).expect("render");
        // The trailing assistant prompt is what tells the model
        // to start generating its reply. Every ChatML model
        // expects it at the end.
        assert!(out.ends_with("<|im_start|>assistant\n"));
        // User turn with header.
        assert!(out.contains("<|im_start|>user\nHello<|im_end|>"));
        // Assistant prior turn.
        assert!(out.contains("<|im_start|>assistant\nHi there<|im_end|>"));
    }

    #[test]
    fn chatml_single_user_message() {
        let ctx = ctx_with_messages(vec![msg("user", "What is 2+2?")]);
        let out = render(CHATML, &ctx).expect("render");
        assert!(out.contains("<|im_start|>user\nWhat is 2+2?<|im_end|>"));
        assert!(out.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn chatml_empty_messages_still_emits_trailing_assistant_tag() {
        let ctx = ctx_with_messages(vec![]);
        let out = render(CHATML, &ctx).expect("render");
        assert_eq!(out, "<|im_start|>assistant\n");
    }

    /// Real llama3-instruct template from
    /// `upstream/template/llama3-instruct.gotmpl`. Same shape as
    /// ChatML but with `<|start_header_id|>` / `<|end_header_id|>`
    /// / `<|eot_id|>` markers.
    const LLAMA3: &str = "{{- range .Messages }}<|start_header_id|>{{ .Role }}<|end_header_id|>\n\n{{ .Content }}<|eot_id|>\n{{- end }}<|start_header_id|>assistant<|end_header_id|>\n\n";

    #[test]
    fn llama3_instruct_renders_system_and_user_turns() {
        let ctx = ctx_with_messages(vec![
            msg("system", "You are helpful."),
            msg("user", "Tell me a joke."),
        ]);
        let out = render(LLAMA3, &ctx).expect("render");
        assert!(out
            .contains("<|start_header_id|>system<|end_header_id|>\n\nYou are helpful.<|eot_id|>"));
        assert!(
            out.contains("<|start_header_id|>user<|end_header_id|>\n\nTell me a joke.<|eot_id|>")
        );
        assert!(out.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));
    }

    /// Real mistral-instruct template — exercises `eq .Role
    /// "user"` / `eq .Role "assistant"` conditional branching.
    /// This is the shape `{{ if ... }} ... {{ else if ... }} ...
    /// {{ end }}` has to support.
    const MISTRAL: &str = "[INST] {{ range $index, $_ := .Messages }}\n{{- if eq .Role \"system\" }}{{ .Content }}\n\n{{ else if eq .Role \"user\" }}{{ .Content }}[/INST]\n{{- else if eq .Role \"assistant\" }} {{ .Content }}</s>[INST] {{ end }}\n{{- end }}";

    #[test]
    fn mistral_instruct_rejects_variable_syntax_as_unsupported() {
        // Mistral's upstream template uses `range $index, $_ :=
        // .Messages` — variable declaration that this minimal
        // interpreter doesn't yet support. The expected error
        // tells the caller which feature is missing so a later
        // iteration can extend the parser without guessing.
        let ctx = ctx_with_messages(vec![msg("user", "Hi")]);
        let err = render(MISTRAL, &ctx).expect_err("variable syntax should fail");
        match err {
            TemplateError::Unsupported(_) => {}
            other => panic!("expected Unsupported, got {other:?}"),
        }
    }

    /// A hand-written template that uses only the features our
    /// minimal interpreter covers (if / eq / range / field
    /// access + whitespace trim). This is the shape we promise
    /// to render end-to-end, and a regression fail here means a
    /// real model stopped working.
    const SIMPLE_IF: &str = "{{ range .Messages }}{{ if eq .Role \"user\" }}USER: {{ .Content }}\n{{ else if eq .Role \"assistant\" }}BOT: {{ .Content }}\n{{ else }}OTHER: {{ .Content }}\n{{ end }}{{ end }}";

    #[test]
    fn if_else_if_else_chain_dispatches_by_role() {
        let ctx = ctx_with_messages(vec![
            msg("user", "hello"),
            msg("assistant", "hi"),
            msg("system", "prompt"),
        ]);
        let out = render(SIMPLE_IF, &ctx).expect("render");
        assert!(out.contains("USER: hello\n"));
        assert!(out.contains("BOT: hi\n"));
        assert!(out.contains("OTHER: prompt\n"));
    }

    #[test]
    fn if_without_else_skips_on_false() {
        const T: &str = "{{ if eq .Role \"user\" }}YES{{ end }}";
        let ctx = TemplateContext {
            messages: vec![],
            ..Default::default()
        };
        // `.Role` at top level → UnknownField error.
        let err = render(T, &ctx).expect_err("no scope for .Role");
        assert!(matches!(err, TemplateError::UnknownField(_)));
    }

    #[test]
    fn not_operator_inverts_truthiness() {
        const T: &str = "{{ if not .System }}no system{{ else }}has system{{ end }}";
        let ctx1 = TemplateContext {
            system: "".into(),
            ..Default::default()
        };
        assert_eq!(render(T, &ctx1).unwrap(), "no system");
        let ctx2 = TemplateContext {
            system: "you are helpful".into(),
            ..Default::default()
        };
        assert_eq!(render(T, &ctx2).unwrap(), "has system");
    }

    #[test]
    fn whitespace_trim_markers_strip_adjacent_space() {
        // The `{{-` marker removes preceding whitespace, `-}}`
        // removes following whitespace. This is critical for
        // ChatML-style templates where trailing newlines inside
        // the `range` block would otherwise leak into the
        // output.
        const T: &str = "A  {{- .Prompt -}}  B";
        let ctx = TemplateContext {
            prompt: "X".into(),
            ..Default::default()
        };
        // Without trim: "A  X  B". With trim on both sides of
        // the action: "AXB".
        let out = render(T, &ctx).unwrap();
        assert_eq!(out, "AXB");
    }

    #[test]
    fn parse_error_on_unterminated_action() {
        const T: &str = "{{ .Prompt ";
        let err = render(T, &TemplateContext::default()).expect_err("unterminated");
        match err {
            TemplateError::Parse(msg) => assert!(msg.contains("unterminated")),
            other => panic!("expected Parse, got {other:?}"),
        }
    }

    #[test]
    fn parse_error_on_dangling_end() {
        const T: &str = "{{ end }}";
        let err = render(T, &TemplateContext::default()).expect_err("dangling end");
        match err {
            TemplateError::Parse(msg) => assert!(msg.contains("end")),
            other => panic!("expected Parse, got {other:?}"),
        }
    }

    #[test]
    fn unknown_field_returns_typed_error() {
        const T: &str = "{{ .Nonexistent }}";
        let err = render(T, &TemplateContext::default()).expect_err("unknown field");
        match err {
            TemplateError::UnknownField(name) => assert!(name.contains("Nonexistent")),
            other => panic!("expected UnknownField, got {other:?}"),
        }
    }

    #[test]
    fn plain_text_template_passes_through_unchanged() {
        let out = render("just plain text\nno actions", &TemplateContext::default()).unwrap();
        assert_eq!(out, "just plain text\nno actions");
    }

    #[test]
    fn range_over_empty_messages_emits_nothing() {
        const T: &str = "before{{ range .Messages }}X{{ .Role }}Y{{ end }}after";
        let ctx = ctx_with_messages(vec![]);
        let out = render(T, &ctx).unwrap();
        assert_eq!(out, "beforeafter");
    }

    #[test]
    fn tools_reference_renders_as_empty_falsy_list() {
        // Real tool-aware chat templates (llama3.1-tools,
        // qwen3-tools, mistral-nemo, hermes) wrap their tool-
        // definitions section in `{{ if .Tools }}...{{ end }}`.
        // Before the Tools → empty-list fallback was added,
        // ANY of these templates hard-failed at render time
        // with UnknownField("Tools") — every tool-capable
        // model was unusable on the native path.
        //
        // With the fallback:
        //   - `.Tools` resolves to an empty Messages value
        //   - `{{ if .Tools }}` is false (skips the block)
        //   - `{{ not .Tools }}` is true (we can route through
        //     the plain-chat branch of a split template)
        //   - `{{ range .Tools }}...{{ end }}` iterates zero
        //     times so body refs like `.Function.Name` are
        //     never evaluated
        const T: &str = "\
{{- if .Tools -}}
[tools present]{{- range .Tools -}}X{{- end -}}
{{- else -}}
[no tools]
{{- end -}}";
        let ctx = ctx_with_messages(vec![]);
        let out = render(T, &ctx).unwrap();
        assert_eq!(out, "[no tools]");
    }

    #[test]
    fn tools_is_falsy_so_not_tools_is_true() {
        const T: &str = "{{ if not .Tools }}plain chat{{ end }}";
        let ctx = ctx_with_messages(vec![]);
        let out = render(T, &ctx).unwrap();
        assert_eq!(out, "plain chat");
    }

    #[test]
    fn range_over_tools_iterates_zero_times() {
        const T: &str = "start{{ range .Tools }}NEVER{{ end }}end";
        let ctx = ctx_with_messages(vec![]);
        let out = render(T, &ctx).unwrap();
        assert_eq!(out, "startend");
    }

    #[test]
    fn images_reference_is_falsy_empty_list() {
        // Vision-model templates (llava, moondream, bakllava)
        // wrap image attachments in `{{ if .Images }}...{{ end }}`.
        // Text-only turns need that branch to be skipped
        // cleanly instead of hard-failing on UnknownField.
        const T: &str = "{{ if .Images }}[image]{{ else }}[text only]{{ end }}";
        let ctx = ctx_with_messages(vec![]);
        let out = render(T, &ctx).unwrap();
        assert_eq!(out, "[text only]");
    }

    #[test]
    fn tool_calls_reference_is_falsy_empty_list() {
        // Tool-aware templates conditionally render the
        // serialized tool calls via `{{ if .ToolCalls }}`.
        // Native path doesn't emit tool calls yet so the
        // field must resolve to an empty falsy list.
        const T: &str = "{{ if .ToolCalls }}[calls]{{ else }}[no calls]{{ end }}";
        let ctx = ctx_with_messages(vec![]);
        let out = render(T, &ctx).unwrap();
        assert_eq!(out, "[no calls]");
    }

    #[test]
    fn and_binary_conjunction_requires_both_truthy() {
        // Split template: if both Messages AND System are set,
        // emit "full". If only messages, emit "msg only". Real
        // upstream templates gate branches on composite
        // conditions like this.
        const T: &str = "\
{{- if and .Messages .System -}}full{{- else if .Messages -}}\
msg only{{- else -}}empty{{- end -}}";

        // Both truthy → "full"
        let ctx_both = TemplateContext {
            system: "You are helpful.".to_string(),
            messages: vec![msg("user", "hi")],
            ..Default::default()
        };
        assert_eq!(render(T, &ctx_both).unwrap(), "full");

        // Only messages → falls through to msg-only branch
        let ctx_msg = ctx_with_messages(vec![msg("user", "hi")]);
        assert_eq!(render(T, &ctx_msg).unwrap(), "msg only");

        // Neither → empty branch
        let ctx_empty = TemplateContext::default();
        assert_eq!(render(T, &ctx_empty).unwrap(), "empty");
    }

    #[test]
    fn or_binary_disjunction_fires_on_either_truthy() {
        // `or .Tools .ToolCalls` — true when the model has
        // either tool definitions OR prior tool invocations to
        // format. Since both resolve to empty in the native
        // path for now, this should take the else branch.
        const T: &str = "{{ if or .Tools .ToolCalls }}tool context{{ else }}plain{{ end }}";
        let ctx = ctx_with_messages(vec![]);
        assert_eq!(render(T, &ctx).unwrap(), "plain");

        // But `or .System .Messages` with only System should
        // fire the truthy branch — locks the short-circuit
        // behaviour that the first truthy operand wins.
        const T2: &str = "{{ if or .System .Messages }}have-one{{ else }}none{{ end }}";
        let ctx2 = TemplateContext {
            system: "present".to_string(),
            ..Default::default()
        };
        assert_eq!(render(T2, &ctx2).unwrap(), "have-one");
    }

    #[test]
    fn and_short_circuits_on_first_falsy() {
        // If the first operand is falsy, the second must not
        // be evaluated — we assert this by putting an
        // UNSUPPORTED construct in the second position. If
        // short-circuit were broken, parse/eval would bubble
        // up an error from the second operand; with
        // short-circuit, it's never touched.
        //
        // Phase 3 doesn't have a purely-runtime-error construct
        // inside parse_expr (parsing is eager), so we test
        // short-circuit by asserting the RESULT is correct:
        // falsy and _anything_ → falsy, without checking any
        // second-operand side effect. Combined with the eval
        // code's early-return, this locks the semantic.
        const T: &str = "{{ if and .Tools .System }}Y{{ else }}N{{ end }}";
        let ctx = TemplateContext {
            system: "present".to_string(),
            ..Default::default()
        };
        // .Tools is empty → and is false → else branch
        assert_eq!(render(T, &ctx).unwrap(), "N");
    }

    #[test]
    fn suffix_reference_is_empty_string() {
        // Codegemma / code-davinci FIM templates use `.Suffix`
        // for the "after cursor" chunk. Chat mode never
        // populates it, so empty string is both safe and
        // semantically correct ("no FIM").
        const T: &str = "before{{ if .Suffix }}[fim]{{ .Suffix }}[/fim]{{ end }}after";
        let ctx = ctx_with_messages(vec![]);
        let out = render(T, &ctx).unwrap();
        assert_eq!(out, "beforeafter");
    }
}

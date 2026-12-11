//! The Qwen4 server's API logic (issue #103), pure: no I/O and no model, only `crate::json` and std. `src/qwen4_serve.rs`
//! is the wiring (HTTP, the engine, the tokenizer).
//!
//! The reference for every prompt rule is the model's own chat template, `docs/qwen4-chat-template.jinja` (the GGUF's
//! `tokenizer.chat_template`), and the goldens in `tests/fixtures/qwen4_api/golden.json` were rendered with it by
//! `tools/qwen4-api/gen_golden.py`. `render_template` must reproduce every golden prompt byte for byte.
//!
//! Layout:
//! 1. values: Python's `str()` for the template's error messages, and Jinja's `tojson`.
//! 2. the template: `resolve_effort`, `resolve_preserve_thinking`, `render_template` (+ normalisation of what clients
//!    send), byte for byte against the template. 2b: the thinking controls both request formats share (issue #106).
//! 3. the output side: `Scanner` turns the decoded pieces of a generation into reasoning, content, finished tool calls
//!    and a stop; `parse_tool_call` reads the template's XML form with a JSON fallback.
//! 4. the OpenAI chat format: request -> one message list, and the message/stream builders.
//! 5. the Anthropic Messages API: request -> the same message list, and the response/stream event builders.

use crate::json::{self, Val};
use std::collections::{HashMap, VecDeque};

// =====================================================================================================================
// 1. Values: Python's `str()` for error messages, Jinja's `tojson`
// =====================================================================================================================

/// The efforts the template accepts (docs/qwen4-chat-template.jinja:99).
pub const EFFORTS: [&str; 4] = ["xhigh", "high", "low", "off"];

/// The template's reasoning tags: `<think>` and `</think>`. Written with escapes so the source cannot be mistaken for
/// markup.
const THINK_OPEN: &str = "\u{3c}think\u{3e}";
const THINK_CLOSE: &str = "\u{3c}/think\u{3e}";

/// The fallback the `signature` field of a thinking block carries (decision 7): this server cannot sign.
pub const THINKING_SIGNATURE: &str = "strata8gb";

/// The effort of a request that names none (issue #106, decision 7): `QWEN4_EFFORT_DEFAULT` when it is one of
/// `EFFORTS`, else `high` (the model card's default; the pre-#106 fallback was `off`).
pub fn effort_default_from(env: Option<&str>) -> &'static str {
    match env {
        Some("xhigh") => "xhigh",
        Some("high") => "high",
        Some("low") => "low",
        Some("off") => "off",
        _ => "high",
    }
}

/// Python's `str()` of a value, for the template's own messages (`~ value` in Jinja: "Unexpected message role robot.").
fn py_str(v: &Val) -> String {
    match v {
        Val::Null => "None".to_string(),
        Val::Bool(true) => "True".to_string(),
        Val::Bool(false) => "False".to_string(),
        Val::Num(n) => py_float(*n),
        Val::Str(s) => s.clone(),
        Val::Arr(items) => {
            let mut out = String::from("[");
            for (i, it) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&py_repr(it));
            }
            out.push(']');
            out
        }
        Val::Obj(fields) => {
            let mut out = String::from("{");
            for (i, (k, val)) in fields.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&py_repr(&Val::Str(k.clone())));
                out.push_str(": ");
                out.push_str(&py_repr(val));
            }
            out.push('}');
            out
        }
    }
}

fn py_repr(v: &Val) -> String {
    match v {
        Val::Str(s) => {
            let mut out = String::from("'");
            for ch in s.chars() {
                match ch {
                    '\\' => out.push_str("\\\\"),
                    '\'' => out.push_str("\\'"),
                    '\n' => out.push_str("\\n"),
                    c => out.push(c),
                }
            }
            out.push('\'');
            out
        }
        _ => py_str(v),
    }
}

/// A number the way Python prints it: integral values without a fraction (a JSON `3` stays `3`, not `3.0`), the rest
/// as the shortest round-trip form, with Python's exponent spelling for the very large and the very small.
fn py_float(n: f64) -> String {
    if !n.is_finite() {
        return "null".to_string();
    }
    if n == n.trunc() && n.abs() < 1e16 {
        return format!("{}", n as i64);
    }
    let a = n.abs();
    if a != 0.0 && (a >= 1e16 || a < 1e-4) {
        return py_exp(&format!("{:e}", n));
    }
    format!("{}", n)
}

/// Rust's `{:e}` writes `1e20` / `1e-5`; Python's repr writes `1e+20` / `1e-05`.
fn py_exp(s: &str) -> String {
    let (mant, exp) = match s.split_once('e') {
        Some(p) => p,
        None => return s.to_string(),
    };
    let (sign, digits) = match exp.strip_prefix('-') {
        Some(d) => ('-', d),
        None => ('+', exp.strip_prefix('+').unwrap_or(exp)),
    };
    format!("{}e{}{:0>2}", mant, sign, digits)
}

/// The `tojson` writer the template uses (decision 3): Jinja's `tojson`, i.e. `json.dumps(ensure_ascii=True,
/// sort_keys=True, separators=(", ", ": "))` followed by `<`, `>`, `&`, `'` as `\u003c`, `\u003e`, `\u0026`, `\u0027`.
pub fn tojson(v: &Val) -> String {
    let mut out = String::new();
    write_tojson(v, &mut out);
    out.replace('<', "\\u003c").replace('>', "\\u003e").replace('&', "\\u0026").replace('\'', "\\u0027")
}

fn write_tojson(v: &Val, out: &mut String) {
    match v {
        Val::Null => out.push_str("null"),
        Val::Bool(true) => out.push_str("true"),
        Val::Bool(false) => out.push_str("false"),
        Val::Num(n) => out.push_str(&py_float(*n)),
        Val::Str(s) => write_json_str(s, out),
        Val::Arr(items) => {
            out.push('[');
            for (i, it) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_tojson(it, out);
            }
            out.push(']');
        }
        Val::Obj(fields) => {
            let mut refs: Vec<&(String, Val)> = fields.iter().collect();
            refs.sort_by(|a, b| a.0.cmp(&b.0));
            out.push('{');
            for (i, (k, val)) in refs.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_json_str(k, out);
                out.push_str(": ");
                write_tojson(val, out);
            }
            out.push('}');
        }
    }
}

/// A JSON string with Python's `ensure_ascii=True`: everything outside `space..~` becomes `\uXXXX` (lowercase hex,
/// surrogate pairs above the BMP), the two mandatory escapes and the five short control escapes as Python writes them.
fn write_json_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            c if (0x20..=0x7e).contains(&(c as u32)) => out.push(c),
            c => {
                let cp = c as u32;
                if cp <= 0xFFFF {
                    out.push_str(&format!("\\u{:04x}", cp));
                } else {
                    let v = cp - 0x10000;
                    out.push_str(&format!("\\u{:04x}\\u{:04x}", 0xD800 + (v >> 10), 0xDC00 + (v & 0x3FF)));
                }
            }
        }
    }
    out.push('"');
}

// =====================================================================================================================
// 2. The model's chat template
// =====================================================================================================================

/// The effort, by the template's rules and with its messages (docs/qwen4-chat-template.jinja:94-114).
/// `enable_thinking` and `reasoning_effort` are the request's raw values (absent or null = not given); `default` is the
/// server's own default (the template's is `high`).
pub fn resolve_effort(enable_thinking: Option<&Val>, reasoning_effort: Option<&Val>, default: &str) -> Result<String, String> {
    let enable = match enable_thinking {
        None | Some(Val::Null) => None,
        Some(Val::Bool(b)) => Some(*b),
        Some(other) => return Err(format!("Unexpected enable_thinking {}. Expected true, false or none.", py_str(other))),
    };
    let effort: Option<String> = match reasoning_effort {
        None | Some(Val::Null) => None,
        Some(Val::Str(s)) if EFFORTS.contains(&s.as_str()) => Some(s.clone()),
        Some(other) => {
            return Err(format!(
                "Unexpected reasoning effort {}. Supported efforts are xhigh, high, low and off.",
                py_str(other)
            ))
        }
    };
    let fallback = if EFFORTS.contains(&default) { default.to_string() } else { "off".to_string() };
    match (enable, effort) {
        (None, e) => Ok(e.unwrap_or(fallback)),
        (Some(true), Some(e)) if e == "off" => {
            Err("Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.".to_string())
        }
        (Some(true), e) => Ok(e.unwrap_or_else(|| "high".to_string())),
        (Some(false), Some(e)) if e != "off" => {
            Err(format!("Conflicting thinking settings: enable_thinking=false with reasoning_effort={}.", e))
        }
        (Some(false), _) => Ok("off".to_string()),
    }
}

/// `preserve_thinking` (docs/qwen4-chat-template.jinja:115-119): absent or null is the template's `true`.
pub fn resolve_preserve_thinking(v: Option<&Val>) -> Result<bool, String> {
    match v {
        None | Some(Val::Null) => Ok(true),
        Some(Val::Bool(b)) => Ok(*b),
        Some(other) => Err(format!("Unexpected preserve_thinking {}. Expected true, false or none.", py_str(other))),
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 2b. The thinking controls both request formats share (issue #106, sections A and B)
// ---------------------------------------------------------------------------------------------------------------------

/// DeepSeek's effort words and the model's own, as the model's level (issue #106, section A): `none` maps to `off`,
/// `minimal` and `low` to `low`, `medium` and `high` to `high`, `max`, `ultra` and `xhigh` to `xhigh`; the model's own
/// `off` stays `off`. Anything else is not an effort word.
pub fn map_effort(word: &str) -> Option<&'static str> {
    match word {
        "none" | "off" => Some("off"),
        "minimal" | "low" => Some("low"),
        "medium" | "high" => Some("high"),
        "max" | "ultra" | "xhigh" => Some("xhigh"),
        _ => None,
    }
}

/// A request's effort word (either API) as the model's level; absent or null means the request did not name one.
fn map_effort_value(v: Option<&Val>, field: &str) -> Result<Option<Val>, ApiError> {
    match v {
        None | Some(Val::Null) => Ok(None),
        Some(other) => match other.as_str().and_then(map_effort) {
            Some(level) => Ok(Some(s(level))),
            None => Err(ApiError::bad(
                "invalid_request_error",
                format!(
                    "Unexpected {} {}. Supported efforts are none, minimal, low, medium, high, xhigh, max, ultra and off.",
                    field,
                    py_str(other)
                ),
            )),
        },
    }
}

/// `thinking.type` as a mode (issue #106, section A): `enabled` and `adaptive` turn thinking on, `disabled` off; any
/// other value (or no `thinking` object at all) is not given.
pub fn thinking_toggle(body: &Val) -> Option<bool> {
    match body.get("thinking").and_then(|t| t.get("type")).and_then(|t| t.as_str()) {
        Some("enabled") | Some("adaptive") => Some(true),
        Some("disabled") => Some(false),
        _ => None,
    }
}

/// The level thinking runs at when a request turns it on but names no usable level: the server's default when that is
/// a level, else `high` (the model card's and DeepSeek's).
fn thinking_level(level: Option<&str>, default: &str) -> String {
    match level {
        Some(e) if e != "off" => e.to_string(),
        _ => {
            if default != "off" && EFFORTS.contains(&default) {
                default.to_string()
            } else {
                "high".to_string()
            }
        }
    }
}

/// The thinking level of a chat completions request (issue #106, section A), in this order: `thinking.type`,
/// `enable_thinking` (also inside `chat_template_kwargs`), `reasoning_effort`, then the default. A conflict between
/// `enable_thinking` and `reasoning_effort` is the template's error.
pub fn openai_effort(body: &Val, default: &str) -> Result<String, ApiError> {
    let kw = body.get("chat_template_kwargs");
    let enable = body.get("enable_thinking").or_else(|| kw.and_then(|k| k.get("enable_thinking")));
    let reasoning = map_effort_value(
        body.get("reasoning_effort").or_else(|| kw.and_then(|k| k.get("reasoning_effort"))),
        "reasoning_effort",
    )?;
    match thinking_toggle(body) {
        // `thinking.type` selects the mode over `reasoning_effort`: `enabled` stays on whatever the effort says.
        Some(true) => Ok(thinking_level(reasoning.as_ref().and_then(|v| v.as_str()), default)),
        Some(false) => Ok("off".to_string()),
        None => resolve_effort(enable, reasoning.as_ref(), default).map_err(template_error),
    }
}

/// The thinking level of a Messages request (issue #106, section A), in this order: `thinking.type` (`enabled` and
/// `adaptive` on, `disabled` off; `budget_tokens` and `display` are ignored), `output_config.effort`, the extras
/// `enable_thinking` and `reasoning_effort`, then the default.
pub fn anthropic_effort(body: &Val, default: &str) -> Result<String, ApiError> {
    let kw = body.get("chat_template_kwargs");
    let enable = body.get("enable_thinking").or_else(|| kw.and_then(|k| k.get("enable_thinking")));
    let reasoning = map_effort_value(
        body.get("reasoning_effort").or_else(|| kw.and_then(|k| k.get("reasoning_effort"))),
        "reasoning_effort",
    )?;
    let output = map_effort_value(body.get("output_config").and_then(|c| c.get("effort")), "output_config.effort")?;
    match thinking_toggle(body) {
        Some(true) => {
            let level = output
                .as_ref()
                .and_then(|v| v.as_str())
                .or_else(|| reasoning.as_ref().and_then(|v| v.as_str()));
            Ok(thinking_level(level, default))
        }
        Some(false) => Ok("off".to_string()),
        None => match output.as_ref().and_then(|v| v.as_str()) {
            // `output_config.effort` outranks the extras: `none` turns thinking off, every other word turns it on.
            Some(level) => Ok(level.to_string()),
            None => resolve_effort(enable, reasoning.as_ref(), default).map_err(template_error),
        },
    }
}

/// `max_tokens` when a request leaves it out (issue #106, section B): 8192 with thinking off, 65536 with it on. The
/// server caps it by the context as it always did.
pub fn default_max_tokens(thinking: bool) -> usize {
    if thinking {
        65536
    } else {
        8192
    }
}

/// `spec.drafts` of a chat or Messages request (issue #120): how many MTP drafts a step of this request chains.
/// `max` is what the process can do: `--mtp-drafts` (or `QWEN4_MTP_DRAFTS`), and 0 when MTP cannot run for the
/// request (no `--mtp` on the server, or the request's `"mtp": false`). The field can only lower it, never raise it:
/// the snapshot rows of a step are VRAM allocated when the model loads. Absent or null is `max`, the behaviour without
/// the field; any other key of `spec` is ignored, as unknown fields are. A value that is not an integer from 1 to `max`
/// is a 400.
pub fn spec_drafts(body: &Val, max: usize) -> Result<usize, ApiError> {
    let bad = |what: String| Err(ApiError::bad("invalid_request_error", what));
    let spec = match body.get("spec") {
        None | Some(Val::Null) => return Ok(max),
        Some(spec @ Val::Obj(_)) => spec,
        Some(other) => return bad(format!("'spec' must be an object with a `drafts` field, not {}", tojson(other))),
    };
    let n = match spec.get("drafts") {
        None | Some(Val::Null) => return Ok(max),
        Some(v) => match v.as_f64().filter(|x| x.is_finite() && x.fract() == 0.0) {
            Some(x) => x as i64,
            None => return bad(format!("spec.drafts: must be an integer, not {}", tojson(v))),
        },
    };
    if n < 1 {
        return bad(format!("spec.drafts {}: must be 1 or more", n));
    }
    if n as usize > max {
        return bad(if max == 0 {
            format!("spec.drafts {}: MTP is off for this request (the server was started without --mtp, or the request's \"mtp\" is false)", n)
        } else {
            format!("spec.drafts {}: above the {} this process drafts a step (--mtp-drafts at load); a request can only lower it", n, max)
        });
    }
    Ok(n as usize)
}

/// The sampling values of the Qwen4-35B-A3B model card ("Best Practices"), resolved for one request (issue #110,
/// section B). `src/qwen4_serve.rs` builds `crate::qwen4::Sampling` from it for chat completions and Messages.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingValues {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: usize,
    pub min_p: f64,
    pub repeat_penalty: f64,
    pub presence_penalty: f64,
    pub frequency_penalty: f64,
}

/// The model card's values for the mode (issue #110, section B): thinking on is its reasoning sample, thinking off its
/// non-reasoning one. `frequency_penalty` is 0 in both, as it was; the card names no value for it.
pub fn qwen_recommended_sampling(thinking: bool) -> SamplingValues {
    if thinking {
        SamplingValues { temperature: 1.0, top_p: 0.95, top_k: 20, min_p: 0.0, repeat_penalty: 1.0, presence_penalty: 0.0, frequency_penalty: 0.0 }
    } else {
        SamplingValues { temperature: 0.7, top_p: 0.80, top_k: 20, min_p: 0.0, repeat_penalty: 1.0, presence_penalty: 1.5, frequency_penalty: 0.0 }
    }
}

/// The sampling of one chat or Messages request (issue #110, decision 3): a value the request sends is used as sent,
/// with today's guards (`top_k` at least 1, `repeat_penalty` above 0 and finite, `min_p` clamped to 0..1); a value it
/// leaves out is the mode's recommended one. A value that is not a usable number falls back to the recommended one.
pub fn resolve_sampling(body: &Val, thinking: bool) -> SamplingValues {
    let d = qwen_recommended_sampling(thinking);
    let number = |key: &str| body.get(key).and_then(|v| v.as_f64()).filter(|v| v.is_finite());
    let repeat_penalty = match number("repeat_penalty").or_else(|| number("repetition_penalty")) {
        Some(v) if v > 0.0 => v,
        _ => d.repeat_penalty,
    };
    SamplingValues {
        temperature: number("temperature").unwrap_or(d.temperature),
        top_p: number("top_p").unwrap_or(d.top_p),
        top_k: body.get("top_k").and_then(|v| v.as_i64()).map(|k| k.max(1) as usize).unwrap_or(d.top_k),
        min_p: number("min_p").map(|v| v.clamp(0.0, 1.0)).unwrap_or(d.min_p),
        repeat_penalty,
        presence_penalty: number("presence_penalty").unwrap_or(d.presence_penalty),
        frequency_penalty: number("frequency_penalty").unwrap_or(d.frequency_penalty),
    }
}

/// How the request wants the model to call tools. The template has no `tool_choice`; `Required` and `Function` add one
/// line after the tools block (`render_template_choice`), which is this server's own addition.
#[derive(Clone, Debug, PartialEq)]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    Function(String),
}

/// The template's prompt for a conversation, with the generation prompt (`add_generation_prompt=true`).
pub fn render_template(messages: &[Val], tools: Option<&[Val]>, effort: &str, preserve_thinking: bool) -> Result<String, String> {
    render_template_choice(messages, tools, effort, preserve_thinking, &ToolChoice::Auto)
}

/// `render_template` with the server's tool_choice line (decision 5).
pub fn render_template_choice(
    messages: &[Val],
    tools: Option<&[Val]>,
    effort: &str,
    preserve_thinking: bool,
    choice: &ToolChoice,
) -> Result<String, String> {
    if !EFFORTS.contains(&effort) {
        return Err(format!("Unexpected reasoning effort {}. Supported efforts are xhigh, high, low and off.", effort));
    }
    let messages = normalize_messages(messages)?;
    let mut out = String::from("<|im_start|>system\nReasoning effort is set to ");
    out.push_str(effort);
    out.push('.');
    let tools = match tools {
        Some(t) if !t.is_empty() => Some(t),
        _ => None,
    };
    if let Some(tools) = tools {
        out.push_str("\n\n");
        out.push_str(&render_tools(tools)?);
        // The server's own line (the template has no tool_choice): issue #103 decision 5.
        match choice {
            ToolChoice::Required => out.push_str("\nYou must call a function now."),
            ToolChoice::Function(name) => {
                out.push_str("\nYou must call the function ");
                out.push_str(name);
                out.push_str(" now.");
            }
            _ => {}
        }
    }
    out.push_str("<|im_end|>\n");
    let messages = order_tool_results(&messages);
    // (`order.messages` in the template; the `none` sentinel already flushed the last run of tool results.)
    let last_user: Option<usize> = if preserve_thinking {
        None
    } else {
        messages
            .iter()
            .enumerate()
            .rev()
            .find(|(_, m)| m.get("role").and_then(|r| r.as_str()) == Some("user"))
            .map(|(i, _)| i)
    };
    for (i, m) in messages.iter().enumerate() {
        let raw_role = m.get("role");
        let role = if raw_role.and_then(|r| r.as_str()) == Some("developer") { Some("system") } else { raw_role.and_then(|r| r.as_str()) };
        match role {
            Some(r @ ("system" | "user")) => {
                out.push_str("<|im_start|>");
                out.push_str(r);
                out.push('\n');
                out.push_str(&render_content(m.get("content"))?);
                out.push_str("<|im_end|>\n");
            }
            Some("assistant") => {
                let reasoning = if last_user.map(|u| i < u).unwrap_or(false) {
                    String::new()
                } else if has_field(m, "reasoning_content") {
                    render_reasoning(m.get("reasoning_content"))?.trim().to_string()
                } else if has_field(m, "reasoning") {
                    render_reasoning(m.get("reasoning"))?.trim().to_string()
                } else {
                    String::new()
                };
                let content = render_content(m.get("content"))?.trim().to_string();
                out.push_str("<|im_start|>assistant\n");
                out.push_str(THINK_OPEN);
                let think_completion = if effort == "off" && reasoning.is_empty() {
                    out.push_str("</think>");
                    String::new()
                } else {
                    format!("{}</think>", reasoning)
                };
                out.push_str(&think_completion);
                out.push_str(&content);
                if let Some(Val::Arr(calls)) = m.get("tool_calls") {
                    if !calls.is_empty() {
                        out.push_str(&render_tool_calls(calls)?);
                    }
                }
                out.push_str("<|im_end|>");
                out.push('\n');
            }
            Some("tool") => {
                out.push_str("<|im_start|>tool\n");
                out.push_str(&render_content(m.get("content"))?);
                out.push_str("\n<|im_end|>\n");
            }
            _ => {
                let shown = match raw_role {
                    Some(v) => py_str(v),
                    None => "None".to_string(),
                };
                return Err(format!(
                    "Unexpected message role {}. Supported roles are system, developer, user, assistant and tool.",
                    shown
                ));
            }
        }
    }
    out.push_str("<|im_start|>assistant\n");
    out.push_str(THINK_OPEN);
    if effort == "off" {
        out.push_str("</think>");
    }
    Ok(out)
}

fn render_content(v: Option<&Val>) -> Result<String, String> {
    match v {
        None | Some(Val::Null) => Ok(String::new()),
        Some(Val::Str(s)) => Ok(s.clone()),
        Some(Val::Arr(items)) => {
            let mut out = String::new();
            for item in items {
                match item {
                    Val::Str(s) => out.push_str(s),
                    Val::Obj(_) => {
                        let ty = item.get("type").and_then(|t| t.as_str());
                        match ty {
                            Some("text") => out.push_str(&text_field(item)),
                            // The engine has no vision adapter: this model file is text-only and the
                            // <image_pad> marker is no special token of its vocabulary, so the old
                            // placeholder string fed the model byte-fallback garbage. The image is
                            // replaced by a plain marker instead (the owner, 9 Dec 2026).
                            Some("image") | Some("image_url") => {
                                out.push_str("[IMAGE_REMOVED]")
                            }
                            Some("video") | Some("video_url") => {
                                out.push_str("<|vision_start|><|video_pad|><|vision_end|>")
                            }
                            Some("audio") | Some("audio_url") => {
                                out.push_str("<|audio_start|><|audio_pad|><|audio_end|>")
                            }
                            other => {
                                let shown = other.map(|t| t.to_string()).unwrap_or_else(|| "None".to_string());
                                return Err(format!(
                                    "Unexpected content part type {}. Supported types are text, image, image_url, video, video_url, audio and audio_url.",
                                    shown
                                ));
                            }
                        }
                    }
                    other => {
                        return Err(format!(
                            "Unexpected content part type {}. Supported types are text, image, image_url, video, video_url, audio and audio_url.",
                            py_str(other)
                        ))
                    }
                }
            }
            Ok(out)
        }
        Some(other) => Ok(tojson(other)),
    }
}

fn render_reasoning(v: Option<&Val>) -> Result<String, String> {
    match v {
        None | Some(Val::Null) => Ok(String::new()),
        Some(Val::Str(s)) => Ok(s.clone()),
        Some(Val::Arr(items)) => {
            let mut out = String::new();
            for item in items {
                match item {
                    Val::Str(s) => out.push_str(s),
                    Val::Obj(_) => {
                        let ty = item.get("type").and_then(|t| t.as_str());
                        match ty {
                            None | Some("text") => out.push_str(&text_field(item)),
                            _ => out.push_str(&tojson(item)),
                        }
                    }
                    other => out.push_str(&tojson(other)),
                }
            }
            Ok(out)
        }
        Some(other) => Ok(tojson(other)),
    }
}

/// `item.get('text', '') | default('', true)`: a missing or falsy value is the empty string.
fn text_field(item: &Val) -> String {
    match item.get("text") {
        Some(Val::Str(s)) => s.clone(),
        None | Some(Val::Null) | Some(Val::Bool(false)) => String::new(),
        Some(Val::Num(n)) if *n == 0.0 => String::new(),
        Some(Val::Arr(a)) if a.is_empty() => String::new(),
        Some(v) => py_str(v),
    }
}

fn render_tools(tools: &[Val]) -> Result<String, String> {
    let mut out = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for tool in tools {
        if !matches!(tool, Val::Obj(_)) {
            return Err(format!("Unexpected tool spec {}. Expected a function schema dict.", py_str(tool)));
        }
        let is_function = tool.get("type").and_then(|t| t.as_str()) == Some("function");
        let has_function = has_field(tool, "function");
        let doc = if is_function && has_function {
            tool.clone()
        } else if has_function {
            obj(vec![("type", s("function")), ("function", tool.get("function").cloned().unwrap_or(Val::Null))])
        } else {
            obj(vec![("type", s("function")), ("function", tool.clone())])
        };
        out.push_str(&tojson(&doc));
        out.push('\n');
    }
    out.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    Ok(out)
}

fn render_tool_calls(calls: &[Val]) -> Result<String, String> {
    let mut out = String::new();
    for call in calls {
        let (name, arguments) = if matches!(call.get("function"), Some(Val::Obj(_))) {
            let f = call.get("function").unwrap();
            (f.get("name").map(py_str).unwrap_or_default(), f.get("arguments").cloned())
        } else if matches!(call, Val::Obj(_)) {
            (call.get("name").map(py_str).unwrap_or_default(), call.get("arguments").cloned())
        } else {
            return Err("Unexpected argument types. Expected dict.".to_string());
        };
        out.push_str("<tool_call>\n<function=");
        out.push_str(&name);
        out.push_str(">\n");
        match arguments {
            Some(Val::Obj(fields)) => {
                for (arg_name, arg_value) in fields {
                    out.push_str("<parameter=");
                    out.push_str(&arg_name);
                    out.push_str(">\n");
                    match arg_value {
                        Val::Str(v) => out.push_str(&v),
                        other => out.push_str(&tojson(&other)),
                    }
                    out.push_str("\n</parameter>\n");
                }
            }
            Some(Val::Str(text)) => {
                // an empty string is "no arguments", as in the template; anything else is not a dict
                if !text.trim().is_empty() {
                    return Err("Unexpected argument types. Expected dict.".to_string());
                }
            }
            None | Some(Val::Null) => {}
            Some(_) => return Err("Unexpected argument types. Expected dict.".to_string()),
        }
        out.push_str("</function>\n</tool_call>");
    }
    Ok(out)
}

/// The template's tool-result ordering (docs/qwen4-chat-template.jinja:126-174): a run of `tool` messages is sorted by
/// the position of its `tool_call_id` in the tool calls of the assistant message before it, when every id resolves;
/// otherwise the run keeps its order.
fn order_tool_results(messages: &[Val]) -> Vec<Val> {
    let mut out: Vec<Val> = Vec::with_capacity(messages.len());
    let mut call_ids: Vec<String> = Vec::new();
    let mut pending: Vec<(Option<usize>, Val)> = Vec::new();
    let mut unresolved = false;
    for m in messages.iter().chain(std::iter::once(&Val::Null)) {
        let is_tool = m.get("role").and_then(|r| r.as_str()) == Some("tool");
        if m != &Val::Null && is_tool {
            match m.get("content") {
                Some(Val::Arr(parts)) => {
                    for part in parts {
                        let ok = match part {
                            Val::Str(_) => true,
                            Val::Obj(_) => part.get("type").and_then(|t| t.as_str()) == Some("text"),
                            _ => false,
                        };
                        if !ok {
                            unresolved = true;
                        }
                    }
                }
                Some(Val::Null) | None | Some(Val::Str(_)) => {}
                Some(_) => unresolved = true,
            }
            let cid = m.get("tool_call_id").filter(|v| !matches!(v, Val::Null));
            let mut position = None;
            if let Some(cid) = cid {
                let want = py_str(cid);
                for (i, id) in call_ids.iter().enumerate() {
                    if *id == want {
                        position = Some(i);
                        break;
                    }
                }
            }
            if position.is_none() {
                unresolved = true;
            }
            pending.push((position, m.clone()));
            continue;
        }
        if !unresolved {
            pending.sort_by_key(|(p, _)| p.unwrap_or(usize::MAX));
        }
        for (_, msg) in pending.drain(..) {
            out.push(msg);
        }
        unresolved = false;
        if m == &Val::Null {
            continue;
        }
        if m.get("role").and_then(|r| r.as_str()) == Some("assistant") {
            call_ids.clear();
            if let Some(Val::Arr(calls)) = m.get("tool_calls") {
                for call in calls {
                    if let Some(id) = call.get("id") {
                        if !matches!(id, Val::Null) {
                            call_ids.push(py_str(id));
                        }
                    }
                }
            }
        }
        out.push(m.clone());
    }
    out
}

fn has_field(v: &Val, key: &str) -> bool {
    matches!(v, Val::Obj(fields) if fields.iter().any(|(k, _)| k == key))
}

fn field_mut<'a>(v: &'a mut Val, key: &str) -> Option<&'a mut Val> {
    match v {
        Val::Obj(fields) => fields.iter_mut().find(|(k, _)| k == key).map(|(_, val)| val),
        _ => None,
    }
}

fn set_field(v: &mut Val, key: &str, value: Val) {
    if let Val::Obj(fields) = v {
        if let Some(e) = fields.iter_mut().find(|(k, _)| k == key) {
            e.1 = value;
        } else {
            fields.push((key.to_string(), value));
        }
    }
}

/// What clients send, normalised before the template (decision 2):
/// - an assistant `content` that starts with a `<think>...</think>` block and has no reasoning field gets that block
///   as its reasoning (the old server left it in the text, so agents replay it there);
/// - the legacy `function` role is rendered like `tool`;
/// - `tool_calls[].function.arguments` given as a JSON string becomes the object the template needs.
pub fn normalize_messages(messages: &[Val]) -> Result<Vec<Val>, String> {
    let mut out = Vec::with_capacity(messages.len());
    for m in messages {
        let mut m = m.clone();
        if m.get("role").and_then(|r| r.as_str()) == Some("function") {
            set_field(&mut m, "role", s("tool"));
        }
        if m.get("role").and_then(|r| r.as_str()) == Some("assistant") && !has_field(&m, "reasoning_content") && !has_field(&m, "reasoning") {
            if let Some(Val::Str(content)) = m.get("content") {
                let content = content.clone();
                let lead = content.len() - content.trim_start().len();
                let rest = &content[lead..];
                let open = THINK_OPEN;
                let close = THINK_CLOSE;
                if rest.starts_with(open) {
                    if let Some(j) = rest.find(close) {
                        let reasoning = rest[open.len()..j].to_string();
                        let tail = rest[j + close.len()..].to_string();
                        set_field(&mut m, "reasoning_content", Val::Str(reasoning));
                        set_field(&mut m, "content", Val::Str(tail));
                    }
                }
            }
        }
        if matches!(m.get("function"), Some(Val::Obj(_))) {
            if let Some(f) = field_mut(&mut m, "function") {
                normalize_arguments(f)?;
            }
        } else {
            normalize_arguments(&mut m)?;
        }
        if let Some(Val::Arr(calls)) = field_mut(&mut m, "tool_calls") {
            for call in calls.iter_mut() {
                if matches!(call.get("function"), Some(Val::Obj(_))) {
                    if let Some(f) = field_mut(call, "function") {
                        normalize_arguments(f)?;
                    }
                } else {
                    normalize_arguments(call)?;
                }
            }
        }
        out.push(m);
    }
    Ok(out)
}

fn normalize_arguments(call: &mut Val) -> Result<(), String> {
    let current = match call.get("arguments") {
        Some(Val::Str(text)) => text.clone(),
        _ => return Ok(()),
    };
    let parsed = if current.trim().is_empty() {
        Val::Null
    } else {
        match json::parse(&current) {
            Ok(v) => v,
            Err(_) => return Err("Unexpected argument types. Expected dict.".to_string()),
        }
    };
    set_field(call, "arguments", parsed);
    Ok(())
}

// =====================================================================================================================
// 3. The output side: the scanner of a generation
// =====================================================================================================================

/// One finished tool call of the model's answer. `arguments` is a JSON object.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Val,
}

impl ToolCall {
    pub fn arguments_json(&self) -> String {
        let mut out = String::new();
        json::write_compact(&self.arguments, false, &mut out);
        out
    }
}

/// `call_` or `toolu_` + 24 hex characters from the request id and a counter (decision 6). A call made on a turn with
/// non-empty reasoning gets `marked_tool_call_id` instead (issue #110, decision 1).
pub fn tool_call_id(prefix: &str, request_id: &str, n: usize) -> String {
    format!("{}{:016x}{:08x}", prefix, id_hash(request_id), n as u32)
}

/// The id of a tool call the server produced on a turn with non-empty reasoning (issue #110, decision 1): `call_r` or
/// `toolu_r` + the same 24 hex characters. The `r` is not a hex digit, so `id_requires_reasoning` reads the marker
/// back without a table, and an id made with thinking off or with empty reasoning keeps the shape it always had.
pub fn marked_tool_call_id(prefix: &str, request_id: &str, n: usize) -> String {
    format!("{}r{:016x}{:08x}", prefix, id_hash(request_id), n as u32)
}

/// True for an id the server marked as made with non-empty reasoning: `call_r…` or `toolu_r…` (issue #110, rule A.1).
/// Tool call ids are opaque to clients and come back unchanged with the tool results.
pub fn id_requires_reasoning(id: &str) -> bool {
    id.starts_with("call_r") || id.starts_with("toolu_r")
}

/// The hash both id forms carry: FNV-1a over the request id.
fn id_hash(request_id: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in request_id.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// How the generation ended (`Stop::None` while it is still running).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Stop {
    None,
    ToolCall,
    StopSequence,
}

/// The finish reasons of both APIs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Finish {
    Stop,
    Length,
    ToolCalls,
    StopSequence,
}

/// `hit_length`: the generation ran out of `max_new`. A call the scanner ended on wins over that, so a call recovered
/// from an open think block at the cut is `tool_calls` (issue #106, section F); a call cut that way is dropped
/// (decision 6) and never reaches this function.
pub fn finish_of(stop: Stop, hit_length: bool, calls: usize) -> Finish {
    if stop == Stop::ToolCall {
        Finish::ToolCalls
    } else if hit_length {
        Finish::Length
    } else if stop == Stop::StopSequence {
        Finish::StopSequence
    } else if calls > 0 {
        Finish::ToolCalls
    } else {
        Finish::Stop
    }
}

pub fn openai_finish_reason(f: Finish) -> &'static str {
    match f {
        Finish::Stop | Finish::StopSequence => "stop",
        Finish::Length => "length",
        Finish::ToolCalls => "tool_calls",
    }
}

pub fn anthropic_stop_reason(f: Finish) -> &'static str {
    match f {
        Finish::Stop => "end_turn",
        Finish::Length => "max_tokens",
        Finish::ToolCalls => "tool_use",
        Finish::StopSequence => "stop_sequence",
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Reasoning(String),
    Content(String),
    ToolCall(ToolCall),
    Stop,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Stage {
    Think,
    Text,
    Call,
    AfterCall,
    Done,
}

/// Turns the decoded pieces of one generation into events, in order: reasoning deltas, content deltas, finished tool
/// calls, then `Event::Stop` (decision 6).
///
/// The template's tool call is `<tool_call>\n<function=NAME>\n<parameter=ARG>\nVALUE\n</parameter>\n</function>\n</tool_call>`;
/// a JSON object inside `<tool_call>` is the fallback. A parameter's text is a JSON string when the tool's schema says
/// `string`, else it is parsed as JSON, else it stays a string. The scanner stops when a tool call is complete and prose
/// longer than `AFTER_CALL_WINDOW` follows it without another `<tool_call>` (a shorter sentence between two calls is
/// content and the second call is read), and when one of the request's stop sequences appears (the sequence itself is
/// not sent out).
pub struct Scanner {
    stage: Stage,
    buf: String,
    trim_nl: bool,
    stops: Vec<String>,
    schemas: Vec<Val>,
    parse_calls: bool,
    id_prefix: String,
    request_id: String,
    calls: usize,
    stop: Stop,
    stop_seq: Option<String>,
    /// The reasoning that went out, kept so a tool call it holds can be recovered at the end (issue #106, section F).
    reasoning: String,
    saw_call: bool,
    /// The raw text of the calls whose argument value starts with the call markup, for the server's log (manager's
    /// follow-up of 6 Dec: the model's slips are recorded as they happen in real clients).
    markup_calls: Vec<String>,
}

/// How many bytes of prose may follow a finished tool call before the generation ends in that call. A sentence between
/// two calls is shorter than this; a model that rambles on after its call is cut as before.
const AFTER_CALL_WINDOW: usize = 400;

impl Scanner {
    /// `thinking`: the answer starts inside `<think>` (the effort is not off). `parse_calls`: read tool calls out of
    /// the text; a raw `/v1/completions` generation leaves them as text. `schemas`: the request's tools, for the
    /// parameter types.
    pub fn new(thinking: bool, stops: &[String], schemas: &[Val], id_prefix: &str, request_id: &str, parse_calls: bool) -> Scanner {
        Scanner {
            stage: if thinking { Stage::Think } else { Stage::Text },
            buf: String::new(),
            trim_nl: false,
            stops: stops.iter().filter(|s| !s.is_empty()).cloned().collect(),
            schemas: schemas.to_vec(),
            parse_calls,
            id_prefix: id_prefix.to_string(),
            request_id: request_id.to_string(),
            calls: 0,
            stop: Stop::None,
            stop_seq: None,
            reasoning: String::new(),
            saw_call: false,
            markup_calls: Vec::new(),
        }
    }

    pub fn stop(&self) -> Stop {
        self.stop
    }

    pub fn should_stop(&self) -> bool {
        self.stop != Stop::None
    }

    pub fn stop_sequence(&self) -> Option<&str> {
        self.stop_seq.as_deref()
    }

    pub fn calls(&self) -> usize {
        self.calls
    }

    /// The think block is still open: the token being generated is a reasoning token (issue #106, decision 4).
    pub fn in_reasoning(&self) -> bool {
        self.stage == Stage::Think
    }

    /// The generation wrote `<tool_call>` inside its reasoning (issue #106, section F).
    pub fn saw_call_in_reasoning(&self) -> bool {
        self.saw_call
    }

    /// The raw text of the calls whose argument value starts with the call markup, each taken once.
    pub fn take_markup_calls(&mut self) -> Vec<String> {
        std::mem::take(&mut self.markup_calls)
    }

    /// The id of the call this generation is about to emit: `marked_tool_call_id` when the turn's reasoning is not
    /// empty at this moment, `tool_call_id` otherwise (issue #110, decision 1). The server marks the harm — a call
    /// made while the model reasoned — and nothing else, so a turn that reasoned nothing keeps today's id and is
    /// never refused.
    fn next_call_id(&self) -> String {
        let n = self.calls + 1;
        if self.reasoning.is_empty() {
            tool_call_id(&self.id_prefix, &self.request_id, n)
        } else {
            marked_tool_call_id(&self.id_prefix, &self.request_id, n)
        }
    }

    pub fn push(&mut self, piece: &str) -> Vec<Event> {
        let mut ev = Vec::new();
        if self.stage == Stage::Done {
            return ev;
        }
        self.buf.push_str(piece);
        self.run(&mut ev);
        ev
    }

    /// Emits a reasoning delta and records it: the whole reasoning is kept, so a call it holds can be recovered at the
    /// end (issue #106, section F), and a `<tool_call>` split across deltas is still found.
    fn emit_reasoning(&mut self, text: String, ev: &mut Vec<Event>) {
        if text.is_empty() {
            return;
        }
        let window = text.len() + 16; // the needle is 11 ASCII bytes: its start cannot be further back than that
        self.reasoning.push_str(&text);
        if !self.saw_call {
            let mut start = self.reasoning.len().saturating_sub(window);
            while start < self.reasoning.len() && !self.reasoning.is_char_boundary(start) {
                start += 1;
            }
            if self.reasoning[start..].contains("<tool_call>") {
                self.saw_call = true;
            }
        }
        ev.push(Event::Reasoning(text));
    }

    /// The generation is over (EOS or `max_new`): flush what is left. A tool call that never closed is dropped, except
    /// inside an open think block, where a complete one is emitted as a call (issue #106, section F).
    pub fn finish(&mut self) -> Vec<Event> {
        let mut ev = Vec::new();
        if self.stage == Stage::Done {
            return ev;
        }
        match self.stage {
            Stage::Think => {
                let text = self.take_all();
                self.emit_reasoning(text, &mut ev);
                // section F: the generation ended while the think block was open (cut by max_new, or the model stopped
                // without the close tag). The reasoning text stays as it is; a complete call it holds is a call.
                let found = if self.parse_calls { parse_complete_calls(&self.reasoning, &self.schemas) } else { Vec::new() };
                if !found.is_empty() {
                    for (name, arguments) in found {
                        let id = self.next_call_id();
                        self.calls += 1;
                        ev.push(Event::ToolCall(ToolCall { id, name, arguments }));
                    }
                    self.finish_stop(Stop::ToolCall, None, &mut ev);
                }
            }
            Stage::Text => {
                self.strip_newlines();
                if !self.buf.is_empty() {
                    ev.push(Event::Content(self.take_all()));
                }
            }
            Stage::AfterCall => {
                // A finished call with nothing but whitespace after it: the generation ends in a tool call.
                self.buf.clear();
                self.finish_stop(Stop::ToolCall, None, &mut ev);
            }
            Stage::Call => {
                self.buf.clear();
            }
            Stage::Done => {}
        }
        self.stage = Stage::Done;
        ev
    }

    fn take(&mut self, n: usize) -> String {
        let head = self.buf[..n].to_string();
        self.buf.drain(..n);
        head
    }

    fn take_all(&mut self) -> String {
        std::mem::take(&mut self.buf)
    }

    /// Right after `</think>` the model writes newlines before the answer; they are not part of it.
    fn strip_newlines(&mut self) {
        if !self.trim_nl {
            return;
        }
        let rest = self.buf.trim_start_matches('\n');
        let n = self.buf.len() - rest.len();
        if n > 0 {
            self.buf.drain(..n);
        }
        if !self.buf.is_empty() {
            self.trim_nl = false;
        }
    }

    fn earliest_stop(&self) -> Option<(usize, String)> {
        let mut best: Option<(usize, String)> = None;
        for stop in &self.stops {
            if let Some(i) = self.buf.find(stop.as_str()) {
                if best.as_ref().map(|(b, _)| i < *b).unwrap_or(true) {
                    best = Some((i, stop.clone()));
                }
            }
        }
        best
    }

    fn run(&mut self, ev: &mut Vec<Event>) {
        loop {
            match self.stage {
                Stage::Think => {
                    let tag = self.buf.find(THINK_CLOSE);
                    let stop = self.earliest_stop();
                    if let Some((si, seq)) = stop {
                        if tag.map(|ti| si <= ti).unwrap_or(true) {
                            if si > 0 {
                                let text = self.take(si);
                                self.emit_reasoning(text, ev);
                            }
                            self.buf.clear();
                            self.finish_stop(Stop::StopSequence, Some(seq), ev);
                            return;
                        }
                    }
                    if let Some(ti) = tag {
                        if ti > 0 {
                            let text = self.take(ti);
                            self.emit_reasoning(text, ev);
                        }
                        self.take(THINK_CLOSE.len());
                        self.stage = Stage::Text;
                        self.trim_nl = true;
                        continue;
                    }
                    let mut needles: Vec<&str> = vec![THINK_CLOSE];
                    needles.extend(self.stops.iter().map(|s| s.as_str()));
                    let keep = holdback(&self.buf, &needles);
                    let n = self.buf.len() - keep;
                    if n > 0 {
                        let text = self.take(n);
                        self.emit_reasoning(text, ev);
                    }
                    return;
                }
                Stage::Text => {
                    self.strip_newlines();
                    if self.buf.is_empty() {
                        return;
                    }
                    let mut needles: Vec<&str> = Vec::new();
                    if self.parse_calls {
                        needles.push("<tool_call>");
                    }
                    needles.extend(self.stops.iter().map(|s| s.as_str()));
                    let stop = self.earliest_stop();
                    let tag = if self.parse_calls { self.buf.find("<tool_call>") } else { None };
                    if let Some((si, seq)) = stop {
                        if tag.map(|ti| si <= ti).unwrap_or(true) {
                            if si > 0 {
                                let text = self.take(si);
                                ev.push(Event::Content(text));
                            }
                            self.buf.clear();
                            self.finish_stop(Stop::StopSequence, Some(seq), ev);
                            return;
                        }
                    }
                    if let Some(ti) = tag {
                        if ti > 0 {
                            let text = self.take(ti);
                            ev.push(Event::Content(text));
                        }
                        self.take("<tool_call>".len());
                        self.stage = Stage::Call;
                        continue;
                    }
                    let keep = holdback(&self.buf, &needles);
                    let n = self.buf.len() - keep;
                    if n > 0 {
                        let text = self.take(n);
                        ev.push(Event::Content(text));
                    }
                    return;
                }
                Stage::Call => {
                    let Some(ci) = self.buf.find("</tool_call>") else { return };
                    let inner = self.take(ci);
                    self.take("</tool_call>".len());
                    match parse_tool_call(&inner, &self.schemas) {
                        Ok((name, arguments)) => {
                            let id = self.next_call_id();
                            self.calls += 1;
                            if arguments_hold_markup(&arguments) {
                                self.markup_calls.push(inner.clone());
                            }
                            ev.push(Event::ToolCall(ToolCall { id, name, arguments }));
                            self.stage = Stage::AfterCall;
                        }
                        Err(_) => {
                            // Not the template's shape: keep it visible as text rather than losing it.
                            let mut text = String::from("<tool_call>");
                            text.push_str(&inner);
                            text.push_str("</tool_call>");
                            ev.push(Event::Content(text));
                            self.stage = Stage::Text;
                        }
                    }
                    continue;
                }
                Stage::AfterCall => {
                    let rest = self.buf.trim_start();
                    let n = self.buf.len() - rest.len();
                    if n > 0 {
                        self.take(n);
                    }
                    if self.buf.is_empty() {
                        return;
                    }
                    if self.buf.starts_with("<tool_call>") {
                        self.take("<tool_call>".len());
                        self.stage = Stage::Call;
                        continue;
                    }
                    if "<tool_call>".starts_with(self.buf.as_str()) {
                        return;
                    }
                    // A sentence between two calls: it is content, and the call that follows it is read (manager's
                    // follow-up of 6 Dec; before, any prose here ended the generation and lost the second call).
                    if let Some(ti) = self.buf.find("<tool_call>") {
                        let text = self.take(ti);
                        let text = text.trim_end();
                        if !text.is_empty() {
                            ev.push(Event::Content(text.to_string()));
                        }
                        self.take("<tool_call>".len());
                        self.stage = Stage::Call;
                        continue;
                    }
                    // The prose is held up to the window; the start of a tag at its edge is waited for
                    let keep = holdback(&self.buf, &["<tool_call>"]);
                    if self.buf.len() - keep > AFTER_CALL_WINDOW {
                        self.buf.clear();
                        self.finish_stop(Stop::ToolCall, None, ev);
                    }
                    return;
                }
                Stage::Done => return,
            }
        }
    }

    fn finish_stop(&mut self, stop: Stop, seq: Option<String>, ev: &mut Vec<Event>) {
        self.stop = stop;
        self.stop_seq = seq;
        self.stage = Stage::Done;
        ev.push(Event::Stop);
    }
}

/// The longest proper prefix of any needle that is a suffix of `buf`: that much must wait for the next piece.
fn holdback(buf: &str, needles: &[&str]) -> usize {
    let mut keep = 0;
    for needle in needles {
        let max = needle.len().saturating_sub(1).min(buf.len());
        let mut k = max;
        while k > keep {
            let start = buf.len() - k;
            if buf.is_char_boundary(start) && &buf[start..] == &needle[..k] {
                keep = k;
                break;
            }
            k -= 1;
        }
    }
    keep
}

/// One `<tool_call>` body: the template's XML form, or a JSON object. Tolerant of the slips models make: a missing
/// `</function>` or `</parameter>` (the value then runs to the next tag) and CRLF line ends.
fn parse_tool_call(inner: &str, schemas: &[Val]) -> Result<(String, Val), String> {
    let text = inner.trim();
    if text.starts_with('{') || text.starts_with('[') {
        let v = json::parse(text).map_err(|e| format!("tool call is not JSON: {}", e))?;
        return parse_json_call(&v, schemas);
    }
    let rest = text.strip_prefix("<function=").ok_or_else(|| "tool call has no <function=NAME>".to_string())?;
    let gt = rest.find('>').ok_or_else(|| "tool call has no end of <function=".to_string())?;
    let name = rest[..gt].trim().to_string();
    let mut cursor = &rest[gt + 1..];
    let mut arguments: Vec<(String, Val)> = Vec::new();
    loop {
        let s = cursor.trim_start_matches(|c: char| c == '\n' || c == '\r' || c == ' ' || c == '\t');
        if s.starts_with("</function>") {
            break;
        }
        let s = match s.strip_prefix("<parameter=") {
            Some(rest) => rest,
            None => break,
        };
        let gt = s.find('>').ok_or_else(|| "tool call has no end of <parameter=".to_string())?;
        let param = s[..gt].trim().to_string();
        let s = &s[gt + 1..];
        // The value ends at its close tag. A missing close tag is told from a value that merely mentions the markup by
        // the schema: only a `<parameter=NAME>` whose NAME is a parameter of this tool ends the value (manager's
        // follow-up of 6 Dec; before, a missing close tag made the value swallow the next parameter).
        let (raw, next) = match s.find("</parameter>") {
            Some(i) => match s[..i].find("<parameter=").filter(|t| names_a_parameter(&s[*t..], &name, schemas)) {
                Some(t) => (&s[..t], &s[t..]),
                None => (&s[..i], &s[i + "</parameter>".len()..]),
            },
            None => {
                // no close tag anywhere: the value ends at the next parameter or at the function's end
                let end = ["<parameter=", "</function>"].iter().filter_map(|t| s.find(t)).min().unwrap_or(s.len());
                (&s[..end], &s[end..])
            }
        };
        let mut value = raw.trim_end_matches('\n');
        if let Some(stripped) = value.strip_prefix("\r\n") {
            value = stripped;
        } else if let Some(stripped) = value.strip_prefix('\n') {
            value = stripped;
        }
        let value = value.trim_end_matches('\r');
        arguments.push((param.clone(), param_value(&name, &param, untag_value(value), schemas)));
        cursor = next;
    }
    Ok((name, Val::Obj(arguments)))
}

/// A value the model wrote as a tag instead of as a line (`<parameter=Hangzhou>` where the template asks for
/// `Hangzhou`; seen live once on 6 Dec, about one call in a hundred): when the whole value is that one tag, with or
/// without its end, the tag's text is the value. Anything else is returned as it is (and flagged for the log).
fn untag_value(value: &str) -> &str {
    let trimmed = value.trim();
    let Some(rest) = trimmed.strip_prefix("<parameter=") else {
        return value;
    };
    let (inner, tail) = match rest.find('>') {
        Some(i) => (&rest[..i], &rest[i + 1..]),
        None => (rest, ""),
    };
    let inner = inner.trim();
    if !inner.is_empty() && tail.trim().is_empty() {
        inner
    } else {
        value
    }
}

/// Whether `s` starts with a parameter tag (`<parameter=NAME>`) whose NAME the tool's schema declares.
fn names_a_parameter(s: &str, tool: &str, schemas: &[Val]) -> bool {
    let Some(rest) = s.strip_prefix("<parameter=") else {
        return false;
    };
    let Some(gt) = rest.find('>') else {
        return false;
    };
    let pname = rest[..gt].trim();
    !pname.is_empty() && schema_has_param(schemas, tool, pname)
}

/// Whether the tool's schema declares a parameter of that name.
fn schema_has_param(schemas: &[Val], tool: &str, param: &str) -> bool {
    for schema in schemas {
        let f = match schema.get("function") {
            Some(f @ Val::Obj(_)) => f,
            _ => schema,
        };
        if f.get("name").and_then(|n| n.as_str()) != Some(tool) {
            continue;
        }
        return f.get("parameters").and_then(|p| p.get("properties")).and_then(|p| p.get(param)).is_some();
    }
    false
}

/// Whether a string argument of a parsed call starts with the call markup: the model slipped in a way the parser does
/// not repair, and the server logs the raw text.
fn arguments_hold_markup(arguments: &Val) -> bool {
    match arguments {
        Val::Arr(items) => items.iter().any(arguments_hold_markup),
        Val::Obj(fields) => fields.iter().any(|(_, v)| arguments_hold_markup(v)),
        Val::Str(text) => {
            let t = text.trim_start();
            t.starts_with("<parameter=") || t.starts_with("</parameter>") || t.starts_with("<function=")
        }
        _ => false,
    }
}

/// Every complete `<tool_call>...</tool_call>` in `text` that parses, in order (issue #106, section F).
fn parse_complete_calls(text: &str, schemas: &[Val]) -> Vec<(String, Val)> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("<tool_call>") {
        let body = &rest[start + "<tool_call>".len()..];
        let Some(end) = body.find("</tool_call>") else { break };
        if let Ok(call) = parse_tool_call(&body[..end], schemas) {
            out.push(call);
        }
        rest = &body[end + "</tool_call>".len()..];
    }
    out
}

fn parse_json_call(v: &Val, _schemas: &[Val]) -> Result<(String, Val), String> {
    let holder = match v.get("function") {
        Some(f @ Val::Obj(_)) => f,
        _ => v,
    };
    let name = holder.get("name").and_then(|n| n.as_str()).ok_or_else(|| "tool call has no name".to_string())?.to_string();
    let arguments = match holder.get("arguments") {
        Some(Val::Obj(_)) => holder.get("arguments").cloned().unwrap_or(Val::Null),
        Some(Val::Str(text)) => match json::parse(text) {
            Ok(obj @ Val::Obj(_)) => obj,
            _ => return Err("tool call arguments are not an object".to_string()),
        },
        None | Some(Val::Null) => Val::Obj(vec![]),
        Some(_) => return Err("tool call arguments are not an object".to_string()),
    };
    Ok((name, arguments))
}

/// A parameter's text as the tool's schema asks for it: a JSON string when the schema says `string`, else JSON, else
/// the text as a string.
fn param_value(tool: &str, param: &str, text: &str, schemas: &[Val]) -> Val {
    if schema_is_string(schemas, tool, param) {
        return Val::Str(text.to_string());
    }
    match json::parse(text) {
        Ok(v) => v,
        Err(_) => Val::Str(text.to_string()),
    }
}

fn schema_is_string(schemas: &[Val], tool: &str, param: &str) -> bool {
    for schema in schemas {
        let f = match schema.get("function") {
            Some(f @ Val::Obj(_)) => f,
            _ => schema,
        };
        if f.get("name").and_then(|n| n.as_str()) != Some(tool) {
            continue;
        }
        let ty = f.get("parameters").and_then(|p| p.get("properties")).and_then(|p| p.get(param)).and_then(|p| p.get("type"));
        match ty {
            Some(Val::Str(t)) => return t == "string",
            Some(Val::Arr(items)) => return items.iter().any(|t| t.as_str() == Some("string")),
            _ => return false,
        }
    }
    false
}

// =====================================================================================================================
// 4. Requests: one message list for both APIs, with the OpenAI chat format's fields
// =====================================================================================================================

#[derive(Clone, Debug, PartialEq)]
pub struct ApiError {
    pub status: u16,
    pub kind: String,
    pub message: String,
}

impl ApiError {
    pub fn new(status: u16, kind: &str, message: String) -> ApiError {
        ApiError { status, kind: kind.to_string(), message }
    }
    pub fn bad(kind: &str, message: String) -> ApiError {
        ApiError::new(400, kind, message)
    }
}

fn template_error(e: String) -> ApiError {
    ApiError::bad("invalid_request_error", e)
}

/// An OpenAI error body (`{"error": {"message": ..., "type": ...}}`, the shape this server always used).
pub fn openai_error_body(e: &ApiError) -> Val {
    obj(vec![
        ("error", obj(vec![("message", s(&e.message)), ("type", s(&e.kind))])),
    ])
}

/// An Anthropic error body (`{"type": "error", "error": {"type": ..., "message": ...}}`).
pub fn anthropic_error_body(e: &ApiError) -> Val {
    obj(vec![
        ("type", s("error")),
        ("error", obj(vec![("type", s(&e.kind)), ("message", s(&e.message))])),
    ])
}

/// One request, reduced to what both APIs share. `tools` is every tool the request offered (the scanner types the
/// parameters with it); `pass_tools` is what the template sees (after `tool_choice`). `max_tokens` is resolved (the
/// request's own, else section B's default), `sampling` is resolved (the request's own values, else the model card's
/// for the mode - issue #110, decision 3), `model` the name it asked for (issue #106, decision 1).
#[derive(Clone, Debug, PartialEq)]
pub struct ApiRequest {
    pub messages: Vec<Val>,
    pub tools: Vec<Val>,
    pub pass_tools: Vec<Val>,
    pub choice: ToolChoice,
    pub effort: String,
    pub preserve_thinking: bool,
    pub stops: Vec<String>,
    pub stream: bool,
    pub include_usage: bool,
    pub thinking: bool,
    pub max_tokens: usize,
    pub sampling: SamplingValues,
    pub model: Option<String>,
}

/// The prompt of a request, with the template's generation prompt.
pub fn render_request(req: &ApiRequest) -> Result<String, String> {
    let tools = if req.pass_tools.is_empty() { None } else { Some(req.pass_tools.as_slice()) };
    render_template_choice(&req.messages, tools, &req.effort, req.preserve_thinking, &req.choice)
}

fn parse_stops(v: Option<&Val>) -> Vec<String> {
    match v {
        Some(Val::Str(s)) if !s.is_empty() => vec![s.clone()],
        Some(Val::Arr(items)) => items.iter().filter_map(|i| i.as_str()).filter(|s| !s.is_empty()).map(|s| s.to_string()).collect(),
        _ => Vec::new(),
    }
}

fn tools_for_choice(tools: &[Val], choice: &ToolChoice) -> Vec<Val> {
    match choice {
        ToolChoice::None => Vec::new(),
        _ => tools.to_vec(),
    }
}

/// `tool_choice`, in the OpenAI and in the Anthropic spelling.
pub fn parse_tool_choice(choice: Option<&Val>, tools: &[Val]) -> Result<ToolChoice, ApiError> {
    let parsed = match choice {
        None | Some(Val::Null) => ToolChoice::Auto,
        Some(Val::Str(s)) => match s.as_str() {
            "auto" => ToolChoice::Auto,
            "none" => ToolChoice::None,
            "required" | "any" => ToolChoice::Required,
            other => {
                return Err(ApiError::bad(
                    "invalid_request_error",
                    format!("invalid tool_choice {:?}: use auto, none, required, or a function", other),
                ))
            }
        },
        Some(Val::Obj(_)) => {
            let kind = choice.and_then(|c| c.get("type")).and_then(|t| t.as_str());
            let named = choice
                .and_then(|c| c.get("name"))
                .and_then(|n| n.as_str())
                .or_else(|| choice.and_then(|c| c.get("function")).and_then(|f| f.get("name")).and_then(|n| n.as_str()));
            match kind {
                Some("auto") => ToolChoice::Auto,
                Some("none") => ToolChoice::None,
                Some("required") | Some("any") => ToolChoice::Required,
                Some("tool") | Some("function") => match named {
                    Some(name) => ToolChoice::Function(name.to_string()),
                    None => {
                        return Err(ApiError::bad(
                            "invalid_request_error",
                            "tool_choice names no function".to_string(),
                        ))
                    }
                },
                _ => match named {
                    Some(name) => ToolChoice::Function(name.to_string()),
                    None => ToolChoice::Auto,
                },
            }
        }
        Some(_) => return Err(ApiError::bad("invalid_request_error", "'tool_choice' must be a string or an object".to_string())),
    };
    if tools.is_empty() && matches!(parsed, ToolChoice::Required | ToolChoice::Function(_)) {
        return Err(ApiError::bad("invalid_request_error", "'tool_choice' asks for a tool but 'tools' is empty".to_string()));
    }
    Ok(parsed)
}

/// The template settings of a chat completions request: the thinking level (section A) and `preserve_thinking`.
fn template_settings(body: &Val, default_effort: &str) -> Result<(String, bool), ApiError> {
    let kw = body.get("chat_template_kwargs");
    let effort = openai_effort(body, default_effort)?;
    let preserve = resolve_preserve_thinking(body.get("preserve_thinking").or_else(|| kw.and_then(|k| k.get("preserve_thinking"))))
        .map_err(template_error)?;
    Ok((effort, preserve))
}

// ---------------------------------------------------------------------------------------------------------------------
// 2b. The reasoning of every earlier assistant turn (issue #110, then issue #115, section A): the digest of a turn,
//     the key of a text turn, the turns this server remembers, and the one check both APIs run
// ---------------------------------------------------------------------------------------------------------------------

/// The chat API's 400 when a turn drops the reasoning it was produced with (issue #115, section B).
const CHAT_REASONING_MISSING: &str = "reasoning_content is missing. This assistant turn was produced with thinking on, so its reasoning must be passed back: send the message as the response gave it, reasoning_content included.";

/// The Messages API's 400 when a turn drops the thinking block it was produced with (issue #115, section B).
const MESSAGES_THINKING_MISSING: &str = "the thinking block is missing. This assistant turn was produced with thinking on, so pass back the assistant's complete content, the thinking block included.";

/// A step of FNV-1a over some bytes: every digest below is this applied to a message's fields, in order.
fn fnv1a(mut h: u64, bytes: &[u8]) -> u64 {
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// One tagged field of a digest: the tag, then the byte length (little-endian), then the bytes. The length keeps two
/// neighbouring fields from reading alike (`("a", "bc")` and `("ab", "c")` differ).
fn digest_field(h: u64, tag: &str, text: &str) -> u64 {
    let h = fnv1a(h, tag.as_bytes());
    let h = fnv1a(h, &(text.len() as u64).to_le_bytes());
    fnv1a(h, text.as_bytes())
}

/// The text a message carries: a string `content`, or the text parts of an array `content` joined (an image part adds
/// nothing, as in the prompt). Reasoning is never part of it.
fn message_text(m: &Val) -> String {
    match m.get("content") {
        Some(Val::Str(text)) => text.clone(),
        Some(Val::Arr(items)) => {
            let mut out = String::new();
            for item in items {
                match item {
                    Val::Str(text) => out.push_str(text),
                    Val::Obj(_) => {
                        if item.get("type").and_then(|t| t.as_str()) == Some("text") {
                            out.push_str(&text_field(item));
                        }
                    }
                    _ => {}
                }
            }
            out
        }
        _ => String::new(),
    }
}

/// A tool call's `name` or `arguments`, in the shape the template reads (`function.name`) or the flat one
/// `render_tool_calls` also accepts.
fn call_field<'a>(call: &'a Val, key: &str) -> Option<&'a Val> {
    call.get("function").and_then(|f| f.get(key)).or_else(|| call.get(key))
}

/// A tool call's arguments as a digest reads them: the string as given, or the text of the parsed object.
fn arguments_text(v: Option<&Val>) -> String {
    match v {
        Some(Val::Str(text)) => text.clone(),
        Some(other) => tojson(other),
        None => String::new(),
    }
}

/// The running digest after one message (issue #115, section A): its role, its text, its `tool_call_id`, and for each
/// tool call the id, the name and the arguments. Reasoning fields, and every other field, are never mixed in, so a turn
/// keeps its digest when a client drops or adds reasoning.
pub fn message_digest(h: u64, m: &Val) -> u64 {
    let mut h = digest_field(h, "role", m.get("role").and_then(|r| r.as_str()).unwrap_or(""));
    h = digest_field(h, "text", message_text(m).trim());
    if let Some(id) = m.get("tool_call_id").and_then(|v| v.as_str()) {
        h = digest_field(h, "tool_call_id", id);
    }
    if let Some(calls) = m.get("tool_calls").and_then(|c| c.as_arr()) {
        for call in calls {
            h = digest_field(h, "call", call.get("id").and_then(|v| v.as_str()).unwrap_or(""));
            h = digest_field(h, "name", call_field(call, "name").and_then(|v| v.as_str()).unwrap_or(""));
            h = digest_field(h, "args", &arguments_text(call_field(call, "arguments")));
        }
    }
    h
}

/// The digest of a message list from the start: what a turn's key is computed from.
pub fn digest_of(messages: &[Val]) -> u64 {
    messages.iter().fold(0u64, |h, m| message_digest(h, m))
}

/// The key of a text turn (issue #115, section A): the running digest of everything before it (`0` when there is
/// nothing) and its own text, trimmed. The server stores the key after it answers, and the client's next request
/// recomputes it from the same history, so the two agree while the server keeps no session.
pub fn turn_key(before: u64, content: &str) -> u64 {
    digest_field(before, "key", content.trim())
}

/// The key of the message at `i` when it is a text turn: the digest of the messages before it and its own text.
pub fn turn_key_at(messages: &[Val], i: usize) -> u64 {
    let before = digest_of(&messages[..i.min(messages.len())]);
    turn_key(before, &messages.get(i).map(message_text).unwrap_or_default())
}

/// The assistant turns of this server process that were produced with thinking on, a non-empty reasoning and no tool
/// call (issue #115, section A), by the key of section A. A turn that reasoned nothing is never stored, so it is never
/// refused; a key that is not stored (a restarted server, an evicted entry, a history the client changed) means "not
/// remembered", which passes.
pub struct Remembered {
    keys: HashMap<u64, ()>,
    order: VecDeque<u64>,
    cap: usize,
}

impl Remembered {
    /// A table of at most `cap` keys; the oldest leaves first.
    pub fn new(cap: usize) -> Remembered {
        Remembered { keys: HashMap::new(), order: VecDeque::new(), cap }
    }

    /// Remember one turn. A key already stored keeps its place, and a full table drops its oldest key.
    pub fn insert(&mut self, key: u64) {
        if self.cap == 0 || self.keys.contains_key(&key) {
            return;
        }
        while self.order.len() >= self.cap {
            match self.order.pop_front() {
                Some(oldest) => {
                    self.keys.remove(&oldest);
                }
                None => break,
            }
        }
        self.order.push_back(key);
        self.keys.insert(key, ());
    }

    pub fn contains(&self, key: u64) -> bool {
        self.keys.contains_key(&key)
    }
}

/// The reasoning an assistant turn carries back: `reasoning_content` (DeepSeek's field, and the one this server sends)
/// or the `reasoning` alias the message carries next to it, so a client that keeps either is not refused; on the
/// Messages API the conversion marks a `redacted_thinking` block with `reasoning_redacted` (the client passed back what
/// it could not decode). A ` thinking…</think>` block at the start of `content` is already reasoning by now
/// (`normalize_messages`).
fn reasoning_present(m: &Val) -> bool {
    ["reasoning_content", "reasoning"]
        .iter()
        .any(|k| m.get(k).and_then(|v| v.as_str()).map(|t| !t.is_empty()).unwrap_or(false))
        || m.get("reasoning_redacted").and_then(|v| v.as_bool()) == Some(true)
}

/// The one rule of both APIs (issue #115, section B), on the unified message list: in a request whose thinking is on —
/// with or without tools — an assistant turn must carry its reasoning when it holds a tool call the server marked
/// (`call_r…` / `toolu_r…`), or when it holds no tool call and this server remembers it (`Remembered`). A turn that
/// reasoned nothing is never marked and never remembered, so it always passes. `index_of[i]` is the index of unified
/// message `i` in the request's own `messages`; `messages_api` picks the wording of the 400.
pub fn check_reasoning(messages: &[Val], index_of: &[usize], remembered: &Remembered, messages_api: bool) -> Result<(), ApiError> {
    let mut before = 0u64;
    for (i, m) in messages.iter().enumerate() {
        if m.get("role").and_then(|r| r.as_str()) == Some("assistant") {
            let calls = m.get("tool_calls").and_then(|c| c.as_arr()).unwrap_or(&[]);
            let marked = calls
                .iter()
                .any(|c| c.get("id").and_then(|id| id.as_str()).map(id_requires_reasoning).unwrap_or(false));
            // (b) a turn with no tool call shows that it reasoned by its key, not by an id
            let required = marked || (calls.is_empty() && remembered.contains(turn_key(before, &message_text(m))));
            if required && !reasoning_present(m) {
                let at = index_of.get(i).copied().unwrap_or(i);
                let message = if messages_api {
                    format!("messages.{}.content: {}", at, MESSAGES_THINKING_MISSING)
                } else {
                    format!("messages.{}: {}", at, CHAT_REASONING_MISSING)
                };
                return Err(ApiError::bad("invalid_request_error", message));
            }
        }
        // the running digest, so the check reads the history once (`turn_key_at` computes the same key)
        before = message_digest(before, m);
    }
    Ok(())
}

/// An OpenAI chat completions request (`POST /v1/chat/completions`).
pub fn openai_request(body: &Val, default_effort: &str, remembered: &Remembered) -> Result<ApiRequest, ApiError> {
    let messages = match body.get("messages").and_then(|m| m.as_arr()) {
        Some(m) if !m.is_empty() => normalize_messages(m).map_err(template_error)?,
        _ => return Err(ApiError::bad("invalid_request_error", "missing 'messages'".to_string())),
    };
    let tools: Vec<Val> = match body.get("tools") {
        None | Some(Val::Null) => Vec::new(),
        Some(Val::Arr(items)) => items.clone(),
        Some(_) => return Err(ApiError::bad("invalid_request_error", "'tools' must be an array".to_string())),
    };
    let choice = parse_tool_choice(body.get("tool_choice"), &tools)?;
    let (effort, preserve_thinking) = template_settings(body, default_effort)?;
    let thinking = effort != "off";
    // issue #115, section B: every earlier assistant turn that was produced with thinking on must come back with its
    // reasoning - in a request that carries tools and in one that does not
    if thinking {
        let index_of: Vec<usize> = (0..messages.len()).collect();
        check_reasoning(&messages, &index_of, remembered, false)?;
    }
    // `max_completion_tokens` wins over `max_tokens`; a value that is not a positive integer is ignored, as before
    let max_tokens = body
        .get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
        .and_then(|v| v.as_i64())
        .filter(|n| *n > 0)
        .map(|n| n as usize)
        .unwrap_or_else(|| default_max_tokens(thinking));
    let stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let include_usage = body
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let model = body.get("model").and_then(|v| v.as_str()).map(|m| m.to_string());
    Ok(ApiRequest {
        pass_tools: tools_for_choice(&tools, &choice),
        messages,
        tools,
        choice,
        thinking,
        effort,
        preserve_thinking,
        stops: parse_stops(body.get("stop")),
        stream,
        include_usage,
        max_tokens,
        sampling: resolve_sampling(body, thinking),
        model,
    })
}

/// An Anthropic Messages request (`POST /v1/messages`), converted into the same message list (decision 1).
pub fn anthropic_request(body: &Val, default_effort: &str, remembered: &Remembered) -> Result<ApiRequest, ApiError> {
    let mut req = anthropic_parts(body, default_effort, remembered)?;
    req.max_tokens = anthropic_max_tokens(body, req.thinking)?;
    Ok(req)
}

/// The prompt of a `POST /v1/messages/count_tokens` body (no `max_tokens` there). The reasoning rule is the same:
/// `count_tokens` parses a body the way `/v1/messages` does, so it refuses a dropped thinking block too.
pub fn anthropic_prompt(body: &Val, default_effort: &str, remembered: &Remembered) -> Result<String, ApiError> {
    let req = anthropic_parts(body, default_effort, remembered)?;
    render_request(&req).map_err(template_error)
}

/// The index of a unified message the request's own `messages` does not number: the `system` field. The check only
/// ever names assistant turns, which always come from `messages`, so this is never read.
const NO_REQUEST_INDEX: usize = usize::MAX;

fn anthropic_parts(body: &Val, default_effort: &str, remembered: &Remembered) -> Result<ApiRequest, ApiError> {
    let mut messages: Vec<Val> = Vec::new();
    // the request's own index of every unified message the conversion builds (issue #115, decision 2), so the 400
    // names the turn the client sent
    let mut index_of: Vec<usize> = Vec::new();
    match body.get("system") {
        None | Some(Val::Null) => {}
        Some(Val::Str(text)) => {
            if !text.is_empty() {
                messages.push(obj(vec![("role", s("system")), ("content", s(text))]));
            }
        }
        Some(Val::Arr(blocks)) => {
            let mut parts = Vec::new();
            for (i, b) in blocks.iter().enumerate() {
                match b.get("type").and_then(|t| t.as_str()) {
                    Some("text") => parts.push(obj(vec![("type", s("text")), ("text", s(&text_field(b)))])),
                    other => {
                        return Err(ApiError::bad(
                            "invalid_request_error",
                            format!("system.{}: unsupported content block type {}", i, other.unwrap_or("null")),
                        ))
                    }
                }
            }
            if !parts.is_empty() {
                messages.push(obj(vec![("role", s("system")), ("content", Val::Arr(parts))]));
            }
        }
        Some(_) => {
            return Err(ApiError::bad(
                "invalid_request_error",
                "'system' must be a string or an array of text blocks".to_string(),
            ))
        }
    }
    if !messages.is_empty() {
        // the `system` field is not one of the request's `messages`
        index_of.push(NO_REQUEST_INDEX);
    }
    let list = match body.get("messages").and_then(|m| m.as_arr()) {
        Some(m) if !m.is_empty() => m,
        _ => return Err(ApiError::bad("invalid_request_error", "messages: Field required".to_string())),
    };
    for (i, m) in list.iter().enumerate() {
        let role = m.get("role").and_then(|r| r.as_str()).ok_or_else(|| {
            ApiError::bad("invalid_request_error", format!("messages.{}: missing 'role'", i))
        })?;
        match role {
            "user" => anthropic_user_turn(m, i, &mut messages)?,
            "assistant" => anthropic_assistant_turn(m, i, &mut messages)?,
            // a system message between turns (issue #106, section E) becomes a system turn at its place
            "system" => anthropic_system_turn(m, i, &mut messages)?,
            other => {
                return Err(ApiError::bad(
                    "invalid_request_error",
                    format!(
                        "messages.{}: unexpected role {}; only user, assistant and system are allowed in messages",
                        i, other
                    ),
                ))
            }
        }
        // one request turn can build several unified messages (a user turn with tool results builds a `tool` message
        // per result); all of them are the request's message `i`
        while index_of.len() < messages.len() {
            index_of.push(i);
        }
    }
    let tools: Vec<Val> = anthropic_tools(body.get("tools"))?;
    let choice = parse_tool_choice(body.get("tool_choice"), &tools)?;
    let effort = anthropic_effort(body, default_effort)?;
    let preserve_thinking = resolve_preserve_thinking(body.get("preserve_thinking")).map_err(template_error)?;
    let thinking = effort != "off";
    // issue #115, section B: the same rule as the chat side, on the unified list. The conversion above kept every
    // thinking block's text (and marked a redacted one), so a dropped block is visible here.
    if thinking {
        check_reasoning(&messages, &index_of, remembered, true)?;
    }
    let stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    Ok(ApiRequest {
        messages,
        pass_tools: tools_for_choice(&tools, &choice),
        tools,
        choice,
        thinking,
        effort,
        preserve_thinking,
        stops: parse_stops(body.get("stop_sequences")),
        stream,
        include_usage: false,
        max_tokens: default_max_tokens(thinking),
        sampling: resolve_sampling(body, thinking),
        model: body.get("model").and_then(|v| v.as_str()).map(|m| m.to_string()),
    })
}

/// The output limit of a Messages request (issue #106, section B): optional now, with section B's default; a value the
/// request does send must be a positive integer.
fn anthropic_max_tokens(body: &Val, thinking: bool) -> Result<usize, ApiError> {
    match body.get("max_tokens") {
        None | Some(Val::Null) => Ok(default_max_tokens(thinking)),
        Some(v) => match v.as_i64() {
            Some(n) if n > 0 => Ok(n as usize),
            _ => Err(ApiError::bad("invalid_request_error", "max_tokens: must be a positive integer".to_string())),
        },
    }
}

fn anthropic_user_turn(m: &Val, i: usize, out: &mut Vec<Val>) -> Result<(), ApiError> {
    match m.get("content") {
        Some(Val::Str(text)) => {
            out.push(obj(vec![("role", s("user")), ("content", s(text))]));
            Ok(())
        }
        Some(Val::Arr(blocks)) => {
            let mut results: Vec<Val> = Vec::new();
            let mut parts: Vec<Val> = Vec::new();
            for (j, b) in blocks.iter().enumerate() {
                match b.get("type").and_then(|t| t.as_str()) {
                    Some("text") => parts.push(obj(vec![("type", s("text")), ("text", s(&text_field(b)))])),
                    Some("image") => parts.push(obj(vec![("type", s("image"))])),
                    Some("tool_result") => {
                        let id = b.get("tool_use_id").and_then(|v| v.as_str()).ok_or_else(|| {
                            ApiError::bad(
                                "invalid_request_error",
                                format!("messages.{}.content.{}: tool_result has no tool_use_id", i, j),
                            )
                        })?;
                        let content = match b.get("content") {
                            Some(Val::Str(text)) => s(text),
                            Some(Val::Arr(items)) => Val::Arr(anthropic_tool_result_parts(items)),
                            None | Some(Val::Null) => s(""),
                            Some(_) => {
                                return Err(ApiError::bad(
                                    "invalid_request_error",
                                    format!("messages.{}.content.{}: unsupported tool_result content", i, j),
                                ))
                            }
                        };
                        results.push(obj(vec![("role", s("tool")), ("tool_call_id", s(id)), ("content", content)]));
                    }
                    other => {
                        return Err(ApiError::bad(
                            "invalid_request_error",
                            format!(
                                "messages.{}.content.{}: unsupported content block type {}",
                                i,
                                j,
                                other.unwrap_or("null")
                            ),
                        ))
                    }
                }
            }
            let has_results = !results.is_empty();
            for r in results {
                out.push(r);
            }
            if !parts.is_empty() {
                out.push(obj(vec![("role", s("user")), ("content", Val::Arr(parts))]));
            } else if !has_results {
                return Err(ApiError::bad(
                    "invalid_request_error",
                    format!("messages.{}: user turn has no content", i),
                ));
            }
            Ok(())
        }
        None | Some(Val::Null) => Err(ApiError::bad(
            "invalid_request_error",
            format!("messages.{}: missing 'content'", i),
        )),
        Some(_) => Err(ApiError::bad(
            "invalid_request_error",
            format!("messages.{}: 'content' must be a string or an array of blocks", i),
        )),
    }
}

/// The blocks of a `tool_result`'s content array (issue #106, section E): text and images are rendered, and a block
/// the server cannot render (`tool_reference`, a document, ...) is skipped instead of refused.
fn anthropic_tool_result_parts(items: &[Val]) -> Vec<Val> {
    let mut parts = Vec::new();
    for b in items {
        match b.get("type").and_then(|t| t.as_str()) {
            Some("text") => parts.push(obj(vec![("type", s("text")), ("text", s(&text_field(b)))])),
            Some("image") => parts.push(obj(vec![("type", s("image"))])),
            _ => {}
        }
    }
    parts
}

fn anthropic_assistant_turn(m: &Val, i: usize, out: &mut Vec<Val>) -> Result<(), ApiError> {
    match m.get("content") {
        Some(Val::Str(text)) => {
            out.push(obj(vec![("role", s("assistant")), ("content", s(text))]));
            Ok(())
        }
        Some(Val::Arr(blocks)) => {
            let mut text = String::new();
            let mut reasoning = String::new();
            let mut calls: Vec<Val> = Vec::new();
            let mut redacted = false;
            for (j, b) in blocks.iter().enumerate() {
                match b.get("type").and_then(|t| t.as_str()) {
                    Some("text") => text.push_str(&text_field(b)),
                    Some("thinking") => reasoning.push_str(b.get("thinking").and_then(|t| t.as_str()).unwrap_or("")),
                    // A redacted thinking block is encrypted text the model cannot read; it is not replayable. The turn
                    // still carried reasoning, so the check must not refuse it (issue #115, section B).
                    Some("redacted_thinking") => redacted = true,
                    Some("tool_use") => {
                        let name = b.get("name").and_then(|n| n.as_str()).ok_or_else(|| {
                            ApiError::bad(
                                "invalid_request_error",
                                format!("messages.{}.content.{}: tool_use has no name", i, j),
                            )
                        })?;
                        let id = b.get("id").and_then(|n| n.as_str()).unwrap_or("");
                        let input = match b.get("input") {
                            Some(Val::Obj(_)) => b.get("input").cloned().unwrap_or(Val::Null),
                            None | Some(Val::Null) => Val::Obj(vec![]),
                            Some(_) => {
                                return Err(ApiError::bad(
                                    "invalid_request_error",
                                    format!("messages.{}.content.{}: tool_use input must be an object", i, j),
                                ))
                            }
                        };
                        calls.push(obj(vec![
                            ("id", s(id)),
                            ("type", s("function")),
                            ("function", obj(vec![("name", s(name)), ("arguments", input)])),
                        ]));
                    }
                    other => {
                        return Err(ApiError::bad(
                            "invalid_request_error",
                            format!(
                                "messages.{}.content.{}: unsupported content block type {}",
                                i,
                                j,
                                other.unwrap_or("null")
                            ),
                        ))
                    }
                }
            }
            let mut fields = vec![("role", s("assistant")), ("content", s(&text))];
            if !reasoning.is_empty() {
                fields.push(("reasoning_content", s(&reasoning)));
            }
            if redacted {
                fields.push(("reasoning_redacted", Val::Bool(true)));
            }
            if !calls.is_empty() {
                fields.push(("tool_calls", Val::Arr(calls)));
            }
            out.push(obj(fields));
            Ok(())
        }
        None | Some(Val::Null) => Err(ApiError::bad(
            "invalid_request_error",
            format!("messages.{}: missing 'content'", i),
        )),
        Some(_) => Err(ApiError::bad(
            "invalid_request_error",
            format!("messages.{}: 'content' must be a string or an array of blocks", i),
        )),
    }
}

/// A `system` message between turns (issue #106, section E): a string or an array of text blocks. `cache_control` is
/// ignored and a block the server cannot render (a `tool_addition`, ...) is skipped, not refused.
fn anthropic_system_turn(m: &Val, i: usize, out: &mut Vec<Val>) -> Result<(), ApiError> {
    match m.get("content") {
        Some(Val::Str(text)) => {
            if !text.is_empty() {
                out.push(obj(vec![("role", s("system")), ("content", s(text))]));
            }
            Ok(())
        }
        Some(Val::Arr(blocks)) => {
            let mut parts = Vec::new();
            for b in blocks {
                if b.get("type").and_then(|t| t.as_str()) == Some("text") {
                    parts.push(obj(vec![("type", s("text")), ("text", s(&text_field(b)))]));
                }
            }
            if !parts.is_empty() {
                out.push(obj(vec![("role", s("system")), ("content", Val::Arr(parts))]));
            }
            Ok(())
        }
        None | Some(Val::Null) => Err(ApiError::bad(
            "invalid_request_error",
            format!("messages.{}: missing 'content'", i),
        )),
        Some(_) => Err(ApiError::bad(
            "invalid_request_error",
            format!("messages.{}: 'content' must be a string or an array of blocks", i),
        )),
    }
}

/// Anthropic tools (`{name, description, input_schema}`) as the OpenAI shape the template reads (issue #106,
/// section E): an entry with no `type` or with `type: "custom"` is a client tool, `defer_loading`, `strict` and
/// `cache_control` are ignored and every client tool is offered; an entry with any other `type` is a server tool
/// (web search, code execution, tool search, ...) and is not offered to the model.
fn anthropic_tools(v: Option<&Val>) -> Result<Vec<Val>, ApiError> {
    match v {
        None | Some(Val::Null) => Ok(Vec::new()),
        Some(Val::Arr(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for t in items {
                // an OpenAI-shaped tool passes through; an Anthropic one is {name, description, input_schema}
                if has_field(t, "function") {
                    out.push(t.clone());
                    continue;
                }
                match t.get("type").and_then(|ty| ty.as_str()) {
                    None | Some("custom") => {}
                    Some(_) => continue,
                }
                let name = t.get("name").and_then(|n| n.as_str()).ok_or_else(|| {
                    ApiError::bad("invalid_request_error", "tools: every tool needs a 'name'".to_string())
                })?;
                let mut fields = vec![("name", s(name))];
                if let Some(d) = t.get("description") {
                    fields.push(("description", d.clone()));
                }
                let schema = match t.get("input_schema") {
                    Some(v) => v.clone(),
                    None => obj(vec![("type", s("object")), ("properties", Val::Obj(vec![]))]),
                };
                fields.push(("parameters", schema));
                out.push(obj(vec![("type", s("function")), ("function", obj(fields))]));
            }
            Ok(out)
        }
        Some(_) => Err(ApiError::bad("invalid_request_error", "'tools' must be an array".to_string())),
    }
}

// =====================================================================================================================
// 5. Responses: the OpenAI chat format and the Anthropic Messages API
// =====================================================================================================================

fn obj(f: Vec<(&str, Val)>) -> Val {
    Val::Obj(f.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

fn s(text: &str) -> Val {
    Val::Str(text.to_string())
}

fn n(v: usize) -> Val {
    Val::Num(v as f64)
}

/// The `system_fingerprint` every OpenAI response carries (issue #106, decision 5): one constant, so a client can tell
/// this server's configuration apart from another's.
pub const SYSTEM_FINGERPRINT: &str = "fp_strata8gb_qwen4";

/// What a stream chunk's `usage` field is (issue #106, decision 3): not sent, `null` (with
/// `stream_options.include_usage` on a chunk that is not the last), or the usage object (the last chunk).
#[derive(Clone, Debug, PartialEq)]
pub enum UsageField {
    Absent,
    Null,
    Value(Val),
}

/// A streaming delta that carries reasoning: both field names (decision 9).
pub fn openai_reasoning_delta(text: &str) -> Val {
    obj(vec![("reasoning_content", s(text)), ("reasoning", s(text))])
}

pub fn openai_content_delta(text: &str) -> Val {
    obj(vec![("content", s(text))])
}

/// The first delta of a stream: the role, with the empty content DeepSeek's example opens with.
pub fn openai_role_delta() -> Val {
    obj(vec![("role", s("assistant")), ("content", s(""))])
}

/// One finished tool call as the two stream deltas DeepSeek sends (issue #106, section C): the first carries the
/// index, id, type and name with empty arguments, the second the arguments.
pub fn openai_tool_deltas(call: &ToolCall, index: usize) -> [Val; 2] {
    let first = obj(vec![(
        "tool_calls",
        Val::Arr(vec![obj(vec![
            ("index", n(index)),
            ("id", s(&call.id)),
            ("type", s("function")),
            ("function", obj(vec![("name", s(&call.name)), ("arguments", s(""))])),
        ])]),
    )]);
    let second = obj(vec![(
        "tool_calls",
        Val::Arr(vec![obj(vec![
            ("index", n(index)),
            ("function", obj(vec![("arguments", s(&call.arguments_json()))])),
        ])]),
    )]);
    [first, second]
}

pub fn openai_tool_calls(calls: &[ToolCall]) -> Val {
    Val::Arr(
        calls
            .iter()
            .map(|c| {
                obj(vec![
                    ("id", s(&c.id)),
                    ("type", s("function")),
                    ("function", obj(vec![("name", s(&c.name)), ("arguments", s(&c.arguments_json()))])),
                ])
            })
            .collect(),
    )
}

/// The `message` of a chat completion: `content` is null when the answer is only tool calls.
pub fn openai_message(reasoning: &str, content: &str, calls: &[ToolCall]) -> Val {
    let mut fields = vec![("role", s("assistant"))];
    if calls.is_empty() || !content.is_empty() {
        fields.push(("content", s(content)));
    } else {
        fields.push(("content", Val::Null));
    }
    if !reasoning.is_empty() {
        fields.push(("reasoning_content", s(reasoning)));
        fields.push(("reasoning", s(reasoning)));
    }
    if !calls.is_empty() {
        fields.push(("tool_calls", openai_tool_calls(calls)));
    }
    obj(fields)
}

/// One `chat.completion.chunk` frame (issue #106, section C); `finish` is None while the stream runs.
pub fn openai_chunk(id: &str, created: u64, model: &str, delta: Val, finish: Option<&str>, usage: &UsageField) -> Val {
    let mut fields = vec![
        ("id", s(id)),
        ("object", s("chat.completion.chunk")),
        ("created", Val::Num(created as f64)),
        ("model", s(model)),
        ("system_fingerprint", s(SYSTEM_FINGERPRINT)),
        (
            "choices",
            Val::Arr(vec![obj(vec![
                ("index", n(0)),
                ("delta", delta),
                ("logprobs", Val::Null),
                ("finish_reason", finish.map(s).unwrap_or(Val::Null)),
            ])]),
        ),
    ];
    match usage {
        UsageField::Absent => {}
        UsageField::Null => fields.push(("usage", Val::Null)),
        UsageField::Value(v) => fields.push(("usage", v.clone())),
    }
    obj(fields)
}

/// A whole chat completion (issue #106, section C).
pub fn openai_completion(id: &str, created: u64, model: &str, message: Val, finish: &str, usage: Val, timings: Val) -> Val {
    obj(vec![
        ("id", s(id)),
        ("object", s("chat.completion")),
        ("created", Val::Num(created as f64)),
        ("model", s(model)),
        (
            "choices",
            Val::Arr(vec![obj(vec![
                ("index", n(0)),
                ("message", message),
                ("logprobs", Val::Null),
                ("finish_reason", s(finish)),
            ])]),
        ),
        ("usage", usage),
        ("system_fingerprint", s(SYSTEM_FINGERPRINT)),
        ("timings", timings),
    ])
}

/// The OpenAI usage object (issue #106, section C): DeepSeek's cache fields (this server caches nothing, so every
/// prompt token is a miss), `cached_tokens` at the top level for Studio, and the reasoning token count.
pub fn openai_usage(prompt_tokens: usize, completion_tokens: usize, reasoning_tokens: usize) -> Val {
    obj(vec![
        ("prompt_tokens", n(prompt_tokens)),
        ("completion_tokens", n(completion_tokens)),
        ("total_tokens", n(prompt_tokens + completion_tokens)),
        (
            "prompt_tokens_details",
            obj(vec![
                ("cached_tokens", n(0)),
                ("prompt_cache_hit_tokens", n(0)),
                ("prompt_cache_miss_tokens", n(prompt_tokens)),
            ]),
        ),
        ("prompt_cache_hit_tokens", n(0)),
        ("prompt_cache_miss_tokens", n(prompt_tokens)),
        ("cached_tokens", n(0)),
        ("completion_tokens_details", obj(vec![("reasoning_tokens", n(reasoning_tokens))])),
    ])
}

/// The timing fields this server has always added to its OpenAI usage objects, in their order.
pub fn add_usage_timings(usage: &mut Val, prefill_seconds: f64, decode_seconds: f64, decode_tokens_per_second: f64, prefill_tokens_per_second: f64) {
    if let Val::Obj(fields) = usage {
        fields.push(("prefill_seconds".to_string(), Val::Num(prefill_seconds)));
        fields.push(("decode_seconds".to_string(), Val::Num(decode_seconds)));
        fields.push(("decode_tokens_per_second".to_string(), Val::Num(decode_tokens_per_second)));
        fields.push(("prefill_tokens_per_second".to_string(), Val::Num(prefill_tokens_per_second)));
    }
}

/// One OpenAI-shaped SSE frame: `data: <json>` and a blank line.
pub fn openai_frame(v: &Val) -> String {
    let mut out = String::from("data: ");
    json::write_compact(v, false, &mut out);
    out.push_str("\n\n");
    out
}

/// One Anthropic-shaped SSE frame: `event: <type>`, `data: <json>` and a blank line.
pub fn anthropic_frame(v: &Val) -> String {
    let mut out = String::from("event: ");
    out.push_str(anthropic_event_name(v));
    out.push_str("\ndata: ");
    json::write_compact(v, false, &mut out);
    out.push_str("\n\n");
    out
}

/// Anthropic's `content` array (decision 7): a `thinking` block when thinking was on and reasoning came, then a `text`
/// block when there is text, then one `tool_use` block per call.
pub fn anthropic_content(thinking: bool, reasoning: &str, content: &str, calls: &[ToolCall]) -> Val {
    let mut blocks = Vec::new();
    if thinking && !reasoning.is_empty() {
        blocks.push(obj(vec![
            ("type", s("thinking")),
            ("thinking", s(reasoning)),
            ("signature", s(THINKING_SIGNATURE)),
        ]));
    }
    if !content.is_empty() {
        blocks.push(obj(vec![("type", s("text")), ("text", s(content))]));
    }
    for c in calls {
        blocks.push(obj(vec![
            ("type", s("tool_use")),
            ("id", s(&c.id)),
            ("name", s(&c.name)),
            ("input", c.arguments.clone()),
        ]));
    }
    Val::Arr(blocks)
}

/// The Anthropic usage object (issue #106, section D): the cache fields are 0 (this server caches nothing),
/// `output_tokens_details.thinking_tokens` is present when thinking was enabled, and the tier is `standard`.
pub fn anthropic_usage(input_tokens: usize, output_tokens: usize, thinking_tokens: Option<usize>) -> Val {
    let mut fields = vec![
        ("input_tokens", n(input_tokens)),
        ("cache_creation_input_tokens", n(0)),
        ("cache_read_input_tokens", n(0)),
        ("output_tokens", n(output_tokens)),
    ];
    if let Some(r) = thinking_tokens {
        fields.push(("output_tokens_details", obj(vec![("thinking_tokens", n(r))])));
    }
    fields.push(("service_tier", s("standard")));
    obj(fields)
}

/// A whole Anthropic message (issue #106, section D).
pub fn anthropic_message(
    id: &str,
    model: &str,
    content: Val,
    stop_reason: &str,
    stop_sequence: Option<&str>,
    usage: Val,
) -> Val {
    obj(vec![
        ("id", s(id)),
        ("type", s("message")),
        ("role", s("assistant")),
        ("model", s(model)),
        ("content", content),
        ("stop_reason", s(stop_reason)),
        ("stop_sequence", stop_sequence.map(s).unwrap_or(Val::Null)),
        ("usage", usage),
    ])
}

/// `message_start`: the message with no content, no stop reason and the usage at 0 output tokens.
pub fn anthropic_message_start(id: &str, model: &str, usage: Val) -> Val {
    obj(vec![
        ("type", s("message_start")),
        (
            "message",
            obj(vec![
                ("id", s(id)),
                ("type", s("message")),
                ("role", s("assistant")),
                ("model", s(model)),
                ("content", Val::Arr(vec![])),
                ("stop_reason", Val::Null),
                ("stop_sequence", Val::Null),
                ("usage", usage),
            ]),
        ),
    ])
}

/// The `ping` event (issue #106, section D: one right after `message_start`).
pub fn anthropic_ping() -> Val {
    obj(vec![("type", s("ping"))])
}

/// The events that open an Anthropic stream, in order: `message_start`, then one `ping`.
pub fn anthropic_stream_head(id: &str, model: &str, usage: Val) -> Vec<Val> {
    vec![anthropic_message_start(id, model, usage), anthropic_ping()]
}

pub fn anthropic_block_start(index: usize, block: Val) -> Val {
    obj(vec![("type", s("content_block_start")), ("index", n(index)), ("content_block", block)])
}

pub fn anthropic_block_delta(index: usize, delta: Val) -> Val {
    obj(vec![("type", s("content_block_delta")), ("index", n(index)), ("delta", delta)])
}

pub fn anthropic_block_stop(index: usize) -> Val {
    obj(vec![("type", s("content_block_stop")), ("index", n(index))])
}

/// `message_delta`: the stop reason, and the whole usage object of the message with the final output count.
pub fn anthropic_message_delta(stop_reason: &str, stop_sequence: Option<&str>, usage: Val) -> Val {
    obj(vec![
        ("type", s("message_delta")),
        (
            "delta",
            obj(vec![
                ("stop_reason", s(stop_reason)),
                ("stop_sequence", stop_sequence.map(s).unwrap_or(Val::Null)),
            ]),
        ),
        ("usage", usage),
    ])
}

pub fn anthropic_message_stop() -> Val {
    obj(vec![("type", s("message_stop"))])
}

/// Anthropic's `{"input_tokens": N}` for `POST /v1/messages/count_tokens`.
pub fn token_count(input_tokens: usize) -> Val {
    obj(vec![("input_tokens", n(input_tokens))])
}

/// Anthropic's `/v1/models` list.
pub fn anthropic_model_list(id: &str, created_at: &str) -> Val {
    let m = anthropic_model(id, created_at);
    obj(vec![
        ("data", Val::Arr(vec![m])),
        ("has_more", Val::Bool(false)),
        ("first_id", s(id)),
        ("last_id", s(id)),
    ])
}

pub fn anthropic_model(id: &str, created_at: &str) -> Val {
    obj(vec![("type", s("model")), ("id", s(id)), ("display_name", s(id)), ("created_at", s(created_at))])
}

/// The stream events of one Anthropic message, in Anthropic's order (decision 7): `message_start`, then per block
/// `content_block_start`, its deltas, `content_block_stop`, then `message_delta` and `message_stop`.
pub struct AnthropicStream {
    next: usize,
    open: Option<usize>,
    kind: Option<&'static str>,
}

impl AnthropicStream {
    pub fn new() -> AnthropicStream {
        AnthropicStream { next: 0, open: None, kind: None }
    }

    fn close(&mut self, out: &mut Vec<Val>) {
        if let Some(i) = self.open.take() {
            if self.kind == Some("thinking") {
                out.push(anthropic_block_delta(
                    i,
                    obj(vec![("type", s("signature_delta")), ("signature", s(THINKING_SIGNATURE))]),
                ));
            }
            self.kind = None;
            out.push(anthropic_block_stop(i));
        }
    }

    fn open(&mut self, kind: &'static str, block: Val, out: &mut Vec<Val>) -> usize {
        if self.kind == Some(kind) {
            if let Some(i) = self.open {
                return i;
            }
        }
        self.close(out);
        let i = self.next;
        self.next += 1;
        self.open = Some(i);
        self.kind = Some(kind);
        out.push(anthropic_block_start(i, block));
        i
    }

    pub fn reasoning(&mut self, text: &str) -> Vec<Val> {
        let mut out = Vec::new();
        if text.is_empty() {
            return out;
        }
        let i = self.open(
            "thinking",
            obj(vec![("type", s("thinking")), ("thinking", s("")), ("signature", s(""))]),
            &mut out,
        );
        out.push(anthropic_block_delta(i, obj(vec![("type", s("thinking_delta")), ("thinking", s(text))])));
        out
    }

    pub fn content(&mut self, text: &str) -> Vec<Val> {
        let mut out = Vec::new();
        if text.is_empty() {
            return out;
        }
        let i = self.open("text", obj(vec![("type", s("text")), ("text", s(""))]), &mut out);
        out.push(anthropic_block_delta(i, obj(vec![("type", s("text_delta")), ("text", s(text))])));
        out
    }

    pub fn tool_call(&mut self, call: &ToolCall) -> Vec<Val> {
        let mut out = Vec::new();
        self.close(&mut out);
        let i = self.next;
        self.next += 1;
        out.push(anthropic_block_start(
            i,
            obj(vec![
                ("type", s("tool_use")),
                ("id", s(&call.id)),
                ("name", s(&call.name)),
                ("input", Val::Obj(vec![])),
            ]),
        ));
        out.push(anthropic_block_delta(
            i,
            obj(vec![("type", s("input_json_delta")), ("partial_json", s(&call.arguments_json()))]),
        ));
        out.push(anthropic_block_stop(i));
        out
    }

    pub fn finish(&mut self, stop_reason: &str, stop_sequence: Option<&str>, usage: Val) -> Vec<Val> {
        let mut out = Vec::new();
        self.close(&mut out);
        out.push(anthropic_message_delta(stop_reason, stop_sequence, usage));
        out.push(anthropic_message_stop());
        out
    }
}

/// The event name of an Anthropic stream event (`"content_block_delta"`), for the `event:` line.
pub fn anthropic_event_name(v: &Val) -> &str {
    v.get("type").and_then(|t| t.as_str()).unwrap_or("message")
}

/// An ISO-8601 UTC timestamp (`2026-12-06T14:30:00Z`) from a Unix time, for Anthropic's model objects.
pub fn iso8601(unix: u64) -> String {
    let days = (unix / 86_400) as i64;
    let secs = unix % 86_400;
    // Howard Hinnant's civil_from_days
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        y,
        m,
        d,
        secs / 3600,
        (secs % 3600) / 60,
        secs % 60
    )
}

// =====================================================================================================================
// Unit tests
// =====================================================================================================================

#[cfg(test)]
mod tests {
    use super::*;

    const GOLDEN: &str = include_str!("../tests/fixtures/qwen4_api/golden.json");

    fn compact(v: &Val) -> String {
        let mut out = String::new();
        json::write_compact(v, false, &mut out);
        out
    }

    fn parse(text: &str) -> Val {
        json::parse(text).unwrap_or_else(|e| panic!("bad test JSON {:?}: {}", text, e))
    }

    /// A table on which this server remembered no turn: what a fresh server has, and what most tests need.
    fn no_turns() -> Remembered {
        Remembered::new(0)
    }

    fn goldens() -> Vec<Val> {
        json::parse(GOLDEN).expect("golden.json parses").as_arr().expect("golden.json is an array").to_vec()
    }

    // ---------- 1. the template and tojson ----------

    #[test]
    fn goldens_render_byte_identical() {
        let mut seen = 0;
        let mut errors = 0;
        for g in goldens() {
            let name = g.get("name").and_then(|v| v.as_str()).unwrap_or("?");
            let messages = g.get("messages").and_then(|v| v.as_arr()).expect("messages");
            let tools = match g.get("tools") {
                Some(Val::Arr(a)) => Some(a.as_slice()),
                _ => None,
            };
            let settings = g.get("settings").expect("settings");
            let effort = resolve_effort(settings.get("enable_thinking"), settings.get("reasoning_effort"), "high");
            let preserve = resolve_preserve_thinking(settings.get("preserve_thinking"));
            let rendered = effort.and_then(|e| preserve.and_then(|p| render_template(messages, tools, &e, p)));
            match (g.get("error").and_then(|v| v.as_str()), rendered) {
                (Some(want), Err(got)) => {
                    assert_eq!(got, want, "golden {} error", name);
                    errors += 1;
                }
                (Some(want), Ok(prompt)) => panic!("golden {}: expected error {:?}, rendered {:?}", name, want, prompt),
                (None, Err(e)) => panic!("golden {}: unexpected error {}", name, e),
                (None, Ok(prompt)) => {
                    let want = g.get("prompt").and_then(|v| v.as_str()).expect("prompt");
                    if prompt != want {
                        let a = prompt.as_bytes();
                        let b = want.as_bytes();
                        let at = a.iter().zip(b.iter()).position(|(x, y)| x != y);
                        panic!(
                            "golden {} prompt: len {} vs {}, first difference at {:?}, left {:?} right {:?}",
                            name,
                            a.len(),
                            b.len(),
                            at,
                            at.map(|i| String::from_utf8_lossy(&a[i.saturating_sub(20)..(i + 20).min(a.len())]).to_string()),
                            at.map(|i| String::from_utf8_lossy(&b[i.saturating_sub(20)..(i + 20).min(b.len())]).to_string())
                        );
                    }
                }
            }
            seen += 1;
        }
        assert_eq!(seen, 82, "22 hand-written cases and 60 random ones");
        assert_eq!(errors, 8);
    }

    #[test]
    fn tojson_is_jinja_tojson() {
        let v = parse(r#"{"b": 1, "a": "<&>'", "c": [1, 2.5, true, null], "d": "Zürich"}"#);
        assert_eq!(tojson(&v), r#"{"a": "\u003c\u0026\u003e\u0027", "b": 1, "c": [1, 2.5, true, null], "d": "Z\u00fcrich"}"#);
        assert_eq!(tojson(&parse(r#""😀""#)), r#""\ud83d\ude00""#);
        assert_eq!(tojson(&parse("{}")), "{}");
        assert_eq!(tojson(&parse("[]")), "[]");
        assert_eq!(tojson(&parse("3.0")), "3");
        assert_eq!(tojson(&parse("0.1")), "0.1");
        assert_eq!(tojson(&parse("-7")), "-7");
        assert_eq!(tojson(&parse("1.5e-9")), "1.5e-09");
    }

    #[test]
    fn tojson_escapes_controls_like_python() {
        let v = Val::Str("a\tb\nc\x01d\x7fe/f".to_string());
        assert_eq!(tojson(&v), r#""a\tb\nc\u0001d\u007fe/f""#);
    }

    #[test]
    fn effort_rules_are_the_templates() {
        assert_eq!(resolve_effort(None, None, "odd").unwrap(), "off");
        assert_eq!(resolve_effort(None, None, "high").unwrap(), "high");
        assert_eq!(resolve_effort(None, Some(&s("low")), "off").unwrap(), "low");
        assert_eq!(resolve_effort(Some(&Val::Bool(true)), None, "off").unwrap(), "high");
        assert_eq!(resolve_effort(Some(&Val::Bool(false)), None, "high").unwrap(), "off");
        assert_eq!(
            resolve_effort(Some(&Val::Bool(true)), Some(&s("off")), "off").unwrap_err(),
            "Conflicting thinking settings: enable_thinking=true with reasoning_effort=off."
        );
        assert_eq!(
            resolve_effort(Some(&Val::Bool(false)), Some(&s("high")), "off").unwrap_err(),
            "Conflicting thinking settings: enable_thinking=false with reasoning_effort=high."
        );
        assert_eq!(
            resolve_effort(None, Some(&s("medium")), "off").unwrap_err(),
            "Unexpected reasoning effort medium. Supported efforts are xhigh, high, low and off."
        );
        assert_eq!(
            resolve_effort(Some(&s("yes")), None, "off").unwrap_err(),
            "Unexpected enable_thinking yes. Expected true, false or none."
        );
        assert_eq!(
            resolve_preserve_thinking(Some(&Val::Str("no".into()))).unwrap_err(),
            "Unexpected preserve_thinking no. Expected true, false or none."
        );
        assert_eq!(resolve_preserve_thinking(None).unwrap(), true);
    }

    #[test]
    fn effort_default_comes_from_the_environment_value() {
        // issue #106, decision 7: unset or unknown is `high` (the pre-#106 fallback was `off`)
        assert_eq!(effort_default_from(None), "high");
        assert_eq!(effort_default_from(Some("high")), "high");
        assert_eq!(effort_default_from(Some("xhigh")), "xhigh");
        assert_eq!(effort_default_from(Some("off")), "off");
        assert_eq!(effort_default_from(Some("bogus")), "high");
    }

    #[test]
    fn no_tools_and_effort_off_is_the_old_prompt() {
        // Acceptance 5: a request without tools and with the effort off renders what the pre-#103 server produced.
        let messages = vec![
            obj(vec![("role", s("system")), ("content", s("You are terse."))]),
            obj(vec![("role", s("user")), ("content", s("Hi"))]),
        ];
        let prompt = render_template(&messages, None, "off", true).unwrap();
        assert_eq!(
            prompt,
            format!("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\nYou are terse.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n{}{}", THINK_OPEN, THINK_CLOSE)
        );
    }

    #[test]
    fn tool_choice_adds_its_line_after_the_tools_block() {
        let messages = vec![obj(vec![("role", s("user")), ("content", s("Hi"))])];
        let tools = vec![parse(r#"{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{}}}}"#)];
        let required = render_template_choice(&messages, Some(&tools), "off", true, &ToolChoice::Required).unwrap();
        assert!(required.contains("</tool_call>\nYou must call a function now.<|im_end|>"), "{}", required);
        let named = render_template_choice(&messages, Some(&tools), "off", true, &ToolChoice::Function("ping".into())).unwrap();
        assert!(named.contains("</tool_call>\nYou must call the function ping now.<|im_end|>"), "{}", named);
        let auto = render_template_choice(&messages, Some(&tools), "off", true, &ToolChoice::Auto).unwrap();
        assert!(auto.contains("</tool_call><|im_end|>"), "{}", auto);
        let none = render_template_choice(&messages, None, "off", true, &ToolChoice::None).unwrap();
        assert!(!none.contains("# Tools"), "{}", none);
    }

    // ---------- 2. normalisation ----------

    #[test]
    fn think_block_in_content_becomes_reasoning() {
        let msgs = vec![
            obj(vec![("role", s("user")), ("content", s("Q1"))]),
            obj(vec![("role", s("assistant")), ("content", s(&format!("{}my thoughts{}the answer", THINK_OPEN, THINK_CLOSE)))]),
        ];
        let norm = normalize_messages(&msgs).unwrap();
        assert_eq!(norm[1].get("reasoning_content").and_then(|v| v.as_str()), Some("my thoughts"));
        assert_eq!(norm[1].get("content").and_then(|v| v.as_str()), Some("the answer"));
        let prompt = render_template(&norm, None, "high", true).unwrap();
        assert!(prompt.contains(&format!("{}my thoughts{}the answer<|im_end|>", THINK_OPEN, THINK_CLOSE)), "{}", prompt);
    }

    #[test]
    fn an_open_think_block_is_left_alone() {
        let msgs = vec![obj(vec![("role", s("assistant")), ("content", s(&format!("{}no close", THINK_OPEN)))])];
        let norm = normalize_messages(&msgs).unwrap();
        assert!(norm[0].get("reasoning_content").is_none());
        assert_eq!(norm[0].get("content").and_then(|v| v.as_str()), Some(format!("{}no close", THINK_OPEN).as_str()));
    }

    #[test]
    fn function_role_is_a_tool_turn() {
        let msgs = vec![
            obj(vec![("role", s("user")), ("content", s("Go"))]),
            obj(vec![("role", s("function")), ("name", s("ping")), ("content", s("pong"))]),
        ];
        let prompt = render_template(&msgs, None, "off", true).unwrap();
        assert!(prompt.contains("<|im_start|>tool\npong\n<|im_end|>\n"), "{}", prompt);
    }

    #[test]
    fn arguments_as_json_string_are_parsed() {
        let msgs = vec![
            obj(vec![("role", s("user")), ("content", s("Go"))]),
            obj(vec![
                ("role", s("assistant")),
                ("content", s("")),
                (
                    "tool_calls",
                    Val::Arr(vec![parse(
                        r#"{"id":"c1","type":"function","function":{"name":"ping","arguments":"{\"n\": 3}"}}"#,
                    )]),
                ),
            ]),
            obj(vec![("role", s("tool")), ("tool_call_id", s("c1")), ("content", s("ok"))]),
        ];
        let prompt = render_template(&msgs, None, "off", true).unwrap();
        assert!(prompt.contains("<parameter=n>\n3\n</parameter>"), "{}", prompt);
        let bad = vec![obj(vec![
            ("role", s("assistant")),
            ("content", s("")),
            (
                "tool_calls",
                Val::Arr(vec![parse(r#"{"id":"c","type":"function","function":{"name":"ping","arguments":"not-a-dict"}}"#)]),
            ),
        ])];
        assert_eq!(normalize_messages(&bad).unwrap_err(), "Unexpected argument types. Expected dict.");
    }

    // ---------- 3. the scanner ----------

    fn scanner(thinking: bool, stops: &[&str], tools: &[Val]) -> Scanner {
        let stops: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
        Scanner::new(thinking, &stops, tools, "call_", "chatcmpl-qwen4-7", true)
    }

    fn text_of(events: &[Event], want: bool) -> String {
        events
            .iter()
            .filter_map(|e| match (e, want) {
                (Event::Reasoning(t), true) => Some(t.as_str()),
                (Event::Content(t), false) => Some(t.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("")
    }

    fn calls_of(events: &[Event]) -> Vec<ToolCall> {
        events
            .iter()
            .filter_map(|e| match e {
                Event::ToolCall(c) => Some(c.clone()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn scanner_splits_reasoning_from_content() {
        let mut sc = scanner(true, &[], &[]);
        let mut events = Vec::new();
        for piece in ["I think", " hard", "</think>", "\n\nHello", " there"] {
            events.extend(sc.push(piece));
        }
        assert_eq!(text_of(&events, true), "I think hard");
        assert_eq!(text_of(&events, false), "Hello there");
        assert!(!sc.should_stop());
        assert!(sc.finish().is_empty());
    }

    #[test]
    fn scanner_parses_the_templates_tool_call() {
        let tools = vec![parse(
            r#"{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"metric":{"type":"boolean"},"opts":{"type":"object"}}}}}"#,
        )];
        let mut sc = scanner(true, &[], &tools);
        let mut events = Vec::new();
        for piece in [
            "Need the weather.",
            "</think>",
            "<tool_call>\n<function=get_weather>\n<parameter=city>\n10 Downing St ",
            "& <London>\n</parameter>\n<parameter=days>\n3\n</parameter>\n",
            "<parameter=metric>\ntrue\n</parameter>\n<parameter=opts>\n{\"a\": 1}\n</parameter>\n</function>\n</tool_call>",
            "\n\n",
        ] {
            events.extend(sc.push(piece));
        }
        assert_eq!(text_of(&events, true), "Need the weather.");
        assert_eq!(text_of(&events, false), "");
        let calls = calls_of(&events);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        // the turn reasoned, so the call carries the marker (issue #110, decision 1)
        assert_eq!(calls[0].id, marked_tool_call_id("call_", "chatcmpl-qwen4-7", 1));
        assert!(id_requires_reasoning(&calls[0].id));
        assert_eq!(compact(&calls[0].arguments), r#"{"city":"10 Downing St & <London>","days":3,"metric":true,"opts":{"a":1}}"#);
        assert!(!sc.should_stop(), "whitespace is looked over, so no decision yet");
        let tail = sc.finish();
        assert!(tail.iter().any(|e| matches!(e, Event::Stop)), "the end of the generation ends a finished call");
        assert_eq!(sc.stop(), Stop::ToolCall);
    }

    #[test]
    fn scanner_reads_a_second_call_that_follows() {
        let tools = vec![parse(r#"{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{}}}}"#)];
        let mut sc = scanner(false, &[], &tools);
        let call = "<tool_call>\n<function=ping>\n</function>\n</tool_call>";
        let mut events = sc.push(&format!("{}\n ", call));
        assert_eq!(calls_of(&events).len(), 1, "the first call is finished");
        assert!(!sc.should_stop(), "whitespace is looked over");
        events = sc.push(" ");
        assert!(calls_of(&events).is_empty());
        assert!(!sc.should_stop(), "still whitespace, no decision yet");
        // a second call that follows is parsed, and the first does not end the generation
        let mut sc2 = scanner(false, &[], &tools);
        let events = sc2.push(&format!("{}{}", call, call));
        assert_eq!(calls_of(&events).len(), 2);
        assert!(!sc2.should_stop(), "a second call follows");
        let tail = sc2.finish();
        assert!(tail.iter().any(|e| matches!(e, Event::Stop)));
        assert_eq!(sc2.stop(), Stop::ToolCall);
    }

    #[test]
    fn scanner_reads_a_call_that_follows_a_sentence() {
        let tools = vec![parse(r#"{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{}}}}"#)];
        let call = "<tool_call>\n<function=ping>\n</function>\n</tool_call>";
        let mut sc = scanner(false, &[], &tools);
        let mut events = sc.push(call);
        events = sc.push("\nNow the second one:\n");
        assert!(!sc.should_stop(), "a sentence between two calls does not end the generation");
        assert!(calls_of(&events).is_empty(), "nothing is decided while the sentence is held");
        events = sc.push(call);
        assert_eq!(calls_of(&events).len(), 1, "the second call is read after the sentence");
        assert_eq!(text_of(&events, false), "Now the second one:", "the sentence is content, without the blank lines around it");
        let tail = sc.finish();
        assert!(tail.iter().any(|e| matches!(e, Event::Stop)));
        assert_eq!(sc.stop(), Stop::ToolCall);
    }

    #[test]
    fn scanner_ends_in_the_call_when_the_prose_after_it_runs_long() {
        let tools = vec![parse(r#"{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{}}}}"#)];
        let call = "<tool_call>\n<function=ping>\n</function>\n</tool_call>";
        let mut sc = scanner(false, &[], &tools);
        let _ = sc.push(call);
        let mut events = sc.push(&"word ".repeat(60));
        assert!(!sc.should_stop(), "prose up to the window is held, in case a call follows");
        events = sc.push(&"word ".repeat(30));
        assert!(events.iter().any(|e| matches!(e, Event::Stop)), "past the window the generation ends in the tool call");
        assert_eq!(sc.stop(), Stop::ToolCall);
        assert_eq!(calls_of(&events).len(), 0);
    }

    #[test]
    fn scanner_waits_for_a_tag_that_starts_at_the_edge_of_the_window() {
        let tools = vec![parse(r#"{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{}}}}"#)];
        let call = "<tool_call>\n<function=ping>\n</function>\n</tool_call>";
        let mut sc = scanner(false, &[], &tools);
        let _ = sc.push(call);
        let _ = sc.push(&format!("{}<tool", "x".repeat(398)));
        assert!(!sc.should_stop(), "the first bytes of a tag at the edge are waited for");
        let events = sc.push("_call>\n<function=ping>\n</function>\n</tool_call>");
        assert_eq!(calls_of(&events).len(), 1);
    }

    #[test]
    fn a_value_the_model_wrote_as_a_tag_becomes_the_value() {
        let tools = vec![parse(
            r#"{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"location":{"type":"string"},"date":{"type":"string"}}}}}"#,
        )];
        let mut sc = scanner(false, &[], &tools);
        // the slip seen live on 6 Dec: the value is written as a parameter tag, with and without its end
        let events = sc.push(
            "<tool_call>\n<function=get_weather>\n<parameter=location>\n<parameter=Hangzhou>\n</parameter>\n<parameter=date>\n<parameter=2026-12-07\n</parameter>\n</function>\n</tool_call>",
        );
        let calls = calls_of(&events);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(compact(&calls[0].arguments), r#"{"location":"Hangzhou","date":"2026-12-07"}"#);
        assert!(sc.take_markup_calls().is_empty(), "the repaired call is not flagged");
        // a value that only starts with such text is kept as it is
        assert_eq!(untag_value("<parameter=a> and more"), "<parameter=a> and more");
        assert_eq!(untag_value("  plain  "), "  plain  ");
    }

    #[test]
    fn a_missing_close_tag_ends_the_value_at_the_next_parameter() {
        let tools = vec![parse(
            r#"{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"location":{"type":"string"},"date":{"type":"string"}}}}}"#,
        )];
        let mut sc = scanner(false, &[], &tools);
        let events = sc.push(
            "<tool_call>\n<function=get_weather>\n<parameter=location>\nHangzhou\n<parameter=date>\n2026-12-07\n</parameter>\n</function>\n</tool_call>",
        );
        let calls = calls_of(&events);
        assert_eq!(calls.len(), 1);
        assert_eq!(compact(&calls[0].arguments), r#"{"location":"Hangzhou","date":"2026-12-07"}"#);
        assert!(sc.take_markup_calls().is_empty());
    }

    #[test]
    fn a_value_that_mentions_the_markup_is_kept_whole() {
        let tools = vec![parse(
            r#"{"type":"function","function":{"name":"write_file","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}}}}}"#,
        )];
        let mut sc = scanner(false, &[], &tools);
        // a file that documents this format: the mentioned tag is not a parameter of the tool, so it is content
        let events = sc.push(
            "<tool_call>\n<function=write_file>\n<parameter=path>\n/tmp/doc.md\n</parameter>\n<parameter=content>\nUse <parameter=x> to pass a value\n</parameter>\n</function>\n</tool_call>",
        );
        let calls = calls_of(&events);
        assert_eq!(calls.len(), 1);
        assert_eq!(
            compact(&calls[0].arguments),
            r#"{"path":"/tmp/doc.md","content":"Use <parameter=x> to pass a value"}"#
        );
    }

    #[test]
    fn a_call_whose_argument_starts_with_markup_is_handed_to_the_log() {
        let tools = vec![parse(
            r#"{"type":"function","function":{"name":"write_file","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}}}}}"#,
        )];
        let mut sc = scanner(false, &[], &tools);
        let events = sc.push(
            "<tool_call>\n<function=write_file>\n<parameter=path>\n/tmp/a.txt\n</parameter>\n<parameter=content>\n<function=x>\n</parameter>\n</function>\n</tool_call>",
        );
        assert_eq!(calls_of(&events).len(), 1);
        let flagged = sc.take_markup_calls();
        assert_eq!(flagged.len(), 1, "the model's raw text goes to the log");
        assert!(flagged[0].contains("<function=write_file>") && flagged[0].contains("<function=x>"));
        assert!(sc.take_markup_calls().is_empty(), "taken once");
        // markup inside a legitimate value (a file that documents this format) is not a slip
        assert!(!arguments_hold_markup(&parse(r#"{"content":"see <parameter=x> and </parameter> in the docs"}"#)));
        assert!(arguments_hold_markup(&parse(r#"{"content":"\n<parameter=x>"}"#)));
    }

    #[test]
    fn scanner_falls_back_to_json_inside_the_tag() {
        let mut sc = scanner(false, &[], &[]);
        let events = sc.push(r#"<tool_call>{"name": "ping", "arguments": {"n": 2}}</tool_call>"#);
        let calls = calls_of(&events);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "ping");
        assert_eq!(compact(&calls[0].arguments), r#"{"n":2}"#);
        // the OpenAI shape with a function wrapper, and arguments as a string
        let mut sc = scanner(false, &[], &[]);
        let events = sc.push(r#"<tool_call>{"id":"x","type":"function","function":{"name":"ping","arguments":"{\"n\": 2}"}}</tool_call>"#);
        assert_eq!(compact(&calls_of(&events)[0].arguments), r#"{"n":2}"#);
    }

    #[test]
    fn scanner_types_parameters_by_the_schema() {
        let tools = vec![parse(
            r#"{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"s":{"type":"string"},"n":{"type":"integer"},"b":{"type":"boolean"},"o":{"type":"object"},"any":{"type":["null","string"]}}}}}"#,
        )];
        let mut sc = scanner(false, &[], &tools);
        let events = sc.push(
            "<tool_call>\n<function=f>\n<parameter=s>\n3\n</parameter>\n<parameter=n>\n3\n</parameter>\n<parameter=b>\ntrue\n</parameter>\n<parameter=o>\n{\"a\": [1]}\n</parameter>\n<parameter=any>\n7\n</parameter>\n<parameter=unknown>\n7\n</parameter>\n<parameter=word>\nParis\n</parameter>\n</function>\n</tool_call>",
        );
        let args = &calls_of(&events)[0].arguments;
        assert_eq!(args.get("s"), Some(&Val::Str("3".into())), "a string parameter stays text");
        assert_eq!(args.get("n"), Some(&Val::Num(3.0)));
        assert_eq!(args.get("b"), Some(&Val::Bool(true)));
        assert_eq!(compact(args.get("o").unwrap()), r#"{"a":[1]}"#);
        assert_eq!(args.get("any"), Some(&Val::Str("7".into())), "a union with string stays text");
        assert_eq!(args.get("unknown"), Some(&Val::Num(7.0)), "no schema: JSON when it parses");
        assert_eq!(args.get("word"), Some(&Val::Str("Paris".into())));
    }

    #[test]
    fn scanner_tolerates_the_slips_models_make() {
        let tools = vec![parse(
            r#"{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"string"}}}}}"#,
        )];
        // CRLF, a missing </function> and a missing </parameter> on the last parameter
        let mut sc = scanner(false, &[], &tools);
        let events = sc.push("<tool_call>\r\n<function=f>\r\n<parameter=a>\r\n1\r\n</parameter>\r\n<parameter=b>\r\nhello\r\n</tool_call>");
        let calls = calls_of(&events);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "f");
        assert_eq!(compact(&calls[0].arguments), r#"{"a":1,"b":"hello"}"#);
    }

    #[test]
    fn scanner_stops_on_a_stop_sequence_without_sending_it() {
        let mut sc = scanner(false, &["</end>", "STOP"], &[]);
        let mut events = Vec::new();
        for piece in ["one ", "two", " ST", "OP three"] {
            events.extend(sc.push(piece));
        }
        assert_eq!(text_of(&events, false), "one two ", "the space before the stop sequence is text");
        assert!(events.iter().any(|e| matches!(e, Event::Stop)));
        assert_eq!(sc.stop(), Stop::StopSequence);
        assert_eq!(sc.stop_sequence(), Some("STOP"));
        assert!(sc.finish().is_empty());
        // nothing after the stop is sent out
        assert!(sc.push("four").is_empty());
    }

    #[test]
    fn scanner_drops_a_call_cut_by_max_new() {
        let mut sc = scanner(false, &[], &[]);
        let events = sc.push("<tool_call>\n<function=ping>\n<parameter=a>\n1");
        assert!(calls_of(&events).is_empty());
        let events = sc.finish();
        assert!(events.is_empty(), "the cut call is dropped, not replayed as text");
        assert_eq!(sc.calls(), 0);
        assert_eq!(finish_of(Stop::None, true, 0), Finish::Length);
    }

    #[test]
    fn scanner_keeps_an_unparsable_call_as_text() {
        let mut sc = scanner(false, &[], &[]);
        let events = sc.push("<tool_call>nonsense</tool_call> then prose");
        assert_eq!(text_of(&events, false), "<tool_call>nonsense</tool_call> then prose");
        assert!(!sc.should_stop());
    }

    #[test]
    fn scanner_reasoning_that_never_closes_comes_out_at_the_end() {
        let mut sc = scanner(true, &[], &[]);
        let events = sc.push("still thinking");
        assert_eq!(text_of(&events, true), "still thinking");
        assert!(events.iter().all(|e| !matches!(e, Event::Stop)));
        assert!(!sc.should_stop());
    }

    #[test]
    fn finish_reasons_map_to_both_apis() {
        assert_eq!(finish_of(Stop::None, false, 0), Finish::Stop);
        assert_eq!(finish_of(Stop::None, false, 2), Finish::ToolCalls);
        assert_eq!(finish_of(Stop::None, true, 0), Finish::Length);
        assert_eq!(finish_of(Stop::StopSequence, false, 0), Finish::StopSequence);
        assert_eq!(finish_of(Stop::ToolCall, false, 1), Finish::ToolCalls);
        assert_eq!(openai_finish_reason(Finish::ToolCalls), "tool_calls");
        assert_eq!(openai_finish_reason(Finish::StopSequence), "stop");
        assert_eq!(anthropic_stop_reason(Finish::ToolCalls), "tool_use");
        assert_eq!(anthropic_stop_reason(Finish::Stop), "end_turn");
        assert_eq!(anthropic_stop_reason(Finish::Length), "max_tokens");
        assert_eq!(anthropic_stop_reason(Finish::StopSequence), "stop_sequence");
    }

    #[test]
    fn tool_call_ids_are_stable_and_distinct() {
        let a = tool_call_id("call_", "req-1", 1);
        assert_eq!(a, tool_call_id("call_", "req-1", 1));
        assert_ne!(a, tool_call_id("call_", "req-1", 2));
        assert_ne!(a, tool_call_id("call_", "req-2", 1));
        assert!(a.starts_with("call_"));
        assert_eq!(a.len(), "call_".len() + 24);
        assert!(a["call_".len()..].chars().all(|c| c.is_ascii_hexdigit()));
        assert!(tool_call_id("toolu_", "req-1", 1).starts_with("toolu_"));
    }

    #[test]
    fn marked_tool_call_ids_carry_the_marker() {
        // issue #110, rule A.1: the same 24 hex characters, with one `r` in front of them
        let plain = tool_call_id("call_", "req-1", 1);
        let marked = marked_tool_call_id("call_", "req-1", 1);
        assert_eq!(marked, format!("call_r{}", &plain["call_".len()..]));
        assert_eq!(marked.len(), "call_".len() + 25);
        assert!(marked.starts_with("call_r"));
        assert!(id_requires_reasoning(&marked));
        assert!(!id_requires_reasoning(&plain));
        assert!(id_requires_reasoning(&marked_tool_call_id("toolu_", "req-1", 1)));
        assert!(!id_requires_reasoning(&tool_call_id("toolu_", "req-1", 1)));
        // every other id stays unmarked, including a client's own and a truncated one
        assert!(!id_requires_reasoning(""));
        assert!(!id_requires_reasoning("call_"));
        assert!(!id_requires_reasoning("toolu_000000000000000000000000"));
        assert!(!id_requires_reasoning("tool_call_1"));
        // the counter and the request id still separate the marked ids
        assert_ne!(marked, marked_tool_call_id("call_", "req-1", 2));
        assert_ne!(marked, marked_tool_call_id("call_", "req-2", 1));
        assert_ne!(marked, marked_tool_call_id("toolu_", "req-1", 1));
        assert_eq!(marked, marked_tool_call_id("call_", "req-1", 1));
    }

    #[test]
    fn scanner_marks_only_a_call_made_with_reasoning() {
        // issue #110, decision 1: the marker is the scanner's, chosen when its reasoning is not empty at the moment it
        // emits the call - a turn that reasoned nothing keeps today's id and is never refused
        let tools = vec![parse(
            r#"{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{}}}}"#,
        )];
        let call = "<tool_call>\n<function=ping>\n</function>\n</tool_call>";
        // thinking on and the model reasoned first: marked
        let mut reasoned = scanner(true, &[], &tools);
        let events = reasoned.push(&format!("I will call it.\n{}\n{}", THINK_CLOSE, call));
        let calls = calls_of(&events);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, marked_tool_call_id("call_", "chatcmpl-qwen4-7", 1));
        assert!(id_requires_reasoning(&calls[0].id));
        // thinking on, an empty think block (the prompt ends inside it), then the call: today's id
        let mut empty = scanner(true, &[], &tools);
        let events = empty.push(&format!("{}\n{}", THINK_CLOSE, call));
        let calls = calls_of(&events);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, tool_call_id("call_", "chatcmpl-qwen4-7", 1));
        assert!(!id_requires_reasoning(&calls[0].id));
        // thinking off: today's id
        let mut off = scanner(false, &[], &tools);
        let calls = calls_of(&off.push(call));
        assert_eq!(calls[0].id, tool_call_id("call_", "chatcmpl-qwen4-7", 1));
        assert!(!id_requires_reasoning(&calls[0].id));
        // two calls on one reasoned turn are both marked, and distinct
        let mut two = scanner(true, &[], &tools);
        let events = two.push(&format!("Why not.\n{}\n{}{}", THINK_CLOSE, call, call));
        let calls = calls_of(&events);
        assert_eq!(calls.len(), 2);
        assert!(id_requires_reasoning(&calls[0].id) && id_requires_reasoning(&calls[1].id));
        assert_eq!(calls[0].id, marked_tool_call_id("call_", "chatcmpl-qwen4-7", 1));
        assert_eq!(calls[1].id, marked_tool_call_id("call_", "chatcmpl-qwen4-7", 2));
        // the Messages API's prefix is marked the same way
        let mut anthropic = Scanner::new(true, &[], &tools, "toolu_", "msg_qwen4_1", true);
        let calls = calls_of(&anthropic.push(&format!("Checking.\n{}\n{}", THINK_CLOSE, call)));
        assert_eq!(calls[0].id, marked_tool_call_id("toolu_", "msg_qwen4_1", 1));
        assert!(id_requires_reasoning(&calls[0].id));
    }

    // ---------- 4. OpenAI requests and responses ----------

    fn tools_fixture() -> Val {
        parse(
            r#"[{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]"#,
        )
    }

    #[test]
    fn effort_words_map_to_the_models_levels() {
        // issue #106, section A
        let table = [
            ("none", Some("off")),
            ("minimal", Some("low")),
            ("low", Some("low")),
            ("medium", Some("high")),
            ("high", Some("high")),
            ("max", Some("xhigh")),
            ("ultra", Some("xhigh")),
            ("xhigh", Some("xhigh")),
            ("off", Some("off")),
            ("bogus", None),
            ("", None),
        ];
        for (word, want) in table {
            assert_eq!(map_effort(word), want, "word {:?}", word);
        }
    }

    #[test]
    fn openai_thinking_settings_are_a_table() {
        // (body, default, expected level or error) - issue #106, section A, in precedence order
        let table: &[(&str, &str, Result<&str, &str>)] = &[
            (r#"{}"#, "high", Ok("high")),
            (r#"{}"#, "off", Ok("off")),
            (r#"{"reasoning_effort":"none"}"#, "high", Ok("off")),
            (r#"{"reasoning_effort":"medium"}"#, "off", Ok("high")),
            (r#"{"reasoning_effort":"max"}"#, "off", Ok("xhigh")),
            (r#"{"enable_thinking":true}"#, "off", Ok("high")),
            (r#"{"enable_thinking":true,"reasoning_effort":"low"}"#, "off", Ok("low")),
            (
                r#"{"enable_thinking":true,"reasoning_effort":"none"}"#,
                "off",
                Err("Conflicting thinking settings: enable_thinking=true with reasoning_effort=off."),
            ),
            (r#"{"thinking":{"type":"enabled"}}"#, "off", Ok("high")),
            (r#"{"thinking":{"type":"enabled"},"reasoning_effort":"low"}"#, "off", Ok("low")),
            // thinking.type selects the mode over reasoning_effort
            (r#"{"thinking":{"type":"enabled"},"reasoning_effort":"none"}"#, "off", Ok("high")),
            (r#"{"thinking":{"type":"enabled"},"reasoning_effort":"none"}"#, "low", Ok("low")),
            (r#"{"thinking":{"type":"disabled"},"reasoning_effort":"high"}"#, "high", Ok("off")),
            (r#"{"thinking":{"type":"disabled"},"enable_thinking":true}"#, "high", Ok("off")),
            (r#"{"chat_template_kwargs":{"reasoning_effort":"minimal"}}"#, "off", Ok("low")),
            (
                r#"{"reasoning_effort":"bogus"}"#,
                "off",
                Err("Unexpected reasoning_effort bogus. Supported efforts are none, minimal, low, medium, high, xhigh, max, ultra and off."),
            ),
        ];
        for (body, default, want) in table {
            match (want, openai_effort(&parse(body), default)) {
                (Ok(w), Ok(g)) => assert_eq!(&g, w, "body {}", body),
                (Err(w), Err(e)) => assert_eq!(&e.message, w, "body {}", body),
                (Ok(w), Err(e)) => panic!("body {}: want {}, got error {}", body, w, e.message),
                (Err(w), Ok(g)) => panic!("body {}: want error {}, got {}", body, w, g),
            }
        }
    }

    #[test]
    fn request_defaults_follow_thinking() {
        // issue #106, section B: max_tokens 8192 off / 65536 on; issue #110: the model card's sampling per mode
        assert_eq!(default_max_tokens(false), 8192);
        assert_eq!(default_max_tokens(true), 65536);
        let body = parse(r#"{"messages":[{"role":"user","content":"Hi"}]}"#);
        let off = openai_request(&body, "off", &no_turns()).unwrap();
        assert!(!off.thinking);
        assert_eq!(off.max_tokens, 8192);
        assert_eq!(off.sampling, qwen_recommended_sampling(false));
        assert_eq!(off.model, None);
        let on = openai_request(&body, "high", &no_turns()).unwrap();
        assert!(on.thinking);
        assert_eq!(on.max_tokens, 65536);
        assert_eq!(on.sampling, qwen_recommended_sampling(true));
        let body = parse(r#"{"messages":[{"role":"user","content":"Hi"}],"temperature":0.3,"model":"qwen4-35b-a3b","max_completion_tokens":40}"#);
        let req = openai_request(&body, "high", &no_turns()).unwrap();
        assert_eq!(req.sampling.temperature, 0.3, "a temperature the request sends is used as sent");
        assert_eq!(req.model.as_deref(), Some("qwen4-35b-a3b"), "the model name the request named");
        assert_eq!(req.max_tokens, 40);
        let anthropic = parse(r#"{"messages":[{"role":"user","content":"Hi"}],"thinking":{"type":"enabled"},"model":"any-name"}"#);
        let req = anthropic_request(&anthropic, "off", &no_turns()).unwrap();
        assert_eq!(req.max_tokens, 65536);
        assert_eq!(req.model.as_deref(), Some("any-name"));
        assert_eq!(req.sampling, qwen_recommended_sampling(true));
        // `stream_options.include_usage` is read on the OpenAI side only
        let body = parse(r#"{"messages":[{"role":"user","content":"Hi"}],"stream":true,"stream_options":{"include_usage":true}}"#);
        let req = openai_request(&body, "off", &no_turns()).unwrap();
        assert!(req.stream && req.include_usage);
        let body = parse(r#"{"messages":[{"role":"user","content":"Hi"}],"stream":true}"#);
        assert!(!openai_request(&body, "off", &no_turns()).unwrap().include_usage);
    }

    #[test]
    fn sampling_defaults_are_the_model_cards_table() {
        // issue #110, section B: the Qwen4-35B-A3B card's "Best Practices", row by row
        let on = qwen_recommended_sampling(true);
        assert_eq!(on.temperature, 1.0);
        assert_eq!(on.top_p, 0.95);
        assert_eq!(on.top_k, 20);
        assert_eq!(on.min_p, 0.0);
        assert_eq!(on.repeat_penalty, 1.0);
        assert_eq!(on.presence_penalty, 0.0);
        assert_eq!(on.frequency_penalty, 0.0);
        let off = qwen_recommended_sampling(false);
        assert_eq!(off.temperature, 0.7);
        assert_eq!(off.top_p, 0.80);
        assert_eq!(off.top_k, 20);
        assert_eq!(off.min_p, 0.0);
        assert_eq!(off.repeat_penalty, 1.0);
        assert_eq!(off.presence_penalty, 1.5);
        assert_eq!(off.frequency_penalty, 0.0);
        // a request that sends nothing gets the row of its mode
        assert_eq!(resolve_sampling(&parse("{}"), true), on);
        assert_eq!(resolve_sampling(&parse("{}"), false), off);
        // a value the request sends is used as sent, in both modes
        let sent = parse(
            r#"{"temperature":0.2,"top_p":0.5,"top_k":7,"min_p":0.1,"repeat_penalty":1.1,"presence_penalty":0.3,"frequency_penalty":0.4}"#,
        );
        let want = SamplingValues {
            temperature: 0.2,
            top_p: 0.5,
            top_k: 7,
            min_p: 0.1,
            repeat_penalty: 1.1,
            presence_penalty: 0.3,
            frequency_penalty: 0.4,
        };
        assert_eq!(resolve_sampling(&sent, true), want);
        assert_eq!(resolve_sampling(&sent, false), want);
        // `repeat_penalty` is this server's spelling and wins over OpenAI's `repetition_penalty`
        assert_eq!(resolve_sampling(&parse(r#"{"repeat_penalty":1.2}"#), true).repeat_penalty, 1.2);
        assert_eq!(resolve_sampling(&parse(r#"{"repetition_penalty":1.3}"#), true).repeat_penalty, 1.3);
        assert_eq!(resolve_sampling(&parse(r#"{"repeat_penalty":1.2,"repetition_penalty":1.3}"#), true).repeat_penalty, 1.2);
        // today's guards: top_k at least 1, repeat_penalty above 0 and finite, min_p clamped to 0..1
        assert_eq!(resolve_sampling(&parse(r#"{"top_k":0}"#), true).top_k, 1);
        assert_eq!(resolve_sampling(&parse(r#"{"top_k":-5}"#), true).top_k, 1);
        assert_eq!(resolve_sampling(&parse(r#"{"repeat_penalty":0}"#), true).repeat_penalty, 1.0);
        assert_eq!(resolve_sampling(&parse(r#"{"repeat_penalty":-2}"#), true).repeat_penalty, 1.0);
        assert_eq!(resolve_sampling(&parse(r#"{"min_p":1.5}"#), true).min_p, 1.0);
        assert_eq!(resolve_sampling(&parse(r#"{"min_p":-1}"#), true).min_p, 0.0);
        // a value that is not a usable number was not sent: the mode's default stands
        assert_eq!(resolve_sampling(&parse(r#"{"temperature":"hot","top_p":null,"min_p":true,"top_k":"many"}"#), true), on);
        assert_eq!(resolve_sampling(&parse(r#"{"presence_penalty":"off"}"#), false), off);
    }

    #[test]
    fn the_resolved_effort_reaches_the_template() {
        let body = parse(r#"{"messages":[{"role":"user","content":"Hi"}],"thinking":{"type":"enabled"},"reasoning_effort":"max"}"#);
        let prompt = render_request(&openai_request(&body, "off", &no_turns()).unwrap()).unwrap();
        assert!(prompt.starts_with("<|im_start|>system\nReasoning effort is set to xhigh."), "{}", prompt);
        let body = parse(r#"{"messages":[{"role":"user","content":"Hi"}],"output_config":{"effort":"none"}}"#);
        let prompt = render_request(&anthropic_request(&body, "high", &no_turns()).unwrap()).unwrap();
        assert!(prompt.starts_with("<|im_start|>system\nReasoning effort is set to off."), "{}", prompt);
        assert!(prompt.ends_with(&format!("<|im_start|>assistant\n{}{}", THINK_OPEN, THINK_CLOSE)), "{}", prompt);
    }

    #[test]
    fn openai_request_carries_tools_and_history() {
        let body = parse(
            r#"{"messages":[{"role":"user","content":"Weather?"}],"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}],"stop":["\nEND"],"max_tokens":64}"#,
        );
        let req = openai_request(&body, "off", &no_turns()).unwrap();
        assert_eq!(req.effort, "off");
        assert_eq!(req.stops, vec!["\nEND".to_string()]);
        assert_eq!(req.max_tokens, 64);
        assert_eq!(req.tools.len(), 1);
        let prompt = render_request(&req).unwrap();
        assert!(prompt.contains("# Tools"), "{}", prompt);
        assert!(prompt.contains(r#""name": "get_weather""#), "{}", prompt);
        assert!(prompt.ends_with(&format!("<|im_start|>assistant\n{}{}", THINK_OPEN, THINK_CLOSE)), "{}", prompt);
    }

    #[test]
    fn openai_tool_choice_none_and_required() {
        let tools = tools_fixture();
        let mk = |choice: &str| {
            let body = parse(&format!(
                r#"{{"messages":[{{"role":"user","content":"Go"}}],"tools":{},"tool_choice":{}}}"#,
                compact(&tools),
                choice
            ));
            openai_request(&body, "off", &no_turns())
        };
        let none = mk(r#""none""#).unwrap();
        assert!(none.pass_tools.is_empty());
        assert!(!render_request(&none).unwrap().contains("# Tools"));
        let auto = mk(r#""auto""#).unwrap();
        assert_eq!(auto.pass_tools.len(), 1);
        let required = mk(r#""required""#).unwrap();
        assert!(render_request(&required).unwrap().contains("You must call a function now."));
        let named = mk(r#"{"type":"function","function":{"name":"get_weather"}}"#).unwrap();
        assert_eq!(named.choice, ToolChoice::Function("get_weather".into()));
        assert!(render_request(&named).unwrap().contains("You must call the function get_weather now."));
        let no_tools = parse(r#"{"messages":[{"role":"user","content":"Go"}],"tool_choice":"required"}"#);
        assert_eq!(openai_request(&no_tools, "off", &no_turns()).unwrap_err().message, "'tool_choice' asks for a tool but 'tools' is empty");
    }

    #[test]
    fn openai_request_reads_effort_from_the_body_and_chat_template_kwargs() {
        let body = parse(r#"{"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"reasoning_effort":"low"}}"#);
        assert_eq!(openai_request(&body, "off", &no_turns()).unwrap().effort, "low");
        let body = parse(r#"{"messages":[{"role":"user","content":"Hi"}],"enable_thinking":true}"#);
        assert_eq!(openai_request(&body, "off", &no_turns()).unwrap().effort, "high");
        let body = parse(r#"{"messages":[{"role":"user","content":"Hi"}],"enable_thinking":false,"reasoning_effort":"high"}"#);
        assert_eq!(
            openai_request(&body, "off", &no_turns()).unwrap_err().message,
            "Conflicting thinking settings: enable_thinking=false with reasoning_effort=high."
        );
        let body = parse(r#"{"messages":[{"role":"user","content":"Hi"}]}"#);
        assert_eq!(openai_request(&body, "xhigh", &no_turns()).unwrap().effort, "xhigh");
    }

    // ---------- 4b. issue #110: the reasoning a tool loop must pass back ----------

    /// One chat assistant turn that holds a tool call (`id`) and, when given, its `reasoning_content`.
    fn chat_assistant(reasoning: Option<&str>, id: &str) -> Val {
        let mut fields = vec![("role", s("assistant")), ("content", Val::Null)];
        if let Some(r) = reasoning {
            fields.push(("reasoning_content", s(r)));
        }
        fields.push((
            "tool_calls",
            Val::Arr(vec![obj(vec![
                ("id", s(id)),
                ("type", s("function")),
                ("function", obj(vec![("name", s("get_weather")), ("arguments", obj(vec![("city", s("Paris"))]))])),
            ])]),
        ));
        obj(fields)
    }

    /// A chat request whose second message is `turn` and whose third carries its result; `tools` offers the tool.
    fn chat_loop_body(turn: Val, id: &str, tools: bool) -> Val {
        let mut fields = vec![(
            "messages",
            Val::Arr(vec![
                obj(vec![("role", s("user")), ("content", s("Weather?"))]),
                turn,
                obj(vec![("role", s("tool")), ("tool_call_id", s(id)), ("content", s("21 C"))]),
            ]),
        )];
        if tools {
            fields.push(("tools", tools_fixture()));
        }
        obj(fields)
    }

    #[test]
    fn the_chat_api_refuses_a_marked_call_without_its_reasoning() {
        // issue #110's rule (a): the turn holds a call the server marked, on the unified message list
        let marked = marked_tool_call_id("call_", "req", 1);
        let plain = tool_call_id("call_", "req", 1);
        let missing = "messages.1: reasoning_content is missing. This assistant turn was produced with thinking on, so its reasoning must be passed back: send the message as the response gave it, reasoning_content included.";
        // missing: the 400 of the rule, naming the request's own index
        let body = chat_loop_body(chat_assistant(None, &marked), &marked, true);
        let e = openai_request(&body, "high", &no_turns()).unwrap_err();
        assert_eq!(e.status, 400);
        assert_eq!(e.kind, "invalid_request_error");
        assert_eq!(e.message, missing);
        // an empty reasoning string is the omission (`reasoning_content: ""`)
        let body = chat_loop_body(chat_assistant(Some(""), &marked), &marked, true);
        assert_eq!(openai_request(&body, "high", &no_turns()).unwrap_err().message, missing);
        // present: accepted, and it reaches the prompt as the turn's reasoning
        let body = chat_loop_body(chat_assistant(Some("I need the weather"), &marked), &marked, true);
        let req = openai_request(&body, "high", &no_turns()).unwrap();
        assert!(req.thinking);
        let prompt = render_request(&req).unwrap();
        assert!(prompt.contains(&format!("<|im_start|>assistant\n{}{}", THINK_OPEN, "I need the weather")), "{}", prompt);
        // an unmarked id was made with thinking off or with empty reasoning: never refused
        let body = chat_loop_body(chat_assistant(None, &plain), &plain, true);
        assert!(openai_request(&body, "high", &no_turns()).is_ok());
        // thinking off: never refused, whoever the id belongs to
        let mut body = chat_loop_body(chat_assistant(None, &marked), &marked, true);
        set_field(&mut body, "enable_thinking", Val::Bool(false));
        assert!(!openai_request(&body, "high", &no_turns()).unwrap().thinking);
        // issue #115: a request without tools is refused too - the rule no longer looks at `tools`
        let body = chat_loop_body(chat_assistant(None, &marked), &marked, false);
        assert_eq!(openai_request(&body, "high", &no_turns()).unwrap_err().message, missing);
        // the `reasoning` alias the response sends next to `reasoning_content` is enough
        let mut turn = chat_assistant(None, &marked);
        set_field(&mut turn, "reasoning", s("I need the weather"));
        assert!(openai_request(&chat_loop_body(turn, &marked, true), "high", &no_turns()).is_ok());
        // a `</think>…` block left at the start of `content` is reasoning after normalisation
        let mut turn = chat_assistant(None, &marked);
        set_field(&mut turn, "content", s(&format!("{}I need the weather{}", THINK_OPEN, THINK_CLOSE)));
        let req = openai_request(&chat_loop_body(turn, &marked, true), "high", &no_turns()).unwrap();
        assert_eq!(req.messages[1].get("reasoning_content").and_then(|v| v.as_str()), Some("I need the weather"));
        // ... and an empty block left there is not
        let mut turn = chat_assistant(None, &marked);
        set_field(&mut turn, "content", s(&format!("{}{}", THINK_OPEN, THINK_CLOSE)));
        assert_eq!(openai_request(&chat_loop_body(turn, &marked, true), "high", &no_turns()).unwrap_err().message, missing);
        // a marked id on a turn with no tool call says nothing about that turn: its key decides, and it is not
        // remembered here
        let turn = obj(vec![("role", s("assistant")), ("content", s("hi"))]);
        assert!(openai_request(&chat_loop_body(turn, &marked, true), "high", &no_turns()).is_ok());
    }

    #[test]
    fn openai_message_carries_reasoning_and_tool_calls() {
        let call = ToolCall { id: "call_1".into(), name: "ping".into(), arguments: parse(r#"{"n":1}"#) };
        let msg = openai_message("why", "", std::slice::from_ref(&call));
        assert_eq!(compact(msg.get("content").unwrap()), "null");
        assert_eq!(compact(msg.get("reasoning").unwrap()), r#""why""#);
        assert_eq!(compact(msg.get("reasoning_content").unwrap()), r#""why""#);
        let sent = compact(msg.get("tool_calls").unwrap());
        assert_eq!(sent, r#"[{"id":"call_1","type":"function","function":{"name":"ping","arguments":"{\"n\":1}"}}]"#);
        let plain = openai_message("", "hello", &[]);
        assert_eq!(compact(plain.get("content").unwrap()), r#""hello""#);
        assert!(plain.get("tool_calls").is_none());
        assert!(plain.get("reasoning").is_none());
        // section C: a tool call is two chunks, the name with empty arguments then the arguments
        let deltas = openai_tool_deltas(&call, 0);
        assert_eq!(
            compact(&openai_chunk("id", 7, "m", deltas[0].clone(), None, &UsageField::Absent)),
            r#"{"id":"id","object":"chat.completion.chunk","created":7,"model":"m","system_fingerprint":"fp_strata8gb_qwen4","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"ping","arguments":""}}]},"logprobs":null,"finish_reason":null}]}"#
        );
        assert_eq!(
            compact(&openai_chunk("id", 7, "m", deltas[1].clone(), None, &UsageField::Null)),
            r#"{"id":"id","object":"chat.completion.chunk","created":7,"model":"m","system_fingerprint":"fp_strata8gb_qwen4","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"n\":1}"}}]},"logprobs":null,"finish_reason":null}],"usage":null}"#
        );
    }

    // ---------- 5. the Anthropic Messages API ----------

    #[test]
    fn anthropic_request_converts_tools_and_turns() {
        let body = parse(
            r#"{"model":"x","max_tokens":128,"system":[{"type":"text","text":"Be terse."}],
                "tools":[{"name":"get_weather","description":"Weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}}],
                "tool_choice":{"type":"auto"},
                "stop_sequences":["END"],
                "messages":[{"role":"user","content":[{"type":"text","text":"Weather in Paris?"}]}]}"#,
        );
        let req = anthropic_request(&body, "off", &no_turns()).unwrap();
        assert_eq!(req.effort, "off");
        assert_eq!(req.max_tokens, 128);
        assert_eq!(req.stops, vec!["END".to_string()]);
        assert_eq!(req.messages.len(), 2);
        assert_eq!(req.messages[0].get("role").and_then(|v| v.as_str()), Some("system"));
        let prompt = render_request(&req).unwrap();
        assert!(prompt.contains("<|im_start|>system\nBe terse.<|im_end|>\n"), "{}", prompt);
        assert!(prompt.contains(r#""name": "get_weather""#), "the tool schema is in the prompt: {}", prompt);
    }

    #[test]
    fn anthropic_replays_tool_use_and_tool_result() {
        let body = parse(
            r#"{"max_tokens":64,
                "tools":[{"name":"get_weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}}],
                "messages":[
                  {"role":"user","content":"Weather in Paris?"},
                  {"role":"assistant","content":[{"type":"text","text":"Let me check."},{"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"city":"Paris"}}]},
                  {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":[{"type":"text","text":"21 C"}]}]},
                  {"role":"user","content":"Thanks"}
                ]}"#,
        );
        let req = anthropic_request(&body, "high", &no_turns()).unwrap();
        assert_eq!(req.messages.len(), 4);
        assert_eq!(req.messages[1].get("reasoning_content"), None);
        assert_eq!(
            compact(req.messages[1].get("tool_calls").unwrap()),
            r#"[{"id":"toolu_1","type":"function","function":{"name":"get_weather","arguments":{"city":"Paris"}}}]"#
        );
        assert_eq!(req.messages[2].get("role").and_then(|v| v.as_str()), Some("tool"));
        assert_eq!(req.messages[2].get("tool_call_id").and_then(|v| v.as_str()), Some("toolu_1"));
        let prompt = render_request(&req).unwrap();
        assert!(prompt.contains("<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"), "{}", prompt);
        assert!(prompt.contains("<|im_start|>tool\n21 C\n<|im_end|>\n"), "{}", prompt);
        assert!(prompt.contains(&format!("<|im_start|>assistant\n{}{}Let me check.", THINK_OPEN, THINK_CLOSE)), "{}", prompt);
        assert_eq!(req.effort, "high");
    }

    // ---------- 5b. issue #110: the reasoning a Messages tool loop must pass back ----------

    fn messages_tool_use(id: &str) -> Val {
        obj(vec![
            ("type", s("tool_use")),
            ("id", s(id)),
            ("name", s("get_weather")),
            ("input", obj(vec![("city", s("Paris"))])),
        ])
    }

    fn messages_thinking(text: &str) -> Val {
        obj(vec![("type", s("thinking")), ("thinking", s(text)), ("signature", s(THINKING_SIGNATURE))])
    }

    /// A Messages request whose assistant turn is `blocks`, with the tool_use's result after it; `tools` offers it.
    fn messages_loop_body(blocks: Vec<Val>, id: &str, tools: bool) -> Val {
        let result = obj(vec![
            ("role", s("user")),
            (
                "content",
                Val::Arr(vec![obj(vec![
                    ("type", s("tool_result")),
                    ("tool_use_id", s(id)),
                    ("content", s("21 C")),
                ])]),
            ),
        ]);
        let mut fields = vec![(
            "messages",
            Val::Arr(vec![
                obj(vec![("role", s("user")), ("content", s("Weather?"))]),
                obj(vec![("role", s("assistant")), ("content", Val::Arr(blocks))]),
                result,
            ]),
        )];
        if tools {
            fields.push((
                "tools",
                parse(r#"[{"name":"get_weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}}]"#),
            ));
        }
        obj(fields)
    }

    #[test]
    fn a_reasoned_tool_round_trip_keeps_the_marker_and_passes_the_check() {
        // the server's own response sent back unchanged: the marker and the reasoning travel together, so no 400
        let tools = vec![parse(
            r#"{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}"#,
        )];
        let call = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
        // chat completions
        let mut sc = Scanner::new(true, &[], &tools, "call_", "chatcmpl-qwen4-1", true);
        let mut events = sc.push(&format!("I need the weather.\n{}\n{}", THINK_CLOSE, call));
        events.extend(sc.finish());
        let calls = calls_of(&events);
        assert!(id_requires_reasoning(&calls[0].id), "the turn reasoned");
        let msg = openai_message("I need the weather", "", &calls);
        assert_eq!(msg.get("reasoning_content").and_then(|v| v.as_str()), Some("I need the weather"));
        let follow_up = obj(vec![
            ("tools", Val::Arr(tools.clone())),
            (
                "messages",
                Val::Arr(vec![
                    obj(vec![("role", s("user")), ("content", s("Weather?"))]),
                    msg,
                    obj(vec![("role", s("tool")), ("tool_call_id", s(&calls[0].id)), ("content", s("21 C"))]),
                ]),
            ),
        ]);
        let req = openai_request(&follow_up, "high", &no_turns()).unwrap();
        let prompt = render_request(&req).unwrap();
        assert!(prompt.contains(&format!("<|im_start|>assistant\n{}{}", THINK_OPEN, "I need the weather")), "{}", prompt);
        // the Messages API: the thinking block is passed back before the tool_use block
        let mut sc = Scanner::new(true, &[], &tools, "toolu_", "msg_qwen4_1", true);
        let mut events = sc.push(&format!("I need the weather.\n{}\n{}", THINK_CLOSE, call));
        events.extend(sc.finish());
        let calls = calls_of(&events);
        let blocks = anthropic_content(true, "I need the weather", "", &calls);
        let body = messages_loop_body(blocks.as_arr().unwrap().to_vec(), &calls[0].id, true);
        let req = anthropic_request(&body, "high", &no_turns()).unwrap();
        assert_eq!(req.messages[1].get("reasoning_content").and_then(|v| v.as_str()), Some("I need the weather"));
    }

    #[test]
    fn the_messages_api_refuses_a_marked_tool_use_without_its_thinking() {
        // issue #110, rule A.2, on the request's own content blocks
        let marked = marked_tool_call_id("toolu_", "req", 1);
        let plain = tool_call_id("toolu_", "req", 1);
        let missing = "messages.1.content: the thinking block is missing. This assistant turn was produced with thinking on, so pass back the assistant's complete content, the thinking block included.";
        // missing: the 400 of the rule, naming the index in the request's list
        let body = messages_loop_body(vec![messages_tool_use(&marked)], &marked, true);
        let e = anthropic_request(&body, "high", &no_turns()).unwrap_err();
        assert_eq!(e.status, 400);
        assert_eq!(e.kind, "invalid_request_error");
        assert_eq!(e.message, missing);
        // `POST /v1/messages/count_tokens` parses the same body and refuses the same way
        assert_eq!(anthropic_prompt(&body, "high", &no_turns()).unwrap_err().message, missing);
        // present: accepted, and it reaches the shared message list as the turn's reasoning
        let body = messages_loop_body(
            vec![messages_thinking("I need the weather"), messages_tool_use(&marked)],
            &marked,
            true,
        );
        let req = anthropic_request(&body, "high", &no_turns()).unwrap();
        assert_eq!(req.messages[1].get("reasoning_content").and_then(|v| v.as_str()), Some("I need the weather"));
        // an empty thinking block is the omission
        let body = messages_loop_body(vec![messages_thinking(""), messages_tool_use(&marked)], &marked, true);
        assert_eq!(anthropic_request(&body, "high", &no_turns()).unwrap_err().message, missing);
        // a redacted_thinking block is the client passing back what it could not decode
        let body = messages_loop_body(
            vec![obj(vec![("type", s("redacted_thinking")), ("data", s("opaque"))]), messages_tool_use(&marked)],
            &marked,
            true,
        );
        assert!(anthropic_request(&body, "high", &no_turns()).is_ok());
        // an unmarked id was made with thinking off or with empty reasoning: never refused
        let body = messages_loop_body(vec![messages_tool_use(&plain)], &plain, true);
        assert!(anthropic_request(&body, "high", &no_turns()).is_ok());
        // thinking off: never refused, whoever the id belongs to
        let mut body = messages_loop_body(vec![messages_tool_use(&marked)], &marked, true);
        set_field(&mut body, "thinking", obj(vec![("type", s("disabled"))]));
        assert!(!anthropic_request(&body, "high", &no_turns()).unwrap().thinking);
        // issue #115: a request without tools is refused too - the rule no longer looks at `tools`
        let body = messages_loop_body(vec![messages_tool_use(&marked)], &marked, false);
        assert_eq!(anthropic_request(&body, "high", &no_turns()).unwrap_err().message, missing);
        // a text-only assistant turn holds no tool_use block: its key decides, and it is not remembered here
        let body = messages_loop_body(vec![obj(vec![("type", s("text")), ("text", s("hi"))])], &marked, true);
        assert!(anthropic_request(&body, "high", &no_turns()).is_ok());
    }

    // ---------- 5c. issue #115: the digest of a turn and the turns the server remembers ----------

    fn chat_user(text: &str) -> Val {
        obj(vec![("role", s("user")), ("content", s(text))])
    }

    fn chat_call(id: &str, name: &str, arguments: &str) -> Val {
        obj(vec![
            ("id", s(id)),
            ("type", s("function")),
            ("function", obj(vec![("name", s(name)), ("arguments", parse(arguments))])),
        ])
    }

    #[test]
    fn a_digest_ignores_reasoning_and_unknown_fields() {
        let base = obj(vec![("role", s("assistant")), ("content", s("Paris is sunny."))]);
        let with_reasoning = obj(vec![
            ("role", s("assistant")),
            ("content", s("Paris is sunny.")),
            ("reasoning_content", s("the user asks about Paris")),
            ("reasoning", s("the user asks about Paris")),
            ("reasoning_redacted", Val::Bool(true)),
            ("some_unknown_field", Val::Num(1.0)),
        ]);
        assert_eq!(message_digest(7, &base), message_digest(7, &with_reasoning));
        // the base of the chain is part of the digest
        assert_ne!(message_digest(7, &base), message_digest(9, &base));
        // the text is trimmed, so a client that pads it still matches
        let padded = obj(vec![("role", s("assistant")), ("content", s("  Paris is sunny.\n"))]);
        assert_eq!(message_digest(7, &base), message_digest(7, &padded));
        // the role and the text are read
        assert_ne!(message_digest(7, &base), message_digest(7, &chat_user("Paris is sunny.")));
        assert_ne!(message_digest(7, &base), message_digest(7, &chat_user("Paris is rainy.")));
        // an array content digests as its text parts joined (an image part adds nothing)
        let parts = obj(vec![
            ("role", s("assistant")),
            (
                "content",
                Val::Arr(vec![
                    obj(vec![("type", s("text")), ("text", s("Paris is"))]),
                    obj(vec![("type", s("image"))]),
                    obj(vec![("type", s("text")), ("text", s(" sunny."))]),
                ]),
            ),
        ]);
        assert_eq!(message_digest(7, &base), message_digest(7, &parts));
    }

    #[test]
    fn a_digest_carries_tool_calls_and_their_results() {
        let base = obj(vec![
            ("role", s("assistant")),
            ("content", Val::Null),
            ("tool_calls", Val::Arr(vec![chat_call("call_1", "get_weather", r#"{"city":"Paris"}"#)])),
        ]);
        // the reasoning of the turn is never part of it
        let mut reasoned = base.clone();
        set_field(&mut reasoned, "reasoning_content", s("I need the weather"));
        assert_eq!(message_digest(0, &base), message_digest(0, &reasoned));
        // the id, the name and the arguments each change the digest
        let mut other = base.clone();
        set_field(&mut other, "tool_calls", Val::Arr(vec![chat_call("call_2", "get_weather", r#"{"city":"Paris"}"#)]));
        assert_ne!(message_digest(0, &base), message_digest(0, &other));
        let mut other = base.clone();
        set_field(&mut other, "tool_calls", Val::Arr(vec![chat_call("call_1", "get_moon", r#"{"city":"Paris"}"#)]));
        assert_ne!(message_digest(0, &base), message_digest(0, &other));
        let mut other = base.clone();
        set_field(&mut other, "tool_calls", Val::Arr(vec![chat_call("call_1", "get_weather", r#"{"city":"Rome"}"#)]));
        assert_ne!(message_digest(0, &base), message_digest(0, &other));
        // a second call, and a different shape of the same call (the flat form)
        let mut two = base.clone();
        set_field(
            &mut two,
            "tool_calls",
            Val::Arr(vec![
                chat_call("call_1", "get_weather", r#"{"city":"Paris"}"#),
                chat_call("call_2", "get_moon", r#"{"city":"Paris"}"#),
            ]),
        );
        assert_ne!(message_digest(0, &base), message_digest(0, &two));
        // a tool result names its call
        let result = obj(vec![("role", s("tool")), ("tool_call_id", s("call_1")), ("content", s("21 C"))]);
        let mut other = result.clone();
        set_field(&mut other, "tool_call_id", s("call_2"));
        assert_ne!(message_digest(0, &result), message_digest(0, &other));
    }

    #[test]
    fn a_turn_key_is_the_same_in_the_request_and_the_next_one() {
        // request 1: what the builder hands to the model, and the answer it produced
        let messages = normalize_messages(&[chat_user("What is the weather in Paris?")]).unwrap();
        let key = turn_key(digest_of(&messages), "Paris is sunny.");
        // request 2: the client appends the assistant answer (with its reasoning) and asks again
        let mut next = messages.clone();
        next.push(obj(vec![
            ("role", s("assistant")),
            ("content", s("Paris is sunny.")),
            ("reasoning_content", s("The user asks about Paris.")),
        ]));
        next.push(chat_user("Thanks."));
        assert_eq!(turn_key_at(&next, 1), key, "the same history computes the same key");
        // the reasoning is not part of the key: dropping or keeping it changes nothing
        let mut without = next.clone();
        without[1] = obj(vec![("role", s("assistant")), ("content", s("Paris is sunny."))]);
        assert_eq!(turn_key_at(&without, 1), key);
        // neither is whitespace around the text
        let mut padded = next.clone();
        set_field(&mut padded[1], "content", s("\nParis is sunny.\n"));
        assert_eq!(turn_key_at(&padded, 1), key);
        // a changed earlier turn, or a changed answer, is another turn
        let mut changed = next.clone();
        changed[0] = chat_user("What is the weather in Rome?");
        assert_ne!(turn_key_at(&changed, 1), key);
        let mut other = next.clone();
        set_field(&mut other[1], "content", s("Rome is sunny."));
        assert_ne!(turn_key_at(&other, 1), key);
        // turn_key_at is the running digest at every index, which is how the check computes it in one pass
        let mut before = 0u64;
        for (i, m) in next.iter().enumerate() {
            assert_eq!(turn_key_at(&next, i), turn_key(before, &message_text(m)));
            before = message_digest(before, m);
        }
    }

    #[test]
    fn remembered_keeps_the_newest_keys_up_to_its_cap() {
        let mut r = Remembered::new(3);
        assert!(!r.contains(1));
        r.insert(1);
        r.insert(2);
        assert!(r.contains(1) && r.contains(2));
        r.insert(3);
        assert!(r.contains(1), "the table is not full yet");
        // one over the cap: the oldest leaves
        r.insert(4);
        assert!(!r.contains(1));
        assert!(r.contains(2) && r.contains(3) && r.contains(4));
        // inserting a key twice keeps its place, so it is not the next to leave
        r.insert(2);
        r.insert(5);
        assert!(!r.contains(2), "2 was the oldest once 1 had left");
        assert!(r.contains(3) && r.contains(4) && r.contains(5));
        // a table of no entries remembers nothing
        let mut none = Remembered::new(0);
        none.insert(1);
        assert!(!none.contains(1));
    }

    // ---------- 5d. issue #115: the check both APIs run ----------

    /// The table as `qwen4_serve` leaves it after answering `content` to `messages` (decision 4): one key, when the
    /// answer reasoned and made no tool call.
    fn remembered_after(messages: &[Val], content: &str, cap: usize) -> Remembered {
        let mut r = Remembered::new(cap);
        r.insert(turn_key(digest_of(messages), content));
        r
    }

    fn chat_body(messages: Vec<Val>) -> Val {
        obj(vec![("messages", Val::Arr(messages))])
    }

    #[test]
    fn a_text_turn_the_server_remembered_is_refused_without_its_reasoning() {
        // the chat API: a two-question conversation with no tools at all
        let first = normalize_messages(&[chat_user("What is the weather in Paris?")]).unwrap();
        let remembered = remembered_after(&first, "Paris is sunny.", 8);
        let mut second = first.clone();
        second.push(obj(vec![("role", s("assistant")), ("content", s("Paris is sunny."))]));
        second.push(chat_user("And tomorrow?"));
        let missing = "messages.1: reasoning_content is missing. This assistant turn was produced with thinking on, so its reasoning must be passed back: send the message as the response gave it, reasoning_content included.";
        // dropped: refused. The turn made no tool call and the request carries no tools, and the rule does not care
        let e = openai_request(&chat_body(second.clone()), "high", &remembered).unwrap_err();
        assert_eq!(e.status, 400);
        assert_eq!(e.kind, "invalid_request_error");
        assert_eq!(e.message, missing);
        // an empty reasoning is the omission
        let mut empty = second.clone();
        set_field(&mut empty[1], "reasoning_content", s(""));
        assert_eq!(openai_request(&chat_body(empty), "high", &remembered).unwrap_err().message, missing);
        // passed back, under either field name: accepted, and it reaches the prompt as the turn's reasoning
        let mut with = second.clone();
        set_field(&mut with[1], "reasoning_content", s("The user asks about Paris."));
        let req = openai_request(&chat_body(with), "high", &remembered).unwrap();
        let prompt = render_request(&req).unwrap();
        assert!(prompt.contains(&format!("<|im_start|>assistant\n{}{}", THINK_OPEN, "The user asks about Paris.")), "{}", prompt);
        let mut alias = second.clone();
        set_field(&mut alias[1], "reasoning", s("The user asks about Paris."));
        assert!(openai_request(&chat_body(alias), "high", &remembered).is_ok());
        // thinking off: never refused
        let mut off = chat_body(second.clone());
        set_field(&mut off, "enable_thinking", Val::Bool(false));
        assert!(!openai_request(&off, "high", &remembered).unwrap().thinking);
        // nothing stores a turn that reasoned nothing, so an empty table never refuses it
        assert!(openai_request(&chat_body(second.clone()), "high", &no_turns()).is_ok());
        // another answer, a changed earlier turn and an evicted entry are all "not remembered", which passes
        let other_answer = remembered_after(&first, "Paris is rainy.", 8);
        assert!(openai_request(&chat_body(second.clone()), "high", &other_answer).is_ok());
        let mut changed = second.clone();
        changed[0] = chat_user("What is the weather in Rome?");
        assert!(openai_request(&chat_body(changed), "high", &remembered).is_ok());
        let mut evicted = Remembered::new(1);
        evicted.insert(turn_key(digest_of(&first), "Paris is sunny."));
        evicted.insert(1234);
        assert!(openai_request(&chat_body(second.clone()), "high", &evicted).is_ok());
        // a rememberable turn that did keep its reasoning is accepted with the tools of the next request too
        let mut with_tools = second.clone();
        set_field(&mut with_tools[1], "reasoning_content", s("The user asks about Paris."));
        let with_tools = obj(vec![("messages", Val::Arr(with_tools)), ("tools", tools_fixture())]);
        assert!(openai_request(&with_tools, "high", &remembered).is_ok());
        // the server's own answer, as `openai_message` sends it, sent back unchanged: accepted; with the reasoning
        // fields stripped (what Studio sends today): refused
        let answer = openai_message("The user asks about Paris.", "Paris is sunny.", &[]);
        let mut turn = vec![chat_user("What is the weather in Paris?"), answer, chat_user("And tomorrow?")];
        assert!(openai_request(&chat_body(turn.clone()), "high", &remembered).is_ok());
        turn[1] = obj(vec![("role", s("assistant")), ("content", s("Paris is sunny."))]);
        assert_eq!(openai_request(&chat_body(turn), "high", &remembered).unwrap_err().message, missing);
    }

    #[test]
    fn the_messages_api_remembers_a_text_turn_and_names_the_request_index() {
        // the Messages API: one user turn, then the assistant's answer, as the server itself sends it
        let first = anthropic_request(&parse(r#"{"messages":[{"role":"user","content":"Hello"}]}"#), "high", &no_turns()).unwrap();
        let remembered = remembered_after(&first.messages, "Hi! How can I help?", 8);
        let assistant = |blocks: Vec<Val>| obj(vec![("role", s("assistant")), ("content", Val::Arr(blocks))]);
        let answer = anthropic_content(true, "The user greets me.", "Hi! How can I help?", &[]);
        let blocks = answer.as_arr().unwrap();
        assert_eq!(blocks.len(), 2, "a thinking block, then the text block");
        let text_answer = blocks[1..].to_vec();
        let body = |blocks: Vec<Val>| {
            obj(vec![(
                "messages",
                Val::Arr(vec![
                    obj(vec![("role", s("user")), ("content", s("Hello"))]),
                    assistant(blocks),
                    obj(vec![("role", s("user")), ("content", s("Say it in French"))]),
                ]),
            )])
        };
        let missing = "messages.1.content: the thinking block is missing. This assistant turn was produced with thinking on, so pass back the assistant's complete content, the thinking block included.";
        // the thinking block dropped: refused, and `count_tokens` refuses the same body the same way
        assert_eq!(anthropic_request(&body(text_answer.clone()), "high", &remembered).unwrap_err().message, missing);
        assert_eq!(anthropic_prompt(&body(text_answer.clone()), "high", &remembered).unwrap_err().message, missing);
        // the answer sent back unchanged passes, and its thinking block reaches the shared list as the reasoning
        let req = anthropic_request(&body(blocks.to_vec()), "high", &remembered).unwrap();
        assert_eq!(req.messages[1].get("reasoning_content").and_then(|v| v.as_str()), Some("The user greets me."));
        // an empty thinking block is not the reasoning
        let mut empty = vec![messages_thinking("")];
        empty.extend(text_answer.clone());
        assert_eq!(anthropic_request(&body(empty), "high", &remembered).unwrap_err().message, missing);
        // a redacted_thinking block is the client passing back what it could not decode
        let mut redacted = vec![obj(vec![("type", s("redacted_thinking")), ("data", s("opaque"))])];
        redacted.extend(text_answer.clone());
        assert!(anthropic_request(&body(redacted), "high", &remembered).is_ok());
        // thinking off, no table, and another answer: never refused
        let mut off = body(text_answer.clone());
        set_field(&mut off, "thinking", obj(vec![("type", s("disabled"))]));
        assert!(!anthropic_request(&off, "high", &remembered).unwrap().thinking);
        assert!(anthropic_request(&body(text_answer.clone()), "high", &no_turns()).is_ok());
        let other_answer = remembered_after(&first.messages, "Hello.", 8);
        assert!(anthropic_request(&body(text_answer), "high", &other_answer).is_ok());
    }

    #[test]
    fn the_messages_error_names_the_requests_own_index() {
        // a user turn with a tool_result *and* text builds two unified messages, so the unified index runs ahead of
        // the request's from there on; the 400 must name the request's own index (issue #115, section B)
        let first_body = parse(
            r#"{"messages":[
              {"role":"user","content":"Weather in Paris?"},
              {"role":"assistant","content":[
                {"type":"thinking","thinking":"I need the weather."},
                {"type":"tool_use","id":"toolu_r1","name":"get_weather","input":{"city":"Paris"}}]},
              {"role":"user","content":[
                {"type":"tool_result","tool_use_id":"toolu_r1","content":"21 C"},
                {"type":"text","text":"Thanks"}]}
            ]}"#,
        );
        let first = anthropic_request(&first_body, "high", &no_turns()).unwrap();
        assert_eq!(first.messages.len(), 4, "user, assistant, tool result, user");
        let remembered = remembered_after(&first.messages, "You are welcome.", 8);
        let mut turns = first_body.get("messages").and_then(|m| m.as_arr()).unwrap().to_vec();
        turns.push(obj(vec![("role", s("assistant")), ("content", s("You are welcome."))]));
        let e = anthropic_request(&obj(vec![("messages", Val::Arr(turns.clone()))]), "high", &remembered).unwrap_err();
        assert!(e.message.starts_with("messages.3.content: "), "the request's index 3, not the unified 4: {}", e.message);
        // the `system` field shifts every unified index by one and is not numbered by the request: still index 3
        let mut with_system = first_body.clone();
        set_field(&mut with_system, "system", s("Be terse."));
        let first = anthropic_request(&with_system, "high", &no_turns()).unwrap();
        assert_eq!(first.messages.len(), 5);
        let remembered = remembered_after(&first.messages, "You are welcome.", 8);
        let body = obj(vec![("system", s("Be terse.")), ("messages", Val::Arr(turns))]);
        let e = anthropic_request(&body, "high", &remembered).unwrap_err();
        assert!(e.message.starts_with("messages.3.content: "), "{}", e.message);
    }

    #[test]
    fn anthropic_system_may_be_empty_a_string_or_text_blocks() {
        let body = parse(r#"{"max_tokens":4,"system":"","messages":[{"role":"user","content":"Hi"}]}"#);
        assert_eq!(anthropic_request(&body, "off", &no_turns()).unwrap().messages.len(), 1, "an empty system adds no turn");
        let body = parse(r#"{"max_tokens":4,"system":[{"type":"text","text":"A"},{"type":"text","text":"B"}],"messages":[{"role":"user","content":"Hi"}]}"#);
        let req = anthropic_request(&body, "off", &no_turns()).unwrap();
        assert_eq!(req.messages.len(), 2);
        assert!(render_request(&req).unwrap().contains("<|im_start|>system\nAB<|im_end|>\n"));
        let body = parse(r#"{"max_tokens":4,"system":{"text":"A"},"messages":[{"role":"user","content":"Hi"}]}"#);
        assert!(anthropic_request(&body, "off", &no_turns()).unwrap_err().message.contains("'system' must be a string"));
    }

    #[test]
    fn anthropic_turns_may_be_system_but_not_tool() {
        // issue #106, section E: a system message between turns is a system turn at its place
        let body = parse(r#"{"messages":[{"role":"system","content":"Be terse."},{"role":"user","content":"Hi"}]}"#);
        let req = anthropic_request(&body, "off", &no_turns()).unwrap();
        assert_eq!(req.messages.len(), 2);
        assert_eq!(req.messages[0].get("role").and_then(|v| v.as_str()), Some("system"));
        let prompt = render_request(&req).unwrap();
        assert!(prompt.contains("<|im_start|>system\nBe terse.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"), "{}", prompt);
        // any other role is still refused
        let body = parse(r#"{"messages":[{"role":"tool","content":"Hi"}]}"#);
        let e = anthropic_request(&body, "off", &no_turns()).unwrap_err();
        assert!(e.message.contains("unexpected role tool"), "{}", e.message);
        assert!(e.message.contains("user, assistant and system"), "{}", e.message);
    }

    #[test]
    fn anthropic_accepts_the_claude_code_first_request() {
        // the request that got a 400 on 6 Dec (docs/claude-code-request-2026-12-06.txt), cut to its shape
        let body = parse(
            r##"{"model":"qwen4-35b-a3b","max_tokens":8000,
                "messages":[
                  {"role":"user","content":[{"type":"text","text":"Read hello.txt."}]},
                  {"role":"system","content":[{"type":"text","text":"# Environment\nPlatform: darwin.","cache_control":{"type":"ephemeral"}}]}
                ],
                "system":[{"type":"text","text":"You are a Claude agent.","cache_control":{"type":"ephemeral"}}],
                "tools":[
                  {"name":"Read","description":"Reads a file","input_schema":{"type":"object","properties":{"file_path":{"type":"string"}}}},
                  {"name":"ToolSearch","defer_loading":true,"input_schema":{"type":"object","properties":{"query":{"type":"string"}}}},
                  {"type":"web_search_20250305","name":"web_search","max_uses":1}
                ],
                "metadata":{"user_id":"abc"},
                "context_management":{"edits":[{"type":"clear_thinking_20251015","keep":"all"}]},
                "thinking":{"type":"adaptive","display":"omitted"},
                "output_config":{"effort":"high"},
                "stream":true}"##,
        );
        let req = anthropic_request(&body, "off", &no_turns()).unwrap();
        assert_eq!(req.effort, "high");
        assert!(req.thinking);
        assert!(req.stream);
        assert_eq!(req.model.as_deref(), Some("qwen4-35b-a3b"));
        assert_eq!(req.messages.len(), 3, "the top-level system, the user turn and the system turn in its place");
        assert_eq!(req.messages[0].get("role").and_then(|v| v.as_str()), Some("system"));
        assert_eq!(req.messages[2].get("role").and_then(|v| v.as_str()), Some("system"));
        // the server tool is not offered; the two client tools are, `defer_loading` ignored
        assert_eq!(req.pass_tools.len(), 2, "{}", compact(&Val::Arr(req.pass_tools.clone())));
        assert!(!compact(&Val::Arr(req.pass_tools.clone())).contains("web_search"));
        let prompt = render_request(&req).unwrap();
        assert!(prompt.contains("<|im_start|>system\nYou are a Claude agent.<|im_end|>\n<|im_start|>user\nRead hello.txt.<|im_end|>\n"), "{}", prompt);
        assert!(prompt.contains("<|im_start|>system\n# Environment\nPlatform: darwin.<|im_end|>\n"), "{}", prompt);
        assert!(prompt.contains(r#""name": "Read""#) && prompt.contains(r#""name": "ToolSearch""#), "{}", prompt);
    }

    #[test]
    fn anthropic_tools_are_client_tools_unless_a_server_type() {
        let tools = parse(
            r#"[
              {"name":"plain","input_schema":{"type":"object","properties":{}}},
              {"name":"custom","type":"custom","strict":true,"cache_control":{"type":"ephemeral"},"input_schema":{"type":"object","properties":{}}},
              {"type":"web_search_20250305","name":"web_search","max_uses":3},
              {"type":"code_execution_20250825","name":"code_execution"},
              {"type":"tool_search_20250624","name":"tool_search"}
            ]"#,
        );
        let body = parse(&format!(r#"{{"messages":[{{"role":"user","content":"Hi"}}],"tools":{}}}"#, compact(&tools)));
        let req = anthropic_request(&body, "off", &no_turns()).unwrap();
        assert_eq!(req.pass_tools.len(), 2, "{}", compact(&Val::Arr(req.pass_tools.clone())));
        let sent = compact(&Val::Arr(req.pass_tools.clone()));
        assert!(sent.contains(r#""name":"plain""#), "{}", sent);
        // only name, description and parameters are copied: strict and cache_control are ignored
        assert!(sent.contains(r#""name":"custom""#) && !sent.contains("strict") && !sent.contains("cache_control"), "{}", sent);
        assert!(!sent.contains("web_search") && !sent.contains("code_execution") && !sent.contains("tool_search"), "{}", sent);
        assert!(!render_request(&req).unwrap().contains("web_search"));
    }

    #[test]
    fn an_image_part_renders_as_image_removed_never_as_vision_tokens() {
        // The owner's rule of 9 Dec 2026: this engine has no vision adapter for the Qwen4 model,
        // and <image_pad> is no special token of its vocabulary, so an image must never reach the
        // template as the old vision marker string. Every surface that accepts images (chat
        // `image`/`image_url`, a Messages image block, an image inside a tool_result) renders it.
        let img = obj(vec![("type", s("image_url")), ("image_url", obj(vec![("url", s("data:image/png;base64,AAAA"))]))]);
        let parts = Val::Arr(vec![obj(vec![("type", s("text")), ("text", s("Look "))]), img]);
        let turn = obj(vec![("role", s("user")), ("content", parts)]);
        let prompt = render_template(&[turn], None, "high", false).unwrap();
        assert!(prompt.contains("user\nLook [IMAGE_REMOVED]<|im_end|>"), "{}", prompt);
        assert!(!prompt.contains("vision_start") && !prompt.contains("image_pad"), "{}", prompt);
        // a Messages image block and an image inside a tool_result take the same path
        let body = parse(
            r#"{"max_tokens":16,"messages":[
                 {"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}}]},
                 {"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"look","input":{}}]},
                 {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":[
                     {"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}}]}]}
               ]}"#,
        );
        let req = anthropic_request(&body, "off", &no_turns()).unwrap();
        let prompt = render_request(&req).unwrap();
        assert_eq!(prompt.matches("[IMAGE_REMOVED]").count(), 2, "{}", prompt);
        assert!(!prompt.contains("vision_start"), "{}", prompt);
    }

    #[test]
    fn tool_result_content_skips_blocks_the_server_cannot_render() {
        let body = parse(
            r#"{"messages":[
                 {"role":"user","content":"search tools"},
                 {"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"search_tools","input":{"query":"weather"}}]},
                 {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":[
                     {"type":"text","text":"found get_weather"},
                     {"type":"tool_reference","tool_name":"get_weather"}
                 ]}]}
               ]}"#,
        );
        let req = anthropic_request(&body, "off", &no_turns()).unwrap();
        let tool = &req.messages[2];
        assert_eq!(tool.get("role").and_then(|v| v.as_str()), Some("tool"));
        assert_eq!(tool.get("tool_call_id").and_then(|v| v.as_str()), Some("toolu_1"));
        assert_eq!(compact(tool.get("content").unwrap()), r#"[{"type":"text","text":"found get_weather"}]"#);
        let prompt = render_request(&req).unwrap();
        assert!(prompt.contains("<|im_start|>tool\nfound get_weather\n<|im_end|>\n"), "{}", prompt);
    }

    #[test]
    fn unknown_top_level_fields_are_ignored_and_any_model_name_is_kept() {
        let body = parse(
            r#"{"model":"claude-opus-5-5","metadata":{"user_id":"x"},"container":null,"mcp_servers":[],
                "service_tier":"auto","max_tokens":16,"messages":[{"role":"user","content":"Hi"}]}"#,
        );
        let req = anthropic_request(&body, "off", &no_turns()).unwrap();
        assert_eq!(req.model.as_deref(), Some("claude-opus-5-5"), "the response gives the name back");
        assert!(render_request(&req).is_ok());
    }

    #[test]
    fn anthropic_max_tokens_is_optional() {
        // issue #106, section B: absent is 8192 with thinking off and 65536 with it on
        let body = parse(r#"{"messages":[{"role":"user","content":"Hi"}]}"#);
        assert_eq!(anthropic_request(&body, "off", &no_turns()).unwrap().max_tokens, 8192);
        assert_eq!(anthropic_request(&body, "high", &no_turns()).unwrap().max_tokens, 65536);
        let body = parse(r#"{"max_tokens":0,"messages":[{"role":"user","content":"Hi"}]}"#);
        let e = anthropic_request(&body, "off", &no_turns()).unwrap_err();
        assert_eq!(e.status, 400);
        assert_eq!(e.kind, "invalid_request_error");
        assert_eq!(e.message, "max_tokens: must be a positive integer");
        let body = parse(r#"{"max_tokens":640,"messages":[{"role":"user","content":"Hi"}]}"#);
        assert_eq!(anthropic_request(&body, "high", &no_turns()).unwrap().max_tokens, 640);
    }

    #[test]
    fn anthropic_thinking_settings_are_a_table() {
        // (body, default, expected level or error) - issue #106, section A, in precedence order
        let table: &[(&str, &str, Result<&str, &str>)] = &[
            (r#"{}"#, "high", Ok("high")),
            (r#"{}"#, "off", Ok("off")),
            (r#"{"thinking":{"type":"enabled","budget_tokens":1024}}"#, "off", Ok("high")),
            (r#"{"thinking":{"type":"enabled"}}"#, "low", Ok("low")),
            (r#"{"thinking":{"type":"adaptive"}}"#, "off", Ok("high")),
            (r#"{"thinking":{"type":"disabled"}}"#, "high", Ok("off")),
            (r#"{"output_config":{"effort":"none"}}"#, "high", Ok("off")),
            (r#"{"output_config":{"effort":"max"}}"#, "off", Ok("xhigh")),
            (r#"{"output_config":{"effort":"minimal"}}"#, "off", Ok("low")),
            // the thinking object selects the mode over output_config.effort
            (r#"{"thinking":{"type":"disabled"},"output_config":{"effort":"high"}}"#, "high", Ok("off")),
            (r#"{"thinking":{"type":"adaptive"},"output_config":{"effort":"none"}}"#, "off", Ok("high")),
            // output_config.effort outranks the extras
            (
                r#"{"thinking":{"type":"enabled"},"output_config":{"effort":"low"},"enable_thinking":false}"#,
                "high",
                Ok("low"),
            ),
            (r#"{"output_config":{"effort":"low"},"enable_thinking":false}"#, "high", Ok("low")),
            (r#"{"enable_thinking":true}"#, "off", Ok("high")),
            (r#"{"reasoning_effort":"low"}"#, "off", Ok("low")),
            (r#"{"enable_thinking":true,"reasoning_effort":"low"}"#, "off", Ok("low")),
            (
                r#"{"enable_thinking":true,"reasoning_effort":"none"}"#,
                "off",
                Err("Conflicting thinking settings: enable_thinking=true with reasoning_effort=off."),
            ),
            (r#"{"chat_template_kwargs":{"reasoning_effort":"medium"}}"#, "off", Ok("high")),
            (
                r#"{"output_config":{"effort":"bogus"}}"#,
                "off",
                Err("Unexpected output_config.effort bogus. Supported efforts are none, minimal, low, medium, high, xhigh, max, ultra and off."),
            ),
        ];
        for (body, default, want) in table {
            match (want, anthropic_effort(&parse(body), default)) {
                (Ok(w), Ok(g)) => assert_eq!(&g, w, "body {}", body),
                (Err(w), Err(e)) => assert_eq!(&e.message, w, "body {}", body),
                (Ok(w), Err(e)) => panic!("body {}: want {}, got error {}", body, w, e.message),
                (Err(w), Ok(g)) => panic!("body {}: want error {}, got {}", body, w, g),
            }
        }
    }

    #[test]
    fn anthropic_count_tokens_prompt_needs_no_max_tokens() {
        let body = parse(r#"{"messages":[{"role":"user","content":"Hi"}]}"#);
        assert_eq!(
            anthropic_prompt(&body, "off", &no_turns()).unwrap(),
            format!("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n{}{}", THINK_OPEN, THINK_CLOSE)
        );
        assert_eq!(compact(&token_count(42)), r#"{"input_tokens":42}"#);
        // count_tokens does not read max_tokens: a value `/v1/messages` refuses is not its business
        let body = parse(r#"{"max_tokens":0,"messages":[{"role":"user","content":"Hi"}]}"#);
        assert!(anthropic_request(&body, "off", &no_turns()).is_err());
        assert!(anthropic_prompt(&body, "off", &no_turns()).is_ok());
    }

    #[test]
    fn anthropic_response_blocks_are_ordered() {
        let call = ToolCall { id: "toolu_1".into(), name: "ping".into(), arguments: parse(r#"{"n":1}"#) };
        let blocks = anthropic_content(true, "thinking", "", std::slice::from_ref(&call));
        assert_eq!(
            compact(&blocks),
            r#"[{"type":"thinking","thinking":"thinking","signature":"strata8gb"},{"type":"tool_use","id":"toolu_1","name":"ping","input":{"n":1}}]"#
        );
        let usage = anthropic_usage(12, 3, Some(2));
        let msg = anthropic_message("msg_1", "qwen4", blocks, "tool_use", None, usage);
        assert_eq!(compact(msg.get("stop_reason").unwrap()), r#""tool_use""#);
        // section D: the whole usage object, with `thinking_tokens` when thinking was on
        assert_eq!(
            compact(msg.get("usage").unwrap()),
            r#"{"input_tokens":12,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"output_tokens":3,"output_tokens_details":{"thinking_tokens":2},"service_tier":"standard"}"#
        );
        let text = anthropic_content(false, "ignored", "hello", &[]);
        assert_eq!(compact(&text), r#"[{"type":"text","text":"hello"}]"#);
        let stop = anthropic_message(
            "msg_2",
            "qwen4",
            anthropic_content(false, "", "hi", &[]),
            "stop_sequence",
            Some("\n\n"),
            anthropic_usage(1, 1, None),
        );
        assert_eq!(compact(stop.get("stop_sequence").unwrap()), r#""\n\n""#);
        assert_eq!(
            compact(stop.get("usage").unwrap()),
            r#"{"input_tokens":1,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"output_tokens":1,"service_tier":"standard"}"#
        );
    }

    #[test]
    fn anthropic_stream_events_are_in_order() {
        let call = ToolCall { id: "toolu_1".into(), name: "ping".into(), arguments: parse(r#"{"n":1}"#) };
        let mut st = AnthropicStream::new();
        let mut events = anthropic_stream_head("msg_1", "m", anthropic_usage(5, 0, Some(0)));
        events.extend(st.reasoning("think"));
        events.extend(st.reasoning(" more"));
        events.extend(st.content("hello"));
        events.extend(st.tool_call(&call));
        events.extend(st.finish("tool_use", None, anthropic_usage(5, 9, Some(3))));
        let names: Vec<&str> = events.iter().map(anthropic_event_name).collect();
        assert_eq!(
            names,
            vec![
                "message_start",
                "ping",
                "content_block_start",
                "content_block_delta",
                "content_block_delta",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop"
            ]
        );
        let thinking = &events[5];
        assert_eq!(compact(thinking.get("delta").unwrap()), r#"{"type":"signature_delta","signature":"strata8gb"}"#);
        let text_start = &events[7];
        assert_eq!(compact(text_start.get("content_block").unwrap()), r#"{"type":"text","text":""}"#);
        let tool_start = &events[10];
        assert_eq!(
            compact(tool_start.get("content_block").unwrap()),
            r#"{"type":"tool_use","id":"toolu_1","name":"ping","input":{}}"#
        );
        assert_eq!(compact(events[11].get("delta").unwrap()), r#"{"type":"input_json_delta","partial_json":"{\"n\":1}"}"#);
        assert_eq!(
            compact(&events[13]),
            r#"{"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"input_tokens":5,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"output_tokens":9,"output_tokens_details":{"thinking_tokens":3},"service_tier":"standard"}}"#
        );
        assert_eq!(compact(&events[14]), r#"{"type":"message_stop"}"#);
        assert_eq!(compact(&events[0]).contains(r#""type":"message_start""#), true);
        assert_eq!(compact(&events[1]), r#"{"type":"ping"}"#);
    }

    #[test]
    fn a_tool_round_trip_through_the_openai_api() {
        let body = parse(r#"{"messages":[{"role":"user","content":"Weather in Paris?"}],"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]}"#);
        let req = openai_request(&body, "off", &no_turns()).unwrap();
        assert!(render_request(&req).unwrap().contains("# Tools"));
        let mut sc = Scanner::new(false, &req.stops, &req.tools, "call_", "chatcmpl-qwen4-1", true);
        let mut events = sc.push("<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>");
        events.extend(sc.finish());
        let calls = calls_of(&events);
        assert_eq!(calls.len(), 1);
        assert_eq!(openai_finish_reason(finish_of(sc.stop(), false, sc.calls())), "tool_calls");
        // the whole message goes back, reasoning included, as the DeepSeek sample does with
        // `messages.append(response.choices[0].message)` (issue #106, acceptance 3)
        let msg = openai_message("I need the weather", "", &calls);
        let follow_up = parse(&format!(
            r#"{{"messages":[{{"role":"user","content":"Weather?"}},{{"role":"assistant","content":null,"reasoning_content":"I need the weather","tool_calls":{}}},{{"role":"tool","tool_call_id":"{}","content":"21 C"}}]}}"#,
            compact(msg.get("tool_calls").unwrap()),
            calls[0].id
        ));
        let prompt = render_request(&openai_request(&follow_up, "off", &no_turns()).unwrap()).unwrap();
        assert!(prompt.contains(&format!("<|im_start|>assistant\n{}{}", THINK_OPEN, "I need the weather")), "{}", prompt);
        assert!(prompt.contains("<function=get_weather>\n<parameter=city>\nParis\n</parameter>"), "{}", prompt);
        assert!(prompt.contains("<|im_start|>tool\n21 C\n<|im_end|>\n"), "{}", prompt);
    }

    #[test]
    fn a_tool_round_trip_through_the_anthropic_api() {
        let body = parse(r#"{"max_tokens":64,"messages":[{"role":"user","content":"Weather in Paris?"}],"tools":[{"name":"get_weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}}]}"#);
        let req = anthropic_request(&body, "off", &no_turns()).unwrap();
        assert!(render_request(&req).unwrap().contains("# Tools"));
        let mut sc = Scanner::new(false, &req.stops, &req.tools, "toolu_", "msg_qwen4_1", true);
        let mut events = sc.push("<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>");
        events.extend(sc.finish());
        let calls = calls_of(&events);
        let blocks = anthropic_content(false, "", "", &calls);
        let resp = anthropic_message("msg_qwen4_1", "qwen4-35b-a3b", blocks, "tool_use", None, anthropic_usage(10, 5, None));
        let follow_up = parse(&format!(
            r#"{{"max_tokens":64,"messages":[{{"role":"user","content":"Weather?"}},{{"role":"assistant","content":{}}},{{"role":"user","content":[{{"type":"tool_result","tool_use_id":"{}","content":"21 C"}}]}}]}}"#,
            compact(resp.get("content").unwrap()),
            calls[0].id
        ));
        let prompt = render_request(&anthropic_request(&follow_up, "off", &no_turns()).unwrap()).unwrap();
        assert!(prompt.contains("<function=get_weather>\n<parameter=city>\nParis\n</parameter>"), "{}", prompt);
        assert!(prompt.contains("<|im_start|>tool\n21 C\n<|im_end|>\n"), "{}", prompt);
    }

    #[test]
    fn anthropic_errors_have_anthropics_shape() {
        let e = ApiError::new(529, "overloaded_error", "busy".to_string());
        assert_eq!(compact(&anthropic_error_body(&e)), r#"{"type":"error","error":{"type":"overloaded_error","message":"busy"}}"#);
        let e = ApiError::bad("invalid_request_error", "bad".to_string());
        assert_eq!(compact(&openai_error_body(&e)), r#"{"error":{"message":"bad","type":"invalid_request_error"}}"#);
    }

    #[test]
    fn anthropic_model_objects_carry_a_timestamp() {
        assert_eq!(iso8601(0), "1970-01-01T00:00:00Z");
        assert_eq!(iso8601(1_767_225_600), "2026-01-01T00:00:00Z");
        let list = anthropic_model_list("qwen4-35b-a3b", "2026-01-01T00:00:00Z");
        assert_eq!(compact(list.get("first_id").unwrap()), r#""qwen4-35b-a3b""#);
        assert_eq!(compact(&list).contains(r#""type":"model""#), true);
    }

    // ---------- 5e. issue #120: the drafts of a step as a request field ----------

    #[test]
    fn spec_drafts_absent_is_the_process_value() {
        // no field, a null, an empty object, a null inside it, another key inside it: the request said nothing
        for body in [
            r#"{"messages":[{"role":"user","content":"Hi"}]}"#,
            r#"{"messages":[{"role":"user","content":"Hi"}],"spec":null}"#,
            r#"{"messages":[{"role":"user","content":"Hi"}],"spec":{}}"#,
            r#"{"messages":[{"role":"user","content":"Hi"}],"spec":{"drafts":null,"speed":2},"metadata":{"a":1}}"#,
        ] {
            assert_eq!(spec_drafts(&parse(body), 4).unwrap(), 4, "body {}", body);
            assert_eq!(spec_drafts(&parse(body), 1).unwrap(), 1, "body {}", body);
            assert_eq!(spec_drafts(&parse(body), 0).unwrap(), 0, "MTP off, body {}", body);
        }
        // the field is a setting of the generation, like "mtp": what the parsers build does not change with it
        let plain = parse(r#"{"messages":[{"role":"user","content":"Hi"}]}"#);
        let with = parse(r#"{"messages":[{"role":"user","content":"Hi"}],"spec":{"drafts":2}}"#);
        assert_eq!(openai_request(&with, "high", &no_turns()).unwrap(), openai_request(&plain, "high", &no_turns()).unwrap());
        assert_eq!(anthropic_request(&with, "high", &no_turns()).unwrap(), anthropic_request(&plain, "high", &no_turns()).unwrap());
        assert!(render_request(&openai_request(&with, "off", &no_turns()).unwrap()).is_ok());
    }

    #[test]
    fn spec_drafts_a_lower_value_is_taken() {
        // the field lowers the count of a step for this request only: 1 is the one-draft path, 2 and more the chain
        assert_eq!(spec_drafts(&parse(r#"{"spec":{"drafts":2}}"#), 4).unwrap(), 2);
        assert_eq!(spec_drafts(&parse(r#"{"spec":{"drafts":1}}"#), 4).unwrap(), 1);
        // equal to the process value is the behaviour without the field
        assert_eq!(spec_drafts(&parse(r#"{"spec":{"drafts":4}}"#), 4).unwrap(), 4);
        assert_eq!(spec_drafts(&parse(r#"{"spec":{"drafts":1}}"#), 1).unwrap(), 1);
        assert_eq!(spec_drafts(&parse(r#"{"spec":{"drafts":7}}"#), 7).unwrap(), 7);
        // the same field on a Messages body
        let e = anthropic_request(&parse(r#"{"max_tokens":16,"spec":{"drafts":3},"messages":[{"role":"user","content":"Hi"}]}"#), "off", &no_turns()).unwrap();
        assert_eq!(e.max_tokens, 16);
    }

    #[test]
    fn spec_drafts_above_the_process_value_is_a_400() {
        // --mtp-drafts 4 was set at load: 5 asks for snapshot rows that were never allocated
        for n in [5, 8, 100] {
            let e = spec_drafts(&parse(&format!(r#"{{"spec":{{"drafts":{}}}}}"#, n)), 4).unwrap_err();
            assert_eq!((e.status, e.kind.as_str()), (400, "invalid_request_error"), "drafts {}", n);
            assert_eq!(
                e.message,
                format!("spec.drafts {n}: above the 4 this process drafts a step (--mtp-drafts at load); a request can only lower it")
            );
        }
        // a process at the default of 1
        let e = spec_drafts(&parse(r#"{"spec":{"drafts":2}}"#), 1).unwrap_err();
        assert_eq!(e.message, "spec.drafts 2: above the 1 this process drafts a step (--mtp-drafts at load); a request can only lower it");
        // MTP cannot run for the request (no --mtp on the server, or "mtp": false): whatever --mtp-drafts said
        for n in [1, 2] {
            let e = spec_drafts(&parse(&format!(r#"{{"mtp":false,"spec":{{"drafts":{}}}}}"#, n)), 0).unwrap_err();
            assert_eq!(e.status, 400, "drafts {}", n);
            assert_eq!(
                e.message,
                format!("spec.drafts {n}: MTP is off for this request (the server was started without --mtp, or the request's \"mtp\" is false)")
            );
        }
        // the 400 has the shape of the API the request belongs to
        let e = spec_drafts(&parse(r#"{"spec":{"drafts":9}}"#), 2).unwrap_err();
        assert!(compact(&openai_error_body(&e)).starts_with(r#"{"error":{"message":"spec.drafts 9"#));
        assert!(compact(&anthropic_error_body(&e)).starts_with(r#"{"type":"error","error":{"type":"invalid_request_error","message":"spec.drafts 9"#));
    }

    #[test]
    fn spec_drafts_below_one_is_a_400() {
        for n in [0, -1, -7] {
            let e = spec_drafts(&parse(&format!(r#"{{"spec":{{"drafts":{}}}}}"#, n)), 4).unwrap_err();
            assert_eq!((e.status, e.kind.as_str(), e.message.as_str()), (400, "invalid_request_error", format!("spec.drafts {n}: must be 1 or more").as_str()));
        }
        // not an integer, or the field in a shape this server cannot read
        let table: &[(&str, &str)] = &[
            (r#"{"spec":{"drafts":2.5}}"#, "spec.drafts: must be an integer, not 2.5"),
            (r#"{"spec":{"drafts":"2"}}"#, "spec.drafts: must be an integer, not \"2\""),
            (r#"{"spec":{"drafts":true}}"#, "spec.drafts: must be an integer, not true"),
            (r#"{"spec":{"drafts":[2]}}"#, "spec.drafts: must be an integer, not [2]"),
            (r#"{"spec":2}"#, "'spec' must be an object with a `drafts` field, not 2"),
            (r#"{"spec":"fast"}"#, "'spec' must be an object with a `drafts` field, not \"fast\""),
        ];
        for (body, want) in table {
            let e = spec_drafts(&parse(body), 4).unwrap_err();
            assert_eq!((e.status, e.kind.as_str(), e.message.as_str()), (400, "invalid_request_error", *want), "body {}", body);
        }
    }

    // ---------- 6. issue #106: the response, stream and scanner rules ----------

    #[test]
    fn openai_usage_is_deepseeks_shape() {
        let mut usage = openai_usage(7, 11, 4);
        assert_eq!(
            compact(&usage),
            r#"{"prompt_tokens":7,"completion_tokens":11,"total_tokens":18,"prompt_tokens_details":{"cached_tokens":0,"prompt_cache_hit_tokens":0,"prompt_cache_miss_tokens":7},"prompt_cache_hit_tokens":0,"prompt_cache_miss_tokens":7,"cached_tokens":0,"completion_tokens_details":{"reasoning_tokens":4}}"#
        );
        add_usage_timings(&mut usage, 0.5, 1.25, 8.75, 4.0);
        assert_eq!(
            compact(&usage),
            r#"{"prompt_tokens":7,"completion_tokens":11,"total_tokens":18,"prompt_tokens_details":{"cached_tokens":0,"prompt_cache_hit_tokens":0,"prompt_cache_miss_tokens":7},"prompt_cache_hit_tokens":0,"prompt_cache_miss_tokens":7,"cached_tokens":0,"completion_tokens_details":{"reasoning_tokens":4},"prefill_seconds":0.5,"decode_seconds":1.25,"decode_tokens_per_second":8.75,"prefill_tokens_per_second":4}"#
        );
    }

    #[test]
    fn openai_completion_is_deepseeks_shape() {
        let call = ToolCall { id: "call_1".into(), name: "ping".into(), arguments: parse(r#"{"n":1}"#) };
        let message = openai_message("I think", "", std::slice::from_ref(&call));
        let timings = obj(vec![("prefill_ms", n(500)), ("decode_ms", n(1250)), ("dflash2_drafted", n(0)), ("dflash2_accepted", n(0))]);
        let v = openai_completion("chatcmpl-qwen4-1", 7, "qwen4-35b-a3b", message, "tool_calls", openai_usage(7, 11, 4), timings);
        assert_eq!(
            compact(&v),
            r#"{"id":"chatcmpl-qwen4-1","object":"chat.completion","created":7,"model":"qwen4-35b-a3b","choices":[{"index":0,"message":{"role":"assistant","content":null,"reasoning_content":"I think","reasoning":"I think","tool_calls":[{"id":"call_1","type":"function","function":{"name":"ping","arguments":"{\"n\":1}"}}]},"logprobs":null,"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":7,"completion_tokens":11,"total_tokens":18,"prompt_tokens_details":{"cached_tokens":0,"prompt_cache_hit_tokens":0,"prompt_cache_miss_tokens":7},"prompt_cache_hit_tokens":0,"prompt_cache_miss_tokens":7,"cached_tokens":0,"completion_tokens_details":{"reasoning_tokens":4}},"system_fingerprint":"fp_strata8gb_qwen4","timings":{"prefill_ms":500,"decode_ms":1250,"dflash2_drafted":0,"dflash2_accepted":0}}"#
        );
        // content is a string when the answer has one
        let plain = openai_completion("id", 1, "m", openai_message("", "Hello", &[]), "stop", openai_usage(1, 1, 0), obj(vec![]));
        assert_eq!(compact(plain.get("choices").unwrap()), r#"[{"index":0,"message":{"role":"assistant","content":"Hello"},"logprobs":null,"finish_reason":"stop"}]"#);
        assert_eq!(compact(plain.get("system_fingerprint").unwrap()), r#""fp_strata8gb_qwen4""#);
    }

    #[test]
    fn openai_stream_frames_are_deepseeks() {
        // the frame sequence of one streamed answer, in the order src/qwen4_serve.rs writes it
        let call = ToolCall { id: "call_1".into(), name: "ping".into(), arguments: parse(r#"{"n":1}"#) };
        let mk = |delta: Val, finish: Option<&str>, usage: &UsageField| {
            openai_frame(&openai_chunk("chatcmpl-qwen4-1", 7, "qwen4-35b-a3b", delta, finish, usage))
        };
        let mid = UsageField::Null;
        let mut frames = Vec::new();
        frames.push(mk(openai_role_delta(), None, &mid));
        frames.push(mk(openai_reasoning_delta("I think"), None, &mid));
        frames.push(mk(openai_content_delta("Hi"), None, &mid));
        for d in openai_tool_deltas(&call, 0) {
            frames.push(mk(d, None, &mid));
        }
        let mut last = openai_chunk(
            "chatcmpl-qwen4-1",
            7,
            "qwen4-35b-a3b",
            openai_content_delta(""),
            Some("tool_calls"),
            &UsageField::Value(openai_usage(7, 11, 4)),
        );
        if let Val::Obj(fields) = &mut last {
            fields.push(("timings".into(), obj(vec![("prefill_ms", n(500))])));
        }
        frames.push(openai_frame(&last));
        frames.push("data: [DONE]\n\n".to_string());
        assert_eq!(
            frames.join(""),
            concat!(
                "data: {\"id\":\"chatcmpl-qwen4-1\",\"object\":\"chat.completion.chunk\",\"created\":7,\"model\":\"qwen4-35b-a3b\",\"system_fingerprint\":\"fp_strata8gb_qwen4\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"logprobs\":null,\"finish_reason\":null}],\"usage\":null}\n\n",
                "data: {\"id\":\"chatcmpl-qwen4-1\",\"object\":\"chat.completion.chunk\",\"created\":7,\"model\":\"qwen4-35b-a3b\",\"system_fingerprint\":\"fp_strata8gb_qwen4\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"I think\",\"reasoning\":\"I think\"},\"logprobs\":null,\"finish_reason\":null}],\"usage\":null}\n\n",
                "data: {\"id\":\"chatcmpl-qwen4-1\",\"object\":\"chat.completion.chunk\",\"created\":7,\"model\":\"qwen4-35b-a3b\",\"system_fingerprint\":\"fp_strata8gb_qwen4\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"},\"logprobs\":null,\"finish_reason\":null}],\"usage\":null}\n\n",
                "data: {\"id\":\"chatcmpl-qwen4-1\",\"object\":\"chat.completion.chunk\",\"created\":7,\"model\":\"qwen4-35b-a3b\",\"system_fingerprint\":\"fp_strata8gb_qwen4\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"ping\",\"arguments\":\"\"}}]},\"logprobs\":null,\"finish_reason\":null}],\"usage\":null}\n\n",
                "data: {\"id\":\"chatcmpl-qwen4-1\",\"object\":\"chat.completion.chunk\",\"created\":7,\"model\":\"qwen4-35b-a3b\",\"system_fingerprint\":\"fp_strata8gb_qwen4\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"n\\\":1}\"}}]},\"logprobs\":null,\"finish_reason\":null}],\"usage\":null}\n\n",
                "data: {\"id\":\"chatcmpl-qwen4-1\",\"object\":\"chat.completion.chunk\",\"created\":7,\"model\":\"qwen4-35b-a3b\",\"system_fingerprint\":\"fp_strata8gb_qwen4\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\"},\"logprobs\":null,\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":11,\"total_tokens\":18,\"prompt_tokens_details\":{\"cached_tokens\":0,\"prompt_cache_hit_tokens\":0,\"prompt_cache_miss_tokens\":7},\"prompt_cache_hit_tokens\":0,\"prompt_cache_miss_tokens\":7,\"cached_tokens\":0,\"completion_tokens_details\":{\"reasoning_tokens\":4}},\"timings\":{\"prefill_ms\":500}}\n\n",
                "data: [DONE]\n\n",
            )
        );
        // without stream_options.include_usage the other chunks carry no usage field at all
        assert_eq!(
            mk(openai_role_delta(), None, &UsageField::Absent),
            "data: {\"id\":\"chatcmpl-qwen4-1\",\"object\":\"chat.completion.chunk\",\"created\":7,\"model\":\"qwen4-35b-a3b\",\"system_fingerprint\":\"fp_strata8gb_qwen4\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"logprobs\":null,\"finish_reason\":null}]}\n\n"
        );
    }

    #[test]
    fn anthropic_stream_is_deepseeks_event_sequence() {
        let call = ToolCall { id: "toolu_1".into(), name: "ping".into(), arguments: parse(r#"{"n":1}"#) };
        let mut st = AnthropicStream::new();
        let mut events = anthropic_stream_head("msg_qwen4_1", "qwen4-35b-a3b", anthropic_usage(5, 0, Some(0)));
        events.extend(st.reasoning("I think"));
        events.extend(st.content("Hi"));
        events.extend(st.tool_call(&call));
        events.extend(st.finish("tool_use", None, anthropic_usage(5, 9, Some(3))));
        let frames: Vec<String> = events.iter().map(anthropic_frame).collect();
        let expected: Vec<&str> = vec![
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_qwen4_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"qwen4-35b-a3b\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":5,\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":0,\"output_tokens\":0,\"output_tokens_details\":{\"thinking_tokens\":0},\"service_tier\":\"standard\"}}}\n\n",
            "event: ping\ndata: {\"type\":\"ping\"}\n\n",
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"I think\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"strata8gb\"}}\n\n",
            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hi\"}}\n\n",
            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"ping\",\"input\":{}}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"n\\\":1}\"}}\n\n",
            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":2}\n\n",
            "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\",\"stop_sequence\":null},\"usage\":{\"input_tokens\":5,\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":0,\"output_tokens\":9,\"output_tokens_details\":{\"thinking_tokens\":3},\"service_tier\":\"standard\"}}\n\n",
            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
        ];
        assert_eq!(frames.len(), expected.len());
        for (i, (got, want)) in frames.iter().zip(expected.iter()).enumerate() {
            assert_eq!(got, want, "frame {}", i);
        }
        // a thinking-free message has no output_tokens_details
        let usage = anthropic_usage(2, 3, None);
        assert_eq!(compact(&usage), r#"{"input_tokens":2,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"output_tokens":3,"service_tier":"standard"}"#);
    }

    #[test]
    fn reasoning_tokens_are_counted_while_the_think_block_is_open() {
        let mut sc = scanner(true, &[], &[]);
        let mut reasoning_tokens = 0;
        for piece in ["I", " think", " hard", THINK_CLOSE, "\n\nHi"] {
            if sc.in_reasoning() {
                reasoning_tokens += 1;
            }
            sc.push(piece);
        }
        // the four pieces up to and including the one that carries the close tag: the block was still open when each
        // was generated
        assert_eq!(reasoning_tokens, 4);
        assert!(!sc.in_reasoning(), "the answer has begun");
        assert!(!sc.saw_call_in_reasoning());
        let off = scanner(false, &[], &[]);
        assert!(!off.in_reasoning(), "thinking off starts in the answer");
    }

    #[test]
    fn scanner_recovers_a_call_from_an_open_think_block() {
        // issue #106, section F: the generation ends inside the think block and the reasoning holds a complete call
        let tools = vec![parse(
            r#"{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{"n":{"type":"integer"}}}}}"#,
        )];
        let mut sc = Scanner::new(true, &[], &tools, "call_", "chatcmpl-qwen4-7", true);
        let reasoning = "I will call it.\n<tool_call>\n<function=ping>\n<parameter=n>\n2\n</parameter>\n</function>\n</tool_call>";
        let mut events = sc.push(reasoning);
        assert!(sc.in_reasoning());
        assert!(sc.saw_call_in_reasoning());
        assert_eq!(calls_of(&events).len(), 0, "nothing is a call until the generation ends");
        events.extend(sc.finish());
        assert_eq!(text_of(&events, true), reasoning, "the reasoning text is left as it is");
        let calls = calls_of(&events);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "ping");
        assert_eq!(calls[0].id, marked_tool_call_id("call_", "chatcmpl-qwen4-7", 1), "the recovery reasoned");
        assert_eq!(compact(&calls[0].arguments), r#"{"n":2}"#);
        assert_eq!(sc.stop(), Stop::ToolCall);
        assert_eq!(sc.calls(), 1);
        // cut by max_new and still a call: the finish reason is tool_calls, not length
        assert_eq!(finish_of(sc.stop(), true, sc.calls()), Finish::ToolCalls);
        assert_eq!(openai_finish_reason(finish_of(sc.stop(), true, sc.calls())), "tool_calls");
        assert_eq!(anthropic_stop_reason(finish_of(sc.stop(), true, sc.calls())), "tool_use");
    }

    #[test]
    fn scanner_reports_a_call_it_cannot_emit() {
        // a `<tool_call>` in the reasoning that never closes: reported (one log line), nothing emitted
        let mut sc = Scanner::new(true, &[], &[], "call_", "chatcmpl-qwen4-7", true);
        let mut events = Vec::new();
        for piece in ["thinking ", "<tool_", "call>\n<function=ping>", "\n</function>"] {
            events.extend(sc.push(piece));
        }
        assert!(sc.saw_call_in_reasoning(), "the tag was split across pieces");
        events.extend(sc.finish());
        assert_eq!(calls_of(&events).len(), 0);
        assert_eq!(sc.calls(), 0);
        assert_eq!(sc.stop(), Stop::None, "the generation just ended");
        // a call cut inside the reasoning is not a call either
        let mut cut = Scanner::new(true, &[], &[], "call_", "chatcmpl-qwen4-7", true);
        cut.push("thinking <tool_call>\n<function=ping>\n<parameter=n>\n1");
        let events = cut.finish();
        assert_eq!(calls_of(&events).len(), 0);
        // and a raw /v1/completions generation never turns reasoning text into calls
        let mut raw = Scanner::new(false, &[], &[], "call_", "x", false);
        raw.push("<tool_call>\n<function=ping>\n</function>\n</tool_call>");
        assert_eq!(calls_of(&raw.finish()).len(), 0);
    }

    #[test]
    fn scanner_does_not_report_a_call_in_the_answer() {
        // a call after the close tag is content, parsed as usual, and not "inside the reasoning"
        let mut sc = Scanner::new(true, &[], &[], "call_", "chatcmpl-qwen4-7", true);
        let events = sc.push("thinking\n</think>\n<tool_call>\n<function=ping>\n</function>\n</tool_call>");
        assert_eq!(calls_of(&events).len(), 1);
        assert!(!sc.saw_call_in_reasoning());
    }
}

//! OpenAI tool-calling support and Meta Muse Glimmer 1.5 ATEM (`<atem:function_calls>`)
//! prompt rendering + streaming/non-streaming output parser.

use std::collections::{BTreeSet, HashMap};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

#[derive(Debug, Clone, Deserialize)]
pub struct ToolCallFnReq {
    pub name: String,
    #[serde(default)]
    pub arguments: Value,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ToolCallReq {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(rename = "type", default)]
    #[allow(dead_code)]
    pub kind: Option<String>,
    pub function: ToolCallFnReq,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatMsg {
    pub role: String,
    #[serde(default)]
    pub content: Value,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCallReq>>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub reasoning: Option<String>,
}

impl ChatMsg {
    pub fn simple(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Value::String(content.into()),
            name: None,
            tool_call_id: None,
            tool_calls: None,
            reasoning_content: None,
            reasoning: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ParsedToolCallFn {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ParsedToolCallFn,
}

/// Neutralise Muse Glimmer special tokens / media placeholders in caller-supplied text.
pub fn esc(value: &str) -> String {
    value
        .replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

pub fn esc_header(value: &str) -> String {
    esc(value).replace('\r', " ").replace('\n', " ")
}

pub fn esc_attr(value: &str) -> String {
    esc_header(value)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn unescape_attr(value: &str) -> String {
    value
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

pub fn extract_content_text(v: &Value) -> String {
    if let Some(s) = v.as_str() {
        return s.to_string();
    }
    if let Some(arr) = v.as_array() {
        let mut out = String::new();
        for part in arr {
            let ptype = part.get("type").and_then(|x| x.as_str()).unwrap_or("");
            if matches!(ptype, "text" | "input_text" | "output_text" | "")
                && let Some(t) = part.get("text").and_then(|x| x.as_str())
            {
                out.push_str(t);
            }
        }
        return out;
    }
    String::new()
}

pub fn parse_arguments_object(v: &Value) -> Map<String, Value> {
    if let Some(obj) = v.as_object() {
        return obj.clone();
    }
    if let Some(s) = v.as_str() {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Map::new();
        }
        if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(trimmed) {
            return obj;
        }
    }
    Map::new()
}

/// Render a single assistant tool call in official Muse Glimmer 1.5 ATEM XML format.
pub fn render_atem(tc: &ToolCallReq) -> String {
    let args = parse_arguments_object(&tc.function.arguments);
    let mut out = String::new();
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"");
    out.push_str(&esc_attr(&tc.function.name));
    out.push_str("\">\n");
    for (k, v) in &args {
        out.push_str("<atem:parameter name=\"");
        out.push_str(&esc_attr(k));
        out.push_str("\">");
        match v {
            Value::Bool(true) => out.push_str("true"),
            Value::Bool(false) => out.push_str("false"),
            Value::Null => out.push_str("null"),
            Value::String(s) => out.push_str(&esc(s)),
            Value::Number(n) => out.push_str(&n.to_string()),
            Value::Array(_) | Value::Object(_) => {
                let j = serde_json::to_string(v).unwrap_or_else(|_| "{}".into());
                out.push_str(&esc(&j));
            }
        }
        out.push_str("</atem:parameter>\n");
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
    out
}

fn render_fn_line(name: &str, fn_obj: &Value, deferred: bool) -> String {
    let desc = fn_obj
        .get("description")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let name_json = esc(&serde_json::to_string(name).unwrap_or_else(|_| "\"\"".into()));
    if deferred {
        let full_desc = if desc.is_empty() {
            "[deferred: use tool_search to load full schema]".to_string()
        } else {
            format!("{desc} [deferred: use tool_search to load full schema]")
        };
        let desc_json = esc(&serde_json::to_string(&full_desc).unwrap_or_else(|_| "\"\"".into()));
        return format!(
            "\n{{\"name\": {name_json}, \"description\": {desc_json}, \"defer_loading\": true}}"
        );
    }

    let desc_json = esc(&serde_json::to_string(desc).unwrap_or_else(|_| "\"\"".into()));
    let params_str = match fn_obj.get("parameters").and_then(|v| v.as_object()) {
        None => "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".into(),
        Some(obj) if obj.is_empty() => {
            "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".into()
        }
        Some(obj) if !obj.contains_key("additionalProperties") => {
            let mut cloned = obj.clone();
            cloned.insert("additionalProperties".into(), Value::Bool(false));
            serde_json::to_string(&Value::Object(cloned)).unwrap_or_else(|_| "{}".into())
        }
        Some(obj) => serde_json::to_string(&Value::Object(obj.clone())).unwrap_or_else(|_| "{}".into()),
    };
    let params_esc = esc(&params_str);
    format!(
        "\n{{\"name\": {name_json}, \"description\": {desc_json}, \"parameters\": {params_esc}}}"
    )
}

/// Render OpenAI `tools` definitions into the exact Muse Glimmer 1.5 system prompt section.
pub fn render_tool_defs(tools: &[Value]) -> String {
    let mut out = String::new();
    out.push_str("In this environment you have access to a set of tools you can use to answer the user's question.\n\n");
    out.push_str("You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n");
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n");
    out.push_str("Here are the functions available in JSONSchema format:\n");

    let mut meta = String::new();
    let mut fns = String::new();
    let mut has_loose = false;

    for tool in tools {
        let is_ns = tool.get("type").and_then(|v| v.as_str()) == Some("namespace");
        if is_ns {
            let ns_name = tool.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let ns_deferred = tool
                .get("defer_loading")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let raw_desc = tool
                .get("description")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let ns_desc = if ns_deferred {
                if raw_desc.is_empty() {
                    "[deferred: use tool_search to discover functions]".to_string()
                } else {
                    format!("{raw_desc} [deferred: use tool_search to discover functions]")
                }
            } else {
                raw_desc.to_string()
            };
            let ns_name_json = esc(&serde_json::to_string(ns_name).unwrap_or_else(|_| "\"\"".into()));
            let ns_desc_json = esc(&serde_json::to_string(&ns_desc).unwrap_or_else(|_| "\"\"".into()));
            if ns_deferred {
                meta.push_str(&format!(
                    "\n{{\"name\": {ns_name_json}, \"description\": {ns_desc_json}, \"has_deferred_functions\": true}}"
                ));
            } else {
                meta.push_str(&format!(
                    "\n{{\"name\": {ns_name_json}, \"description\": {ns_desc_json}}}"
                ));
            }
            if let Some(members) = tool.get("tools").and_then(|v| v.as_array()) {
                let mut any_t = false;
                let mut any_f = false;
                for m in members {
                    let mfn = m.get("function").unwrap_or(m);
                    let d = mfn.get("defer_loading").and_then(|v| v.as_bool());
                    any_t |= d != Some(false);
                    any_f |= d == Some(false);
                }
                for m in members {
                    let mfn = m.get("function").unwrap_or(m);
                    let mname = mfn.get("name").and_then(|v| v.as_str()).unwrap_or("");
                    let d = mfn.get("defer_loading").and_then(|v| v.as_bool());
                    let eager = any_t && any_f && d == Some(false);
                    if !ns_deferred || eager {
                        let def = if ns_deferred { !eager } else { d.unwrap_or(false) };
                        fns.push_str(&render_fn_line(&format!("{ns_name}.{mname}"), mfn, def));
                    }
                }
            }
        } else {
            let fn_obj = tool.get("function").unwrap_or(tool);
            let fname = fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or("");
            if fname.is_empty() {
                continue;
            }
            if !has_loose {
                meta.push_str("\n{\"name\": \"\", \"description\": \"\"}");
                has_loose = true;
            }
            let def = fn_obj
                .get("defer_loading")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            fns.push_str(&render_fn_line(fname, fn_obj, def));
        }
    }

    out.push_str("// Tool metadata");
    out.push_str(&meta);
    out.push_str("\n// Function schemas");
    out.push_str(&fns);
    out.push_str("\n\n");
    out.push_str("Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n");
    out.push_str("(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n");
    out.push_str("to=example_tool_name_1.example_function_name_1\n\n");
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n");
    out.push_str("<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n");
    out.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("to=example_tool_name_2.example_function_name_2\n\n");
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n");
    out.push_str("<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n");
    out.push_str("<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n");
    out.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("Tool Use Constraints:\n");
    out.push_str("You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
    out
}

/// Render the exact Muse Glimmer 1.5 valid recipients block.
pub fn render_valid_recipients(tools: Option<&[Value]>) -> String {
    let mut out = String::new();
    let mut recipients: Vec<String> = vec!["\"self\"".into(), "\"commentary\"".into()];
    out.push_str("Use the appropriate recipient for each message:\n\n");
    out.push_str("- \"self\": private reasoning and tool planning.\n");
    out.push_str("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");

    if let Some(tlist) = tools
        && !tlist.is_empty()
    {
        let mut names: BTreeSet<String> = BTreeSet::new();
        let mut first_loose: Option<String> = None;
        for tool in tlist {
            if tool.get("type").and_then(|v| v.as_str()) == Some("namespace") {
                if let Some(n) = tool.get("name").and_then(|v| v.as_str()) {
                    names.insert(format!("{n}.*"));
                }
            } else if first_loose.is_none() {
                let fn_obj = tool.get("function").unwrap_or(tool);
                if let Some(n) = fn_obj.get("name").and_then(|v| v.as_str())
                    && !n.is_empty()
                {
                    first_loose = Some(n.to_string());
                    names.insert(format!("[func_name] (e.g., {n})"));
                }
            }
        }
        for name in names {
            recipients.push(format!("\"{}\"", esc_header(&name)));
        }
        out.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }

    recipients.push("\"user\"".into());
    out.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");
    out.push_str(&format!("\n# Valid recipients: {}.", recipients.join(", ")));
    out
}

/// Lookup table mapping `function_name -> { param_name -> JSON Schema }` for accurate
/// ATEM parameter type coercion (preserving string params like `"42"` while converting
/// declared integer/number/boolean/array/object params).
#[derive(Debug, Default, Clone)]
pub struct ToolSchemaIndex {
    params: HashMap<String, HashMap<String, Value>>,
}

impl ToolSchemaIndex {
    pub fn from_tools(tools: Option<&[Value]>) -> Self {
        let mut idx = Self::default();
        let Some(tlist) = tools else {
            return idx;
        };
        for tool in tlist {
            if tool.get("type").and_then(|v| v.as_str()) == Some("namespace") {
                let ns = tool.get("name").and_then(|v| v.as_str()).unwrap_or("");
                if let Some(members) = tool.get("tools").and_then(|v| v.as_array()) {
                    for m in members {
                        let mfn = m.get("function").unwrap_or(m);
                        if let Some(mn) = mfn.get("name").and_then(|v| v.as_str()) {
                            idx.insert_fn(&format!("{ns}.{mn}"), mfn);
                        }
                    }
                }
            } else {
                let fn_obj = tool.get("function").unwrap_or(tool);
                if let Some(name) = fn_obj.get("name").and_then(|v| v.as_str()) {
                    idx.insert_fn(name, fn_obj);
                }
            }
        }
        idx
    }

    fn insert_fn(&mut self, name: &str, fn_obj: &Value) {
        let mut pmap = HashMap::new();
        if let Some(props) = fn_obj
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(|p| p.as_object())
        {
            for (k, v) in props {
                pmap.insert(k.clone(), v.clone());
            }
        }
        self.params.insert(name.to_string(), pmap);
    }

    pub fn coerce_param(&self, fn_name: &str, param_name: &str, raw: &str) -> Value {
        let schema = self
            .params
            .get(fn_name)
            .and_then(|m| m.get(param_name));

        let Some(schema) = schema else {
            return coerce_untyped(raw);
        };

        let mut allowed_types: Vec<&str> = Vec::new();
        collect_schema_types(schema, &mut allowed_types);
        if allowed_types.is_empty() {
            return coerce_untyped(raw);
        }

        let has_str = allowed_types.contains(&"string");
        let has_null = allowed_types.contains(&"null");
        let has_bool = allowed_types.contains(&"boolean");
        let has_int = allowed_types.contains(&"integer");
        let has_num = allowed_types.contains(&"number");
        let has_arr = allowed_types.contains(&"array");
        let has_obj = allowed_types.contains(&"object");

        // If the schema only allows string (or string|null), NEVER coerce numbers/booleans/JSON!
        if has_str && !has_bool && !has_int && !has_num && !has_arr && !has_obj {
            if has_null && raw.trim() == "null" {
                return Value::Null;
            }
            return Value::String(raw.to_string());
        }

        let trimmed = raw.trim();
        if has_null && trimmed == "null" {
            return Value::Null;
        }
        if has_bool {
            if trimmed == "true" {
                return Value::Bool(true);
            }
            if trimmed == "false" {
                return Value::Bool(false);
            }
        }
        if has_int {
            if let Ok(i) = trimmed.parse::<i64>() {
                return Value::Number(i.into());
            }
            if let Ok(u) = trimmed.parse::<u64>() {
                return Value::Number(u.into());
            }
        }
        if has_num
            && let Ok(Value::Number(n)) = serde_json::from_str::<Value>(trimmed)
        {
            return Value::Number(n);
        }
        if has_arr
            && let Ok(v @ Value::Array(_)) = serde_json::from_str::<Value>(trimmed)
        {
            return v;
        }
        if has_obj
            && let Ok(v @ Value::Object(_)) = serde_json::from_str::<Value>(trimmed)
        {
            return v;
        }
        Value::String(raw.to_string())
    }
}

fn collect_schema_types<'a>(schema: &'a Value, out: &mut Vec<&'a str>) {
    if let Some(t) = schema.get("type").and_then(|v| v.as_str()) {
        out.push(t);
    } else if let Some(arr) = schema.get("type").and_then(|v| v.as_array()) {
        for item in arr {
            if let Some(t) = item.as_str() {
                out.push(t);
            }
        }
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(arr) = schema.get(key).and_then(|v| v.as_array()) {
            for sub in arr {
                collect_schema_types(sub, out);
            }
        }
    }
}

fn coerce_untyped(raw: &str) -> Value {
    let trimmed = raw.trim();
    if trimmed == "true" {
        return Value::Bool(true);
    }
    if trimmed == "false" {
        return Value::Bool(false);
    }
    if trimmed == "null" {
        return Value::Null;
    }
    if ((trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']')))
        && let Ok(v) = serde_json::from_str::<Value>(trimmed)
    {
        return v;
    }
    if let Ok(i) = trimmed.parse::<i64>() {
        return Value::Number(i.into());
    }
    Value::String(raw.to_string())
}

/// Extract the value of `name="..."` or `name='...'` inside an XML opening tag's attributes.
fn extract_name_attr(attrs: &str) -> Option<String> {
    let idx = attrs.find("name")?;
    let rest = attrs[idx + 4..].trim_start();
    let rest = rest.strip_prefix('=')?.trim_start();
    let quote = rest.chars().next()?;
    if quote != '"' && quote != '\'' {
        return None;
    }
    let after = &rest[1..];
    let end = after.find(quote)?;
    Some(unescape_attr(&after[..end]))
}

/// Parse all `<atem:invoke name="...">...</atem:invoke>` (or `<invoke ...>`) tool calls from `text`.
pub fn parse_atem_tool_calls(
    text: &str,
    schemas: &ToolSchemaIndex,
    id_prefix: &str,
    next_idx: &mut usize,
    fallback_tool_name: Option<&str>,
) -> Vec<ParsedToolCall> {
    let mut calls = Vec::new();
    let mut pos = 0usize;

    while pos < text.len() {
        // Locate next `<atem:invoke` or `<invoke`.
        let next_atem = text[pos..].find("<atem:invoke");
        let next_bare = text[pos..].find("<invoke");
        let (rel, tag_len, close_tag) = match (next_atem, next_bare) {
            (Some(a), Some(b)) if a <= b => (a, "<atem:invoke".len(), "</atem:invoke>"),
            (Some(a), None) => (a, "<atem:invoke".len(), "</atem:invoke>"),
            (_, Some(b)) => (b, "<invoke".len(), "</invoke>"),
            (None, None) => break,
        };
        let tag_start = pos + rel;
        let after_tag = tag_start + tag_len;
        let Some(gt_rel) = text[after_tag..].find('>') else {
            break;
        };
        let attrs = &text[after_tag..after_tag + gt_rel];
        let body_start = after_tag + gt_rel + 1;
        let (body, next_pos) = if let Some(c_rel) = text[body_start..].find(close_tag) {
            (&text[body_start..body_start + c_rel], body_start + c_rel + close_tag.len())
        } else if let Some(c_rel) = text[body_start..].find("</atem:function_calls>") {
            (&text[body_start..body_start + c_rel], body_start + c_rel)
        } else {
            (&text[body_start..], text.len())
        };
        pos = next_pos;

        let Some(fn_name) = extract_name_attr(attrs).filter(|s| !s.is_empty()) else {
            continue;
        };

        let mut args_map = Map::new();
        let mut ppos = 0usize;
        while ppos < body.len() {
            let p_atem = body[ppos..].find("<atem:parameter");
            let p_bare = body[ppos..].find("<parameter");
            let (prel, ptag_len, pclose) = match (p_atem, p_bare) {
                (Some(a), Some(b)) if a <= b => (a, "<atem:parameter".len(), "</atem:parameter>"),
                (Some(a), None) => (a, "<atem:parameter".len(), "</atem:parameter>"),
                (_, Some(b)) => (b, "<parameter".len(), "</parameter>"),
                (None, None) => break,
            };
            let ptag_start = ppos + prel;
            let pafter = ptag_start + ptag_len;
            let Some(pgt) = body[pafter..].find('>') else {
                break;
            };
            let pattrs = &body[pafter..pafter + pgt];
            let pval_start = pafter + pgt + 1;
            let Some(pc_rel) = body[pval_start..].find(pclose) else {
                break;
            };
            let raw_val = &body[pval_start..pval_start + pc_rel];
            ppos = pval_start + pc_rel + pclose.len();

            if let Some(pname) = extract_name_attr(pattrs) {
                let coerced = schemas.coerce_param(&fn_name, &pname, raw_val);
                args_map.insert(pname, coerced);
            }
        }

        let id = format!("call_{id_prefix}_{}", *next_idx);
        *next_idx += 1;
        let args_json = serde_json::to_string(&Value::Object(args_map)).unwrap_or_else(|_| "{}".into());
        calls.push(ParsedToolCall {
            id,
            kind: "function".into(),
            function: ParsedToolCallFn {
                name: fn_name,
                arguments: args_json,
            },
        });
    }

    // Defensive fallback: if recipient was `to=<tool_name>` and body was a raw JSON object
    // (without `<atem:invoke>`), convert it into a valid tool call.
    if calls.is_empty()
        && let Some(fname) = fallback_tool_name
        && !fname.is_empty()
        && fname != "tool"
    {
        let trimmed = text.trim();
        if trimmed.starts_with('{')
            && trimmed.ends_with('}')
            && let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(trimmed)
        {
            let id = format!("call_{id_prefix}_{}", *next_idx);
            *next_idx += 1;
            let args_json = serde_json::to_string(&Value::Object(obj)).unwrap_or_else(|_| "{}".into());
            calls.push(ParsedToolCall {
                id,
                kind: "function".into(),
                function: ParsedToolCallFn {
                    name: fname.to_string(),
                    arguments: args_json,
                },
            });
        }
    }

    calls
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamEvent {
    ContentDelta(String),
    ReasoningDelta(String),
    ToolCall(ParsedToolCall),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Recipient {
    Reasoning,
    Text,
    Tool(String),
}

#[derive(Debug, Clone)]
enum Phase {
    Header {
        buf: String,
    },
    Body {
        recipient: Recipient,
        raw: String,
        emitted: usize,
        in_atem: bool,
        atem_start: usize,
    },
}

const ATEM_OPEN_TAGS: [&str; 2] = ["<atem:function_calls>", "<function_calls>"];
const ATEM_CLOSE_TAGS: [&str; 2] = ["</atem:function_calls>", "</function_calls>"];

/// Compute the length of the longest suffix of `s` that is a strict prefix of any ATEM open tag.
fn trailing_atem_prefix_len(s: &str) -> usize {
    let mut best = 0usize;
    for tag in ATEM_OPEN_TAGS {
        let max_k = s.len().min(tag.len().saturating_sub(1));
        for k in (1..=max_k).rev() {
            if s.is_char_boundary(s.len() - k) && s[s.len() - k..] == tag[..k] {
                if k > best {
                    best = k;
                }
                break;
            }
        }
    }
    best
}

fn find_first_tag<'a>(s: &str, tags: &[&'a str]) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for &t in tags {
        if let Some(pos) = s.find(t)
            && best.is_none_or(|(bp, _)| pos < bp)
        {
            best = Some((pos, t));
        }
    }
    best
}

fn parse_recipient(header: &str) -> Recipient {
    let h = header.trim();
    let rec = if let Some(idx) = h.find("to=") {
        h[idx + 3..].split_whitespace().next().unwrap_or("")
    } else {
        ""
    };
    match rec {
        "self" => Recipient::Reasoning,
        "" | "user" | "commentary" => Recipient::Text,
        other => Recipient::Tool(other.to_string()),
    }
}

/// Incremental UTF-8-safe, channel-aware parser for Muse Glimmer 1.5 token streams.
/// Routes `to=self` -> `ReasoningDelta`, `to=user`/`to=commentary` -> `ContentDelta`
/// (with live `<atem:function_calls>` interception), and `to=<tool>` -> `ToolCall`.
pub struct GlimmerStreamParser {
    phase: Phase,
    utf8_pending: Vec<u8>,
    schemas: ToolSchemaIndex,
    id_prefix: String,
    next_call_idx: usize,
}

impl GlimmerStreamParser {
    pub fn new(
        initial_recipient: Option<&str>,
        schemas: ToolSchemaIndex,
        id_prefix: String,
    ) -> Self {
        let phase = match initial_recipient {
            None => Phase::Header { buf: String::new() },
            Some("user") | Some("commentary") | Some("") => Phase::Body {
                recipient: Recipient::Text,
                raw: String::new(),
                emitted: 0,
                in_atem: false,
                atem_start: 0,
            },
            Some("self") => Phase::Body {
                recipient: Recipient::Reasoning,
                raw: String::new(),
                emitted: 0,
                in_atem: false,
                atem_start: 0,
            },
            Some(tool) => Phase::Body {
                recipient: Recipient::Tool(tool.to_string()),
                raw: String::new(),
                emitted: 0,
                in_atem: false,
                atem_start: 0,
            },
        };
        Self {
            phase,
            utf8_pending: Vec::new(),
            schemas,
            id_prefix,
            next_call_idx: 0,
        }
    }

    fn drain_valid_utf8(&mut self, flush_incomplete: bool) -> String {
        if self.utf8_pending.is_empty() {
            return String::new();
        }
        match std::str::from_utf8(&self.utf8_pending) {
            Ok(s) => {
                let out = s.to_string();
                self.utf8_pending.clear();
                out
            }
            Err(e) => {
                let valid_up_to = e.valid_up_to();
                let mut out = String::new();
                if valid_up_to > 0 {
                    out.push_str(
                        std::str::from_utf8(&self.utf8_pending[..valid_up_to]).unwrap_or(""),
                    );
                    self.utf8_pending.drain(..valid_up_to);
                }
                if flush_incomplete || e.error_len().is_some() {
                    out.push_str(&String::from_utf8_lossy(&self.utf8_pending));
                    self.utf8_pending.clear();
                }
                out
            }
        }
    }

    pub fn push_bytes(&mut self, bytes: &[u8], events: &mut Vec<StreamEvent>) {
        if bytes.is_empty() {
            return;
        }
        self.utf8_pending.extend_from_slice(bytes);
        let text = self.drain_valid_utf8(false);
        if !text.is_empty() {
            self.push_text(&text, events);
        }
    }

    fn push_text(&mut self, text: &str, events: &mut Vec<StreamEvent>) {
        match &mut self.phase {
            Phase::Header { buf } => {
                buf.push_str(text);
            }
            Phase::Body {
                recipient,
                raw,
                emitted,
                in_atem,
                atem_start,
            } => match recipient {
                Recipient::Reasoning => {
                    raw.push_str(text);
                    *emitted = raw.len();
                    events.push(StreamEvent::ReasoningDelta(text.to_string()));
                }
                Recipient::Tool(_) => {
                    raw.push_str(text);
                }
                Recipient::Text => {
                    raw.push_str(text);
                    loop {
                        if !*in_atem {
                            let tail = &raw[*emitted..];
                            if let Some((pos, _tag)) = find_first_tag(tail, &ATEM_OPEN_TAGS) {
                                if pos > 0 {
                                    events.push(StreamEvent::ContentDelta(tail[..pos].to_string()));
                                }
                                *atem_start = *emitted + pos;
                                *emitted = *atem_start;
                                *in_atem = true;
                            } else {
                                let hold = trailing_atem_prefix_len(tail);
                                let safe_len = tail.len() - hold;
                                if safe_len > 0 {
                                    events.push(StreamEvent::ContentDelta(
                                        tail[..safe_len].to_string(),
                                    ));
                                    *emitted += safe_len;
                                }
                                break;
                            }
                        } else {
                            let block_tail = &raw[*atem_start..];
                            if let Some((cpos, ctag)) = find_first_tag(block_tail, &ATEM_CLOSE_TAGS)
                            {
                                let block_end = *atem_start + cpos + ctag.len();
                                let block = &raw[*atem_start..block_end];
                                let calls = parse_atem_tool_calls(
                                    block,
                                    &self.schemas,
                                    &self.id_prefix,
                                    &mut self.next_call_idx,
                                    None,
                                );
                                for c in calls {
                                    events.push(StreamEvent::ToolCall(c));
                                }
                                *emitted = block_end;
                                *in_atem = false;
                            } else {
                                break;
                            }
                        }
                    }
                }
            },
        }
    }

    pub fn on_start_or_eom(&mut self, events: &mut Vec<StreamEvent>) {
        self.flush_current_body(events);
        self.phase = Phase::Header { buf: String::new() };
    }

    pub fn on_message_token(&mut self, events: &mut Vec<StreamEvent>) {
        let leftover = self.drain_valid_utf8(true);
        if !leftover.is_empty() {
            self.push_text(&leftover, events);
        }
        let recipient = match &self.phase {
            Phase::Header { buf } => parse_recipient(buf),
            Phase::Body { .. } => {
                self.flush_current_body(events);
                Recipient::Text
            }
        };
        self.phase = Phase::Body {
            recipient,
            raw: String::new(),
            emitted: 0,
            in_atem: false,
            atem_start: 0,
        };
    }

    pub fn finish(&mut self, events: &mut Vec<StreamEvent>) {
        self.flush_current_body(events);
    }

    fn flush_current_body(&mut self, events: &mut Vec<StreamEvent>) {
        let leftover = self.drain_valid_utf8(true);
        if !leftover.is_empty() {
            self.push_text(&leftover, events);
        }
        match &mut self.phase {
            Phase::Header { .. } => {}
            Phase::Body {
                recipient,
                raw,
                emitted,
                in_atem,
                atem_start,
            } => match recipient {
                Recipient::Reasoning => {}
                Recipient::Tool(hint) => {
                    let calls = parse_atem_tool_calls(
                        raw,
                        &self.schemas,
                        &self.id_prefix,
                        &mut self.next_call_idx,
                        Some(hint.as_str()),
                    );
                    for c in calls {
                        events.push(StreamEvent::ToolCall(c));
                    }
                    raw.clear();
                    *emitted = 0;
                }
                Recipient::Text => {
                    if *in_atem {
                        let tail = &raw[*atem_start..];
                        let calls = parse_atem_tool_calls(
                            tail,
                            &self.schemas,
                            &self.id_prefix,
                            &mut self.next_call_idx,
                            None,
                        );
                        if !calls.is_empty() {
                            for c in calls {
                                events.push(StreamEvent::ToolCall(c));
                            }
                        } else if !tail.is_empty() {
                            events.push(StreamEvent::ContentDelta(tail.to_string()));
                        }
                        *emitted = raw.len();
                        *in_atem = false;
                    } else if *emitted < raw.len() {
                        events.push(StreamEvent::ContentDelta(raw[*emitted..].to_string()));
                        *emitted = raw.len();
                    }
                }
            },
        }
    }
}

/// Extract optional forced function name from OpenAI `tool_choice` (`{"type":"function","function":{"name":"..."}}`).
pub fn forced_tool_name(tool_choice: Option<&Value>) -> Option<String> {
    let tc = tool_choice?;
    if tc.get("type").and_then(|v| v.as_str()) == Some("function")
        && let Some(name) = tc
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(|n| n.as_str())
        && !name.is_empty()
    {
        return Some(name.to_string());
    }
    None
}

pub fn tools_disabled_by_choice(tool_choice: Option<&Value>) -> bool {
    tool_choice.and_then(|v| v.as_str()) == Some("none")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_atem_with_schema_coercion_and_preserves_string_spaces() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Write file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                        "line": {"type": "integer"},
                        "create": {"type": "boolean"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "version": {"type": "string"}
                    }
                }
            }
        })];
        let schemas = ToolSchemaIndex::from_tools(Some(&tools));
        let raw = concat!(
            "<atem:function_calls>\n",
            "<atem:invoke name=\"write_file\">\n",
            "<atem:parameter name=\"path\">src/main.rs</atem:parameter>\n",
            "<atem:parameter name=\"content\">  fn f<T>() -> bool { a < b && c > d }\n</atem:parameter>\n",
            "<atem:parameter name=\"line\">42</atem:parameter>\n",
            "<atem:parameter name=\"create\">true</atem:parameter>\n",
            "<atem:parameter name=\"tags\">[\"rust\", \"chaos\"]</atem:parameter>\n",
            "<atem:parameter name=\"version\">123</atem:parameter>\n",
            "</atem:invoke>\n",
            "</atem:function_calls>"
        );
        let mut idx = 0;
        let calls = parse_atem_tool_calls(raw, &schemas, "t", &mut idx, None);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "write_file");
        let parsed: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(parsed["path"], "src/main.rs");
        assert_eq!(parsed["content"], "  fn f<T>() -> bool { a < b && c > d }\n");
        assert_eq!(parsed["line"], 42);
        assert_eq!(parsed["create"], true);
        assert_eq!(parsed["tags"], json!(["rust", "chaos"]));
        // Declared as string -> must remain string "123", not integer 123!
        assert_eq!(parsed["version"], "123");
    }

    #[test]
    fn stream_parser_routes_reasoning_commentary_and_parallel_tool_calls() {
        let tools = vec![
            json!({"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}),
            json!({"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}}),
        ];
        let schemas = ToolSchemaIndex::from_tools(Some(&tools));
        let mut parser = GlimmerStreamParser::new(None, schemas, "1".into());
        let mut events = Vec::new();

        // Turn: to=self -> to=commentary -> to=read -> to=bash
        parser.push_bytes(b" to=self", &mut events);
        parser.on_message_token(&mut events);
        parser.push_bytes(b"Let me check.", &mut events);
        parser.on_start_or_eom(&mut events);

        parser.push_bytes(b"assistant to=commentary", &mut events);
        parser.on_message_token(&mut events);
        parser.push_bytes(b"Reading file...", &mut events);
        parser.on_start_or_eom(&mut events);

        parser.push_bytes(b"assistant to=read", &mut events);
        parser.on_message_token(&mut events);
        parser.push_bytes(
            b"<atem:function_calls>\n<atem:invoke name=\"read\">\n<atem:parameter name=\"path\">Cargo.toml</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
            &mut events,
        );
        parser.on_start_or_eom(&mut events);

        parser.push_bytes(b"assistant to=bash", &mut events);
        parser.on_message_token(&mut events);
        parser.push_bytes(
            b"<atem:function_calls>\n<atem:invoke name=\"bash\">\n<atem:parameter name=\"cmd\">ls</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
            &mut events,
        );
        parser.finish(&mut events);

        let reasoning: String = events
            .iter()
            .filter_map(|e| match e {
                StreamEvent::ReasoningDelta(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let content: String = events
            .iter()
            .filter_map(|e| match e {
                StreamEvent::ContentDelta(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let tcs: Vec<&ParsedToolCall> = events
            .iter()
            .filter_map(|e| match e {
                StreamEvent::ToolCall(tc) => Some(tc),
                _ => None,
            })
            .collect();

        assert_eq!(reasoning, "Let me check.");
        assert_eq!(content, "Reading file...");
        assert_eq!(tcs.len(), 2);
        assert_eq!(tcs[0].function.name, "read");
        assert_eq!(tcs[0].function.arguments, "{\"path\":\"Cargo.toml\"}");
        assert_eq!(tcs[1].function.name, "bash");
        assert_eq!(tcs[1].function.arguments, "{\"cmd\":\"ls\"}");
    }

    #[test]
    fn stream_parser_intercepts_atem_embedded_in_user_channel_without_leaking_markup() {
        let schemas = ToolSchemaIndex::default();
        let mut parser = GlimmerStreamParser::new(Some("user"), schemas, "2".into());
        let mut events = Vec::new();

        // Feed byte-by-byte to stress partial prefix buffering and UTF-8 handling!
        let payload = "Checking a < b (Gr\u{00fc}\u{00df}e)\n<atem:function_calls>\n<atem:invoke name=\"ls\">\n<atem:parameter name=\"dir\">.</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        for b in payload.as_bytes() {
            parser.push_bytes(&[*b], &mut events);
        }
        parser.finish(&mut events);

        let content: String = events
            .iter()
            .filter_map(|e| match e {
                StreamEvent::ContentDelta(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let tcs: Vec<&ParsedToolCall> = events
            .iter()
            .filter_map(|e| match e {
                StreamEvent::ToolCall(tc) => Some(tc),
                _ => None,
            })
            .collect();

        assert_eq!(content, "Checking a < b (Gr\u{00fc}\u{00df}e)\n");
        assert!(!content.contains("atem:"));
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].function.name, "ls");
        assert_eq!(tcs[0].function.arguments, "{\"dir\":\".\"}");
    }

    #[test]
    fn renders_tool_defs_valid_recipients_and_atem_roundtrip() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from disk",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"]
                }
            }
        })];
        let defs = render_tool_defs(&tools);
        assert!(defs.contains("// Tool metadata"));
        assert!(defs.contains("// Function schemas"));
        assert!(defs.contains("\"name\": \"read_file\""));
        assert!(defs.contains("\"additionalProperties\":false"));

        let rec = render_valid_recipients(Some(&tools));
        assert!(rec.contains("\"[func_name] (e.g., read_file)\""));
        assert!(rec.contains("- \"tool\" or \"[tool name]\""));

        let req = ToolCallReq {
            id: Some("call_1".into()),
            kind: Some("function".into()),
            function: ToolCallFnReq {
                name: "read_file".into(),
                arguments: Value::String("{\"path\":\"README.md\"}".into()),
            },
        };
        let rendered = render_atem(&req);
        assert!(rendered.contains("<atem:invoke name=\"read_file\">"));
        assert!(rendered.contains("<atem:parameter name=\"path\">README.md</atem:parameter>"));
    }
}

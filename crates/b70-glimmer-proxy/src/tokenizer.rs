//! Clean-room Meta Muse Glimmer 1.5 GPT-2 ByteLevel BPE tokenizer (`tokenizer.json`, 202,048 vocab)
//! and `chat_template.jinja` prompt encoder.

use std::collections::HashMap;
use std::path::Path;

use serde_json::Value;

use crate::tools::{
    ChatMsg, esc, esc_attr, esc_header, extract_content_text, forced_tool_name, render_atem,
    render_tool_defs, render_valid_recipients, tools_disabled_by_choice,
};

pub const GLIMMER_BOS: u32 = 200_000;
pub const GLIMMER_EOS: u32 = 200_001;
pub const GLIMMER_EOM: u32 = 200_007;
pub const GLIMMER_EOT: u32 = 200_008;
pub const GLIMMER_START: u32 = 200_022;
pub const GLIMMER_MESSAGE: u32 = 200_023;

fn build_gpt2_unicode_to_byte() -> HashMap<char, u8> {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut map = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        if let Some(ch) = char::from_u32(c) {
            map.insert(ch, b);
        }
    }
    map
}

fn decode_gpt2_piece(s: &str, u2b: &HashMap<char, u8>) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len());
    for ch in s.chars() {
        if let Some(&b) = u2b.get(&ch) {
            out.push(b);
        } else {
            let mut tmp = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
        }
    }
    out
}

pub struct GlimmerTokenizer {
    byte_to_id: [u32; 256],
    piece_to_id: HashMap<Vec<u8>, u32>,
    merges: HashMap<(u32, u32), (u32, u32)>,
    decoder: Vec<Vec<u8>>,
    special_dec: HashMap<u32, String>,
}

impl GlimmerTokenizer {
    pub fn from_tokenizer_json(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let root: serde_json::Value =
            serde_json::from_slice(&raw).map_err(|e| format!("parse {}: {e}", path.display()))?;
        let u2b = build_gpt2_unicode_to_byte();

        let model = root
            .get("model")
            .ok_or_else(|| format!("{}: missing model object", path.display()))?;
        let vocab_obj = model
            .get("vocab")
            .and_then(|v| v.as_object())
            .ok_or_else(|| format!("{}: missing model.vocab", path.display()))?;

        let mut max_id = 202_047usize;
        if let Some(arr) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(id) = item.get("id").and_then(|v| v.as_u64()) {
                    max_id = max_id.max(id as usize);
                }
            }
        }
        let mut decoder: Vec<Vec<u8>> = vec![Vec::new(); max_id + 1];
        let mut piece_to_id: HashMap<Vec<u8>, u32> = HashMap::with_capacity(vocab_obj.len());
        let mut str_to_id: HashMap<String, u32> = HashMap::with_capacity(vocab_obj.len());
        let mut byte_to_id = [0u32; 256];

        for (tok_str, id_val) in vocab_obj {
            let Some(id_u64) = id_val.as_u64() else {
                continue;
            };
            let id = id_u64 as u32;
            let bytes = decode_gpt2_piece(tok_str, &u2b);
            if bytes.len() == 1 {
                byte_to_id[bytes[0] as usize] = id;
            }
            if (id as usize) < decoder.len() {
                decoder[id as usize] = bytes.clone();
            }
            piece_to_id.insert(bytes, id);
            str_to_id.insert(tok_str.clone(), id);
        }

        let mut special_dec = HashMap::new();
        if let Some(arr) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for item in arr {
                let (Some(id_u64), Some(content)) = (
                    item.get("id").and_then(|v| v.as_u64()),
                    item.get("content").and_then(|v| v.as_str()),
                ) else {
                    continue;
                };
                let id = id_u64 as u32;
                special_dec.insert(id, content.to_string());
                if (id as usize) < decoder.len() && decoder[id as usize].is_empty() {
                    decoder[id as usize] = content.as_bytes().to_vec();
                }
            }
        }

        let merges_arr = model
            .get("merges")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("{}: missing model.merges", path.display()))?;
        let mut merges: HashMap<(u32, u32), (u32, u32)> = HashMap::with_capacity(merges_arr.len());
        for (rank, entry) in merges_arr.iter().enumerate() {
            let (a_str, b_str) = if let Some(s) = entry.as_str() {
                let Some((a, b)) = s.split_once(' ') else {
                    continue;
                };
                (a, b)
            } else if let Some(pair) = entry.as_array()
                && pair.len() == 2
                && let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str())
            {
                (a, b)
            } else {
                continue;
            };
            if let (Some(&a_id), Some(&b_id)) = (str_to_id.get(a_str), str_to_id.get(b_str)) {
                let mut merged = String::with_capacity(a_str.len() + b_str.len());
                merged.push_str(a_str);
                merged.push_str(b_str);
                if let Some(&m_id) = str_to_id.get(&merged) {
                    merges.insert((a_id, b_id), (rank as u32, m_id));
                }
            }
        }

        Ok(Self {
            byte_to_id,
            piece_to_id,
            merges,
            decoder,
            special_dec,
        })
    }

    pub fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) {
        for chunk in pretokenize_glimmer_chunks(text) {
            if let Some(&id) = self.piece_to_id.get(chunk.as_bytes()) {
                out.push(id);
            } else {
                self.bpe_encode_bytes(chunk.as_bytes(), out);
            }
        }
    }

    fn bpe_encode_bytes(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        let mut ids: Vec<u32> = piece.iter().map(|&b| self.byte_to_id[b as usize]).collect();
        while ids.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_pos = usize::MAX;
            let mut best_merged = 0u32;
            for i in 0..ids.len() - 1 {
                if let Some(&(rank, merged)) = self.merges.get(&(ids[i], ids[i + 1]))
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_pos = i;
                    best_merged = merged;
                }
            }
            if best_pos == usize::MAX {
                break;
            }
            ids[best_pos] = best_merged;
            ids.remove(best_pos + 1);
        }
        out.extend_from_slice(&ids);
    }

    pub fn token_bytes(&self, id: u32) -> &[u8] {
        if self.special_dec.contains_key(&id) {
            return &[];
        }
        self.decoder.get(id as usize).map(|v| v.as_slice()).unwrap_or(&[])
    }

    #[inline]
    pub fn is_stop_token(&self, id: u32) -> bool {
        id == GLIMMER_EOT || id == GLIMMER_EOS
    }

    fn push_escaped_text(&self, text: &str, out: &mut Vec<u32>) {
        self.encode_ordinary(&esc(text), out);
    }

    /// Encode OpenAI chat messages (including `tools`, `tool_calls`, `role: "tool"`, `reasoning_content`,
    /// and `response_format`) using Meta Muse Glimmer 1.5 `chat_template.jinja`.
    /// Returns `(prompt_tokens, initial_recipient)` where `initial_recipient` is `None` when the prompt
    /// ends at `<|start|>assistant` (model chooses recipient) or `Some(recipient)` when prefilled.
    pub fn encode_chat_full(
        &self,
        messages: &[ChatMsg],
        tools: Option<&[Value]>,
        tool_choice: Option<&Value>,
        response_format: Option<&Value>,
        enable_thinking: bool,
        reasoning_effort: Option<&str>,
    ) -> (Vec<u32>, Option<String>) {
        let mut tokens = Vec::with_capacity(512);
        tokens.push(GLIMMER_BOS);

        let active_tools: Option<&[Value]> = match tools {
            Some(t) if !t.is_empty() && !tools_disabled_by_choice(tool_choice) => Some(t),
            _ => None,
        };

        let effort_strength: u32 = match reasoning_effort.map(|s| s.to_ascii_lowercase()).as_deref()
        {
            Some("low") | Some("none") | Some("off") => 8,
            Some("medium") => 32,
            Some("high") => 256,
            Some("xhigh") => 512,
            _ => {
                if enable_thinking {
                    256
                } else {
                    8
                }
            }
        };

        let mut sys_instructions = String::new();
        let mut rest_start = 0usize;
        if let Some(first) = messages.first()
            && (first.role == "system" || first.role == "developer")
        {
            let raw = extract_content_text(&first.content)
                .replace("Reasoning effort", "Reasoning strength")
                .replace("Reasoning Effort", "Reasoning Strength")
                .replace("reasoning effort", "reasoning strength")
                .replace("REASONING EFFORT", "REASONING STRENGTH");
            sys_instructions.push_str(&raw);
            rest_start = 1;
        }

        let today_date = {
            let secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0);
            // Howard Hinnant civil-from-days algorithm (UTC YYYY-MM-DD).
            let z = secs.div_euclid(86_400) + 719_468;
            let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
            let doe = (z - era * 146_097) as u64;
            let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
            let y = (yoe as i64) + era * 400;
            let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
            let mp = (5 * doy + 2) / 153;
            let d = doy - (153 * mp + 2) / 5 + 1;
            let m = if mp < 10 { mp + 3 } else { mp - 9 };
            let y = if m <= 2 { y + 1 } else { y };
            format!("Current date: {y:04}-{m:02}-{d:02}.")
        };
        let mut sys_parts: Vec<String> = vec![
            "You are an open source large language model trained by Meta Superintelligence Labs"
                .into(),
            "Knowledge cutoff: 2026-02-28.".into(),
            today_date,
        ];
        if !sys_instructions.is_empty() {
            sys_parts.push(esc(&sys_instructions));
        }
        if let Some(tlist) = active_tools {
            sys_parts.push(render_tool_defs(tlist).trim().to_string());
            if tool_choice.and_then(|v| v.as_str()) == Some("required") {
                sys_parts.push(
                    "You must invoke at least one of the available tools in this turn.".into(),
                );
            }
        }
        if let Some(rf) = response_format
            && rf.get("type").and_then(|v| v.as_str()) == Some("json_schema")
            && let Some(schema) = rf
                .get("json_schema")
                .and_then(|j| j.get("schema"))
                .filter(|s| s.is_object())
        {
            let schema_json = serde_json::to_string(schema).unwrap_or_else(|_| "{}".into());
            sys_parts.push(format!(
                "In your final response to the user's latest message the output must adhere to the following json schema: {}",
                esc(&schema_json)
            ));
        }
        if !sys_instructions
            .to_ascii_lowercase()
            .contains("reasoning strength:")
        {
            sys_parts.push(format!("Reasoning strength: {effort_strength}."));
        }
        sys_parts.push(render_valid_recipients(active_tools).trim().to_string());

        tokens.push(GLIMMER_START);
        self.encode_ordinary("system", &mut tokens);
        tokens.push(GLIMMER_MESSAGE);
        self.encode_ordinary(&sys_parts.join("\n\n"), &mut tokens);
        tokens.push(GLIMMER_EOT);

        let rest = &messages[rest_start..];
        for (idx, msg) in rest.iter().enumerate() {
            let role = msg.role.as_str();
            let same_next = rest.get(idx + 1).is_some_and(|n| n.role == role);
            let end_tok = if same_next { GLIMMER_EOM } else { GLIMMER_EOT };

            match role {
                "system" | "developer" => {
                    tokens.push(GLIMMER_START);
                    self.encode_ordinary(role, &mut tokens);
                    tokens.push(GLIMMER_MESSAGE);
                    self.push_escaped_text(&extract_content_text(&msg.content), &mut tokens);
                    tokens.push(GLIMMER_EOT);
                }
                "user" => {
                    tokens.push(GLIMMER_START);
                    self.encode_ordinary("user", &mut tokens);
                    tokens.push(GLIMMER_MESSAGE);
                    self.push_escaped_text(&extract_content_text(&msg.content), &mut tokens);
                    tokens.push(GLIMMER_EOT);
                }
                "tool" => {
                    let tname = resolve_tool_name(msg, messages);
                    tokens.push(GLIMMER_START);
                    self.encode_ordinary(&format!("tool {}", esc_header(&tname)), &mut tokens);
                    tokens.push(GLIMMER_MESSAGE);
                    self.encode_ordinary(
                        &format!("<tool_output name=\"{}\">\n", esc_attr(&tname)),
                        &mut tokens,
                    );
                    self.push_escaped_text(&extract_content_text(&msg.content), &mut tokens);
                    self.encode_ordinary("\n</tool_output>", &mut tokens);
                    tokens.push(end_tok);
                }
                "assistant" => {
                    let reasoning = msg
                        .reasoning_content
                        .as_deref()
                        .or(msg.reasoning.as_deref())
                        .filter(|s| !s.is_empty());
                    if let Some(rtxt) = reasoning {
                        tokens.push(GLIMMER_START);
                        self.encode_ordinary("assistant to=self", &mut tokens);
                        tokens.push(GLIMMER_MESSAGE);
                        self.push_escaped_text(rtxt, &mut tokens);
                        tokens.push(GLIMMER_EOM);
                    }
                    let body = extract_content_text(&msg.content);
                    if let Some(tcs) = msg.tool_calls.as_deref()
                        && !tcs.is_empty()
                    {
                        if !body.is_empty() {
                            tokens.push(GLIMMER_START);
                            self.encode_ordinary("assistant to=commentary", &mut tokens);
                            tokens.push(GLIMMER_MESSAGE);
                            self.push_escaped_text(&body, &mut tokens);
                            tokens.push(GLIMMER_EOM);
                        }
                        for (ti, tc) in tcs.iter().enumerate() {
                            tokens.push(GLIMMER_START);
                            self.encode_ordinary(
                                &format!("assistant to={}", esc_header(&tc.function.name)),
                                &mut tokens,
                            );
                            tokens.push(GLIMMER_MESSAGE);
                            self.encode_ordinary(&render_atem(tc), &mut tokens);
                            tokens.push(if ti + 1 == tcs.len() {
                                end_tok
                            } else {
                                GLIMMER_EOM
                            });
                        }
                    } else if !body.is_empty() || reasoning.is_none() {
                        tokens.push(GLIMMER_START);
                        self.encode_ordinary("assistant to=user", &mut tokens);
                        tokens.push(GLIMMER_MESSAGE);
                        self.push_escaped_text(&body, &mut tokens);
                        tokens.push(GLIMMER_EOT);
                    }
                }
                other => {
                    tokens.push(GLIMMER_START);
                    self.encode_ordinary(&esc_header(other), &mut tokens);
                    tokens.push(GLIMMER_MESSAGE);
                    self.push_escaped_text(&extract_content_text(&msg.content), &mut tokens);
                    tokens.push(GLIMMER_EOT);
                }
            }
        }

        tokens.push(GLIMMER_START);
        if let Some(forced) = forced_tool_name(tool_choice)
            && active_tools.is_some()
        {
            self.encode_ordinary(&format!("assistant to={}", esc_header(&forced)), &mut tokens);
            tokens.push(GLIMMER_MESSAGE);
            (tokens, Some(forced))
        } else if enable_thinking || active_tools.is_some() {
            self.encode_ordinary("assistant", &mut tokens);
            (tokens, None)
        } else {
            self.encode_ordinary("assistant to=user", &mut tokens);
            tokens.push(GLIMMER_MESSAGE);
            (tokens, Some("user".into()))
        }
    }

    /// Convenience wrapper for simple `(role, content)` CLI chat turns.
    pub fn encode_chat(
        &self,
        messages: &[(String, String)],
        enable_thinking: bool,
        reasoning_effort: Option<&str>,
    ) -> Vec<u32> {
        let full: Vec<ChatMsg> = messages
            .iter()
            .map(|(r, c)| ChatMsg::simple(r.as_str(), c.as_str()))
            .collect();
        self.encode_chat_full(&full, None, None, None, enable_thinking, reasoning_effort)
            .0
    }
}

fn resolve_tool_name(msg: &ChatMsg, all_messages: &[ChatMsg]) -> String {
    if let Some(n) = msg.name.as_deref()
        && !n.is_empty()
    {
        return n.to_string();
    }
    if let Some(tcid) = msg.tool_call_id.as_deref() {
        for m in all_messages {
            if let Some(tcs) = m.tool_calls.as_deref() {
                for tc in tcs {
                    if tc.id.as_deref() == Some(tcid) && !tc.function.name.is_empty() {
                        return tc.function.name.clone();
                    }
                }
            }
        }
        if !tcid.is_empty() {
            return tcid.to_string();
        }
    }
    "tool".to_string()
}

fn pretokenize_glimmer_chunks(s: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;

    let match_contraction = |rest: &str| -> usize {
        if !rest.starts_with('\'') {
            return 0;
        }
        let lc = rest.as_bytes();
        if lc.len() >= 3
            && matches!(
                (lc[1].to_ascii_lowercase(), lc[2].to_ascii_lowercase()),
                (b'r', b'e') | (b'v', b'e') | (b'l', b'l')
            )
        {
            3
        } else if lc.len() >= 2
            && matches!(lc[1].to_ascii_lowercase(), b's' | b't' | b'm' | b'd')
        {
            2
        } else {
            0
        }
    };

    while i < bytes.len() {
        let rest = &s[i..];
        let ch = rest.chars().next().unwrap();
        let ch_len = ch.len_utf8();

        if ch.is_numeric() {
            let start = i;
            let mut count = 1;
            i += ch_len;
            while i < s.len() && count < 3 {
                let c = s[i..].chars().next().unwrap();
                if c.is_numeric() {
                    i += c.len_utf8();
                    count += 1;
                } else {
                    break;
                }
            }
            chunks.push(&s[start..i]);
            continue;
        }
        if ch.is_alphabetic() {
            let start = i;
            i += ch_len;
            while i < s.len() {
                let c = s[i..].chars().next().unwrap();
                if c.is_alphabetic() {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            i += match_contraction(&s[i..]);
            chunks.push(&s[start..i]);
            continue;
        }
        if ch != '\r'
            && ch != '\n'
            && let Some(next_c) = s[i + ch_len..].chars().next()
            && next_c.is_alphabetic()
        {
            let start = i;
            i += ch_len + next_c.len_utf8();
            while i < s.len() {
                let c = s[i..].chars().next().unwrap();
                if c.is_alphabetic() {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            i += match_contraction(&s[i..]);
            chunks.push(&s[start..i]);
            continue;
        }
        if ch == ' '
            && let Some(next_c) = s[i + ch_len..].chars().next()
            && !next_c.is_whitespace()
            && !next_c.is_alphabetic()
            && !next_c.is_numeric()
        {
            let start = i;
            i += ch_len + next_c.len_utf8();
            while i < s.len() {
                let c = s[i..].chars().next().unwrap();
                if !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric() {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            while i < s.len() && matches!(bytes[i], b'\r' | b'\n' | b'/') {
                i += 1;
            }
            chunks.push(&s[start..i]);
            continue;
        }
        if !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_numeric() {
            let start = i;
            i += ch_len;
            while i < s.len() {
                let c = s[i..].chars().next().unwrap();
                if !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric() {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            while i < s.len() && matches!(bytes[i], b'\r' | b'\n' | b'/') {
                i += 1;
            }
            chunks.push(&s[start..i]);
            continue;
        }

        let start = i;
        let mut last_nl = None;
        while i < s.len() {
            let c = s[i..].chars().next().unwrap();
            if !c.is_whitespace() {
                break;
            }
            i += c.len_utf8();
            if c == '\r' || c == '\n' {
                last_nl = Some(i);
            }
        }
        if let Some(nl_end) = last_nl {
            chunks.push(&s[start..nl_end]);
            i = nl_end;
        } else if i < s.len() && i - start > 1 {
            let prev = s[start..i]
                .char_indices()
                .next_back()
                .map(|(p, _)| start + p)
                .unwrap_or(start);
            if prev > start {
                chunks.push(&s[start..prev]);
                i = prev;
            } else {
                chunks.push(&s[start..i]);
            }
        } else {
            chunks.push(&s[start..i]);
        }
    }
    chunks
}

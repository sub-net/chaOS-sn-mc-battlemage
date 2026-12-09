//! Pure-Rust Qwen3 byte-level BPE tokenizer (`tokenizer.json`) + `flux2-klein-embed.bf16` lookup.

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::Path;

use flux2_proto::TXT_SEQ_LEN;

pub const PAD_TOKEN_ID: u32 = 151_643; // <|endoftext|>
pub const IM_START_ID: u32 = 151_644; // <|im_start|>
pub const IM_END_ID: u32 = 151_645; // <|im_end|>
pub const THINK_START_ID: u32 = 151_667; // <think>
pub const THINK_END_ID: u32 = 151_668; // </think>

pub struct Qwen3Tokenizer {
    vocab: HashMap<String, u32>,
    merges: HashMap<(String, String), usize>,
    byte_to_char: [char; 256],
    embed_file: File,
}

fn build_gpt2_byte_encoder() -> [char; 256] {
    let mut bs: Vec<u8> = Vec::new();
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
    let mut table = ['\0'; 256];
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        table[b as usize] = char::from_u32(c).unwrap();
    }
    table
}

/// Pre-tokenize UTF-8 text into GPT-2/Qwen2 word chunks (approximates the Qwen2 regex cleanly).
fn pre_tokenize(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let rest = &text[i..];
        // Newlines grouped together
        if bytes[i] == b'\n' || bytes[i] == b'\r' {
            let start = i;
            while i < bytes.len() && (bytes[i] == b'\n' || bytes[i] == b'\r') {
                i += 1;
            }
            chunks.push(&text[start..i]);
            continue;
        }
        // Single digit (Qwen2 splits digits individually)
        if bytes[i].is_ascii_digit() {
            chunks.push(&text[i..i + 1]);
            i += 1;
            continue;
        }
        // Optional leading space + letters
        let start = i;
        let mut chars = rest.char_indices().peekable();
        if let Some(&(_, c)) = chars.peek() {
            if c == ' ' {
                let mut look = chars.clone();
                look.next();
                if let Some(&(_, c2)) = look.peek() {
                    if c2.is_alphabetic() {
                        chars.next();
                        let mut end = start + 1;
                        for (off, ch) in chars {
                            if ch.is_alphabetic() {
                                end = start + off + ch.len_utf8();
                            } else {
                                break;
                            }
                        }
                        chunks.push(&text[start..end]);
                        i = end;
                        continue;
                    } else if !c2.is_whitespace() && !c2.is_ascii_digit() {
                        // Space + punctuation run
                        chars.next();
                        let mut end = start + 1;
                        for (off, ch) in chars {
                            if !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_ascii_digit() {
                                end = start + off + ch.len_utf8();
                            } else {
                                break;
                            }
                        }
                        chunks.push(&text[start..end]);
                        i = end;
                        continue;
                    }
                }
                // Run of spaces
                let mut end = start;
                for (off, ch) in chars {
                    if ch == ' ' || ch == '\t' {
                        end = start + off + ch.len_utf8();
                    } else {
                        break;
                    }
                }
                chunks.push(&text[start..end]);
                i = end;
                continue;
            }
            if c.is_alphabetic() {
                let mut end = start;
                for (off, ch) in chars {
                    if ch.is_alphabetic() {
                        end = start + off + ch.len_utf8();
                    } else {
                        break;
                    }
                }
                chunks.push(&text[start..end]);
                i = end;
                continue;
            }
            if c.is_whitespace() {
                let end = start + c.len_utf8();
                chunks.push(&text[start..end]);
                i = end;
                continue;
            }
            // Punctuation run
            let mut end = start;
            for (off, ch) in chars {
                if !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_ascii_digit() {
                    end = start + off + ch.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[start..end]);
            i = end;
        }
    }
    chunks
}

impl Qwen3Tokenizer {
    pub fn load(tokenizer_json: &Path, embed_bf16: &Path) -> Result<Self, String> {
        let mut raw = String::new();
        File::open(tokenizer_json)
            .map_err(|e| format!("open {}: {e}", tokenizer_json.display()))?
            .read_to_string(&mut raw)
            .map_err(|e| format!("read tokenizer.json: {e}"))?;
        let v: serde_json::Value =
            serde_json::from_str(&raw).map_err(|e| format!("parse tokenizer.json: {e}"))?;

        let mut vocab = HashMap::with_capacity(160_000);
        if let Some(obj) = v["model"]["vocab"].as_object() {
            for (tok, id) in obj {
                if let Some(n) = id.as_u64() {
                    vocab.insert(tok.clone(), n as u32);
                }
            }
        }
        if let Some(arr) = v["added_tokens"].as_array() {
            for item in arr {
                if let (Some(content), Some(id)) = (item["content"].as_str(), item["id"].as_u64()) {
                    vocab.insert(content.to_string(), id as u32);
                }
            }
        }

        let mut merges = HashMap::with_capacity(160_000);
        if let Some(arr) = v["model"]["merges"].as_array() {
            for (rank, m) in arr.iter().enumerate() {
                if let Some(s) = m.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                } else if let Some(pair) = m.as_array() {
                    if pair.len() == 2 {
                        if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                            merges.insert((a.to_string(), b.to_string()), rank);
                        }
                    }
                }
            }
        }

        let embed_file = File::open(embed_bf16)
            .map_err(|e| format!("open {}: {e}", embed_bf16.display()))?;

        Ok(Self {
            vocab,
            merges,
            byte_to_char: build_gpt2_byte_encoder(),
            embed_file,
        })
    }

    fn bpe_encode_piece(&self, piece: &str, out: &mut Vec<u32>) {
        let mut word: Vec<String> = piece
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_char[b as usize].to_string())
            .collect();
        if word.is_empty() {
            return;
        }
        while word.len() > 1 {
            let mut best_rank = usize::MAX;
            let mut best_idx = None;
            for i in 0..word.len() - 1 {
                if let Some(&r) = self.merges.get(&(word[i].clone(), word[i + 1].clone())) {
                    if r < best_rank {
                        best_rank = r;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(idx) = best_idx else {
                break;
            };
            let merged = format!("{}{}", word[idx], word[idx + 1]);
            word[idx] = merged;
            word.remove(idx + 1);
        }
        for sym in word {
            if let Some(&id) = self.vocab.get(&sym) {
                out.push(id);
            }
        }
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        for chunk in pre_tokenize(text) {
            self.bpe_encode_piece(chunk, out);
        }
    }

    /// Apply exact Flux2KleinPipeline Qwen3 chat template (`enable_thinking=False`),
    /// truncate/right-pad to `512` tokens, returning `(ids[512], valid_len)`.
    pub fn encode_flux2_prompt(&self, prompt: &str) -> ([u32; TXT_SEQ_LEN], u32) {
        let mut ids = Vec::with_capacity(TXT_SEQ_LEN);
        // `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`
        ids.push(IM_START_ID);
        self.encode_plain("user\n", &mut ids);
        self.encode_plain(prompt, &mut ids);
        ids.push(IM_END_ID);
        self.encode_plain("\n", &mut ids);
        ids.push(IM_START_ID);
        self.encode_plain("assistant\n", &mut ids);
        ids.push(THINK_START_ID);
        self.encode_plain("\n\n", &mut ids);
        ids.push(THINK_END_ID);
        self.encode_plain("\n\n", &mut ids);

        let valid_len = ids.len().min(TXT_SEQ_LEN) as u32;
        let mut padded = [PAD_TOKEN_ID; TXT_SEQ_LEN];
        for i in 0..(valid_len as usize) {
            padded[i] = ids[i];
        }
        (padded, valid_len)
    }

    /// Encode `ConceptAttention` concept phrases into a single Qwen3 sequence capped at
    /// `MAX_CONCEPT_TOKENS` (64), returning `(ids[512], valid_len, concept_len, spans)`.
    pub fn encode_concept_groups(
        &self,
        concepts: &[&str],
    ) -> ([u32; TXT_SEQ_LEN], u32, u32, Vec<(usize, usize)>) {
        let mut ids = Vec::with_capacity(64);
        let mut spans = Vec::with_capacity(concepts.len());
        ids.push(IM_START_ID);
        self.encode_plain("user\n", &mut ids);
        for (i, &phrase) in concepts.iter().enumerate() {
            if i > 0 {
                self.encode_plain(", ", &mut ids);
            }
            let s = ids.len();
            self.encode_plain(phrase, &mut ids);
            let e = ids.len();
            spans.push((s.min(64), e.min(64)));
        }
        let concept_len = ids.len().min(64) as u32;
        ids.push(IM_END_ID);
        self.encode_plain("\n", &mut ids);
        ids.push(IM_START_ID);
        self.encode_plain("assistant\n", &mut ids);
        ids.push(THINK_START_ID);
        self.encode_plain("\n\n", &mut ids);
        ids.push(THINK_END_ID);
        self.encode_plain("\n\n", &mut ids);

        let valid_len = ids.len().min(TXT_SEQ_LEN) as u32;
        let mut padded = [PAD_TOKEN_ID; TXT_SEQ_LEN];
        for i in 0..(valid_len as usize) {
            padded[i] = ids[i];
        }
        (padded, valid_len, concept_len, spans)
    }

    /// Look up `[512, 2560]` BF16 input embeddings (2,621,440 bytes) from `flux2-klein-embed.bf16`.
    pub fn lookup_embeddings(&self, ids: &[u32; TXT_SEQ_LEN]) -> Result<Vec<u8>, String> {
        const ROW_BYTES: usize = 2560 * 2;
        let mut out = vec![0u8; TXT_SEQ_LEN * ROW_BYTES];
        for (i, &tok) in ids.iter().enumerate() {
            let off = (tok as u64) * (ROW_BYTES as u64);
            let dst = &mut out[i * ROW_BYTES..(i + 1) * ROW_BYTES];
            self.embed_file
                .read_exact_at(dst, off)
                .map_err(|e| format!("read embed row {tok}: {e}"))?;
        }
        Ok(out)
    }
}

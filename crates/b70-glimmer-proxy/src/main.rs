//! Linux IPv6 OpenAI HTTP/SSE host proxy and CLI client for `b70-glimmer-unikernel`
//! (Meta Muse Glimmer 1.5 30B NVFP4 on Intel Arc Pro B60 24 GB / B70 32 GB).

mod tokenizer;
mod tools;

use std::env;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use chaos_ipc::{BULK_OFFSET, GuestState, MIN_SHM_SIZE, Message, MsgType, ShmLayout};
use glimmer_proto::{
    CMD_BENCH, CMD_DECODE_SPEC, CMD_DECODE_STEP, CMD_HEALTH, CMD_PREFILL, CMD_RESET,
    CMD_SELECT_SLOT, CMD_SET_SAMPLING, CMD_TRUNCATE, GLIMMER_BULK_MAX, GlimmerHeader, RcoHeader,
    SWA_RING_SLOTS, SWA_WINDOW, SamplingConfig,
};
use serde::Deserialize;

use crate::tokenizer::{GLIMMER_EOM, GLIMMER_MESSAGE, GLIMMER_START, GlimmerTokenizer};
use crate::tools::{
    ChatMsg, GlimmerStreamParser, ParsedToolCall, StreamEvent, ToolSchemaIndex,
};

const DEFAULT_SHM: &str = "/dev/shm/chaos-b70-glimmer.ivshmem";
const DEFAULT_BIND: &str = "[::]:8080";
const UPLOAD_CHUNK_BYTES: usize = 32 * 1024 * 1024;
const MODEL_ID: &str = "muse-glimmer-1.5-30b";
const DEFAULT_MAX_TOKENS: usize = 16_384;
const DEFAULT_MAX_GEN_TOKENS: usize = 65_536;
const DEFAULT_MAX_THINKING_TOKENS: usize = 16_384;

static REQ_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_request_seed() -> (u64, u64) {
    let seq = REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    let now_ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(1);
    // SplitMix64 mix so rapid back-to-back unseeded requests get distinct, high-entropy seeds.
    let mut z = now_ns ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (seq, z.max(1))
}

fn env_bool(key: &str, default: bool) -> bool {
    match env::var(key) {
        Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"),
        Err(_) => default,
    }
}

fn env_f32(key: &str, default: f32) -> f32 {
    env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn env_u32(key: &str, default: u32) -> u32 {
    env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn env_usize(key: &str, default: usize) -> usize {
    env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Lightweight cycle + quasi-periodic loop detector and hard thinking backstop for both
/// reasoning (`to=self`) and content (`to=user`/`to=commentary`) channels.
/// Detects exact repeating cycles (period 1..=3 x12, period 4..=64 x4) AND quasi-periodic
/// numbered/incrementing loops via 5-gram repetition ratio over a 256-token tail window.
struct OutputLoopGuard {
    reasoning_toks: Vec<u32>,
    content_toks: Vec<u32>,
    max_thinking_tokens: usize,
    detect_loops: bool,
}

impl OutputLoopGuard {
    fn new(max_thinking_tokens: usize, detect_loops: bool) -> Self {
        Self {
            reasoning_toks: Vec::new(),
            content_toks: Vec::new(),
            max_thinking_tokens,
            detect_loops,
        }
    }

    fn has_exact_cycle(toks: &[u32], short_tag: &'static str, long_tag: &'static str) -> Option<&'static str> {
        let n = toks.len();
        for p in 1..=3usize {
            if n >= p * 12 {
                let tail = &toks[n - p * 12..n];
                let unit = &tail[p * 11..];
                if tail.chunks_exact(p).all(|c| c == unit) {
                    return Some(short_tag);
                }
            }
        }
        for p in 4..=64usize {
            if n >= p * 4 {
                let tail = &toks[n - p * 4..n];
                let unit = &tail[p * 3..];
                if tail.chunks_exact(p).all(|c| c == unit) {
                    return Some(long_tag);
                }
            }
        }
        None
    }

    fn has_quasi_periodic_loop(
        toks: &[u32],
        win: usize,
        repeat_pct: usize,
        uniq_pct: usize,
        tag: &'static str,
    ) -> Option<&'static str> {
        const HIST: usize = 512;
        const NGRAM: usize = 5;
        let n = toks.len();
        if n < HIST + win || (n & 15) != 0 {
            return None;
        }
        let win_start = n - win;
        let hist_start = win_start - HIST;
        let mut hist = std::collections::HashSet::with_capacity(HIST);
        for w in toks[hist_start..win_start].windows(NGRAM) {
            hist.insert(w);
        }
        let total = win - NGRAM + 1;
        let mut hits = 0usize;
        let mut uniq = std::collections::HashSet::with_capacity(total);
        for w in toks[win_start..n].windows(NGRAM) {
            uniq.insert(w);
            if hist.contains(w) {
                hits += 1;
            }
        }
        if hits * 100 >= total * repeat_pct && uniq.len() * 100 <= total * uniq_pct {
            Some(tag)
        } else {
            None
        }
    }

    fn push_reasoning(&mut self, tok: u32) -> Option<&'static str> {
        self.reasoning_toks.push(tok);
        if self.max_thinking_tokens > 0 && self.reasoning_toks.len() >= self.max_thinking_tokens {
            return Some("thinking_token_limit");
        }
        if !self.detect_loops {
            return None;
        }
        Self::has_exact_cycle(&self.reasoning_toks, "reasoning_short_cycle", "reasoning_repeat_cycle")
            .or_else(|| {
                Self::has_quasi_periodic_loop(
                    &self.reasoning_toks,
                    256,
                    65,
                    40,
                    "reasoning_quasi_periodic_loop",
                )
            })
    }

    fn push_content(&mut self, tok: u32) -> Option<&'static str> {
        self.content_toks.push(tok);
        if !self.detect_loops {
            return None;
        }
        Self::has_exact_cycle(&self.content_toks, "content_short_cycle", "content_repeat_cycle")
            .or_else(|| {
                Self::has_quasi_periodic_loop(
                    &self.content_toks,
                    384,
                    68,
                    38,
                    "content_quasi_periodic_loop",
                )
            })
    }
}

fn gpu_label_from_device_id(did: u32) -> &'static str {
    match did {
        0xE211 | 0xE215 | 0xE216 => "Intel Arc Pro B60 24 GB",
        0xE212 => "Intel Arc Pro B50 16 GB",
        0xE20B | 0xE209 => "Intel Arc B580 12 GB",
        0xE20C => "Intel Arc B570 10 GB",
        0xE223 | 0xE220 | 0xE221 | 0xE222 => "Intel Arc Pro B70 32 GB",
        _ => "Intel Arc Battlemage",
    }
}

#[derive(Clone, Default)]
struct KvSlotCache {
    tokens: Vec<u32>,
    max_kv_written: usize,
    last_used: u64,
}

/// Choose the best KV cache slot for `prompt_tokens`:
/// 1. True continuation of an existing conversation (`usable > 0` and rolls back <= 32 tokens from that slot),
///    picking the longest shared prefix (tie-break by most-recently-used).
/// 2. First empty slot (`tokens.is_empty()`), so a new session that only shares a system prompt never
///    cannibalizes another live conversation while idle slots exist.
/// 3. If all slots are occupied, prefer a substantial prefix match (`usable >= 256` and rolls back <= half
///    of the slot), otherwise evict the least-recently-used slot (lowest `last_used`).
fn pick_best_kv_slot(slots: &[KvSlotCache], prompt_tokens: &[u32]) -> (usize, usize) {
    let max_reuse = prompt_tokens.len().saturating_sub(1);
    let mut best_cont: Option<(usize, usize, u64)> = None;
    let mut best_branch: Option<(usize, usize, u64)> = None;
    for (idx, s) in slots.iter().enumerate() {
        if s.tokens.is_empty() {
            continue;
        }
        let common = s
            .tokens
            .iter()
            .zip(prompt_tokens.iter())
            .take_while(|(a, b)| a == b)
            .count()
            .min(max_reuse);
        let safe = s.max_kv_written <= SWA_RING_SLOTS
            || s.max_kv_written.saturating_sub(common) <= SWA_WINDOW;
        let usable = if safe { common } else { 0 };
        if usable == 0 {
            continue;
        }
        let lost = s.tokens.len().saturating_sub(usable);
        if lost <= 32 {
            let better = match best_cont {
                None => true,
                Some((_, b_len, b_ts)) => usable > b_len || (usable == b_len && s.last_used > b_ts),
            };
            if better {
                best_cont = Some((idx, usable, s.last_used));
            }
        } else if usable >= 256 && lost <= usable {
            let better = match best_branch {
                None => true,
                Some((_, b_len, b_ts)) => usable > b_len || (usable == b_len && s.last_used > b_ts),
            };
            if better {
                best_branch = Some((idx, usable, s.last_used));
            }
        }
    }
    if let Some((idx, usable, _)) = best_cont {
        return (idx, usable);
    }
    if let Some((idx, _)) = slots.iter().enumerate().find(|(_, s)| s.tokens.is_empty()) {
        return (idx, 0);
    }
    if let Some((idx, usable, _)) = best_branch {
        return (idx, usable);
    }
    let lru_idx = slots
        .iter()
        .enumerate()
        .min_by_key(|(_, s)| s.last_used)
        .map(|(i, _)| i)
        .unwrap_or(0);
    let s = &slots[lru_idx];
    let common = s
        .tokens
        .iter()
        .zip(prompt_tokens.iter())
        .take_while(|(a, b)| a == b)
        .count()
        .min(max_reuse);
    let safe = s.max_kv_written <= SWA_RING_SLOTS
        || s.max_kv_written.saturating_sub(common) <= SWA_WINDOW;
    (lru_idx, if safe { common } else { 0 })
}

struct MappedShm {
    ptr: *mut u8,
    len: usize,
    seq: u64,
    slots: Vec<KvSlotCache>,
    active_slot: usize,
    slot_clock: u64,
}

unsafe impl Send for MappedShm {}

impl MappedShm {
    fn open(path: &PathBuf) -> Result<Self, String> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(|e| format!("open {}: {e}", path.display()))?;
        let len = file
            .metadata()
            .map_err(|e| format!("stat {}: {e}", path.display()))?
            .len() as usize;
        if len < MIN_SHM_SIZE + 4 * 1024 * 1024 {
            return Err(format!("{} too small ({} B)", path.display(), len));
        }
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(format!("mmap {} failed", path.display()));
        }
        Ok(Self {
            ptr: ptr as *mut u8,
            len,
            seq: 1,
            slots: vec![KvSlotCache::default()],
            active_slot: 0,
            slot_clock: 0,
        })
    }

    fn init_slots(&mut self, n: usize) {
        let count = n.max(1);
        self.slots = vec![KvSlotCache::default(); count];
        self.active_slot = 0;
        self.slot_clock = 0;
    }

    fn sync_slots_from_guest(&mut self) -> Result<usize, String> {
        let resp = self.rpc(MsgType::TokenStep, &CMD_HEALTH.to_le_bytes(), Duration::from_secs(5))?;
        let n = u32::from_le_bytes(resp.payload[32..36].try_into().unwrap()) as usize;
        let active = u32::from_le_bytes(resp.payload[36..40].try_into().unwrap()) as usize;
        let count = n.max(1);
        if self.slots.len() != count {
            self.slots = vec![KvSlotCache::default(); count];
        }
        self.active_slot = active.min(count - 1);
        Ok(count)
    }

    fn select_slot(&mut self, slot_id: usize) -> Result<(), String> {
        if slot_id == self.active_slot {
            return Ok(());
        }
        let mut p = [0u8; 8];
        p[0..4].copy_from_slice(&CMD_SELECT_SLOT.to_le_bytes());
        p[4..8].copy_from_slice(&(slot_id as u32).to_le_bytes());
        let _ = self.rpc(MsgType::TokenStep, &p, Duration::from_secs(10))?;
        self.active_slot = slot_id;
        Ok(())
    }

    fn layout(&self) -> &ShmLayout {
        unsafe { chaos_ipc::map_layout(self.ptr, self.len) }.expect("valid ShmLayout")
    }

    fn bulk_mut(&mut self, len: usize) -> &mut [u8] {
        assert!(BULK_OFFSET + len <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(BULK_OFFSET), len) }
    }

    fn wait_ready(&self, timeout: Duration) -> Result<(), String> {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            let shm = self.layout();
            if shm.is_initialized() && shm.guest_state() == GuestState::Ready {
                return Ok(());
            }
            thread::sleep(Duration::from_millis(10));
        }
        Err("timed out waiting for b70-glimmer-unikernel READY".into())
    }

    fn rpc(&mut self, kind: MsgType, payload: &[u8], timeout: Duration) -> Result<Message, String> {
        let seq = self.seq;
        self.seq += 1;
        let msg = Message::new(kind, seq, payload);
        let shm = self.layout();
        while shm.h2g.try_push(msg).is_err() {
            thread::sleep(Duration::from_micros(50));
        }
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if let Some(resp) = shm.g2h.try_pop() {
                if resp.seq == seq {
                    if resp.kind() == MsgType::ErrorResponse {
                        return Err(format!("guest ErrorResponse code={}", resp.payload[0]));
                    }
                    return Ok(resp);
                }
            }
            thread::sleep(Duration::from_micros(50));
        }
        Err(format!("RPC {:?} seq={} timed out", kind, seq))
    }

    fn upload_model(&mut self, path: &PathBuf) -> Result<(u32, u32, u32), String> {
        let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut hdr_bytes = vec![0u8; 16384];
        f.read_exact(&mut hdr_bytes)
            .map_err(|e| format!("read header: {e}"))?;
        let (magic_lbl, ver, n_layers, total, file_off) = if let Some(hdr) = GlimmerHeader::from_bytes(&hdr_bytes) {
            ("CHGL4NV4", hdr.version, hdr.num_layers, hdr.vram_total_bytes, hdr.vram_file_off)
        } else if let Some(hdr) = RcoHeader::from_bytes(&hdr_bytes) {
            ("CHGL3RCO", hdr.version, hdr.num_layers, hdr.vram_total_bytes, hdr.vram_file_off)
        } else {
            return Err(format!("{}: invalid CHGL4NV4 / CHGL3RCO v1 header", path.display()));
        };
        eprintln!(
            "[proxy] uploading {} v{} ({}L, {:.2} GiB) to Ring-0 GPU...",
            magic_lbl,
            ver,
            n_layers,
            (total as f64) / (1024.0 * 1024.0 * 1024.0)
        );
        let t0 = Instant::now();
        self.rpc(MsgType::ModelInit, &total.to_le_bytes(), Duration::from_secs(30))?;
        f.seek(SeekFrom::Start(file_off))
            .map_err(|e| format!("seek vram region: {e}"))?;

        let mut sent = 0u64;
        while sent < total {
            let chunk = ((total - sent) as usize)
                .min(UPLOAD_CHUNK_BYTES)
                .min(GLIMMER_BULK_MAX);
            f.read_exact(self.bulk_mut(chunk))
                .map_err(|e| format!("read chunk @ {sent}: {e}"))?;
            let mut p = [0u8; 12];
            p[0..8].copy_from_slice(&sent.to_le_bytes());
            p[8..12].copy_from_slice(&(chunk as u32).to_le_bytes());
            self.rpc(MsgType::ModelChunk, &p, Duration::from_secs(60))?;
            sent += chunk as u64;
            if (sent % (2 * 1024 * 1024 * 1024)) < (chunk as u64) || sent == total {
                let dt = t0.elapsed().as_secs_f64().max(0.001);
                eprintln!(
                    "[proxy] uploaded {:.2}/{:.2} GiB ({:.2} GiB/s)",
                    (sent as f64) / (1024.0 * 1024.0 * 1024.0),
                    (total as f64) / (1024.0 * 1024.0 * 1024.0),
                    (sent as f64) / (1024.0 * 1024.0 * 1024.0) / dt
                );
            }
        }

        self.bulk_mut(hdr_bytes.len())
            .copy_from_slice(&hdr_bytes);
        let ack = self.rpc(MsgType::ModelFinalize, &[], Duration::from_secs(30))?;
        let used_mib = u32::from_le_bytes(ack.payload[0..4].try_into().unwrap());
        let total_mib = u32::from_le_bytes(ack.payload[4..8].try_into().unwrap());
        let max_seq = u32::from_le_bytes(ack.payload[8..12].try_into().unwrap());
        let kv_slots = (u32::from_le_bytes(ack.payload[12..16].try_into().unwrap()) as usize).max(1);
        eprintln!(
            "[proxy] model READY in {:.2}s (VRAM {}/{} MiB, {} KV slots x {} tok)",
            t0.elapsed().as_secs_f64(),
            used_mib,
            total_mib,
            kv_slots,
            max_seq
        );
        self.init_slots(kv_slots);
        Ok((used_mib, total_mib, max_seq))
    }

    fn reset(&mut self) -> Result<(), String> {
        self.rpc(MsgType::TokenStep, &CMD_RESET.to_le_bytes(), Duration::from_secs(10))?;
        let s = &mut self.slots[self.active_slot];
        s.tokens.clear();
        s.max_kv_written = 0;
        Ok(())
    }

    fn truncate(&mut self, new_pos: usize) -> Result<(bool, u32), String> {
        let mut p = [0u8; 8];
        p[0..4].copy_from_slice(&CMD_TRUNCATE.to_le_bytes());
        p[4..8].copy_from_slice(&(new_pos as u32).to_le_bytes());
        let ack = self.rpc(MsgType::TokenStep, &p, Duration::from_secs(10))?;
        let reused = u32::from_le_bytes(ack.payload[0..4].try_into().unwrap()) != 0;
        let pos = u32::from_le_bytes(ack.payload[4..8].try_into().unwrap());
        let s = &mut self.slots[self.active_slot];
        if reused {
            s.tokens.truncate(pos as usize);
        } else {
            s.tokens.clear();
            s.max_kv_written = 0;
        }
        Ok((reused, pos))
    }

    /// Select the best KV slot (longest rollback-safe prefix hit, empty, or LRU), configure sampling
    /// on that slot, reuse the longest shared KV prefix (leaving >= 1 token to sample), and prefill the delta.
    /// Returns `(slot_id, reused_prefix_len, sampled_tok, new_pos, pf_us)`.
    fn prefill_cached(
        &mut self,
        prompt_tokens: &[u32],
        inv_temp: f32,
        sampling: SamplingConfig,
        seed: u64,
    ) -> Result<(usize, usize, u32, u32, u32), String> {
        let (best_slot, want_reuse) = pick_best_kv_slot(&self.slots, prompt_tokens);
        self.select_slot(best_slot)?;
        self.set_sampling(sampling, true)?;
        let reused_len = if want_reuse > 0 {
            let (ok, pos) = self.truncate(want_reuse)?;
            if ok { pos as usize } else { 0 }
        } else {
            self.reset()?;
            0
        };
        let delta = &prompt_tokens[reused_len..];
        let (tok, pos, dt_us) = self.prefill(delta, inv_temp, seed)?;
        self.slot_clock += 1;
        self.slots[best_slot].last_used = self.slot_clock;
        Ok((best_slot, reused_len, tok, pos, dt_us))
    }

    fn set_sampling(&mut self, cfg: SamplingConfig, reset_counts: bool) -> Result<(), String> {
        let mut p = [0u8; 28];
        p[0..4].copy_from_slice(&CMD_SET_SAMPLING.to_le_bytes());
        p[4..8].copy_from_slice(&cfg.top_k.to_le_bytes());
        p[8..12].copy_from_slice(&cfg.top_p.to_bits().to_le_bytes());
        p[12..16].copy_from_slice(&cfg.min_p.to_bits().to_le_bytes());
        p[16..20].copy_from_slice(&cfg.presence_penalty.to_bits().to_le_bytes());
        p[20..24].copy_from_slice(&cfg.frequency_penalty.to_bits().to_le_bytes());
        p[24..28].copy_from_slice(&(u32::from(reset_counts)).to_le_bytes());
        let _ = self.rpc(MsgType::TokenStep, &p, Duration::from_secs(10))?;
        Ok(())
    }

    fn prefill(
        &mut self,
        tokens: &[u32],
        inv_temp: f32,
        seed: u64,
    ) -> Result<(u32, u32, u32), String> {
        let bytes = tokens.len() * 4;
        if bytes > GLIMMER_BULK_MAX {
            return Err("prompt exceeds bulk window".into());
        }
        {
            let dst = self.bulk_mut(bytes);
            for (i, &t) in tokens.iter().enumerate() {
                dst[i * 4..i * 4 + 4].copy_from_slice(&t.to_le_bytes());
            }
        }
        let mut p = [0u8; 24];
        p[0..4].copy_from_slice(&CMD_PREFILL.to_le_bytes());
        p[4..8].copy_from_slice(&(tokens.len() as u32).to_le_bytes());
        p[8..12].copy_from_slice(&1u32.to_le_bytes());
        p[12..16].copy_from_slice(&inv_temp.to_bits().to_le_bytes());
        p[16..24].copy_from_slice(&seed.to_le_bytes());
        let ack = self.rpc(MsgType::TokenStep, &p, Duration::from_secs(600))?;
        let tok = u32::from_le_bytes(ack.payload[0..4].try_into().unwrap());
        let pos = u32::from_le_bytes(ack.payload[4..8].try_into().unwrap());
        let dt_us = u32::from_le_bytes(ack.payload[8..12].try_into().unwrap());
        let s = &mut self.slots[self.active_slot];
        s.tokens.extend_from_slice(tokens);
        s.max_kv_written = s.max_kv_written.max(s.tokens.len());
        Ok((tok, pos, dt_us))
    }

    fn decode_step(
        &mut self,
        tok_id: u32,
        inv_temp: f32,
        seed: u64,
    ) -> Result<(u32, u32, u32), String> {
        let mut p = [0u8; 20];
        p[0..4].copy_from_slice(&CMD_DECODE_STEP.to_le_bytes());
        p[4..8].copy_from_slice(&tok_id.to_le_bytes());
        p[8..12].copy_from_slice(&inv_temp.to_bits().to_le_bytes());
        p[12..20].copy_from_slice(&seed.to_le_bytes());
        let ack = self.rpc(MsgType::TokenStep, &p, Duration::from_secs(60))?;
        let next = u32::from_le_bytes(ack.payload[0..4].try_into().unwrap());
        let pos = u32::from_le_bytes(ack.payload[4..8].try_into().unwrap());
        let dt_us = u32::from_le_bytes(ack.payload[8..12].try_into().unwrap());
        let s = &mut self.slots[self.active_slot];
        s.tokens.push(tok_id);
        s.max_kv_written = s.max_kv_written.max(s.tokens.len());
        Ok((next, pos, dt_us))
    }

    fn decode_spec(
        &mut self,
        anchor_tok: u32,
        inv_temp: f32,
        seed: u64,
        max_emit: usize,
    ) -> Result<(Vec<u32>, u32, u32), String> {
        let mut p = [0u8; 24];
        p[0..4].copy_from_slice(&CMD_DECODE_SPEC.to_le_bytes());
        p[4..8].copy_from_slice(&anchor_tok.to_le_bytes());
        p[8..12].copy_from_slice(&inv_temp.to_bits().to_le_bytes());
        p[12..20].copy_from_slice(&seed.to_le_bytes());
        p[20..24].copy_from_slice(&(max_emit.clamp(1, 16) as u32).to_le_bytes());
        let ack = self.rpc(MsgType::TokenStep, &p, Duration::from_secs(60))?;
        let acc = u32::from_le_bytes(ack.payload[0..4].try_into().unwrap()) as usize;
        let pos = u32::from_le_bytes(ack.payload[4..8].try_into().unwrap());
        let dt_us = u32::from_le_bytes(ack.payload[8..12].try_into().unwrap());
        let mut toks = Vec::with_capacity(acc);
        let raw = self.bulk_mut(acc * 4);
        for i in 0..acc {
            toks.push(u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap()));
        }
        // `speculative_step` commits `anchor_tok` + `toks[0..acc-1]` (`acc` tokens) into KV + DFlash-2 ring,
        // while verify writes up to `16` positions ahead (`cur_pos + 16`).
        if acc > 0 {
            let s = &mut self.slots[self.active_slot];
            let pre_len = s.tokens.len();
            s.tokens.push(anchor_tok);
            s.tokens.extend_from_slice(&toks[..acc - 1]);
            s.max_kv_written = s.max_kv_written.max(pre_len + 16);
        }
        Ok((toks, pos, dt_us))
    }

    fn health(&mut self) -> Result<serde_json::Value, String> {
        let did = self.layout().header.gpu_device_id.load(Ordering::Acquire);
        let resp = self.rpc(MsgType::TokenStep, &CMD_HEALTH.to_le_bytes(), Duration::from_secs(5))?;
        let used_mib = u32::from_le_bytes(resp.payload[0..4].try_into().unwrap());
        let total_mib = u32::from_le_bytes(resp.payload[4..8].try_into().unwrap());
        let loaded = u32::from_le_bytes(resp.payload[8..12].try_into().unwrap()) != 0;
        let max_seq = u32::from_le_bytes(resp.payload[12..16].try_into().unwrap());
        let seq_pos = u32::from_le_bytes(resp.payload[16..20].try_into().unwrap());
        let last_step_us = u32::from_le_bytes(resp.payload[20..24].try_into().unwrap());
        let tokens = u64::from_le_bytes(resp.payload[24..32].try_into().unwrap());
        let kv_slots = (u32::from_le_bytes(resp.payload[32..36].try_into().unwrap()) as usize).max(1);
        let active_slot = u32::from_le_bytes(resp.payload[36..40].try_into().unwrap()) as usize;
        Ok(serde_json::json!({
            "status": "ok",
            "model": MODEL_ID,
            "gpu": gpu_label_from_device_id(did),
            "gpu_device_id": format!("{:#06x}", did),
            "model_loaded": loaded,
            "vram_used_mib": used_mib,
            "vram_total_mib": total_mib,
            "kv_slots": kv_slots,
            "active_slot": active_slot,
            "max_seq_len": max_seq,
            "seq_pos": seq_pos,
            "last_step_us": last_step_us,
            "tokens_generated": tokens
        }))
    }
}

impl Drop for MappedShm {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
    }
}

#[derive(Deserialize, Default)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Deserialize)]
struct ChatReq {
    #[serde(default)]
    messages: Vec<ChatMsg>,
    #[serde(default)]
    tools: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    tool_choice: Option<serde_json::Value>,
    #[serde(default)]
    response_format: Option<serde_json::Value>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<u32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    stop: Option<serde_json::Value>,
}

fn extract_stop_sequences(v: Option<&serde_json::Value>) -> Vec<String> {
    let Some(v) = v else {
        return Vec::new();
    };
    if let Some(s) = v.as_str() {
        return if s.is_empty() { vec![] } else { vec![s.to_string()] };
    }
    if let Some(arr) = v.as_array() {
        return arr
            .iter()
            .filter_map(|x| x.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .collect();
    }
    Vec::new()
}

fn read_chunked_body<R: BufRead>(reader: &mut R, max_bytes: usize) -> Result<Vec<u8>, ()> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        if reader.read_line(&mut size_line).map_err(|_| ())? == 0 {
            break;
        }
        let hex = size_line.split(';').next().unwrap_or("").trim();
        let sz = usize::from_str_radix(hex, 16).map_err(|_| ())?;
        if sz == 0 {
            let mut trailer = String::new();
            let _ = reader.read_line(&mut trailer);
            break;
        }
        if out.len().saturating_add(sz) > max_bytes {
            return Err(());
        }
        let start = out.len();
        out.resize(start + sz, 0);
        reader.read_exact(&mut out[start..]).map_err(|_| ())?;
        let mut crlf = [0u8; 2];
        let _ = reader.read_exact(&mut crlf);
    }
    Ok(out)
}

struct SharedState {
    shm: Mutex<MappedShm>,
    tok: GlimmerTokenizer,
}

fn send_http(stream: &mut TcpStream, status: &str, ctype: &str, body: &[u8]) {
    let hdr = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body);
}

fn handle_client(mut stream: TcpStream, state: Arc<SharedState>) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).is_err() || req_line.is_empty() {
        return;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let (method, raw_path) = (parts[0], parts[1]);
    let path = raw_path.split('?').next().unwrap_or(raw_path);
    let mut content_len = 0usize;
    let mut is_chunked = false;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).is_err() || line.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            } else if k.eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            }
        }
    }
    let body = if is_chunked {
        match read_chunked_body(&mut reader, 32 * 1024 * 1024) {
            Ok(b) => b,
            Err(()) => {
                send_http(&mut stream, "400 Bad Request", "text/plain", b"bad chunked body");
                return;
            }
        }
    } else {
        let mut buf = vec![0u8; content_len.min(32 * 1024 * 1024)];
        if content_len > 0 && reader.read_exact(&mut buf).is_err() {
            return;
        }
        buf
    };

    match (method, path) {
        ("OPTIONS", _) => {
            send_http(&mut stream, "204 No Content", "text/plain", b"");
        }
        ("GET", "/health") | ("GET", "/healthz") => {
            let res = state.shm.lock().unwrap().health();
            match res {
                Ok(v) => send_http(&mut stream, "200 OK", "application/json", v.to_string().as_bytes()),
                Err(e) => send_http(&mut stream, "500 Internal Server Error", "text/plain", e.as_bytes()),
            }
        }
        ("GET", "/v1/models") | ("GET", "/models") => {
            let v = serde_json::json!({
                "object": "list",
                "data": [{ "id": MODEL_ID, "object": "model", "owned_by": "sub-net" }]
            });
            send_http(&mut stream, "200 OK", "application/json", v.to_string().as_bytes());
        }
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
            let req: ChatReq = match serde_json::from_slice(&body) {
                Ok(r) => r,
                Err(e) => {
                    send_http(&mut stream, "400 Bad Request", "text/plain", format!("bad JSON: {e}").as_bytes());
                    return;
                }
            };
            // Official Muse Glimmer 1.5 prompting spec: reasoning is always enabled across
            // `low` (8), `medium` (32), `high` (256), and `xhigh` (512, default).
            let default_effort = env::var("CHAOS_DEFAULT_REASONING_EFFORT")
                .unwrap_or_else(|_| "xhigh".to_string());
            let effort = req
                .reasoning_effort
                .as_deref()
                .unwrap_or(default_effort.as_str());
            let enable_thinking = !matches!(
                effort.to_ascii_lowercase().as_str(),
                "none" | "off"
            );
            let (prompt_tokens, initial_recipient) = state.tok.encode_chat_full(
                &req.messages,
                req.tools.as_deref(),
                req.tool_choice.as_ref(),
                req.response_format.as_ref(),
                enable_thinking,
                Some(effort),
            );
            let schemas = ToolSchemaIndex::from_tools(req.tools.as_deref());
            let stop_seqs = extract_stop_sequences(req.stop.as_ref());
            // Official Muse Glimmer 1.5 defaults: temp=1.0, top_p=0.95, top_k=64, presence_penalty=0.0.
            // Clients can override any field per-request; `temperature: 0.0` forces deterministic greedy.
            let default_temp = env_f32("CHAOS_DEFAULT_TEMPERATURE", 1.0);
            let default_top_p = env_f32("CHAOS_DEFAULT_TOP_P", 0.95);
            let default_top_k = env_u32("CHAOS_DEFAULT_TOP_K", 64);
            let default_min_p = env_f32("CHAOS_DEFAULT_MIN_P", 0.0);
            let temp = req.temperature.unwrap_or(default_temp);
            let inv_temp = if temp > 1e-4 { 1.0 / temp } else { 0.0 };
            let sampling = SamplingConfig {
                top_k: req.top_k.unwrap_or(default_top_k).min(64),
                top_p: req.top_p.unwrap_or(default_top_p).clamp(0.0, 1.0),
                min_p: req.min_p.unwrap_or(default_min_p).clamp(0.0, 1.0),
                presence_penalty: req.presence_penalty.unwrap_or(0.0).clamp(-2.0, 2.0),
                frequency_penalty: req.frequency_penalty.unwrap_or(0.0).clamp(-2.0, 2.0),
            };
            let (req_seq, auto_seed) = next_request_seed();
            let base_seed = req.seed.unwrap_or(auto_seed);

            let mut shm = state.shm.lock().unwrap();
            let t_start = Instant::now();
            let (kv_slot, cached_len, cur_tok, _, pf_us) = match shm.prefill_cached(&prompt_tokens, inv_temp, sampling, base_seed) {
                Ok(r) => r,
                Err(e) => {
                    send_http(&mut stream, "500 Internal Server Error", "text/plain", e.as_bytes());
                    return;
                }
            };
            let _ = kv_slot;

            let created = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let cmpl_id = format!("chatcmpl-{created}-{req_seq:x}");
            let max_gen_cap = env_usize("CHAOS_MAX_GEN_TOKENS", DEFAULT_MAX_GEN_TOKENS).max(1);
            let default_max_tok = env_usize("CHAOS_DEFAULT_MAX_TOKENS", DEFAULT_MAX_TOKENS).clamp(1, max_gen_cap);
            let max_tok = req
                .max_completion_tokens
                .or(req.max_tokens)
                .unwrap_or(default_max_tok)
                .clamp(1, max_gen_cap);
            let max_think_tok = env_usize("CHAOS_MAX_THINKING_TOKENS", DEFAULT_MAX_THINKING_TOKENS);
            let detect_loops = env_bool("CHAOS_THINK_LOOP_GUARD", true);
            let mut loop_guard = OutputLoopGuard::new(max_think_tok, detect_loops);
            let include_usage = req
                .stream_options
                .as_ref()
                .is_some_and(|o| o.include_usage);

            if req.stream {
                let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
                let _ = stream.write_all(hdr.as_bytes());
            }

            let mut parser = GlimmerStreamParser::new(
                initial_recipient.as_deref(),
                schemas,
                format!("{created}_{req_seq:x}"),
            );
            let mut content_text = String::new();
            let mut reasoning_text = String::new();
            let mut tool_calls: Vec<ParsedToolCall> = Vec::new();
            let mut streamed_role = false;
            let mut gen_count = 0usize;
            let mut spec_steps = 0usize;
            let mut finish_reason = "length";
            let mut pending: Vec<u32> = vec![cur_tok];
            let mut stopped = false;

            let mut emit_events = |events: &mut Vec<StreamEvent>,
                                   content_text: &mut String,
                                   reasoning_text: &mut String,
                                   tool_calls: &mut Vec<ParsedToolCall>,
                                   streamed_role: &mut bool,
                                   stopped: &mut bool,
                                   finish_reason: &mut &str| {
                for ev in events.drain(..) {
                    match ev {
                        StreamEvent::ContentDelta(mut piece) => {
                            if !stop_seqs.is_empty() {
                                let prev_len = content_text.len();
                                content_text.push_str(&piece);
                                if let Some(cut) = stop_seqs
                                    .iter()
                                    .filter_map(|s| content_text.find(s.as_str()))
                                    .min()
                                {
                                    content_text.truncate(cut);
                                    piece = if cut > prev_len {
                                        content_text[prev_len..].to_string()
                                    } else {
                                        String::new()
                                    };
                                    *stopped = true;
                                    *finish_reason = "stop";
                                }
                            } else {
                                content_text.push_str(&piece);
                            }
                            if req.stream && !piece.is_empty() {
                                let delta = if !*streamed_role {
                                    *streamed_role = true;
                                    serde_json::json!({"role": "assistant", "content": piece})
                                } else {
                                    serde_json::json!({"content": piece})
                                };
                                let chunk = serde_json::json!({
                                    "id": &cmpl_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": MODEL_ID,
                                    "choices": [{"index": 0, "delta": delta, "finish_reason": serde_json::Value::Null}]
                                });
                                let _ = write!(stream, "data: {}\n\n", chunk);
                                let _ = stream.flush();
                            }
                            if *stopped {
                                break;
                            }
                        }
                        StreamEvent::ReasoningDelta(piece) => {
                            reasoning_text.push_str(&piece);
                            if req.stream && !piece.is_empty() {
                                let delta = if !*streamed_role {
                                    *streamed_role = true;
                                    serde_json::json!({"role": "assistant", "reasoning_content": piece})
                                } else {
                                    serde_json::json!({"reasoning_content": piece})
                                };
                                let chunk = serde_json::json!({
                                    "id": &cmpl_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": MODEL_ID,
                                    "choices": [{"index": 0, "delta": delta, "finish_reason": serde_json::Value::Null}]
                                });
                                let _ = write!(stream, "data: {}\n\n", chunk);
                                let _ = stream.flush();
                            }
                        }
                        StreamEvent::ToolCall(tc) => {
                            let tc_index = tool_calls.len();
                            if req.stream {
                                let tc_delta = serde_json::json!([{
                                    "index": tc_index,
                                    "id": &tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": &tc.function.name,
                                        "arguments": &tc.function.arguments
                                    }
                                }]);
                                let delta = if !*streamed_role {
                                    *streamed_role = true;
                                    serde_json::json!({"role": "assistant", "content": serde_json::Value::Null, "tool_calls": tc_delta})
                                } else {
                                    serde_json::json!({"tool_calls": tc_delta})
                                };
                                let chunk = serde_json::json!({
                                    "id": &cmpl_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": MODEL_ID,
                                    "choices": [{"index": 0, "delta": delta, "finish_reason": serde_json::Value::Null}]
                                });
                                let _ = write!(stream, "data: {}\n\n", chunk);
                                let _ = stream.flush();
                            }
                            tool_calls.push(tc);
                        }
                    }
                }
            };

            let mut events: Vec<StreamEvent> = Vec::new();
            while gen_count < max_tok && !stopped {
                let mut last_tok = 0u32;
                for &t in &pending {
                    if gen_count >= max_tok || stopped {
                        break;
                    }
                    if state.tok.is_stop_token(t) {
                        finish_reason = "stop";
                        stopped = true;
                        break;
                    }
                    if t == GLIMMER_START || t == GLIMMER_EOM {
                        parser.on_start_or_eom(&mut events);
                    } else if t == GLIMMER_MESSAGE {
                        parser.on_message_token(&mut events);
                    } else {
                        let tb = state.tok.token_bytes(t);
                        parser.push_bytes(tb, &mut events);
                    }
                    let prev_reasoning_len = reasoning_text.len();
                    let prev_content_len = content_text.len();
                    emit_events(
                        &mut events,
                        &mut content_text,
                        &mut reasoning_text,
                        &mut tool_calls,
                        &mut streamed_role,
                        &mut stopped,
                        &mut finish_reason,
                    );
                    if !stopped {
                        let loop_hit = if reasoning_text.len() > prev_reasoning_len {
                            loop_guard.push_reasoning(t)
                        } else if content_text.len() > prev_content_len {
                            loop_guard.push_content(t)
                        } else {
                            None
                        };
                        if let Some(reason) = loop_hit {
                            eprintln!(
                                "[proxy] output loop guard triggered ({reason}) after {} reasoning / {} content tokens",
                                loop_guard.reasoning_toks.len(),
                                loop_guard.content_toks.len(),
                            );
                            finish_reason = "length";
                            stopped = true;
                            break;
                        }
                    }
                    last_tok = t;
                    gen_count += 1;
                }
                if stopped || gen_count >= max_tok {
                    break;
                }
                let rem = (max_tok - gen_count).min(16);
                spec_steps += 1;
                match shm.decode_spec(last_tok, inv_temp, base_seed, rem) {
                    Ok((toks, _, _)) if !toks.is_empty() => pending = toks,
                    Ok(_) => break,
                    Err(e) => {
                        eprintln!("[proxy] decode err: {e}");
                        break;
                    }
                }
            }
            drop(shm);

            parser.finish(&mut events);
            emit_events(
                &mut events,
                &mut content_text,
                &mut reasoning_text,
                &mut tool_calls,
                &mut streamed_role,
                &mut stopped,
                &mut finish_reason,
            );

            if !tool_calls.is_empty() {
                finish_reason = "tool_calls";
            }

            let total_ms = t_start.elapsed().as_millis();
            eprintln!(
                "[proxy] prompt={} tok (cached={}, delta={} in {} ms) | gen={} tok ({} spec steps, {} tool_calls) | total={} ms",
                prompt_tokens.len(),
                cached_len,
                prompt_tokens.len().saturating_sub(cached_len),
                pf_us / 1000,
                gen_count,
                spec_steps,
                tool_calls.len(),
                total_ms
            );

            let usage = serde_json::json!({
                "prompt_tokens": prompt_tokens.len(),
                "completion_tokens": gen_count,
                "total_tokens": prompt_tokens.len() + gen_count
            });

            if req.stream {
                let done = serde_json::json!({
                    "id": &cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": MODEL_ID,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]
                });
                let _ = write!(stream, "data: {}\n\n", done);
                if include_usage {
                    let uchunk = serde_json::json!({
                        "id": &cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": MODEL_ID,
                        "choices": [],
                        "usage": usage
                    });
                    let _ = write!(stream, "data: {}\n\n", uchunk);
                }
                let _ = write!(stream, "data: [DONE]\n\n");
                let _ = stream.flush();
            } else {
                let mut msg_obj = serde_json::Map::new();
                msg_obj.insert("role".into(), serde_json::json!("assistant"));
                if !tool_calls.is_empty() && content_text.trim().is_empty() {
                    msg_obj.insert("content".into(), serde_json::Value::Null);
                } else {
                    msg_obj.insert("content".into(), serde_json::json!(content_text));
                }
                if !reasoning_text.is_empty() {
                    msg_obj.insert("reasoning_content".into(), serde_json::json!(reasoning_text));
                }
                if !tool_calls.is_empty() {
                    msg_obj.insert("tool_calls".into(), serde_json::json!(tool_calls));
                }
                let resp = serde_json::json!({
                    "id": &cmpl_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": MODEL_ID,
                    "choices": [{
                        "index": 0,
                        "message": serde_json::Value::Object(msg_obj),
                        "finish_reason": finish_reason
                    }],
                    "usage": usage
                });
                send_http(&mut stream, "200 OK", "application/json", resp.to_string().as_bytes());
            }
        }
        _ => send_http(&mut stream, "404 Not Found", "text/plain", b"not found"),
    }
}

fn main() {
    let mut shm_path = PathBuf::from(DEFAULT_SHM);
    let mut model_path: Option<PathBuf> = None;
    let mut tok_path: Option<PathBuf> = None;
    let mut bind_addr = DEFAULT_BIND.to_string();
    let mut prompt: Option<String> = None;
    let mut prompt2: Option<String> = None;
    let mut max_tokens: usize = 64;
    let mut skip_upload = false;
    let mut no_spec = false;
    let mut bench_m: Option<u32> = None;
    let mut cli_temp: f32 = 0.0;
    let mut cli_top_p: f32 = 0.95;
    let mut cli_top_k: u32 = 64;
    let mut cli_min_p: f32 = 0.0;
    let mut cli_pres_pen: f32 = 0.0;
    let mut cli_freq_pen: f32 = 0.0;
    let mut cli_seed: u64 = 1;

    let mut args = env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--shm" => shm_path = PathBuf::from(args.next().expect("--shm value")),
            "--model" => model_path = Some(PathBuf::from(args.next().expect("--model value"))),
            "--tokenizer" => tok_path = Some(PathBuf::from(args.next().expect("--tokenizer value"))),
            "--bind" => bind_addr = args.next().expect("--bind value"),
            "--prompt" => prompt = Some(args.next().expect("--prompt value")),
            "--prompt2" => prompt2 = Some(args.next().expect("--prompt2 value")),
            "--max-tokens" => max_tokens = args.next().expect("--max-tokens").parse().unwrap(),
            "--temp" => cli_temp = args.next().expect("--temp").parse().unwrap(),
            "--top-p" => cli_top_p = args.next().expect("--top-p").parse().unwrap(),
            "--top-k" => cli_top_k = args.next().expect("--top-k").parse().unwrap(),
            "--min-p" => cli_min_p = args.next().expect("--min-p").parse().unwrap(),
            "--presence-penalty" => cli_pres_pen = args.next().expect("--presence-penalty").parse().unwrap(),
            "--frequency-penalty" => cli_freq_pen = args.next().expect("--frequency-penalty").parse().unwrap(),
            "--seed" => cli_seed = args.next().expect("--seed").parse().unwrap(),
            "--skip-upload" => skip_upload = true,
            "--no-spec" => no_spec = true,
            "--bench" => bench_m = Some(args.next().expect("--bench M value").parse().unwrap()),
            _ => {
                eprintln!("unknown arg: {a}");
                std::process::exit(2);
            }
        }
    }

    let tok_file = tok_path.expect("--tokenizer /path/to/tokenizer.json is required");
    let tok = GlimmerTokenizer::from_tokenizer_json(&tok_file).expect("load tokenizer");
    let mut shm = MappedShm::open(&shm_path).expect("open ivshmem");
    shm.wait_ready(Duration::from_secs(60)).expect("wait guest READY");

    if !skip_upload {
        let mp = model_path.expect("--model /path/to/muse-glimmer.chaosbin is required");
        shm.upload_model(&mp).expect("upload CHGL4NV4 model");
    } else {
        let _ = shm.sync_slots_from_guest();
    }

    if let Some(pm) = bench_m {
        let mut pl = [0u8; 8];
        pl[0..4].copy_from_slice(&CMD_BENCH.to_le_bytes());
        pl[4..8].copy_from_slice(&pm.to_le_bytes());
        shm.rpc(MsgType::TokenStep, &pl, Duration::from_secs(60))
            .expect("CMD_BENCH");
        eprintln!("[bench] completed (see guest serial console for per-kernel breakdown)");
        if prompt.is_none() {
            return;
        }
    }

    if let Some(p_text) = prompt {
        let mut msgs = vec![("user".to_string(), p_text)];
        let mut turn = 0usize;
        let follow_up = prompt2;
        let cli_inv_temp = if cli_temp > 1e-4 { 1.0 / cli_temp } else { 0.0 };
        let cli_sampling = SamplingConfig {
            top_k: cli_top_k.min(64),
            top_p: cli_top_p.clamp(0.0, 1.0),
            min_p: cli_min_p.clamp(0.0, 1.0),
            presence_penalty: cli_pres_pen.clamp(-2.0, 2.0),
            frequency_penalty: cli_freq_pen.clamp(-2.0, 2.0),
        };
        loop {
            turn += 1;
            let ids = tok.encode_chat(&msgs, false, Some("none"));
            let t0 = Instant::now();
            let (cached_len, cur, _, pf_us) = if turn == 1 {
                shm.set_sampling(cli_sampling, true).expect("set_sampling");
                shm.reset().expect("reset");
                let (c, p, u) = shm.prefill(&ids, cli_inv_temp, cli_seed).expect("prefill");
                (0usize, c, p, u)
            } else {
                let (_, r, c, p, u) = shm
                    .prefill_cached(&ids, cli_inv_temp, cli_sampling, cli_seed)
                    .expect("prefill_cached");
                (r, c, p, u)
            };
            let delta_len = ids.len().saturating_sub(cached_len);
            eprintln!(
                "[cli]  turn={} prefill {} tok (cached={}, delta={}) in {:.2} ms ({:.1} tok/s)",
                turn,
                ids.len(),
                cached_len,
                delta_len,
                (pf_us as f64) / 1000.0,
                (delta_len as f64) / ((pf_us as f64) / 1e6).max(1e-6)
            );
            let t_dec = Instant::now();
            let mut n_dec = 0usize;
            let mut n_steps = 0usize;
            let mut pending: Vec<u32> = vec![cur];
            let mut stopped = false;
            let mut reply_bytes: Vec<u8> = Vec::new();
            while n_dec < max_tokens && !stopped {
                let mut last_tok = 0u32;
                for &t in &pending {
                    if n_dec >= max_tokens {
                        break;
                    }
                    if tok.is_stop_token(t) {
                        stopped = true;
                        break;
                    }
                    let tb = tok.token_bytes(t);
                    reply_bytes.extend_from_slice(tb);
                    print!("{}", String::from_utf8_lossy(tb));
                    let _ = std::io::stdout().flush();
                    last_tok = t;
                    n_dec += 1;
                }
                if stopped || n_dec >= max_tokens {
                    break;
                }
                n_steps += 1;
                if no_spec {
                    let (nxt, _, _) = shm.decode_step(last_tok, cli_inv_temp, cli_seed).expect("decode");
                    pending = vec![nxt];
                } else {
                    let rem = (max_tokens - n_dec).min(16);
                    let (toks, _, _) = shm.decode_spec(last_tok, cli_inv_temp, cli_seed, rem).expect("decode_spec");
                    pending = toks;
                }
            }
            println!();
            let dec_s = t_dec.elapsed().as_secs_f64().max(1e-6);
            let avg_acc = if n_steps > 0 { (n_dec.saturating_sub(1) as f64) / (n_steps as f64) } else { 1.0 };
            eprintln!(
                "[cli]  turn={} generated {} tok in {:.2}s ({:.2} tok/s, steps={}, avg_acc={:.2}, mode={}, total {:.2}s)",
                turn,
                n_dec,
                dec_s,
                (n_dec as f64) / dec_s,
                n_steps,
                avg_acc,
                if no_spec { "serial" } else { "dflash2" },
                t0.elapsed().as_secs_f64()
            );
            if turn == 1
                && let Some(ref p2) = follow_up
            {
                msgs.push(("assistant".to_string(), String::from_utf8_lossy(&reply_bytes).to_string()));
                msgs.push(("user".to_string(), p2.clone()));
                continue;
            }
            break;
        }
        return;
    }

    let state = Arc::new(SharedState {
        shm: Mutex::new(shm),
        tok,
    });
    let listener = TcpListener::bind(&bind_addr).expect("bind HTTP listener");
    eprintln!("[proxy] listening on http://{bind_addr} (model={MODEL_ID})");
    for conn in listener.incoming().flatten() {
        let st = Arc::clone(&state);
        thread::spawn(move || handle_client(conn, st));
    }
}

#[cfg(test)]
mod tests {
    use super::{KvSlotCache, OutputLoopGuard, next_request_seed, pick_best_kv_slot};

    #[test]
    fn kv_slot_picker_reuses_longest_prefix_and_evicts_lru() {
        let mut slots = vec![KvSlotCache::default(); 3];
        // Realistic chats sharing a 150-token system prompt!
        let sys: Vec<u32> = (1..=150).collect();
        let mut p_a = sys.clone();
        p_a.extend(1000..1500);
        let mut p_b = sys.clone();
        p_b.extend(2000..2500);
        let mut p_c = sys.clone();
        p_c.extend(3000..3500);

        // New sessions sharing only the system prompt take empty slots 0, 1, 2 without cannibalizing each other!
        assert_eq!(pick_best_kv_slot(&slots, &p_a), (0, 0));
        slots[0] = KvSlotCache { tokens: p_a.clone(), max_kv_written: p_a.len(), last_used: 1 };
        assert_eq!(pick_best_kv_slot(&slots, &p_b), (1, 0));
        slots[1] = KvSlotCache { tokens: p_b.clone(), max_kv_written: p_b.len(), last_used: 2 };
        assert_eq!(pick_best_kv_slot(&slots, &p_c), (2, 0));
        slots[2] = KvSlotCache { tokens: p_c.clone(), max_kv_written: p_c.len(), last_used: 3 };

        // Follow-up on Session A hits slot 0 with full prefix!
        let mut p_a2 = p_a.clone();
        p_a2.extend(9000..9020);
        assert_eq!(pick_best_kv_slot(&slots, &p_a2), (0, p_a.len()));
        slots[0] = KvSlotCache { tokens: p_a2.clone(), max_kv_written: p_a2.len(), last_used: 4 };

        // Unrelated Session D (still sharing the 150-tok system prompt) evicts LRU slot 1 and reuses sys!
        let mut p_d = sys.clone();
        p_d.extend(4000..4500);
        assert_eq!(pick_best_kv_slot(&slots, &p_d), (1, 150));
    }

    #[test]
    fn output_loop_guard_catches_exact_and_quasi_periodic_loops() {
        let mut normal = OutputLoopGuard::new(16_384, true);
        for i in 0..1000u32 {
            assert_eq!(normal.push_reasoning(i), None);
            assert_eq!(normal.push_content(i + 10_000), None);
        }

        let mut cyc = OutputLoopGuard::new(16_384, true);
        let phrase = [10u32, 20, 30, 40, 50, 60, 70, 80];
        let mut triggered = None;
        for rep in 0..5 {
            for &t in &phrase {
                if let Some(r) = cyc.push_reasoning(t) {
                    triggered = Some((rep, r));
                    break;
                }
            }
            if triggered.is_some() {
                break;
            }
        }
        assert_eq!(triggered, Some((3, "reasoning_repeat_cycle")));

        // Quasi-periodic numbered loop in content (e.g. "Step N: check the file again\n")
        let mut qcyc = OutputLoopGuard::new(16_384, true);
        let mut qhit = None;
        'outer: for step in 0..80u32 {
            let line = [100, 101, 2000 + step, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114];
            for &t in &line {
                if let Some(r) = qcyc.push_content(t) {
                    qhit = Some(r);
                    break 'outer;
                }
            }
        }
        assert_eq!(qhit, Some("content_quasi_periodic_loop"));

        let mut capped = OutputLoopGuard::new(32, true);
        let mut hit = None;
        for i in 0..40u32 {
            if let Some(r) = capped.push_reasoning(i) {
                hit = Some((i, r));
                break;
            }
        }
        assert_eq!(hit, Some((31, "thinking_token_limit")));

        // Rapid back-to-back unseeded requests get distinct non-zero SplitMix64 seeds.
        let (s1, seed1) = next_request_seed();
        let (s2, seed2) = next_request_seed();
        assert_ne!(s1, s2);
        assert_ne!(seed1, seed2);
        assert!(seed1 > 0 && seed2 > 0);
    }
}

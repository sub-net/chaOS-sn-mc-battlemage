//! Linux IPv6 OpenAI HTTP/SSE host proxy and CLI client for `b70-glimmer-unikernel`
//! (Meta Muse Glimmer 1.5 30B NVFP4 on Intel Arc Pro B60 24 GB / B70 32 GB).

mod tokenizer;
mod tools;

use std::collections::VecDeque;
use std::env;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use chaos_ipc::{BULK_OFFSET, GuestState, MIN_SHM_SIZE, Message, MsgType, ShmLayout};
use glimmer_proto::{
    BATCH_FLAG_USE_SPEC, BATCH_SLOT_REQ_BYTES, BATCH_SLOT_RESP_BYTES, BatchSlotReq, BatchSlotResp,
    CMD_BENCH, CMD_DECODE_SPEC, CMD_DECODE_SPEC_BATCH, CMD_DECODE_STEP, CMD_HEALTH, CMD_PREFILL,
    CMD_RESET, CMD_SELECT_SLOT, CMD_SET_SAMPLING, CMD_TRUNCATE, GLIMMER_BULK_MAX, GlimmerHeader,
    RcoHeader, SWA_RING_SLOTS, SWA_WINDOW, SamplingConfig,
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

/// Choose the best non-busy KV cache slot for `prompt_tokens`, skipping any slot whose bit is set
/// in `busy_mask` (currently owned by an active continuous-batching request):
/// 1. True continuation of an existing conversation (`usable > 0` and rolls back <= 32 tokens from that slot),
///    picking the longest shared prefix (tie-break by most-recently-used).
/// 2. First empty slot (`tokens.is_empty()`), so a new session that only shares a system prompt never
///    cannibalizes another live conversation while idle slots exist.
/// 3. If all free slots are occupied, prefer a substantial prefix match (`usable >= 256` and rolls back <= half
///    of the slot), otherwise evict the least-recently-used non-busy slot (lowest `last_used`).
fn pick_best_kv_slot_excluding(
    slots: &[KvSlotCache],
    prompt_tokens: &[u32],
    busy_mask: u32,
) -> Option<(usize, usize)> {
    let is_busy = |idx: usize| idx < 32 && (busy_mask & (1u32 << idx)) != 0;
    let max_reuse = prompt_tokens.len().saturating_sub(1);
    let mut best_cont: Option<(usize, usize, u64)> = None;
    let mut best_branch: Option<(usize, usize, u64)> = None;
    for (idx, s) in slots.iter().enumerate() {
        if is_busy(idx) || s.tokens.is_empty() {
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
        return Some((idx, usable));
    }
    if let Some((idx, _)) = slots
        .iter()
        .enumerate()
        .find(|(idx, s)| !is_busy(*idx) && s.tokens.is_empty())
    {
        return Some((idx, 0));
    }
    if let Some((idx, usable, _)) = best_branch {
        return Some((idx, usable));
    }
    let lru_idx = slots
        .iter()
        .enumerate()
        .filter(|(idx, _)| !is_busy(*idx))
        .min_by_key(|(_, s)| s.last_used)
        .map(|(i, _)| i)?;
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
    Some((lru_idx, if safe { common } else { 0 }))
}

#[cfg(test)]
fn pick_best_kv_slot(slots: &[KvSlotCache], prompt_tokens: &[u32]) -> (usize, usize) {
    pick_best_kv_slot_excluding(slots, prompt_tokens, 0).unwrap_or((0, 0))
}

struct MappedShm {
    ptr: *mut u8,
    len: usize,
    seq: u64,
    slots: Vec<KvSlotCache>,
    active_slot: usize,
    slot_clock: u64,
    last_sampling: Option<SamplingConfig>,
    max_seq_len: usize,
    model_path: Option<PathBuf>,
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
            last_sampling: None,
            max_seq_len: glimmer_proto::DEFAULT_MAX_SEQ_LEN as usize,
            model_path: None,
        })
    }

    fn set_model_path(&mut self, path: PathBuf) {
        self.model_path = Some(path);
    }

    fn init_slots(&mut self, n: usize) {
        let count = n.max(1);
        self.slots = vec![KvSlotCache::default(); count];
        self.active_slot = 0;
        self.slot_clock = 0;
        self.last_sampling = None;
    }

    fn sync_slots_from_guest(&mut self) -> Result<usize, String> {
        let resp = self.rpc(MsgType::TokenStep, &CMD_HEALTH.to_le_bytes(), Duration::from_secs(5))?;
        let max_seq = u32::from_le_bytes(resp.payload[12..16].try_into().unwrap()) as usize;
        let n = u32::from_le_bytes(resp.payload[32..36].try_into().unwrap()) as usize;
        let active = u32::from_le_bytes(resp.payload[36..40].try_into().unwrap()) as usize;
        if max_seq > 0 {
            self.max_seq_len = max_seq;
        }
        let count = n.max(1);
        if self.slots.len() != count {
            self.slots = vec![KvSlotCache::default(); count];
        }
        self.active_slot = active.min(count - 1);
        Ok(count)
    }

    /// Detect if the guest unikernel rebooted (re-initializing `ivshmem` with `model_loaded == 0`)
    /// and automatically re-upload the model when `--model` was configured.
    /// Returns `Ok(true)` if the guest had rebooted and was reloaded, `Ok(false)` if still loaded.
    fn recover_if_guest_rebooted(&mut self) -> Result<bool, String> {
        self.wait_ready(Duration::from_secs(60))?;
        let resp = self.rpc(MsgType::TokenStep, &CMD_HEALTH.to_le_bytes(), Duration::from_secs(5))?;
        let model_loaded = u32::from_le_bytes(resp.payload[8..12].try_into().unwrap()) != 0;
        if model_loaded {
            return Ok(false);
        }
        let Some(mp) = self.model_path.clone() else {
            let n = self.slots.len();
            self.init_slots(n);
            return Err("guest rebooted with no model loaded (restart proxy with --model)".into());
        };
        eprintln!(
            "[proxy] detected guest reboot (model_loaded=0); re-uploading {}...",
            mp.display()
        );
        self.upload_model(&mp)?;
        Ok(true)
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
        let deadline = Instant::now() + timeout;
        while shm.h2g.try_push(msg).is_err() {
            if Instant::now() >= deadline {
                return Err(format!(
                    "RPC {:?} seq={} h2g push timed out (guest unresponsive)",
                    kind, seq
                ));
            }
            thread::sleep(Duration::from_micros(50));
        }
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
        if max_seq > 0 {
            self.max_seq_len = max_seq as usize;
        }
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

    fn begin_prefill_excluding(
        &mut self,
        prompt_tokens: &[u32],
        sampling: SamplingConfig,
        busy_mask: u32,
    ) -> Result<(usize, usize), String> {
        if prompt_tokens.is_empty() {
            return Err("empty prompt".into());
        }
        let (best_slot, want_reuse) =
            pick_best_kv_slot_excluding(&self.slots, prompt_tokens, busy_mask)
                .ok_or_else(|| "no free KV slot available".to_string())?;
        self.select_slot(best_slot)?;
        self.set_sampling(sampling, true)?;
        let reused_len = if want_reuse > 0 {
            let (ok, pos) = self.truncate(want_reuse)?;
            if ok { pos as usize } else { 0 }
        } else {
            self.reset()?;
            0
        };
        self.slot_clock += 1;
        self.slots[best_slot].last_used = self.slot_clock;
        Ok((best_slot, reused_len))
    }

    /// Select the best non-busy KV slot (longest rollback-safe prefix hit, empty, or LRU), configure sampling
    /// on that slot, reuse the longest shared KV prefix (leaving >= 1 token to sample), and prefill the delta.
    /// Returns `(slot_id, reused_prefix_len, sampled_tok, new_pos, pf_us)`.
    fn prefill_cached_excluding(
        &mut self,
        prompt_tokens: &[u32],
        inv_temp: f32,
        sampling: SamplingConfig,
        seed: u64,
        busy_mask: u32,
    ) -> Result<(usize, usize, u32, u32, u32), String> {
        let (best_slot, reused_len) =
            self.begin_prefill_excluding(prompt_tokens, sampling, busy_mask)?;
        let delta = &prompt_tokens[reused_len..];
        let (tok, pos, dt_us) = self.prefill(delta, inv_temp, seed)?;
        Ok((best_slot, reused_len, tok, pos, dt_us))
    }

    fn prefill_cached(
        &mut self,
        prompt_tokens: &[u32],
        inv_temp: f32,
        sampling: SamplingConfig,
        seed: u64,
    ) -> Result<(usize, usize, u32, u32, u32), String> {
        self.prefill_cached_excluding(prompt_tokens, inv_temp, sampling, seed, 0)
    }

    fn sampling_eq(a: SamplingConfig, b: SamplingConfig) -> bool {
        a.top_k == b.top_k
            && a.top_p.to_bits() == b.top_p.to_bits()
            && a.min_p.to_bits() == b.min_p.to_bits()
            && a.presence_penalty.to_bits() == b.presence_penalty.to_bits()
            && a.frequency_penalty.to_bits() == b.frequency_penalty.to_bits()
    }

    fn ensure_sampling(&mut self, cfg: SamplingConfig) -> Result<(), String> {
        if self.last_sampling.is_some_and(|prev| Self::sampling_eq(prev, cfg)) {
            return Ok(());
        }
        self.set_sampling(cfg, false)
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
        self.last_sampling = Some(cfg);
        Ok(())
    }

    fn prefill_slice(
        &mut self,
        tokens: &[u32],
        sample_last: bool,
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
        p[8..12].copy_from_slice(&(u32::from(sample_last)).to_le_bytes());
        p[12..16].copy_from_slice(&inv_temp.to_bits().to_le_bytes());
        p[16..24].copy_from_slice(&seed.to_le_bytes());
        let ack = match self.rpc(MsgType::TokenStep, &p, Duration::from_secs(120)) {
            Ok(ack) => ack,
            Err(e) => {
                // Guest invalidates its slot KV cursor on prefill error; mirror that here so
                // future prefix-cache lookups never assume stale KV state.
                let s = &mut self.slots[self.active_slot];
                s.tokens.clear();
                s.max_kv_written = 0;
                return Err(e);
            }
        };
        let tok = u32::from_le_bytes(ack.payload[0..4].try_into().unwrap());
        let pos = u32::from_le_bytes(ack.payload[4..8].try_into().unwrap());
        let dt_us = u32::from_le_bytes(ack.payload[8..12].try_into().unwrap());
        let s = &mut self.slots[self.active_slot];
        s.tokens.extend_from_slice(tokens);
        s.max_kv_written = s.max_kv_written.max(s.tokens.len());
        Ok((tok, pos, dt_us))
    }

    fn prefill(
        &mut self,
        tokens: &[u32],
        inv_temp: f32,
        seed: u64,
    ) -> Result<(u32, u32, u32), String> {
        if tokens.is_empty() {
            return Err("empty prefill".into());
        }
        let mut done = 0usize;
        let mut total_us = 0u32;
        let mut last_tok = 0u32;
        let mut last_pos = 0u32;
        while done < tokens.len() {
            let cur_pos = self.slots[self.active_slot].tokens.len();
            let step = prefill_slice_len(cur_pos, false).min(tokens.len() - done);
            let is_last = done + step == tokens.len();
            let (tok, pos, dt_us) =
                self.prefill_slice(&tokens[done..done + step], is_last, inv_temp, seed)?;
            last_tok = tok;
            last_pos = pos;
            total_us = total_us.saturating_add(dt_us);
            done += step;
        }
        Ok((last_tok, last_pos, total_us))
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

    fn decode_spec_batch(
        &mut self,
        reqs: &[BatchSlotReq],
    ) -> Result<(Vec<BatchSlotResp>, u32), String> {
        let n = reqs.len();
        if n == 0 {
            return Ok((Vec::new(), 0));
        }
        {
            let dst = self.bulk_mut(n * BATCH_SLOT_REQ_BYTES);
            for (i, r) in reqs.iter().enumerate() {
                let mut rec = [0u8; BATCH_SLOT_REQ_BYTES];
                r.to_bytes(&mut rec);
                dst[i * BATCH_SLOT_REQ_BYTES..(i + 1) * BATCH_SLOT_REQ_BYTES].copy_from_slice(&rec);
            }
        }
        let mut p = [0u8; 8];
        p[0..4].copy_from_slice(&CMD_DECODE_SPEC_BATCH.to_le_bytes());
        p[4..8].copy_from_slice(&(n as u32).to_le_bytes());
        let ack = self.rpc(MsgType::TokenStep, &p, Duration::from_secs(60))?;
        let dt_us = u32::from_le_bytes(ack.payload[4..8].try_into().unwrap());
        let mut resps = Vec::with_capacity(n);
        {
            let raw = self.bulk_mut(n * BATCH_SLOT_RESP_BYTES);
            for i in 0..n {
                resps.push(BatchSlotResp::from_bytes(
                    &raw[i * BATCH_SLOT_RESP_BYTES..(i + 1) * BATCH_SLOT_RESP_BYTES],
                ));
            }
        }
        self.slot_clock += 1;
        let clock = self.slot_clock;
        for (req, resp) in reqs.iter().zip(resps.iter()) {
            let s = &mut self.slots[req.slot_idx as usize];
            let acc = (resp.acc as usize).min(16);
            if acc > 0 {
                let pre_len = s.tokens.len();
                s.tokens.push(req.anchor_tok);
                s.tokens.extend_from_slice(&resp.tokens[..acc - 1]);
                s.max_kv_written = s.max_kv_written.max(pre_len + 16);
            }
            s.last_used = clock;
        }
        Ok((resps, dt_us))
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

enum JobEvent {
    Prefilled {
        kv_slot: usize,
        cached_len: usize,
        pf_us: u32,
        first_tok: u32,
    },
    Tokens {
        toks: Vec<u32>,
    },
    Error(String),
}

struct PendingJob {
    prompt_tokens: Vec<u32>,
    inv_temp: f32,
    sampling: SamplingConfig,
    seed: u64,
    max_tokens: usize,
    use_spec: bool,
    cancel: Arc<AtomicBool>,
    tx: mpsc::Sender<JobEvent>,
}

/// Choose a `MAX_PREFILL_BATCH`-aligned (128-token) chunked-prefill slice size so long prompts
/// stay responsive to `/health`, client disconnects, and interleaved decode streams.
const fn prefill_slice_len(cur_pos: usize, has_active_decode: bool) -> usize {
    if has_active_decode {
        if cur_pos >= 49_152 {
            128
        } else if cur_pos >= 16_384 {
            256
        } else {
            512
        }
    } else if cur_pos >= 65_536 {
        256
    } else if cur_pos >= 32_768 {
        512
    } else {
        1024
    }
}

struct PrefillingJob {
    slot_idx: usize,
    cached_len: usize,
    prompt_tokens: Vec<u32>,
    cursor: usize,
    pf_us: u32,
    inv_temp: f32,
    sampling: SamplingConfig,
    seed: u64,
    max_tokens: usize,
    use_spec: bool,
    cancel: Arc<AtomicBool>,
    tx: mpsc::Sender<JobEvent>,
}

struct ActiveJob {
    slot_idx: usize,
    anchor_tok: u32,
    inv_temp: f32,
    sampling: SamplingConfig,
    seed: u64,
    max_tokens: usize,
    emitted: usize,
    use_spec: bool,
    cancel: Arc<AtomicBool>,
    tx: mpsc::Sender<JobEvent>,
}

struct SchedulerInbox {
    pending: VecDeque<PendingJob>,
    health: Vec<mpsc::Sender<Result<serde_json::Value, String>>>,
}

struct BatchEngine {
    inbox: Mutex<SchedulerInbox>,
    cv: Condvar,
}

impl BatchEngine {
    fn start(mut shm: MappedShm, tok: Arc<GlimmerTokenizer>) -> Arc<Self> {
        let engine = Arc::new(Self {
            inbox: Mutex::new(SchedulerInbox {
                pending: VecDeque::new(),
                health: Vec::new(),
            }),
            cv: Condvar::new(),
        });
        let worker_eng = Arc::clone(&engine);
        thread::Builder::new()
            .name("glimmer-batch-gpu".into())
            .spawn(move || {
                let max_slots = shm.slots.len().max(1);
                let mut active: Vec<ActiveJob> = Vec::with_capacity(max_slots);
                let mut prefilling: VecDeque<PrefillingJob> = VecDeque::with_capacity(max_slots);
                let mut busy_mask: u32 = 0;

                loop {
                    // 1. Drain health probes immediately and wait if completely idle.
                    let mut health_reqs = Vec::new();
                    {
                        let mut guard = worker_eng.inbox.lock().unwrap();
                        while active.is_empty()
                            && prefilling.is_empty()
                            && guard.pending.is_empty()
                            && guard.health.is_empty()
                        {
                            guard = worker_eng.cv.wait(guard).unwrap();
                        }
                        std::mem::swap(&mut health_reqs, &mut guard.health);
                    }
                    if !health_reqs.is_empty() {
                        let res = shm.health().map(|mut v| {
                            if let Some(obj) = v.as_object_mut() {
                                obj.insert("active_batch_size".into(), serde_json::json!(active.len()));
                                obj.insert(
                                    "prefilling_batch_size".into(),
                                    serde_json::json!(prefilling.len()),
                                );
                            }
                            v
                        });
                        for tx in health_reqs {
                            let _ = tx.send(res.clone());
                        }
                    }

                    // 2. Retire any cancelled active or prefilling jobs before admitting new work.
                    active.retain(|j| {
                        if j.cancel.load(Ordering::Acquire) {
                            busy_mask &= !(1u32 << j.slot_idx);
                            false
                        } else {
                            true
                        }
                    });
                    prefilling.retain(|j| {
                        if j.cancel.load(Ordering::Acquire) {
                            busy_mask &= !(1u32 << j.slot_idx);
                            false
                        } else {
                            true
                        }
                    });

                    // 3. Admit queued requests into free KV slots (fast metadata/reset only;
                    // actual prefill runs in bounded chunks below so decode never starves!).
                    while active.len() + prefilling.len() < max_slots {
                        let next_job = {
                            let mut guard = worker_eng.inbox.lock().unwrap();
                            guard.pending.pop_front()
                        };
                        let Some(job) = next_job else {
                            break;
                        };
                        if job.cancel.load(Ordering::Acquire) {
                            continue;
                        }
                        match shm.begin_prefill_excluding(
                            &job.prompt_tokens,
                            job.sampling,
                            busy_mask,
                        ) {
                            Ok((kv_slot, cached_len)) => {
                                busy_mask |= 1u32 << kv_slot;
                                prefilling.push_back(PrefillingJob {
                                    slot_idx: kv_slot,
                                    cached_len,
                                    prompt_tokens: job.prompt_tokens,
                                    cursor: cached_len,
                                    pf_us: 0,
                                    inv_temp: job.inv_temp,
                                    sampling: job.sampling,
                                    seed: job.seed,
                                    max_tokens: job.max_tokens,
                                    use_spec: job.use_spec,
                                    cancel: job.cancel,
                                    tx: job.tx,
                                });
                            }
                            Err(e) => {
                                let _ = job.tx.send(JobEvent::Error(e));
                            }
                        }
                    }

                    // 4. Advance ONE bounded chunked-prefill slice (round-robin across prefilling
                    // slots) so long prompts interleave cleanly with active decode streams.
                    if let Some(mut pf) = prefilling.pop_front() {
                        if pf.cancel.load(Ordering::Acquire) {
                            busy_mask &= !(1u32 << pf.slot_idx);
                        } else {
                            let rem = pf.prompt_tokens.len().saturating_sub(pf.cursor);
                            let step = prefill_slice_len(pf.cursor, !active.is_empty()).min(rem);
                            let is_last = pf.cursor + step >= pf.prompt_tokens.len();
                            let slice_res = if step == 0 {
                                Err("empty prefill delta".into())
                            } else {
                                shm.select_slot(pf.slot_idx)
                                    .and_then(|()| {
                                        if is_last {
                                            shm.ensure_sampling(pf.sampling)
                                        } else {
                                            Ok(())
                                        }
                                    })
                                    .and_then(|()| {
                                        shm.prefill_slice(
                                            &pf.prompt_tokens[pf.cursor..pf.cursor + step],
                                            is_last,
                                            pf.inv_temp,
                                            pf.seed,
                                        )
                                    })
                            };
                            match slice_res {
                                Ok((first_tok, _, dt_us)) => {
                                    pf.cursor += step;
                                    pf.pf_us = pf.pf_us.saturating_add(dt_us);
                                    if is_last {
                                        let send_ok = pf
                                            .tx
                                            .send(JobEvent::Prefilled {
                                                kv_slot: pf.slot_idx,
                                                cached_len: pf.cached_len,
                                                pf_us: pf.pf_us,
                                                first_tok,
                                            })
                                            .is_ok();
                                        let done = !send_ok
                                            || tok.is_stop_token(first_tok)
                                            || pf.max_tokens <= 1
                                            || pf.cancel.load(Ordering::Acquire);
                                        if done {
                                            busy_mask &= !(1u32 << pf.slot_idx);
                                        } else {
                                            active.push(ActiveJob {
                                                slot_idx: pf.slot_idx,
                                                anchor_tok: first_tok,
                                                inv_temp: pf.inv_temp,
                                                sampling: pf.sampling,
                                                seed: pf.seed,
                                                max_tokens: pf.max_tokens,
                                                emitted: 1,
                                                use_spec: pf.use_spec,
                                                cancel: pf.cancel,
                                                tx: pf.tx,
                                            });
                                        }
                                    } else {
                                        prefilling.push_back(pf);
                                    }
                                }
                                Err(e) => {
                                    busy_mask &= !(1u32 << pf.slot_idx);
                                    if e.contains("code=99") {
                                        // Guest rebooted with `MODEL_HDR == None`: drop stale jobs
                                        // whose KV state was lost, reload model if configured, and
                                        // retry this job cleanly from token 0.
                                        for j in active.drain(..) {
                                            busy_mask &= !(1u32 << j.slot_idx);
                                            let _ = j.tx.send(JobEvent::Error("guest rebooted during generation".into()));
                                        }
                                        for other in prefilling.drain(..) {
                                            busy_mask &= !(1u32 << other.slot_idx);
                                            let _ = other.tx.send(JobEvent::Error("guest rebooted during prefill".into()));
                                        }
                                        match shm.recover_if_guest_rebooted() {
                                            Ok(true) => {
                                                match shm.begin_prefill_excluding(
                                                    &pf.prompt_tokens,
                                                    pf.sampling,
                                                    busy_mask,
                                                ) {
                                                    Ok((kv_slot, cached_len)) => {
                                                        busy_mask |= 1u32 << kv_slot;
                                                        pf.slot_idx = kv_slot;
                                                        pf.cached_len = cached_len;
                                                        pf.cursor = cached_len;
                                                        pf.pf_us = 0;
                                                        prefilling.push_front(pf);
                                                    }
                                                    Err(re) => {
                                                        let _ = pf.tx.send(JobEvent::Error(re));
                                                    }
                                                }
                                            }
                                            Ok(false) => {
                                                let _ = pf.tx.send(JobEvent::Error(e));
                                            }
                                            Err(re) => {
                                                let _ = pf.tx.send(JobEvent::Error(re));
                                            }
                                        }
                                    } else {
                                        let _ = pf.tx.send(JobEvent::Error(e));
                                    }
                                }
                            }
                        }
                    }

                    if active.is_empty() {
                        continue;
                    }

                    // 5. Execute GPU decode steps across all active users (`1` = single-slot fast path,
                    // `2..=4` = batched M<=16!). When a prefill is also in flight, run a short decode
                    // burst (up to 4 steps) per prefill slice to keep interactive streaming smooth.
                    let decode_burst = if prefilling.is_empty() { 1 } else { 4 };
                    for _ in 0..decode_burst {
                        active.retain(|j| {
                            if j.cancel.load(Ordering::Acquire) {
                                busy_mask &= !(1u32 << j.slot_idx);
                                false
                            } else {
                                true
                            }
                        });
                        if active.is_empty() {
                            break;
                        }
                        if active.len() == 1 {
                            let j = &mut active[0];
                            let rem = j.max_tokens.saturating_sub(j.emitted).min(16);
                            let step_res = shm
                                .select_slot(j.slot_idx)
                                .and_then(|()| shm.ensure_sampling(j.sampling))
                                .and_then(|()| {
                                    if j.use_spec && rem > 1 {
                                        shm.decode_spec(j.anchor_tok, j.inv_temp, j.seed, rem)
                                            .map(|(toks, _, _)| toks)
                                    } else {
                                        shm.decode_step(j.anchor_tok, j.inv_temp, j.seed)
                                            .map(|(t, _, _)| vec![t])
                                    }
                                });
                            let mut finished = false;
                            match step_res {
                                Ok(toks) if !toks.is_empty() => {
                                    let mut stop_hit = false;
                                    let mut last_t = j.anchor_tok;
                                    for &t in &toks {
                                        if tok.is_stop_token(t) {
                                            stop_hit = true;
                                            break;
                                        }
                                        last_t = t;
                                        j.emitted += 1;
                                        if j.emitted >= j.max_tokens {
                                            break;
                                        }
                                    }
                                    j.anchor_tok = last_t;
                                    let send_ok = j.tx.send(JobEvent::Tokens { toks }).is_ok();
                                    if !send_ok
                                        || stop_hit
                                        || j.emitted >= j.max_tokens
                                        || j.cancel.load(Ordering::Acquire)
                                    {
                                        finished = true;
                                    }
                                }
                                Ok(_) => finished = true,
                                Err(e) => {
                                    let _ = j.tx.send(JobEvent::Error(e));
                                    finished = true;
                                }
                            }
                            if finished {
                                busy_mask &= !(1u32 << j.slot_idx);
                                active.clear();
                            }
                        } else {
                            let reqs: Vec<BatchSlotReq> = active
                                .iter()
                                .map(|j| {
                                    let rem = j.max_tokens.saturating_sub(j.emitted).min(16) as u32;
                                    BatchSlotReq {
                                        slot_idx: j.slot_idx as u32,
                                        anchor_tok: j.anchor_tok,
                                        max_emit: rem.max(1),
                                        flags: if j.use_spec {
                                            BATCH_FLAG_USE_SPEC
                                        } else {
                                            0
                                        },
                                        inv_temp: j.inv_temp,
                                        sampling: j.sampling,
                                        rng_seed: j.seed,
                                    }
                                })
                                .collect();
                            match shm.decode_spec_batch(&reqs) {
                                Ok((resps, _)) => {
                                    let mut keep = Vec::with_capacity(active.len());
                                    for (mut j, resp) in active.drain(..).zip(resps.into_iter()) {
                                        let acc = (resp.acc as usize).min(16);
                                        if acc == 0 {
                                            busy_mask &= !(1u32 << j.slot_idx);
                                            continue;
                                        }
                                        let toks = resp.tokens[..acc].to_vec();
                                        let mut stop_hit = false;
                                        let mut last_t = j.anchor_tok;
                                        for &t in &toks {
                                            if tok.is_stop_token(t) {
                                                stop_hit = true;
                                                break;
                                            }
                                            last_t = t;
                                            j.emitted += 1;
                                            if j.emitted >= j.max_tokens {
                                                break;
                                            }
                                        }
                                        j.anchor_tok = last_t;
                                        let send_ok = j.tx.send(JobEvent::Tokens { toks }).is_ok();
                                        if !send_ok
                                            || stop_hit
                                            || j.emitted >= j.max_tokens
                                            || j.cancel.load(Ordering::Acquire)
                                        {
                                            busy_mask &= !(1u32 << j.slot_idx);
                                        } else {
                                            keep.push(j);
                                        }
                                    }
                                    active = keep;
                                }
                                Err(e) => {
                                    for j in active.drain(..) {
                                        busy_mask &= !(1u32 << j.slot_idx);
                                        let _ = j.tx.send(JobEvent::Error(e.clone()));
                                    }
                                }
                            }
                        }
                    }
                }
            })
            .expect("spawn glimmer-batch-gpu worker");
        engine
    }

    fn health(&self) -> Result<serde_json::Value, String> {
        let (tx, rx) = mpsc::channel();
        {
            let mut guard = self.inbox.lock().unwrap();
            guard.health.push(tx);
            self.cv.notify_one();
        }
        rx.recv().map_err(|_| "batch worker exited".to_string())?
    }

    fn submit(
        &self,
        prompt_tokens: Vec<u32>,
        inv_temp: f32,
        sampling: SamplingConfig,
        seed: u64,
        max_tokens: usize,
        use_spec: bool,
    ) -> (mpsc::Receiver<JobEvent>, Arc<AtomicBool>) {
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        {
            let mut guard = self.inbox.lock().unwrap();
            guard.pending.push_back(PendingJob {
                prompt_tokens,
                inv_temp,
                sampling,
                seed,
                max_tokens,
                use_spec,
                cancel: Arc::clone(&cancel),
                tx,
            });
            self.cv.notify_one();
        }
        (rx, cancel)
    }
}

struct SharedState {
    engine: Arc<BatchEngine>,
    tok: Arc<GlimmerTokenizer>,
    use_spec: bool,
    max_seq_len: usize,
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
            let res = state.engine.health();
            match res {
                Ok(v) => send_http(&mut stream, "200 OK", "application/json", v.to_string().as_bytes()),
                Err(e) => send_http(&mut stream, "500 Internal Server Error", "text/plain", e.as_bytes()),
            }
        }
        ("GET", "/v1/models") | ("GET", "/models") => {
            let v = serde_json::json!({
                "object": "list",
                "data": [{
                    "id": MODEL_ID,
                    "object": "model",
                    "owned_by": "sub-net",
                    "context_length": state.max_seq_len,
                    "max_model_len": state.max_seq_len
                }]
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

            let prompt_len = prompt_tokens.len();
            if prompt_len == 0 {
                let err = serde_json::json!({
                    "error": {
                        "message": "prompt encoded to 0 tokens",
                        "type": "invalid_request_error",
                        "code": "invalid_prompt"
                    }
                });
                send_http(&mut stream, "400 Bad Request", "application/json", err.to_string().as_bytes());
                return;
            }
            if prompt_len >= state.max_seq_len {
                let err = serde_json::json!({
                    "error": {
                        "message": format!(
                            "prompt length ({prompt_len} tokens) exceeds model max_seq_len ({})",
                            state.max_seq_len
                        ),
                        "type": "invalid_request_error",
                        "code": "context_length_exceeded"
                    }
                });
                send_http(&mut stream, "400 Bad Request", "application/json", err.to_string().as_bytes());
                return;
            }
            let max_tok = max_tok.min(state.max_seq_len.saturating_sub(prompt_len).max(1));
            let t_start = Instant::now();
            let (rx, cancel) = state.engine.submit(
                prompt_tokens,
                inv_temp,
                sampling,
                base_seed,
                max_tok,
                state.use_spec,
            );
            let (kv_slot, cached_len, first_tok, pf_us) = match rx.recv() {
                Ok(JobEvent::Prefilled {
                    kv_slot,
                    cached_len,
                    pf_us,
                    first_tok,
                }) => (kv_slot, cached_len, first_tok, pf_us),
                Ok(JobEvent::Error(e)) => {
                    send_http(&mut stream, "500 Internal Server Error", "text/plain", e.as_bytes());
                    return;
                }
                _ => {
                    send_http(
                        &mut stream,
                        "500 Internal Server Error",
                        "text/plain",
                        b"gpu batch worker closed",
                    );
                    return;
                }
            };

            if req.stream {
                let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
                if stream.write_all(hdr.as_bytes()).is_err() {
                    cancel.store(true, Ordering::Release);
                    return;
                }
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
            let mut pending: Vec<u32> = vec![first_tok];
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
                                if write!(stream, "data: {}\n\n", chunk).is_err() || stream.flush().is_err() {
                                    *stopped = true;
                                }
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
                                if write!(stream, "data: {}\n\n", chunk).is_err() || stream.flush().is_err() {
                                    *stopped = true;
                                    break;
                                }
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
                                if write!(stream, "data: {}\n\n", chunk).is_err() || stream.flush().is_err() {
                                    *stopped = true;
                                }
                            }
                            tool_calls.push(tc);
                            if *stopped {
                                break;
                            }
                        }
                    }
                }
            };

            let mut events: Vec<StreamEvent> = Vec::new();
            while gen_count < max_tok && !stopped {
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
                    gen_count += 1;
                }
                if stopped || gen_count >= max_tok {
                    break;
                }
                match rx.recv() {
                    Ok(JobEvent::Tokens { toks }) if !toks.is_empty() => {
                        spec_steps += 1;
                        pending = toks;
                    }
                    Ok(JobEvent::Tokens { .. }) => break,
                    Ok(JobEvent::Error(e)) => {
                        eprintln!("[proxy] decode err: {e}");
                        break;
                    }
                    Ok(JobEvent::Prefilled { .. }) | Err(_) => break,
                }
            }
            cancel.store(true, Ordering::Release);
            drop(rx);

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
                "[proxy] slot={} prompt={} tok (cached={}, delta={} in {} ms) | gen={} tok ({} steps, {} tool_calls) | total={} ms",
                kv_slot,
                prompt_len,
                cached_len,
                prompt_len.saturating_sub(cached_len),
                pf_us / 1000,
                gen_count,
                spec_steps,
                tool_calls.len(),
                total_ms
            );

            let usage = serde_json::json!({
                "prompt_tokens": prompt_len,
                "completion_tokens": gen_count,
                "total_tokens": prompt_len + gen_count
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
        shm.set_model_path(mp.clone());
        shm.upload_model(&mp).expect("upload CHGL4NV4 model");
    } else {
        if let Some(mp) = model_path {
            shm.set_model_path(mp);
        }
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

    let kv_slots = shm.slots.len();
    let max_seq_len = shm.max_seq_len;
    let tok = Arc::new(tok);
    let engine = BatchEngine::start(shm, Arc::clone(&tok));
    let state = Arc::new(SharedState {
        engine,
        tok,
        use_spec: !no_spec,
        max_seq_len,
    });
    let listener = TcpListener::bind(&bind_addr).expect("bind HTTP listener");
    eprintln!(
        "[proxy] listening on http://{bind_addr} (model={MODEL_ID}, max_batch={kv_slots}, max_seq={max_seq_len}, mode={})",
        if no_spec { "serial" } else { "dflash2" }
    );
    for conn in listener.incoming().flatten() {
        let st = Arc::clone(&state);
        thread::spawn(move || handle_client(conn, st));
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BATCH_FLAG_USE_SPEC, BATCH_SLOT_REQ_BYTES, BATCH_SLOT_RESP_BYTES, BatchSlotReq,
        BatchSlotResp, KvSlotCache, OutputLoopGuard, SamplingConfig, next_request_seed,
        pick_best_kv_slot, pick_best_kv_slot_excluding,
    };

    #[test]
    fn kv_slot_picker_never_evicts_busy_active_slots() {
        let mut slots = vec![KvSlotCache::default(); 4];
        let p0: Vec<u32> = (1..=300).collect();
        let p1: Vec<u32> = (1001..=1300).collect();
        slots[0] = KvSlotCache { tokens: p0.clone(), max_kv_written: p0.len(), last_used: 1 };
        slots[1] = KvSlotCache { tokens: p1.clone(), max_kv_written: p1.len(), last_used: 2 };
        slots[2] = KvSlotCache { tokens: (2001..=2300).collect(), max_kv_written: 300, last_used: 3 };
        slots[3] = KvSlotCache { tokens: (3001..=3300).collect(), max_kv_written: 300, last_used: 4 };

        // Even if prompt matches slot 0 (oldest + exact continuation), busy_mask bit 0 forbids touching it!
        let mut p0_cont = p0.clone();
        p0_cont.push(999);
        assert_eq!(pick_best_kv_slot_excluding(&slots, &p0_cont, 1u32 << 0), Some((1, 0)));
        // When slots 0, 1, 2 are busy, only slot 3 can be picked!
        assert_eq!(pick_best_kv_slot_excluding(&slots, &p0_cont, 0b0111), Some((3, 0)));
        // When all 4 slots are busy, returns None.
        assert_eq!(pick_best_kv_slot_excluding(&slots, &p0_cont, 0b1111), None);
    }

    #[test]
    fn batch_slot_req_resp_roundtrip() {
        let req = BatchSlotReq {
            slot_idx: 3,
            anchor_tok: 42_123,
            max_emit: 4,
            flags: BATCH_FLAG_USE_SPEC,
            inv_temp: 1.0,
            sampling: SamplingConfig {
                top_k: 64,
                top_p: 0.95,
                min_p: 0.05,
                presence_penalty: 0.2,
                frequency_penalty: 0.1,
            },
            rng_seed: 0xDEAD_BEEF_CAFE_BABE,
        };
        let mut buf = [0u8; BATCH_SLOT_REQ_BYTES];
        req.to_bytes(&mut buf);
        let dec = BatchSlotReq::from_bytes(&buf);
        assert_eq!(dec.slot_idx, req.slot_idx);
        assert_eq!(dec.anchor_tok, req.anchor_tok);
        assert_eq!(dec.max_emit, req.max_emit);
        assert_eq!(dec.flags, req.flags);
        assert_eq!(dec.inv_temp.to_bits(), req.inv_temp.to_bits());
        assert_eq!(dec.sampling.top_k, req.sampling.top_k);
        assert_eq!(dec.sampling.top_p.to_bits(), req.sampling.top_p.to_bits());
        assert_eq!(dec.sampling.min_p.to_bits(), req.sampling.min_p.to_bits());
        assert_eq!(dec.sampling.presence_penalty.to_bits(), req.sampling.presence_penalty.to_bits());
        assert_eq!(dec.sampling.frequency_penalty.to_bits(), req.sampling.frequency_penalty.to_bits());
        assert_eq!(dec.rng_seed, req.rng_seed);

        let mut resp = BatchSlotResp {
            acc: 3,
            new_pos: 517,
            tokens: [0; 16],
        };
        resp.tokens[0] = 10;
        resp.tokens[1] = 20;
        resp.tokens[2] = 30;
        let mut rbuf = [0u8; BATCH_SLOT_RESP_BYTES];
        resp.to_bytes(&mut rbuf);
        let rdec = BatchSlotResp::from_bytes(&rbuf);
        assert_eq!(rdec.acc, 3);
        assert_eq!(rdec.new_pos, 517);
        assert_eq!(&rdec.tokens[..3], &[10, 20, 30]);
    }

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

    #[test]
    fn prefill_slice_len_scales_down_with_context_and_active_decode() {
        for (pos, active, expected) in [
            (0, false, 1024),
            (32_768, false, 512),
            (65_536, false, 256),
            (85_289, false, 256),
            (0, true, 512),
            (16_384, true, 256),
            (49_152, true, 128),
            (85_289, true, 128),
        ] {
            let got = super::prefill_slice_len(pos, active);
            assert_eq!(got, expected);
            assert_eq!(got % glimmer_proto::MAX_PREFILL_BATCH, 0);
        }
    }
}

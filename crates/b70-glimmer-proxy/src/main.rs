//! Linux IPv6 OpenAI HTTP/SSE host proxy and CLI client for `b70-glimmer-unikernel`
//! (Meta Muse Glimmer 1.5 30B NVFP4 on Intel Arc Pro B60 24 GB / B70 32 GB).

mod tokenizer;

use std::env;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use chaos_ipc::{BULK_OFFSET, GuestState, MIN_SHM_SIZE, Message, MsgType, ShmLayout};
use glimmer_proto::{
    CMD_DECODE_STEP, CMD_HEALTH, CMD_PREFILL, CMD_RESET, GLIMMER_BULK_MAX, GlimmerHeader,
};
use serde::Deserialize;

use crate::tokenizer::{GLIMMER_EOM, GLIMMER_MESSAGE, GLIMMER_START, GlimmerTokenizer};

const DEFAULT_SHM: &str = "/dev/shm/chaos-b70-glimmer.ivshmem";
const DEFAULT_BIND: &str = "[::]:8080";
const UPLOAD_CHUNK_BYTES: usize = 32 * 1024 * 1024;
const MODEL_ID: &str = "muse-glimmer-1.5-30b";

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

struct MappedShm {
    ptr: *mut u8,
    len: usize,
    seq: u64,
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
        })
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
        let mut hdr_bytes = vec![0u8; GlimmerHeader::SIZE];
        f.read_exact(&mut hdr_bytes)
            .map_err(|e| format!("read header: {e}"))?;
        let hdr = GlimmerHeader::from_bytes(&hdr_bytes)
            .ok_or_else(|| format!("{}: invalid CHGL4NV4 v1 header", path.display()))?;
        let total = hdr.vram_total_bytes;
        let file_off = hdr.vram_file_off;
        eprintln!(
            "[proxy] uploading CHGL4NV4 v{} ({}L, {:.2} GiB) to Ring-0 GPU...",
            hdr.version,
            hdr.num_layers,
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

        self.bulk_mut(GlimmerHeader::SIZE)
            .copy_from_slice(&hdr_bytes);
        let ack = self.rpc(MsgType::ModelFinalize, &[], Duration::from_secs(30))?;
        let used_mib = u32::from_le_bytes(ack.payload[0..4].try_into().unwrap());
        let total_mib = u32::from_le_bytes(ack.payload[4..8].try_into().unwrap());
        let max_seq = u32::from_le_bytes(ack.payload[8..12].try_into().unwrap());
        eprintln!(
            "[proxy] model READY in {:.2}s (VRAM {}/{} MiB, max_seq={})",
            t0.elapsed().as_secs_f64(),
            used_mib,
            total_mib,
            max_seq
        );
        Ok((used_mib, total_mib, max_seq))
    }

    fn reset(&mut self) -> Result<(), String> {
        self.rpc(MsgType::TokenStep, &CMD_RESET.to_le_bytes(), Duration::from_secs(10))?;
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
        Ok((next, pos, dt_us))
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
        Ok(serde_json::json!({
            "status": "ok",
            "model": MODEL_ID,
            "gpu": gpu_label_from_device_id(did),
            "gpu_device_id": format!("{:#06x}", did),
            "model_loaded": loaded,
            "vram_used_mib": used_mib,
            "vram_total_mib": total_mib,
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

#[derive(Deserialize)]
struct ChatMsg {
    role: String,
    #[serde(default)]
    content: serde_json::Value,
}

#[derive(Deserialize)]
struct ChatReq {
    #[serde(default)]
    messages: Vec<ChatMsg>,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    reasoning_effort: Option<String>,
}

fn default_max_tokens() -> usize {
    256
}

fn extract_content_text(v: &serde_json::Value) -> String {
    if let Some(s) = v.as_str() {
        return s.to_string();
    }
    if let Some(arr) = v.as_array() {
        let mut out = String::new();
        for part in arr {
            if let Some(t) = part.get("text").and_then(|x| x.as_str()) {
                out.push_str(t);
            }
        }
        return out;
    }
    String::new()
}

struct SharedState {
    shm: Mutex<MappedShm>,
    tok: GlimmerTokenizer,
}

fn send_http(stream: &mut TcpStream, status: &str, ctype: &str, body: &[u8]) {
    let hdr = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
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
    let (method, path) = (parts[0], parts[1]);
    let mut content_len = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).is_err() || line.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':')
            && k.eq_ignore_ascii_case("content-length")
        {
            content_len = v.trim().parse().unwrap_or(0);
        }
    }
    let mut body = vec![0u8; content_len.min(8 * 1024 * 1024)];
    if content_len > 0 && reader.read_exact(&mut body).is_err() {
        return;
    }

    match (method, path) {
        ("GET", "/health") | ("GET", "/healthz") => {
            let res = state.shm.lock().unwrap().health();
            match res {
                Ok(v) => send_http(&mut stream, "200 OK", "application/json", v.to_string().as_bytes()),
                Err(e) => send_http(&mut stream, "500 Internal Server Error", "text/plain", e.as_bytes()),
            }
        }
        ("GET", "/v1/models") => {
            let v = serde_json::json!({
                "object": "list",
                "data": [{ "id": MODEL_ID, "object": "model", "owned_by": "sub-net" }]
            });
            send_http(&mut stream, "200 OK", "application/json", v.to_string().as_bytes());
        }
        ("POST", "/v1/chat/completions") => {
            let req: ChatReq = match serde_json::from_slice(&body) {
                Ok(r) => r,
                Err(e) => {
                    send_http(&mut stream, "400 Bad Request", "text/plain", format!("bad JSON: {e}").as_bytes());
                    return;
                }
            };
            let msgs: Vec<(String, String)> = req
                .messages
                .iter()
                .map(|m| (m.role.clone(), extract_content_text(&m.content)))
                .collect();
            let enable_thinking = matches!(
                req.reasoning_effort.as_deref(),
                Some("medium") | Some("high") | Some("xhigh")
            );
            let prompt_tokens = state
                .tok
                .encode_chat(&msgs, enable_thinking, req.reasoning_effort.as_deref());
            let temp = req.temperature.unwrap_or(0.0);
            let inv_temp = if temp > 1e-4 { 1.0 / temp } else { 0.0 };
            let base_seed = req.seed.unwrap_or_else(|| {
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(1)
            });

            let mut shm = state.shm.lock().unwrap();
            if let Err(e) = shm.reset() {
                send_http(&mut stream, "500 Internal Server Error", "text/plain", e.as_bytes());
                return;
            }
            let t_start = Instant::now();
            let (mut cur_tok, _, pf_us) = match shm.prefill(&prompt_tokens, inv_temp, base_seed) {
                Ok(r) => r,
                Err(e) => {
                    send_http(&mut stream, "500 Internal Server Error", "text/plain", e.as_bytes());
                    return;
                }
            };

            let created = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let max_tok = req.max_tokens.clamp(1, 8192);

            if req.stream {
                let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                let _ = stream.write_all(hdr.as_bytes());
            }

            let mut out_bytes: Vec<u8> = Vec::new();
            let mut gen_count = 0usize;
            let mut finish_reason = "length";
            let mut in_header = enable_thinking;

            for step in 0..max_tok {
                if state.tok.is_stop_token(cur_tok) {
                    finish_reason = "stop";
                    break;
                }
                if cur_tok == GLIMMER_START || cur_tok == GLIMMER_EOM {
                    in_header = true;
                } else if cur_tok == GLIMMER_MESSAGE {
                    in_header = false;
                } else if !in_header {
                    let tb = state.tok.token_bytes(cur_tok);
                    out_bytes.extend_from_slice(tb);
                    if req.stream && !tb.is_empty() {
                        let piece = String::from_utf8_lossy(tb);
                        let chunk = serde_json::json!({
                            "id": format!("chatcmpl-{created}"),
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": MODEL_ID,
                            "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": serde_json::Value::Null}]
                        });
                        let _ = write!(stream, "data: {}\n\n", chunk);
                        let _ = stream.flush();
                    }
                }
                gen_count += 1;
                if step + 1 >= max_tok {
                    break;
                }
                let seed = base_seed.wrapping_add((step as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                match shm.decode_step(cur_tok, inv_temp, seed) {
                    Ok((nxt, _, _)) => cur_tok = nxt,
                    Err(e) => {
                        eprintln!("[proxy] decode err: {e}");
                        break;
                    }
                }
            }
            drop(shm);

            let total_ms = t_start.elapsed().as_millis();
            eprintln!(
                "[proxy] prompt={} tok ({} ms) | gen={} tok | total={} ms",
                prompt_tokens.len(),
                pf_us / 1000,
                gen_count,
                total_ms
            );

            if req.stream {
                let done = serde_json::json!({
                    "id": format!("chatcmpl-{created}"),
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": MODEL_ID,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]
                });
                let _ = write!(stream, "data: {}\n\ndata: [DONE]\n\n", done);
            } else {
                let text = String::from_utf8_lossy(&out_bytes).to_string();
                let resp = serde_json::json!({
                    "id": format!("chatcmpl-{created}"),
                    "object": "chat.completion",
                    "created": created,
                    "model": MODEL_ID,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": finish_reason
                    }],
                    "usage": {
                        "prompt_tokens": prompt_tokens.len(),
                        "completion_tokens": gen_count,
                        "total_tokens": prompt_tokens.len() + gen_count
                    }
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
    let mut max_tokens: usize = 64;
    let mut skip_upload = false;

    let mut args = env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--shm" => shm_path = PathBuf::from(args.next().expect("--shm value")),
            "--model" => model_path = Some(PathBuf::from(args.next().expect("--model value"))),
            "--tokenizer" => tok_path = Some(PathBuf::from(args.next().expect("--tokenizer value"))),
            "--bind" => bind_addr = args.next().expect("--bind value"),
            "--prompt" => prompt = Some(args.next().expect("--prompt value")),
            "--max-tokens" => max_tokens = args.next().expect("--max-tokens").parse().unwrap(),
            "--skip-upload" => skip_upload = true,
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
    }

    if let Some(p_text) = prompt {
        let msgs = vec![("user".to_string(), p_text)];
        let ids = tok.encode_chat(&msgs, false, Some("none"));
        shm.reset().expect("reset");
        let t0 = Instant::now();
        let (mut cur, _, pf_us) = shm.prefill(&ids, 0.0, 1).expect("prefill");
        eprintln!(
            "[cli]  prefill {} tok in {:.2} ms ({:.1} tok/s)",
            ids.len(),
            (pf_us as f64) / 1000.0,
            (ids.len() as f64) / ((pf_us as f64) / 1e6).max(1e-6)
        );
        let t_dec = Instant::now();
        let mut out = Vec::new();
        let mut n_dec = 0usize;
        for step in 0..max_tokens {
            if tok.is_stop_token(cur) {
                break;
            }
            let tb = tok.token_bytes(cur);
            out.extend_from_slice(tb);
            print!("{}", String::from_utf8_lossy(tb));
            let _ = std::io::stdout().flush();
            n_dec += 1;
            if step + 1 >= max_tokens {
                break;
            }
            let (nxt, _, _) = shm.decode_step(cur, 0.0, step as u64 + 2).expect("decode");
            cur = nxt;
        }
        println!();
        let dec_s = t_dec.elapsed().as_secs_f64().max(1e-6);
        eprintln!(
            "[cli]  generated {} tok in {:.2}s ({:.2} tok/s, total {:.2}s)",
            n_dec,
            dec_s,
            (n_dec as f64) / dec_s,
            t0.elapsed().as_secs_f64()
        );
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

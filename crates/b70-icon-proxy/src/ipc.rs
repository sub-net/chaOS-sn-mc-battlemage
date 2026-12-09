//! Lock-free `ivshmem-plain` client for `b70-icon-unikernel`.

use std::fs::{File, OpenOptions};
use std::io::Read;
use std::path::Path;
use std::ptr::NonNull;
use std::time::{Duration, Instant};

use chaos_ipc::{BULK_CHUNK_MAX, BULK_OFFSET, GuestState, HostState, Message, MsgType, ShmLayout};
use flux2_proto::{
    CMD_CONCEPT_PROBE, CMD_DENOISE_AND_DECODE, CMD_ENCODE_TEXT, CMD_HEALTH, CMD_VAE_ENCODE_REF,
    FLAG_APG, FLAG_CFG_ZERO_STAR, FLAG_CONCEPT_MASK, FLAG_DO_CFG, FLAG_HICACHE, FLAG_LIMITED_CFG,
    FLAG_USE_EXTRACT_LORA, FLAG_USE_INT8, ICON_BULK_MAX,
};

#[derive(Clone, Copy)]
pub struct DenoiseOptions {
    pub use_lora: bool,
    pub use_int8: bool,
    pub do_cfg: bool,
    pub cfg_zero_star: bool,
    pub use_apg: bool,
    pub apg_eta: f32,
    pub limited_cfg: bool,
    pub use_hicache: bool,
    pub cache_interval: u32,
    pub concept_len: u32,
}

pub struct DenoiseResult {
    pub rgba_f32: Vec<f32>,
    #[allow(dead_code)]
    pub concept_scores: Vec<f32>,
    #[allow(dead_code)]
    pub gpu_ms: u32,
    pub full_dit_calls: u32,
    pub cached_dit_calls: u32,
}

pub struct HealthInfo {
    pub vram_used_mib: u32,
    pub vram_total_mib: u32,
    pub ready: bool,
    pub last_infer_ms: u32,
    pub jobs_served: u64,
}

pub struct ShmClient {
    ptr: NonNull<u8>,
    len: usize,
    seq: u64,
}

unsafe impl Send for ShmClient {}

impl ShmClient {
    pub fn open(path: &Path) -> Result<Self, String> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(|e| format!("open {}: {e}", path.display()))?;
        let len = file
            .metadata()
            .map_err(|e| format!("stat {}: {e}", path.display()))?
            .len() as usize;
        if len < BULK_OFFSET + ICON_BULK_MAX {
            return Err(format!(
                "ivshmem {} is {} bytes (need >= {} bytes)",
                path.display(),
                len,
                BULK_OFFSET + ICON_BULK_MAX
            ));
        }
        use std::os::fd::AsRawFd;
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(format!("mmap {} failed", path.display()));
        }
        let ptr = NonNull::new(raw as *mut u8).ok_or("null mmap")?;
        let client = Self { ptr, len, seq: 1 };
        client.layout().set_host_state(HostState::Ready);
        Ok(client)
    }

    #[inline]
    pub fn layout(&self) -> &ShmLayout {
        unsafe { &*(self.ptr.as_ptr() as *const ShmLayout) }
    }

    #[inline]
    fn bulk_mut(&mut self, len: usize) -> &mut [u8] {
        assert!(len <= self.len - BULK_OFFSET);
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr().add(BULK_OFFSET), len) }
    }

    #[inline]
    fn bulk_ref(&self, len: usize) -> &[u8] {
        assert!(len <= self.len - BULK_OFFSET);
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr().add(BULK_OFFSET), len) }
    }

    pub fn guest_state(&self) -> GuestState {
        self.layout().guest_state()
    }

    fn rpc(&mut self, ty: MsgType, payload: &[u8], timeout: Duration) -> Result<Message, String> {
        let seq = self.seq;
        self.seq = self.seq.wrapping_add(1).max(1);
        let msg = Message::new(ty, seq, payload);

        let deadline = Instant::now() + timeout;
        while self.layout().h2g.try_push(msg).is_err() {
            if Instant::now() > deadline {
                return Err("timeout pushing to h2g ring".into());
            }
            std::thread::sleep(Duration::from_micros(50));
        }

        loop {
            if let Some(resp) = self.layout().g2h.try_pop() {
                if resp.seq == seq {
                    if resp.kind() == MsgType::ErrorResponse {
                        return Err(format!("guest ErrorResponse code={}", resp.payload[0]));
                    }
                    return Ok(resp);
                }
            }
            if Instant::now() > deadline {
                return Err(format!("timeout waiting for response to {:?} seq={seq}", ty));
            }
            std::thread::sleep(Duration::from_micros(200));
        }
    }

    pub fn ping(&mut self) -> Result<Duration, String> {
        let t0 = Instant::now();
        let _ = self.rpc(MsgType::Ping, &[], Duration::from_secs(5))?;
        Ok(t0.elapsed())
    }

    pub fn health(&mut self) -> Result<HealthInfo, String> {
        let mut p = [0u8; 4];
        p.copy_from_slice(&CMD_HEALTH.to_le_bytes());
        let resp = self.rpc(MsgType::TokenStep, &p, Duration::from_secs(5))?;
        let d = &resp.payload;
        Ok(HealthInfo {
            vram_used_mib: u32::from_le_bytes(d[0..4].try_into().unwrap()),
            vram_total_mib: u32::from_le_bytes(d[4..8].try_into().unwrap()),
            ready: u32::from_le_bytes(d[8..12].try_into().unwrap()) != 0,
            last_infer_ms: u32::from_le_bytes(d[12..16].try_into().unwrap()),
            jobs_served: u64::from_le_bytes(d[16..24].try_into().unwrap()),
        })
    }

    pub fn shutdown(&mut self) -> Result<(), String> {
        let _ = self.rpc(MsgType::Shutdown, &[], Duration::from_secs(5))?;
        Ok(())
    }

    /// Stream packed `flux2-klein-b70.chaosbin` into B70 GDDR6 VRAM over `ivshmem`.
    pub fn load_model(&mut self, model_bin: &Path) -> Result<(u32, u32), String> {
        let mut file = File::open(model_bin)
            .map_err(|e| format!("open {}: {e}", model_bin.display()))?;
        let total = file
            .metadata()
            .map_err(|e| format!("stat {}: {e}", model_bin.display()))?
            .len();

        let t0 = Instant::now();
        let _ = self.rpc(MsgType::ModelInit, &total.to_le_bytes(), Duration::from_secs(30))?;

        let mut offset = 0u64;
        let chunk_cap = BULK_CHUNK_MAX; // 8 MiB
        let mut buf = vec![0u8; chunk_cap];
        while offset < total {
            let want = ((total - offset) as usize).min(chunk_cap);
            file.read_exact(&mut buf[..want])
                .map_err(|e| format!("read model at {offset}: {e}"))?;
            self.bulk_mut(want).copy_from_slice(&buf[..want]);
            let mut p = [0u8; 16];
            p[0..8].copy_from_slice(&offset.to_le_bytes());
            p[8..12].copy_from_slice(&(want as u32).to_le_bytes());
            let _ = self.rpc(MsgType::ModelChunk, &p, Duration::from_secs(30))?;
            offset += want as u64;
        }

        let resp = self.rpc(MsgType::ModelFinalize, &[], Duration::from_secs(30))?;
        let used_mib = u32::from_le_bytes(resp.payload[0..4].try_into().unwrap());
        let total_mib = u32::from_le_bytes(resp.payload[4..8].try_into().unwrap());
        let secs = t0.elapsed().as_secs_f64();
        eprintln!(
            "[proxy] loaded {:.2} GiB into B70 VRAM in {:.2}s ({:.2} GiB/s) — {used_mib}/{total_mib} MiB",
            (total as f64) / (1024.0 * 1024.0 * 1024.0),
            secs,
            ((total as f64) / (1024.0 * 1024.0 * 1024.0)) / secs.max(0.001)
        );
        Ok((used_mib, total_mib))
    }

    pub fn encode_text(&mut self, slot: u32, valid_len: u32, embed_bf16: &[u8]) -> Result<u32, String> {
        self.bulk_mut(embed_bf16.len()).copy_from_slice(embed_bf16);
        let mut p = [0u8; 12];
        p[0..4].copy_from_slice(&CMD_ENCODE_TEXT.to_le_bytes());
        p[4..8].copy_from_slice(&slot.to_le_bytes());
        p[8..12].copy_from_slice(&valid_len.to_le_bytes());
        let resp = self.rpc(MsgType::TokenStep, &p, Duration::from_secs(60))?;
        Ok(u32::from_le_bytes(resp.payload[0..4].try_into().unwrap()))
    }

    pub fn vae_encode_ref(
        &mut self,
        ref_slot: u32,
        width: u32,
        height: u32,
        rgba_nchw_f32: &[f32],
    ) -> Result<(u32, u32), String> {
        let bytes = unsafe {
            std::slice::from_raw_parts(
                rgba_nchw_f32.as_ptr() as *const u8,
                rgba_nchw_f32.len() * 4,
            )
        };
        self.bulk_mut(bytes.len()).copy_from_slice(bytes);
        let mut p = [0u8; 16];
        p[0..4].copy_from_slice(&CMD_VAE_ENCODE_REF.to_le_bytes());
        p[4..8].copy_from_slice(&ref_slot.to_le_bytes());
        p[8..12].copy_from_slice(&width.to_le_bytes());
        p[12..16].copy_from_slice(&height.to_le_bytes());
        let resp = self.rpc(MsgType::TokenStep, &p, Duration::from_secs(60))?;
        let dt_us = u32::from_le_bytes(resp.payload[0..4].try_into().unwrap());
        let tokens = u32::from_le_bytes(resp.payload[4..8].try_into().unwrap());
        Ok((dt_us, tokens))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn denoise_and_decode(
        &mut self,
        width: u32,
        height: u32,
        steps: u32,
        num_refs: u32,
        cfg_scale: f32,
        opts: DenoiseOptions,
        noise_f32: &[f32],
        rope_cos: &[f32],
        rope_sin: &[f32],
        sigmas: &[f32],
        t_projs_bf16: &[u8],
    ) -> Result<DenoiseResult, String> {
        let mut off = 0usize;
        let bulk = self.bulk_mut(ICON_BULK_MAX);
        let write_f32 = |dst: &mut [u8], pos: &mut usize, src: &[f32]| {
            let raw = unsafe {
                std::slice::from_raw_parts(src.as_ptr() as *const u8, src.len() * 4)
            };
            dst[*pos..*pos + raw.len()].copy_from_slice(raw);
            *pos += raw.len();
        };
        write_f32(bulk, &mut off, noise_f32);
        write_f32(bulk, &mut off, rope_cos);
        write_f32(bulk, &mut off, rope_sin);
        write_f32(bulk, &mut off, sigmas);
        bulk[off..off + t_projs_bf16.len()].copy_from_slice(t_projs_bf16);

        let mut flags = 0u32;
        if opts.use_lora {
            flags |= FLAG_USE_EXTRACT_LORA;
        }
        if opts.use_int8 {
            flags |= FLAG_USE_INT8;
        }
        if opts.do_cfg {
            flags |= FLAG_DO_CFG;
        }
        if opts.cfg_zero_star {
            flags |= FLAG_CFG_ZERO_STAR;
        }
        if opts.use_apg {
            flags |= FLAG_APG;
        }
        if opts.limited_cfg {
            flags |= FLAG_LIMITED_CFG;
        }
        if opts.use_hicache {
            flags |= FLAG_HICACHE;
        }
        if opts.concept_len > 0 {
            flags |= FLAG_CONCEPT_MASK;
        }

        let mut p = [0u8; 40];
        p[0..4].copy_from_slice(&CMD_DENOISE_AND_DECODE.to_le_bytes());
        p[4..8].copy_from_slice(&width.to_le_bytes());
        p[8..12].copy_from_slice(&height.to_le_bytes());
        p[12..16].copy_from_slice(&steps.to_le_bytes());
        p[16..20].copy_from_slice(&num_refs.to_le_bytes());
        p[20..24].copy_from_slice(&cfg_scale.to_bits().to_le_bytes());
        p[24..28].copy_from_slice(&flags.to_le_bytes());
        p[28..32].copy_from_slice(&opts.apg_eta.to_bits().to_le_bytes());
        p[32..36].copy_from_slice(&opts.cache_interval.to_le_bytes());
        p[36..40].copy_from_slice(&opts.concept_len.to_le_bytes());

        let resp = self.rpc(MsgType::TokenStep, &p, Duration::from_secs(300))?;
        let dt_ms = u32::from_le_bytes(resp.payload[0..4].try_into().unwrap());
        let full_dit_calls = u32::from_le_bytes(resp.payload[12..16].try_into().unwrap());
        let cached_dit_calls = u32::from_le_bytes(resp.payload[16..20].try_into().unwrap());
        let csteps = u32::from_le_bytes(resp.payload[20..24].try_into().unwrap());

        let out_floats = (4 * width * height) as usize;
        let out_bytes_len = out_floats * 4;
        let s_noise = ((height / 16) * (width / 16)) as usize;
        let c_floats = if opts.concept_len > 0 && csteps > 0 {
            s_noise * (opts.concept_len as usize)
        } else {
            0
        };
        let raw_all = self.bulk_ref(out_bytes_len + c_floats * 4);

        let mut img_f32 = vec![0.0f32; out_floats];
        unsafe {
            std::ptr::copy_nonoverlapping(
                raw_all.as_ptr(),
                img_f32.as_mut_ptr() as *mut u8,
                out_bytes_len,
            );
        }
        let mut concept_scores = vec![0.0f32; c_floats];
        if c_floats > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    raw_all.as_ptr().add(out_bytes_len),
                    concept_scores.as_mut_ptr() as *mut u8,
                    c_floats * 4,
                );
            }
        }
        Ok(DenoiseResult {
            rgba_f32: img_f32,
            concept_scores,
            gpu_ms: dt_ms,
            full_dit_calls,
            cached_dit_calls,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn concept_probe(
        &mut self,
        width: u32,
        height: u32,
        concept_len: u32,
        noise_f32: &[f32],
        rope_cos: &[f32],
        rope_sin: &[f32],
        sigmas: &[f32],
        t_projs_bf16: &[u8],
    ) -> Result<(Vec<f32>, u32), String> {
        let mut off = 0usize;
        let bulk = self.bulk_mut(ICON_BULK_MAX);
        let write_f32 = |dst: &mut [u8], pos: &mut usize, src: &[f32]| {
            let raw = unsafe {
                std::slice::from_raw_parts(src.as_ptr() as *const u8, src.len() * 4)
            };
            dst[*pos..*pos + raw.len()].copy_from_slice(raw);
            *pos += raw.len();
        };
        write_f32(bulk, &mut off, noise_f32);
        write_f32(bulk, &mut off, rope_cos);
        write_f32(bulk, &mut off, rope_sin);
        write_f32(bulk, &mut off, sigmas);
        bulk[off..off + t_projs_bf16.len()].copy_from_slice(t_projs_bf16);

        let mut p = [0u8; 20];
        p[0..4].copy_from_slice(&CMD_CONCEPT_PROBE.to_le_bytes());
        p[4..8].copy_from_slice(&width.to_le_bytes());
        p[8..12].copy_from_slice(&height.to_le_bytes());
        p[12..16].copy_from_slice(&(sigmas.len() as u32).to_le_bytes());
        p[16..20].copy_from_slice(&concept_len.to_le_bytes());

        let resp = self.rpc(MsgType::TokenStep, &p, Duration::from_secs(60))?;
        let dt_ms = u32::from_le_bytes(resp.payload[0..4].try_into().unwrap());
        let s_noise = ((height / 16) * (width / 16)) as usize;
        let c_floats = s_noise * (concept_len as usize);
        let raw = self.bulk_ref(c_floats * 4);
        let mut scores = vec![0.0f32; c_floats];
        unsafe {
            std::ptr::copy_nonoverlapping(
                raw.as_ptr(),
                scores.as_mut_ptr() as *mut u8,
                c_floats * 4,
            );
        }
        Ok((scores, dt_ms))
    }
}

impl Drop for ShmClient {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr.as_ptr() as *mut libc::c_void, self.len);
        }
    }
}

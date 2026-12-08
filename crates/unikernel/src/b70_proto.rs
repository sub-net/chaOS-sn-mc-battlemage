//! Raw Layer-2 (`0x88B5`, MTU 9000) protocol & Xe2 CCS0 GPU / VRAM-backed compute kernels for the
//! Intel Arc Pro B70 (`chaOS-sn-mc-battlemage`) Spatial Ecology & AI Coprocessor.

use chaos::bmg::ccs::{
    CcsError, CcsRuntime, DispatchMetrics, DispatchParams, GPU_VA_CCS_RT_ARENA_BASE,
    VRAM_CCS_ARENA_BASE,
};

pub const B70_CLUSTER_ID: u16 = 0xB700;

pub const MSG_B70_PING_REQ: u8 = 0x01;
pub const MSG_B70_PING_RESP: u8 = 0x02;
pub const MSG_ECO_STEP_REQ: u8 = 0x03;
pub const MSG_ECO_STEP_RESP: u8 = 0x04;
pub const MSG_AI_FLOW_REQ: u8 = 0x05;
pub const MSG_AI_FLOW_RESP: u8 = 0x06;

pub const REALM_ANY: u32 = 0;
pub const REALM_DEV: u32 = 1;
pub const REALM_PROD: u32 = 2;

/// Fixed Proxmox NIC MACs on `vmbr3120` for strict dev/prod isolation on the shared L2 VLAN.
pub const MAC_B70_DEV: [u8; 6] = [0xBC, 0x24, 0x11, 0x91, 0x45, 0x79];
pub const MAC_B70_PROD: [u8; 6] = [0xBC, 0x24, 0x11, 0x2D, 0x36, 0xA4];

/// `B70Telemetry.hw_exec_flags` bit flags reported in `MSG_B70_PING_RESP` bytes `28..32`.
pub const HW_FLAG_CTB_OK: u32 = 1 << 0;
pub const HW_FLAG_GPU_STORE_OK: u32 = 1 << 1;
pub const HW_FLAG_BLT_COPY_OK: u32 = 1 << 2;
pub const HW_FLAG_CCS_VECADD_OK: u32 = 1 << 3;
pub const HW_FLAG_CCS_ECO_OK: u32 = 1 << 4;
pub const HW_FLAG_CCS_AI_OK: u32 = 1 << 5;
pub const HW_FLAG_CCS_XMX_OK: u32 = 1 << 6;
pub const HW_FLAG_RING_WRAP_OK: u32 = 1 << 7;

/// Kernel ISA slots inside `CcsRuntime`.
pub const SLOT_ECO_STEP: usize = 0;
pub const SLOT_AI_FLOW: usize = 1;
pub const SLOT_XMX_GEMM: usize = 2;

/// Sub-allocations inside `CcsRuntime`'s reusable 512 KiB BAR2 VRAM RPC arena.
pub const ARENA_ECO_IN_OFF: u64 = 0x0000_0000;
pub const ARENA_ECO_OUT_OFF: u64 = 0x0001_0000;
pub const ARENA_AI_IN_OFF: u64 = 0x0002_0000;
pub const ARENA_AI_OUT_OFF: u64 = 0x0003_0000;

pub const MAX_ECO_TILES: usize = 64;
pub const MAX_AI_AGENTS: usize = 64;

pub const ECO_TILE_IN_BYTES: usize = 28;
pub const ECO_TILE_OUT_BYTES: usize = 16;
pub const AI_AGENT_IN_BYTES: usize = 16;
pub const AI_AGENT_OUT_BYTES: usize = 16;

/// BAR2 VRAM scratch offsets (above 2 MiB to stay clear of offset 0 and top-of-VRAM stolen regions).
pub const VRAM_SELFTEST_OFF: u64 = 0x0020_0000;
pub const VRAM_ECO_ARENA_OFF: u64 = 0x0021_0000;
pub const VRAM_AI_ARENA_OFF: u64 = 0x0022_0000;

const Q16_ONE: i64 = 65_536;
/// Filippov spatial refuge threshold `m = 0.25` in Q16.16.
const REFUGE_Q16: i64 = 16_384;
/// Dispersal survival factor `eta = 0.90` in Q16.16.
const ETA_Q16: i64 = 58_982;
/// Dispersal coupling rate (`0.08` per macro step).
const DISP_RATE_Q16: i64 = 5_243;

pub fn realm_tag_from_mac(mac: [u8; 6]) -> u32 {
    if mac == MAC_B70_DEV {
        REALM_DEV
    } else if mac == MAC_B70_PROD {
        REALM_PROD
    } else {
        REALM_ANY
    }
}

pub fn realm_matches(my_tag: u32, req_tag: u32) -> bool {
    req_tag == REALM_ANY || my_tag == REALM_ANY || req_tag == my_tag
}

#[derive(Clone, Copy)]
pub struct B70Telemetry {
    pub realm_tag: u32,
    pub device_id: u16,
    pub guc_ready: bool,
    pub vram_ok: bool,
    pub guc_status: u32,
    pub hwconfig_bytes: u32,
    pub hw_exec_flags: u32,
    pub vram_mib: u32,
    pub bar2_addr: u64,
    pub bar2_size: u64,
    pub jobs_served: u64,
    pub eco_tiles_in_vram: u32,
    pub last_job_us: u32,
    pub last_gpu_us: u32,
    pub vram_checksum: u64,
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct EcoTileWork {
    pub tx: i16,
    pub tz: i16,
    pub forage: u32,
    pub prey: u32,
    pub pred: u32,
    pub h_forage: u32,
    pub h_prey: u32,
    pub h_pred: u32,
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct AiAgentWork {
    pub entity_id: u32,
    pub faction: u8,
    pub role: u8,
    pub flags: u16,
    pub x_mm: i32,
    pub z_mm: i32,
}

#[inline]
fn read_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn read_i16(b: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn read_i32(b: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn read_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

#[inline]
fn write_u16(dst: &mut [u8], off: usize, v: u16) {
    dst[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_u32(dst: &mut [u8], off: usize, v: u32) {
    dst[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_u64(dst: &mut [u8], off: usize, v: u64) {
    dst[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn clamp_q16(v: i64) -> u32 {
    if v <= 0 {
        0
    } else if v >= Q16_ONE {
        Q16_ONE as u32
    } else {
        v as u32
    }
}

#[inline]
fn qmul(a: i64, b: i64) -> i64 {
    (a * b) >> 16
}

#[inline]
fn fnv1a_u32(words: &[u32]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for chunk in words.chunks(2) {
        let lo = chunk[0] as u64;
        let hi = chunk.get(1).copied().unwrap_or(0) as u64;
        let w = lo | (hi << 32);
        hash ^= w;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Encode `MSG_B70_PING_RESP` (64 bytes).
pub fn encode_ping_resp(
    dst: &mut [u8],
    req_id: u64,
    tel: &B70Telemetry,
    uptime_ms: u64,
) -> Option<usize> {
    if dst.len() < 64 {
        return None;
    }
    write_u64(dst, 0, req_id);
    write_u32(dst, 8, tel.realm_tag);
    write_u16(dst, 12, tel.device_id);
    dst[14] = u8::from(tel.guc_ready);
    dst[15] = u8::from(tel.vram_ok);
    write_u32(dst, 16, tel.guc_status);
    write_u32(dst, 20, tel.hwconfig_bytes);
    write_u32(dst, 24, tel.vram_mib);
    write_u32(dst, 28, tel.hw_exec_flags);
    write_u64(dst, 32, tel.jobs_served);
    write_u32(dst, 40, tel.eco_tiles_in_vram);
    write_u32(dst, 44, tel.last_job_us);
    write_u64(dst, 48, uptime_ms);
    write_u64(dst, 56, tel.vram_checksum);
    Some(64)
}

/// Mirror a slice of POD structs into B70 BAR2 GDDR6 VRAM, fence, read back, and compute FNV-1a checksum.
unsafe fn vram_stage_and_hash<T: Copy>(
    bar2_addr: u64,
    bar2_size: u64,
    offset: u64,
    items: &[T],
) -> u64 {
    let byte_len = core::mem::size_of_val(items) as u64;
    if bar2_addr == 0 || offset.saturating_add(byte_len) > bar2_size || items.is_empty() {
        return 0;
    }
    let ptr = (bar2_addr + offset) as *mut T;
    for (i, item) in items.iter().enumerate() {
        unsafe { core::ptr::write_volatile(ptr.add(i), *item) };
    }
    core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    let qwords = (byte_len / 8) as usize;
    let qptr = (bar2_addr + offset) as *const u64;
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for i in 0..qwords {
        let w = unsafe { core::ptr::read_volatile(qptr.add(i)) };
        hash ^= w;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Exact CPU reference implementation of `eco_step`, emitting 4 `u32` words per tile
/// (`[tx|tz<<16, forage, prey, pred]`) matching `kernels/eco_step.cl` bit-for-bit.
pub fn eco_step_cpu_ref(tiles: &[EcoTileWork], out_words: &mut [u32]) {
    let count = tiles.len().min(MAX_ECO_TILES);
    let mut next_f = [0i64; MAX_ECO_TILES];
    let mut next_p = [0i64; MAX_ECO_TILES];
    let mut next_r = [0i64; MAX_ECO_TILES];

    // Pass 1: Local Q16.16 logistic regrowth + Lotka-Volterra predation + Filippov refuge harvest.
    for i in 0..count {
        let f = tiles[i].forage as i64;
        let p = tiles[i].prey as i64;
        let r = tiles[i].pred as i64;

        let df_grow = qmul(3_932, qmul(f, Q16_ONE - f));
        let graze = qmul(2_621, qmul(f, p));
        let dp_grow = qmul(2_621, qmul(p, f.saturating_sub(p / 2).max(0)));
        let hunt = qmul(3_277, qmul(p, r));
        let dr_grow = qmul(1_966, qmul(r, p)) - qmul(1_311, r);

        let hf = (tiles[i].h_forage as i64).min((f - REFUGE_Q16).max(0));
        let hp = (tiles[i].h_prey as i64).min((p - REFUGE_Q16).max(0));
        let hr = (tiles[i].h_pred as i64).min((r - REFUGE_Q16).max(0));

        next_f[i] = (f + df_grow - graze - hf).clamp(REFUGE_Q16 / 2, Q16_ONE);
        next_p[i] = (p + dp_grow - hunt - hp).clamp(REFUGE_Q16 / 2, Q16_ONE);
        next_r[i] = (r + dr_grow - hr).clamp(REFUGE_Q16 / 4, Q16_ONE);
    }

    // Pass 2: 4-neighbor spatial dispersal with survival factor eta = 0.90.
    for i in 0..count {
        let mut df_in = 0i64;
        let mut dp_in = 0i64;
        let mut dr_in = 0i64;
        let mut neighbors = 0i64;
        for j in 0..count {
            if i == j {
                continue;
            }
            let manhattan =
                (tiles[i].tx as i32 - tiles[j].tx as i32).abs()
                    + (tiles[i].tz as i32 - tiles[j].tz as i32).abs();
            if manhattan == 1 {
                neighbors += 1;
                df_in += qmul(ETA_Q16, next_f[j]) - next_f[i];
                dp_in += qmul(ETA_Q16, next_p[j]) - next_p[i];
                dr_in += qmul(ETA_Q16, next_r[j]) - next_r[i];
            }
        }
        let (out_f, out_p, out_r) = if neighbors > 0 {
            (
                clamp_q16(next_f[i] + qmul(DISP_RATE_Q16, df_in / neighbors)),
                clamp_q16(next_p[i] + qmul(DISP_RATE_Q16, dp_in / neighbors)),
                clamp_q16(next_r[i] + qmul(DISP_RATE_Q16, dr_in / neighbors)),
            )
        } else {
            (
                clamp_q16(next_f[i]),
                clamp_q16(next_p[i]),
                clamp_q16(next_r[i]),
            )
        };
        let xy = (tiles[i].tx as u16 as u32) | ((tiles[i].tz as u16 as u32) << 16);
        out_words[i * 4] = xy;
        out_words[i * 4 + 1] = out_f;
        out_words[i * 4 + 2] = out_p;
        out_words[i * 4 + 3] = out_r;
    }
}

/// Dispatch `kernels/eco_step.cl` on real Intel Xe2 `CCS0` silicon via BAR2 GDDR6 VRAM.
pub fn eco_step_gpu(
    ccs: &mut CcsRuntime,
    tiles: &[EcoTileWork],
    out_words: &mut [u32],
    now_us: impl Fn() -> u64,
) -> Result<DispatchMetrics, CcsError> {
    let count = tiles.len().min(MAX_ECO_TILES);
    let mut in_words = [0u32; MAX_ECO_TILES * 7];
    for (i, t) in tiles.iter().take(count).enumerate() {
        let base = i * 7;
        in_words[base] = (t.tx as u16 as u32) | ((t.tz as u16 as u32) << 16);
        in_words[base + 1] = t.forage;
        in_words[base + 2] = t.prey;
        in_words[base + 3] = t.pred;
        in_words[base + 4] = t.h_forage;
        in_words[base + 5] = t.h_prey;
        in_words[base + 6] = t.h_pred;
    }

    let in_vram = VRAM_CCS_ARENA_BASE + ARENA_ECO_IN_OFF;
    let out_vram = VRAM_CCS_ARENA_BASE + ARENA_ECO_OUT_OFF;
    let in_va = GPU_VA_CCS_RT_ARENA_BASE + ARENA_ECO_IN_OFF;
    let out_va = GPU_VA_CCS_RT_ARENA_BASE + ARENA_ECO_OUT_OFF;

    ccs.write_vram_u32(in_vram, &in_words[..count * 7])?;
    let inline_data: [u32; 8] = [
        in_va as u32,
        (in_va >> 32) as u32,
        out_va as u32,
        (out_va >> 32) as u32,
        count as u32,
        0,
        0,
        0,
    ];
    let metrics = ccs.dispatch(
        SLOT_ECO_STEP,
        &DispatchParams {
            num_groups: [1, 1, 1],
            inline_data,
            indirect_data: &[],
            max_polls: 2_000_000,
        },
        now_us,
    )?;
    ccs.read_vram_u32(out_vram, &mut out_words[..count * 4])?;
    Ok(metrics)
}

/// Exact CPU reference implementation of `ai_flow`, emitting 4 `u32` words per agent
/// matching `kernels/ai_flow.cl` bit-for-bit.
pub fn ai_flow_cpu_ref(agents: &[AiAgentWork], out_words: &mut [u32]) {
    let count = agents.len().min(MAX_AI_AGENTS);
    for i in 0..count {
        let mut rx: i64 = 0;
        let mut rz: i64 = 0;
        let mut best_enemy_idx: i16 = -1;
        let mut best_enemy_d2: i64 = i64::MAX;
        let mut allies: u8 = 0;
        let mut enemies: u8 = 0;

        for j in 0..count {
            if i == j {
                continue;
            }
            let dx = (agents[i].x_mm as i64) - (agents[j].x_mm as i64);
            let dz = (agents[i].z_mm as i64) - (agents[j].z_mm as i64);
            let d2 = dx * dx + dz * dz;

            if d2 > 0 && d2 < 5_760_000 {
                let d_mm = isqrt_i64(d2).max(1);
                let push = (2_400 - d_mm) * 512 / 2_400;
                rx += dx * push / d_mm;
                rz += dz * push / d_mm;
            }
            if agents[i].faction == agents[j].faction {
                if d2 <= 324_000_000 {
                    allies = allies.saturating_add(1);
                }
            } else {
                if d2 <= 324_000_000 {
                    enemies = enemies.saturating_add(1);
                }
                if d2 < best_enemy_d2 {
                    best_enemy_d2 = d2;
                    best_enemy_idx = j as i16;
                }
            }
        }

        let dist_dm = if best_enemy_idx >= 0 {
            (isqrt_i64(best_enemy_d2) / 100).min(u16::MAX as i64) as u16
        } else {
            u16::MAX
        };
        let mut pflags = 0u16;
        if enemies >= 2 && enemies > allies {
            pflags |= 1;
        }
        if dist_dm <= 35 {
            pflags |= 2;
        }
        let rx_i16 = rx.clamp(i16::MIN as i64, i16::MAX as i64) as i16;
        let rz_i16 = rz.clamp(i16::MIN as i64, i16::MAX as i64) as i16;

        out_words[i * 4] = agents[i].entity_id;
        out_words[i * 4 + 1] = (rx_i16 as u16 as u32) | ((rz_i16 as u16 as u32) << 16);
        out_words[i * 4 + 2] = (best_enemy_idx as u16 as u32) | ((dist_dm as u32) << 16);
        out_words[i * 4 + 3] =
            (allies as u32) | ((enemies as u32) << 8) | ((pflags as u32) << 16);
    }
}

/// Dispatch `kernels/ai_flow.cl` on real Intel Xe2 `CCS0` silicon via BAR2 GDDR6 VRAM.
pub fn ai_flow_gpu(
    ccs: &mut CcsRuntime,
    agents: &[AiAgentWork],
    out_words: &mut [u32],
    now_us: impl Fn() -> u64,
) -> Result<DispatchMetrics, CcsError> {
    let count = agents.len().min(MAX_AI_AGENTS);
    let mut in_words = [0u32; MAX_AI_AGENTS * 4];
    for (i, a) in agents.iter().take(count).enumerate() {
        let base = i * 4;
        in_words[base] = a.entity_id;
        in_words[base + 1] =
            (a.faction as u32) | ((a.role as u32) << 8) | ((a.flags as u32) << 16);
        in_words[base + 2] = a.x_mm as u32;
        in_words[base + 3] = a.z_mm as u32;
    }

    let in_vram = VRAM_CCS_ARENA_BASE + ARENA_AI_IN_OFF;
    let out_vram = VRAM_CCS_ARENA_BASE + ARENA_AI_OUT_OFF;
    let in_va = GPU_VA_CCS_RT_ARENA_BASE + ARENA_AI_IN_OFF;
    let out_va = GPU_VA_CCS_RT_ARENA_BASE + ARENA_AI_OUT_OFF;

    ccs.write_vram_u32(in_vram, &in_words[..count * 4])?;
    // `ai_flow.cl` stages all <=64 agents into 1,024 B SLM inside a single 32-lane workgroup.
    let inline_data: [u32; 8] = [
        in_va as u32,
        (in_va >> 32) as u32,
        out_va as u32,
        (out_va >> 32) as u32,
        count as u32,
        0,
        0,
        0,
    ];
    let metrics = ccs.dispatch(
        SLOT_AI_FLOW,
        &DispatchParams {
            num_groups: [1, 1, 1],
            inline_data,
            indirect_data: &[],
            max_polls: 2_000_000,
        },
        now_us,
    )?;
    ccs.read_vram_u32(out_vram, &mut out_words[..count * 4])?;
    Ok(metrics)
}

/// Parse `MSG_ECO_STEP_REQ`, dispatch Q16.16 Filippov-refuge spatial ecology on Xe2 `CCS0` GPU
/// (falling back to CPU reference only if `eco_step.bin` is not staged), and encode `MSG_ECO_STEP_RESP`.
pub fn handle_eco_step(
    payload: &[u8],
    tel: &mut B70Telemetry,
    mut ccs: Option<&mut CcsRuntime>,
    out: &mut [u8],
    now_us: impl Fn() -> u64,
) -> Option<usize> {
    if payload.len() < 20 {
        return None;
    }
    let req_id = read_u64(payload, 0);
    let req_realm = read_u32(payload, 8);
    if !realm_matches(tel.realm_tag, req_realm) {
        return None;
    }
    let tick = read_u32(payload, 12);
    let count = (read_u16(payload, 16) as usize).min(MAX_ECO_TILES);
    if payload.len() < 20 + count * ECO_TILE_IN_BYTES {
        return None;
    }
    let resp_len = 28 + count * ECO_TILE_OUT_BYTES;
    if out.len() < resp_len {
        return None;
    }

    let mut tiles = [EcoTileWork::default(); MAX_ECO_TILES];
    for (i, t) in tiles.iter_mut().take(count).enumerate() {
        let off = 20 + i * ECO_TILE_IN_BYTES;
        t.tx = read_i16(payload, off);
        t.tz = read_i16(payload, off + 2);
        t.forage = read_u32(payload, off + 4);
        t.prey = read_u32(payload, off + 8);
        t.pred = read_u32(payload, off + 12);
        t.h_forage = read_u32(payload, off + 16);
        t.h_prey = read_u32(payload, off + 20);
        t.h_pred = read_u32(payload, off + 24);
    }

    let t0 = now_us();
    let mut out_words = [0u32; MAX_ECO_TILES * 4];
    let mut used_gpu = false;
    let mut gpu_us = 0u32;

    if count > 0 {
        if let Some(rt) = ccs.as_deref_mut() {
            if rt.has_kernel(SLOT_ECO_STEP) {
                if let Ok(m) = eco_step_gpu(rt, &tiles[..count], &mut out_words[..count * 4], &now_us)
                {
                    used_gpu = true;
                    gpu_us = m.gpu_us;
                }
            }
        }
    }

    let vram_hash = if used_gpu {
        tel.last_gpu_us = gpu_us;
        tel.hw_exec_flags |= HW_FLAG_CCS_ECO_OK;
        fnv1a_u32(&out_words[..count * 4])
    } else {
        eco_step_cpu_ref(&tiles[..count], &mut out_words[..count * 4]);
        if tel.vram_ok {
            unsafe {
                vram_stage_and_hash(
                    tel.bar2_addr,
                    tel.bar2_size,
                    VRAM_ECO_ARENA_OFF,
                    &out_words[..count * 4],
                )
            }
        } else {
            0
        }
    };

    let compute_us = if used_gpu {
        gpu_us
    } else {
        now_us().saturating_sub(t0) as u32
    };
    tel.jobs_served = tel.jobs_served.saturating_add(1);
    tel.eco_tiles_in_vram = count as u32;
    tel.last_job_us = compute_us;
    if vram_hash != 0 {
        tel.vram_checksum = vram_hash;
    }

    // Response header: req_id(8) + tick(4) + tile_count(2) + flags(2) + compute_us(4) + vram_hash(8) = 28 bytes
    let resp_flags = u16::from(tel.vram_ok) | (u16::from(used_gpu) << 1);
    write_u64(out, 0, req_id);
    write_u32(out, 8, tick);
    write_u16(out, 12, count as u16);
    write_u16(out, 14, resp_flags);
    write_u32(out, 16, compute_us);
    write_u64(out, 20, vram_hash);
    for i in 0..count {
        let off = 28 + i * ECO_TILE_OUT_BYTES;
        write_u32(out, off, out_words[i * 4]);
        write_u32(out, off + 4, out_words[i * 4 + 1]);
        write_u32(out, off + 8, out_words[i * 4 + 2]);
        write_u32(out, off + 12, out_words[i * 4 + 3]);
    }
    Some(resp_len)
}

/// Parse `MSG_AI_FLOW_REQ`, dispatch O(N^2) crowd repulsion + tactical density on Xe2 `CCS0` GPU
/// (falling back to CPU reference only if `ai_flow.bin` is not staged), and encode `MSG_AI_FLOW_RESP`.
pub fn handle_ai_flow(
    payload: &[u8],
    tel: &mut B70Telemetry,
    mut ccs: Option<&mut CcsRuntime>,
    out: &mut [u8],
    now_us: impl Fn() -> u64,
) -> Option<usize> {
    if payload.len() < 20 {
        return None;
    }
    let req_id = read_u64(payload, 0);
    let req_realm = read_u32(payload, 8);
    if !realm_matches(tel.realm_tag, req_realm) {
        return None;
    }
    let tick = read_u32(payload, 12);
    let count = (read_u16(payload, 16) as usize).min(MAX_AI_AGENTS);
    if payload.len() < 20 + count * AI_AGENT_IN_BYTES {
        return None;
    }
    let resp_len = 28 + count * AI_AGENT_OUT_BYTES;
    if out.len() < resp_len {
        return None;
    }

    let mut agents = [AiAgentWork::default(); MAX_AI_AGENTS];
    for (i, a) in agents.iter_mut().take(count).enumerate() {
        let off = 20 + i * AI_AGENT_IN_BYTES;
        a.entity_id = read_u32(payload, off);
        a.faction = payload[off + 4];
        a.role = payload[off + 5];
        a.flags = read_u16(payload, off + 6);
        a.x_mm = read_i32(payload, off + 8);
        a.z_mm = read_i32(payload, off + 12);
    }

    let t0 = now_us();
    let mut out_words = [0u32; MAX_AI_AGENTS * 4];
    let mut used_gpu = false;
    let mut gpu_us = 0u32;

    if count > 0 {
        if let Some(rt) = ccs.as_deref_mut() {
            if rt.has_kernel(SLOT_AI_FLOW) {
                if let Ok(m) = ai_flow_gpu(rt, &agents[..count], &mut out_words[..count * 4], &now_us)
                {
                    used_gpu = true;
                    gpu_us = m.gpu_us;
                }
            }
        }
    }

    let vram_hash = if used_gpu {
        tel.last_gpu_us = gpu_us;
        tel.hw_exec_flags |= HW_FLAG_CCS_AI_OK;
        fnv1a_u32(&out_words[..count * 4])
    } else {
        ai_flow_cpu_ref(&agents[..count], &mut out_words[..count * 4]);
        if tel.vram_ok {
            unsafe {
                vram_stage_and_hash(
                    tel.bar2_addr,
                    tel.bar2_size,
                    VRAM_AI_ARENA_OFF,
                    &out_words[..count * 4],
                )
            }
        } else {
            0
        }
    };

    let compute_us = if used_gpu {
        gpu_us
    } else {
        now_us().saturating_sub(t0) as u32
    };
    tel.jobs_served = tel.jobs_served.saturating_add(1);
    tel.last_job_us = compute_us;
    if vram_hash != 0 {
        tel.vram_checksum = vram_hash;
    }

    let resp_flags = u16::from(tel.vram_ok) | (u16::from(used_gpu) << 1);
    write_u64(out, 0, req_id);
    write_u32(out, 8, tick);
    write_u16(out, 12, count as u16);
    write_u16(out, 14, resp_flags);
    write_u32(out, 16, compute_us);
    write_u64(out, 20, vram_hash);
    for i in 0..count {
        let off = 28 + i * AI_AGENT_OUT_BYTES;
        write_u32(out, off, out_words[i * 4]);
        write_u32(out, off + 4, out_words[i * 4 + 1]);
        write_u32(out, off + 8, out_words[i * 4 + 2]);
        write_u32(out, off + 12, out_words[i * 4 + 3]);
    }
    Some(resp_len)
}

#[inline]
fn isqrt_i64(n: i64) -> i64 {
    if n <= 0 {
        return 0;
    }
    let mut x = n as u64;
    let mut y = (x + 1) >> 1;
    while y < x {
        x = y;
        y = (x + (n as u64) / x) >> 1;
    }
    x as i64
}

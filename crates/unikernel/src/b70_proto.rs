//! Raw Layer-2 (`0x88B5`, MTU 9000) protocol & Xe2 CCS0 GPU / VRAM-backed compute kernels for the
//! Intel Arc Pro B70 (`chaOS-sn-mc-battlemage`) Spatial Ecology & AI Coprocessor.

use chaos::bmg::ccs::{CcsError, CcsRuntime, DispatchMetrics, DispatchParams, GPU_VA_CCS_RT_ARENA_BASE};

pub const B70_CLUSTER_ID: u16 = 0xB700;

pub const MSG_B70_PING_REQ: u8 = 0x01;
pub const MSG_B70_PING_RESP: u8 = 0x02;
pub const MSG_ECO_STEP_REQ: u8 = 0x03;
pub const MSG_ECO_STEP_RESP: u8 = 0x04;
pub const MSG_AI_FLOW_REQ: u8 = 0x05;
pub const MSG_AI_FLOW_RESP: u8 = 0x06;
pub const MSG_ECO_STEP_V2_REQ: u8 = 0x07;
pub const MSG_ECO_STEP_V2_RESP: u8 = 0x08;
pub const MSG_AI_FLOW_V2_REQ: u8 = 0x09;
pub const MSG_AI_FLOW_V2_RESP: u8 = 0x0A;
pub const MSG_VOXEL_LOS_REQ: u8 = 0x0B;
pub const MSG_VOXEL_LOS_RESP: u8 = 0x0C;
pub const MSG_AI_COMBAT_REQ: u8 = 0x0D;
pub const MSG_AI_COMBAT_RESP: u8 = 0x0E;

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
pub const HW_FLAG_LLM_DECODE_OK: u32 = 1 << 8;
/// Protocol v2 multi-frame jumbo batching (up to 1,024 eco tiles / 2,048 AI agents).
pub const HW_FLAG_BATCH_V2_OK: u32 = 1 << 9;
/// Batched 3D voxel line-of-sight DDA offload (`MSG_VOXEL_LOS_REQ` / `RESP`, up to 2,048 rays).
pub const HW_FLAG_VOXEL_LOS_OK: u32 = 1 << 10;
/// Boot-verified v2 multi-workgroup GPU kernels (>64 tiles / >64 agents) active on Xe2 `CCS0`.
pub const HW_FLAG_CCS_V2_GPU_OK: u32 = 1 << 11;
/// Batched `QuantizedCombatNet` INT8 MLP (`24->32->24->8`) active (`MSG_AI_COMBAT_REQ` / `RESP`).
pub const HW_FLAG_COMBAT_NET_OK: u32 = 1 << 12;

/// Kernel ISA slots inside `CcsRuntime`.
pub const SLOT_ECO_STEP: usize = 0;
pub const SLOT_AI_FLOW: usize = 1;
pub const SLOT_XMX_GEMM: usize = 2;
pub const SLOT_RMSNORM_ROPE: usize = 3;
pub const SLOT_W8A16_GEMV: usize = 4;
pub const SLOT_FLASH_ATTN: usize = 5;
pub const SLOT_VOXEL_LOS: usize = 6;
pub const SLOT_COMBAT_NET: usize = 7;
pub const SLOT_W8A16_GATE_UP: usize = 8;
pub const SLOT_W4A16_GEMV: usize = 9;
pub const SLOT_FLASH_ATTN_SPLITK_PART: usize = 10;
pub const SLOT_FLASH_ATTN_SPLITK_REDUCE: usize = 11;

/// Sub-allocations inside `CcsRuntime`'s reusable 256 KiB BAR2 VRAM RPC arena (`0x00000..0x40000`).
pub const ARENA_ECO_IN_OFF: u64 = 0x0000_0000;
pub const ARENA_ECO_OUT_OFF: u64 = 0x0001_0000;
pub const ARENA_AI_IN_OFF: u64 = 0x0002_0000;
pub const ARENA_AI_OUT_OFF: u64 = 0x0003_0000;
/// Voxel LOS shares the sequential 256 KiB RPC arena (`rays: 32 KiB`, `occ: 16 KiB`, `out: 16 KiB`).
pub const ARENA_LOS_RAYS_OFF: u64 = 0x0000_0000;
pub const ARENA_LOS_OCC_OFF: u64 = 0x0001_0000;
pub const ARENA_LOS_OUT_OFF: u64 = 0x0002_0000;
/// CombatNet shares the sequential 256 KiB RPC arena (`weights: 4 KiB`, `in: 64 KiB`, `out: 32 KiB`).
pub const ARENA_COMBAT_WEIGHTS_OFF: u64 = 0x0000_0000;
pub const ARENA_COMBAT_IN_OFF: u64 = 0x0001_0000;
pub const ARENA_COMBAT_OUT_OFF: u64 = 0x0002_0000;

pub const MAX_ECO_TILES: usize = 64;
pub const MAX_AI_AGENTS: usize = 64;
pub const MAX_ECO_TILES_V2: usize = 1_024;
pub const MAX_AI_AGENTS_V2: usize = 2_048;
pub const MAX_VOXEL_LOS_RAYS: usize = 2_048;
pub const MAX_COMBAT_AGENTS: usize = 2_048;
pub const COMBAT_WEIGHT_WORDS: usize = 465;
pub const V2_OUT_CHUNK_MAX: usize = 512;
pub const VOXEL_LOS_OCC_WORDS: usize = 4_096;

pub const ECO_TILE_IN_BYTES: usize = 28;
pub const ECO_TILE_OUT_BYTES: usize = 16;
pub const AI_AGENT_IN_BYTES: usize = 16;
pub const AI_AGENT_OUT_BYTES: usize = 16;
pub const VOXEL_LOS_RAY_IN_BYTES: usize = 16;
pub const VOXEL_LOS_OUT_BYTES: usize = 8;
pub const COMBAT_AGENT_IN_BYTES: usize = 32;
pub const COMBAT_AGENT_OUT_BYTES: usize = 16;

// Compile-time vector-stride & alignment invariants (guards against packed read/write width mismatches).
const _: () = {
    assert!(COMBAT_AGENT_IN_BYTES % 16 == 0);
    assert!(COMBAT_AGENT_OUT_BYTES % 16 == 0);
    assert!(VOXEL_LOS_RAY_IN_BYTES % 16 == 0);
    assert!(VOXEL_LOS_OUT_BYTES % 8 == 0);
    assert!(VOXEL_LOS_OCC_WORDS % 4 == 0);
    assert!(ARENA_LOS_RAYS_OFF % 64 == 0);
    assert!(ARENA_LOS_OCC_OFF % 64 == 0);
    assert!(ARENA_LOS_OUT_OFF % 64 == 0);
    assert!(ARENA_COMBAT_WEIGHTS_OFF % 64 == 0);
    assert!(ARENA_COMBAT_IN_OFF % 64 == 0);
    assert!(ARENA_COMBAT_OUT_OFF % 64 == 0);
    assert!(COMBAT_WEIGHT_WORDS == 465);
};

/// Chunk request flags (`flags` field at bytes `22..24` in v2 requests).
pub const V2_FLAG_FINAL_CHUNK: u16 = 1 << 0;
/// Voxel LOS sub-chunk kind (`flags` bit 1 = occupancy bitset chunk, else ray chunk).
pub const V2_FLAG_LOS_OCC_CHUNK: u16 = 1 << 1;
/// CombatNet weights upload chunk (`465 u32s = 1,860 B`, cached in BSS across ticks).
pub const V2_FLAG_COMBAT_WEIGHTS_CHUNK: u16 = 1 << 2;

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

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct VoxelLosRay {
    pub ray_id: u32,
    pub sx: u8,
    pub sy: u8,
    pub sz: u8,
    pub max_steps: u8,
    pub ex: u8,
    pub ey: u8,
    pub ez: u8,
    pub flags: u8,
    pub reserved: u32,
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

    let in_va = GPU_VA_CCS_RT_ARENA_BASE + ARENA_ECO_IN_OFF;
    let out_va = GPU_VA_CCS_RT_ARENA_BASE + ARENA_ECO_OUT_OFF;

    ccs.write_arena_u32(ARENA_ECO_IN_OFF, &in_words[..count * 7])?;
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
    ccs.read_arena_u32(ARENA_ECO_OUT_OFF, &mut out_words[..count * 4])?;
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

    let in_va = GPU_VA_CCS_RT_ARENA_BASE + ARENA_AI_IN_OFF;
    let out_va = GPU_VA_CCS_RT_ARENA_BASE + ARENA_AI_OUT_OFF;

    ccs.write_arena_u32(ARENA_AI_IN_OFF, &in_words[..count * 4])?;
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
    let groups = count.div_ceil(16).max(1) as u32;
    let metrics = ccs.dispatch(
        SLOT_AI_FLOW,
        &DispatchParams {
            num_groups: [groups, 1, 1],
            inline_data,
            indirect_data: &[],
            max_polls: 2_000_000,
        },
        now_us,
    )?;
    ccs.read_arena_u32(ARENA_AI_OUT_OFF, &mut out_words[..count * 4])?;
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

// ============================================================================
// Protocol v2: Multi-frame jumbo batching (1,024 eco tiles, 2,048 AI agents,
// 2,048 3D voxel LOS rays) backed by static BSS staging (zero UEFI stack bloat).
// ============================================================================

/// Static BSS staging state for multi-frame v2 `0x88B5` batches.
pub struct B70BatchState {
    pub eco_req_id: u64,
    pub eco_total: usize,
    pub eco_received: usize,
    pub eco_tiles: [EcoTileWork; MAX_ECO_TILES_V2],
    pub eco_in_words: [u32; MAX_ECO_TILES_V2 * 7],
    pub eco_out_words: [u32; MAX_ECO_TILES_V2 * 4],
    pub eco_next_f: [i64; MAX_ECO_TILES_V2],
    pub eco_next_p: [i64; MAX_ECO_TILES_V2],
    pub eco_next_r: [i64; MAX_ECO_TILES_V2],

    pub ai_req_id: u64,
    pub ai_total: usize,
    pub ai_received: usize,
    pub ai_agents: [AiAgentWork; MAX_AI_AGENTS_V2],
    pub ai_in_words: [u32; MAX_AI_AGENTS_V2 * 4],
    pub ai_out_words: [u32; MAX_AI_AGENTS_V2 * 4],

    pub los_req_id: u64,
    pub los_total: usize,
    pub los_received: usize,
    pub los_occ_words: [u32; VOXEL_LOS_OCC_WORDS],
    pub los_rays: [VoxelLosRay; MAX_VOXEL_LOS_RAYS],
    pub los_in_words: [u32; MAX_VOXEL_LOS_RAYS * 4],
    pub los_out_words: [u32; MAX_VOXEL_LOS_RAYS * 2],

    pub combat_req_id: u64,
    pub combat_total: usize,
    pub combat_received: usize,
    pub combat_weights_loaded: bool,
    pub combat_weights: [u32; COMBAT_WEIGHT_WORDS],
    pub combat_in_words: [u32; MAX_COMBAT_AGENTS * 8],
    pub combat_out_words: [u32; MAX_COMBAT_AGENTS * 4],

    pub tx_buf: [u8; 8_448],
}

impl B70BatchState {
    pub const fn new() -> Self {
        const ZERO_ECO: EcoTileWork = EcoTileWork {
            tx: 0,
            tz: 0,
            forage: 0,
            prey: 0,
            pred: 0,
            h_forage: 0,
            h_prey: 0,
            h_pred: 0,
        };
        const ZERO_AI: AiAgentWork = AiAgentWork {
            entity_id: 0,
            faction: 0,
            role: 0,
            flags: 0,
            x_mm: 0,
            z_mm: 0,
        };
        const ZERO_RAY: VoxelLosRay = VoxelLosRay {
            ray_id: 0,
            sx: 0,
            sy: 0,
            sz: 0,
            max_steps: 0,
            ex: 0,
            ey: 0,
            ez: 0,
            flags: 0,
            reserved: 0,
        };
        Self {
            eco_req_id: 0,
            eco_total: 0,
            eco_received: 0,
            eco_tiles: [ZERO_ECO; MAX_ECO_TILES_V2],
            eco_in_words: [0; MAX_ECO_TILES_V2 * 7],
            eco_out_words: [0; MAX_ECO_TILES_V2 * 4],
            eco_next_f: [0; MAX_ECO_TILES_V2],
            eco_next_p: [0; MAX_ECO_TILES_V2],
            eco_next_r: [0; MAX_ECO_TILES_V2],
            ai_req_id: 0,
            ai_total: 0,
            ai_received: 0,
            ai_agents: [ZERO_AI; MAX_AI_AGENTS_V2],
            ai_in_words: [0; MAX_AI_AGENTS_V2 * 4],
            ai_out_words: [0; MAX_AI_AGENTS_V2 * 4],
            los_req_id: 0,
            los_total: 0,
            los_received: 0,
            los_occ_words: [0; VOXEL_LOS_OCC_WORDS],
            los_rays: [ZERO_RAY; MAX_VOXEL_LOS_RAYS],
            los_in_words: [0; MAX_VOXEL_LOS_RAYS * 4],
            los_out_words: [0; MAX_VOXEL_LOS_RAYS * 2],
            combat_req_id: 0,
            combat_total: 0,
            combat_received: 0,
            combat_weights_loaded: false,
            combat_weights: [0; COMBAT_WEIGHT_WORDS],
            combat_in_words: [0; MAX_COMBAT_AGENTS * 8],
            combat_out_words: [0; MAX_COMBAT_AGENTS * 4],
            tx_buf: [0; 8_448],
        }
    }
}

/// Exact CPU reference implementation of `eco_step` for up to `MAX_ECO_TILES_V2` tiles,
/// using caller-provided scratch slices to avoid UEFI stack allocations.
pub fn eco_step_cpu_ref_v2(
    tiles: &[EcoTileWork],
    next_f: &mut [i64],
    next_p: &mut [i64],
    next_r: &mut [i64],
    out_words: &mut [u32],
) {
    let count = tiles
        .len()
        .min(MAX_ECO_TILES_V2)
        .min(next_f.len())
        .min(next_p.len())
        .min(next_r.len());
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

    for i in 0..count {
        let mut df_in = 0i64;
        let mut dp_in = 0i64;
        let mut dr_in = 0i64;
        let mut neighbors = 0i64;
        for j in 0..count {
            if i == j {
                continue;
            }
            let manhattan = (tiles[i].tx as i32 - tiles[j].tx as i32).abs()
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

/// Dispatch v2 `kernels/eco_step.cl` (up to `MAX_ECO_TILES_V2 = 1,024`) on Xe2 `CCS0`.
pub fn eco_step_gpu_v2(
    ccs: &mut CcsRuntime,
    tiles: &[EcoTileWork],
    in_words: &mut [u32],
    out_words: &mut [u32],
    now_us: impl Fn() -> u64,
) -> Result<DispatchMetrics, CcsError> {
    let count = tiles.len().min(MAX_ECO_TILES_V2);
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

    let in_va = GPU_VA_CCS_RT_ARENA_BASE + ARENA_ECO_IN_OFF;
    let out_va = GPU_VA_CCS_RT_ARENA_BASE + ARENA_ECO_OUT_OFF;
    ccs.write_arena_u32(ARENA_ECO_IN_OFF, &in_words[..count * 7])?;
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
            max_polls: 4_000_000,
        },
        now_us,
    )?;
    ccs.read_arena_u32(ARENA_ECO_OUT_OFF, &mut out_words[..count * 4])?;
    Ok(metrics)
}

/// Exact CPU reference implementation of `ai_flow` for up to `MAX_AI_AGENTS_V2` agents.
pub fn ai_flow_cpu_ref_v2(agents: &[AiAgentWork], out_words: &mut [u32]) {
    let count = agents.len().min(MAX_AI_AGENTS_V2);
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

/// Dispatch v2 multi-workgroup `kernels/ai_flow.cl` (up to `MAX_AI_AGENTS_V2 = 2,048`) on Xe2 `CCS0`.
pub fn ai_flow_gpu_v2(
    ccs: &mut CcsRuntime,
    agents: &[AiAgentWork],
    in_words: &mut [u32],
    out_words: &mut [u32],
    now_us: impl Fn() -> u64,
) -> Result<DispatchMetrics, CcsError> {
    let count = agents.len().min(MAX_AI_AGENTS_V2);
    for (i, a) in agents.iter().take(count).enumerate() {
        let base = i * 4;
        in_words[base] = a.entity_id;
        in_words[base + 1] =
            (a.faction as u32) | ((a.role as u32) << 8) | ((a.flags as u32) << 16);
        in_words[base + 2] = a.x_mm as u32;
        in_words[base + 3] = a.z_mm as u32;
    }

    let in_va = GPU_VA_CCS_RT_ARENA_BASE + ARENA_AI_IN_OFF;
    let out_va = GPU_VA_CCS_RT_ARENA_BASE + ARENA_AI_OUT_OFF;
    ccs.write_arena_u32(ARENA_AI_IN_OFF, &in_words[..count * 4])?;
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
    let groups = count.div_ceil(16).max(1) as u32;
    let metrics = ccs.dispatch(
        SLOT_AI_FLOW,
        &DispatchParams {
            num_groups: [groups, 1, 1],
            inline_data,
            indirect_data: &[],
            max_polls: 4_000_000,
        },
        now_us,
    )?;
    ccs.read_arena_u32(ARENA_AI_OUT_OFF, &mut out_words[..count * 4])?;
    Ok(metrics)
}

/// Exact CPU reference for 3D integer Bresenham voxel LOS matching `kernels/voxel_los.cl`.
pub fn voxel_los_cpu_ref(rays: &[VoxelLosRay], occ_bits: &[u32; VOXEL_LOS_OCC_WORDS], out_words: &mut [u32]) {
    #[inline]
    fn is_solid(occ_bits: &[u32; VOXEL_LOS_OCC_WORDS], x: i32, y: i32, z: i32) -> bool {
        if !(0..64).contains(&x) || !(0..32).contains(&y) || !(0..64).contains(&z) {
            return false;
        }
        let idx = ((y as usize) * 64 + (z as usize)) * 64 + (x as usize);
        ((occ_bits[idx >> 5] >> (idx & 31)) & 1) != 0
    }

    let count = rays.len().min(MAX_VOXEL_LOS_RAYS);
    for (i, r) in rays.iter().take(count).enumerate() {
        let (x0, y0, z0) = (r.sx as i32, r.sy as i32, r.sz as i32);
        let (x1, y1, z1) = (r.ex as i32, r.ey as i32, r.ez as i32);
        let max_steps = if r.max_steps == 0 { 128u32 } else { r.max_steps as u32 };

        let dx = (x1 - x0).abs();
        let dy = (y1 - y0).abs();
        let dz = (z1 - z0).abs();
        let sx = if x1 >= x0 { 1 } else { -1 };
        let sy = if y1 >= y0 { 1 } else { -1 };
        let sz = if z1 >= z0 { 1 } else { -1 };

        let (mut x, mut y, mut z) = (x0, y0, z0);
        let mut blocked = 0u32;
        let mut steps = 0u32;

        if dx >= dy && dx >= dz {
            let mut p1e = 2 * dy - dx;
            let mut p2e = 2 * dz - dx;
            while x != x1 && steps < max_steps {
                x += sx;
                if p1e >= 0 {
                    y += sy;
                    p1e -= 2 * dx;
                }
                if p2e >= 0 {
                    z += sz;
                    p2e -= 2 * dx;
                }
                p1e += 2 * dy;
                p2e += 2 * dz;
                steps += 1;
                if x == x1 && y == y1 && z == z1 {
                    break;
                }
                if is_solid(occ_bits, x, y, z) {
                    blocked = 1;
                    break;
                }
            }
        } else if dy >= dx && dy >= dz {
            let mut p1e = 2 * dx - dy;
            let mut p2e = 2 * dz - dy;
            while y != y1 && steps < max_steps {
                y += sy;
                if p1e >= 0 {
                    x += sx;
                    p1e -= 2 * dy;
                }
                if p2e >= 0 {
                    z += sz;
                    p2e -= 2 * dy;
                }
                p1e += 2 * dx;
                p2e += 2 * dz;
                steps += 1;
                if x == x1 && y == y1 && z == z1 {
                    break;
                }
                if is_solid(occ_bits, x, y, z) {
                    blocked = 1;
                    break;
                }
            }
        } else {
            let mut p1e = 2 * dy - dz;
            let mut p2e = 2 * dx - dz;
            while z != z1 && steps < max_steps {
                z += sz;
                if p1e >= 0 {
                    y += sy;
                    p1e -= 2 * dz;
                }
                if p2e >= 0 {
                    x += sx;
                    p2e -= 2 * dz;
                }
                p1e += 2 * dy;
                p2e += 2 * dx;
                steps += 1;
                if x == x1 && y == y1 && z == z1 {
                    break;
                }
                if is_solid(occ_bits, x, y, z) {
                    blocked = 1;
                    break;
                }
            }
        }

        out_words[i * 2] = r.ray_id;
        out_words[i * 2 + 1] = (blocked & 1)
            | ((steps & 0xFF) << 8)
            | (((x as u32) & 0xFF) << 16)
            | (((y as u32) & 0xFF) << 24);
    }
}

/// Dispatch `kernels/voxel_los.cl` on Xe2 `CCS0` (up to `MAX_VOXEL_LOS_RAYS = 2,048`).
pub fn voxel_los_gpu(
    ccs: &mut CcsRuntime,
    rays: &[VoxelLosRay],
    occ_bits: &[u32; VOXEL_LOS_OCC_WORDS],
    in_words: &mut [u32],
    out_words: &mut [u32],
    now_us: impl Fn() -> u64,
) -> Result<DispatchMetrics, CcsError> {
    let count = rays.len().min(MAX_VOXEL_LOS_RAYS);
    for (i, r) in rays.iter().take(count).enumerate() {
        let base = i * 4;
        in_words[base] = r.ray_id;
        in_words[base + 1] = (r.sx as u32)
            | ((r.sy as u32) << 8)
            | ((r.sz as u32) << 16)
            | ((r.max_steps as u32) << 24);
        in_words[base + 2] = (r.ex as u32)
            | ((r.ey as u32) << 8)
            | ((r.ez as u32) << 16)
            | ((r.flags as u32) << 24);
        in_words[base + 3] = r.reserved;
    }

    let rays_va = GPU_VA_CCS_RT_ARENA_BASE + ARENA_LOS_RAYS_OFF;
    let occ_va = GPU_VA_CCS_RT_ARENA_BASE + ARENA_LOS_OCC_OFF;
    let out_va = GPU_VA_CCS_RT_ARENA_BASE + ARENA_LOS_OUT_OFF;
    ccs.write_arena_u32(ARENA_LOS_RAYS_OFF, &in_words[..count * 4])?;
    ccs.write_arena_u32(ARENA_LOS_OCC_OFF, occ_bits)?;
    let inline_data: [u32; 8] = [
        rays_va as u32,
        (rays_va >> 32) as u32,
        occ_va as u32,
        (occ_va >> 32) as u32,
        out_va as u32,
        (out_va >> 32) as u32,
        count as u32,
        0,
    ];
    let groups = count.div_ceil(16).max(1) as u32;
    let metrics = ccs.dispatch(
        SLOT_VOXEL_LOS,
        &DispatchParams {
            num_groups: [groups, 1, 1],
            inline_data,
            indirect_data: &[],
            max_polls: 4_000_000,
        },
        now_us,
    )?;
    ccs.read_arena_u32(ARENA_LOS_OUT_OFF, &mut out_words[..count * 2])?;
    Ok(metrics)
}

/// Handle one chunk of `MSG_ECO_STEP_V2_REQ` (`0x07`). On final complete chunk, executes
/// up to 1,024 tiles on Xe2 `CCS0` (if v2 GPU kernel verified) or CPU ref and streams
/// `MSG_ECO_STEP_V2_RESP` (`0x08`) frames via `emit_frame`.
pub fn handle_eco_step_v2(
    payload: &[u8],
    tel: &mut B70Telemetry,
    mut ccs: Option<&mut CcsRuntime>,
    state: &mut B70BatchState,
    now_us: impl Fn() -> u64,
    mut emit_frame: impl FnMut(&[u8]),
) {
    if payload.len() < 24 {
        return;
    }
    let req_id = read_u64(payload, 0);
    let req_realm = read_u32(payload, 8);
    if !realm_matches(tel.realm_tag, req_realm) {
        return;
    }
    let tick = read_u32(payload, 12);
    let total_count = (read_u16(payload, 16) as usize).min(MAX_ECO_TILES_V2);
    let chunk_offset = read_u16(payload, 18) as usize;
    let chunk_count = read_u16(payload, 20) as usize;
    let flags = read_u16(payload, 22);
    if total_count == 0
        || chunk_offset.saturating_add(chunk_count) > total_count
        || payload.len() < 24 + chunk_count * ECO_TILE_IN_BYTES
    {
        return;
    }
    if state.eco_req_id != req_id {
        state.eco_req_id = req_id;
        state.eco_total = total_count;
        state.eco_received = 0;
    }
    for i in 0..chunk_count {
        let off = 24 + i * ECO_TILE_IN_BYTES;
        let dst = &mut state.eco_tiles[chunk_offset + i];
        dst.tx = read_i16(payload, off);
        dst.tz = read_i16(payload, off + 2);
        dst.forage = read_u32(payload, off + 4);
        dst.prey = read_u32(payload, off + 8);
        dst.pred = read_u32(payload, off + 12);
        dst.h_forage = read_u32(payload, off + 16);
        dst.h_prey = read_u32(payload, off + 20);
        dst.h_pred = read_u32(payload, off + 24);
    }
    state.eco_received = state.eco_received.saturating_add(chunk_count);
    if (flags & V2_FLAG_FINAL_CHUNK) == 0 || state.eco_received < total_count {
        return;
    }

    let t0 = now_us();
    let mut used_gpu = false;
    let mut gpu_us = 0u32;
    let can_gpu = total_count <= MAX_ECO_TILES || (tel.hw_exec_flags & HW_FLAG_CCS_V2_GPU_OK) != 0;
    if can_gpu {
        if let Some(rt) = ccs.as_deref_mut() {
            if rt.has_kernel(SLOT_ECO_STEP) {
                if let Ok(m) = eco_step_gpu_v2(
                    rt,
                    &state.eco_tiles[..total_count],
                    &mut state.eco_in_words,
                    &mut state.eco_out_words,
                    &now_us,
                ) {
                    used_gpu = true;
                    gpu_us = m.gpu_us;
                }
            }
        }
    }

    if !used_gpu {
        eco_step_cpu_ref_v2(
            &state.eco_tiles[..total_count],
            &mut state.eco_next_f,
            &mut state.eco_next_p,
            &mut state.eco_next_r,
            &mut state.eco_out_words,
        );
    }
    let vram_hash = fnv1a_u32(&state.eco_out_words[..total_count * 4]);
    let compute_us = if used_gpu {
        tel.last_gpu_us = gpu_us;
        tel.hw_exec_flags |= HW_FLAG_CCS_ECO_OK;
        gpu_us
    } else {
        now_us().saturating_sub(t0) as u32
    };
    tel.jobs_served = tel.jobs_served.saturating_add(1);
    tel.eco_tiles_in_vram = total_count as u32;
    tel.last_job_us = compute_us;
    if vram_hash != 0 {
        tel.vram_checksum = vram_hash;
    }

    // Stream reply chunks (`<= 512` tiles × 16 B = 8,192 B + 32 B header = 8,224 B < MTU 9000).
    let mut sent = 0usize;
    while sent < total_count {
        let take = (total_count - sent).min(V2_OUT_CHUNK_MAX);
        let is_final = sent + take >= total_count;
        let resp_flags =
            u16::from(tel.vram_ok) | (u16::from(used_gpu) << 1) | (u16::from(is_final) << 2);
        let out = &mut state.tx_buf;
        write_u64(out, 0, req_id);
        write_u32(out, 8, tick);
        write_u16(out, 12, total_count as u16);
        write_u16(out, 14, sent as u16);
        write_u16(out, 16, take as u16);
        write_u16(out, 18, resp_flags);
        write_u32(out, 20, compute_us);
        write_u64(out, 24, vram_hash);
        for i in 0..take {
            let idx = sent + i;
            let off = 32 + i * ECO_TILE_OUT_BYTES;
            write_u32(out, off, state.eco_out_words[idx * 4]);
            write_u32(out, off + 4, state.eco_out_words[idx * 4 + 1]);
            write_u32(out, off + 8, state.eco_out_words[idx * 4 + 2]);
            write_u32(out, off + 12, state.eco_out_words[idx * 4 + 3]);
        }
        emit_frame(&out[..32 + take * ECO_TILE_OUT_BYTES]);
        sent += take;
    }
}

/// Handle one chunk of `MSG_AI_FLOW_V2_REQ` (`0x09`). On final complete chunk, executes
/// up to 2,048 agents on Xe2 `CCS0` (if v2 GPU kernel verified) or CPU ref and streams
/// `MSG_AI_FLOW_V2_RESP` (`0x0A`) frames via `emit_frame`.
pub fn handle_ai_flow_v2(
    payload: &[u8],
    tel: &mut B70Telemetry,
    mut ccs: Option<&mut CcsRuntime>,
    state: &mut B70BatchState,
    now_us: impl Fn() -> u64,
    mut emit_frame: impl FnMut(&[u8]),
) {
    if payload.len() < 24 {
        return;
    }
    let req_id = read_u64(payload, 0);
    let req_realm = read_u32(payload, 8);
    if !realm_matches(tel.realm_tag, req_realm) {
        return;
    }
    let tick = read_u32(payload, 12);
    let total_count = (read_u16(payload, 16) as usize).min(MAX_AI_AGENTS_V2);
    let chunk_offset = read_u16(payload, 18) as usize;
    let chunk_count = read_u16(payload, 20) as usize;
    let flags = read_u16(payload, 22);
    if total_count == 0
        || chunk_offset.saturating_add(chunk_count) > total_count
        || payload.len() < 24 + chunk_count * AI_AGENT_IN_BYTES
    {
        return;
    }
    if state.ai_req_id != req_id {
        state.ai_req_id = req_id;
        state.ai_total = total_count;
        state.ai_received = 0;
    }
    for i in 0..chunk_count {
        let off = 24 + i * AI_AGENT_IN_BYTES;
        let dst = &mut state.ai_agents[chunk_offset + i];
        dst.entity_id = read_u32(payload, off);
        dst.faction = payload[off + 4];
        dst.role = payload[off + 5];
        dst.flags = read_u16(payload, off + 6);
        dst.x_mm = read_i32(payload, off + 8);
        dst.z_mm = read_i32(payload, off + 12);
    }
    state.ai_received = state.ai_received.saturating_add(chunk_count);
    if (flags & V2_FLAG_FINAL_CHUNK) == 0 || state.ai_received < total_count {
        return;
    }

    let t0 = now_us();
    let mut used_gpu = false;
    let mut gpu_us = 0u32;
    let can_gpu = total_count <= MAX_AI_AGENTS || (tel.hw_exec_flags & HW_FLAG_CCS_V2_GPU_OK) != 0;
    if can_gpu {
        if let Some(rt) = ccs.as_deref_mut() {
            if rt.has_kernel(SLOT_AI_FLOW) {
                if let Ok(m) = ai_flow_gpu_v2(
                    rt,
                    &state.ai_agents[..total_count],
                    &mut state.ai_in_words,
                    &mut state.ai_out_words,
                    &now_us,
                ) {
                    used_gpu = true;
                    gpu_us = m.gpu_us;
                }
            }
        }
    }

    if !used_gpu {
        ai_flow_cpu_ref_v2(&state.ai_agents[..total_count], &mut state.ai_out_words);
    }
    let vram_hash = fnv1a_u32(&state.ai_out_words[..total_count * 4]);
    let compute_us = if used_gpu {
        tel.last_gpu_us = gpu_us;
        tel.hw_exec_flags |= HW_FLAG_CCS_AI_OK;
        gpu_us
    } else {
        now_us().saturating_sub(t0) as u32
    };
    tel.jobs_served = tel.jobs_served.saturating_add(1);
    tel.last_job_us = compute_us;
    if vram_hash != 0 {
        tel.vram_checksum = vram_hash;
    }

    let mut sent = 0usize;
    while sent < total_count {
        let take = (total_count - sent).min(V2_OUT_CHUNK_MAX);
        let is_final = sent + take >= total_count;
        let resp_flags =
            u16::from(tel.vram_ok) | (u16::from(used_gpu) << 1) | (u16::from(is_final) << 2);
        let out = &mut state.tx_buf;
        write_u64(out, 0, req_id);
        write_u32(out, 8, tick);
        write_u16(out, 12, total_count as u16);
        write_u16(out, 14, sent as u16);
        write_u16(out, 16, take as u16);
        write_u16(out, 18, resp_flags);
        write_u32(out, 20, compute_us);
        write_u64(out, 24, vram_hash);
        for i in 0..take {
            let idx = sent + i;
            let off = 32 + i * AI_AGENT_OUT_BYTES;
            write_u32(out, off, state.ai_out_words[idx * 4]);
            write_u32(out, off + 4, state.ai_out_words[idx * 4 + 1]);
            write_u32(out, off + 8, state.ai_out_words[idx * 4 + 2]);
            write_u32(out, off + 12, state.ai_out_words[idx * 4 + 3]);
        }
        emit_frame(&out[..32 + take * AI_AGENT_OUT_BYTES]);
        sent += take;
    }
}

/// Handle one chunk of `MSG_VOXEL_LOS_REQ` (`0x0B`): either an occupancy bitset chunk
/// (`V2_FLAG_LOS_OCC_CHUNK`, `u32` word offset + word count) or a ray chunk (`16 B` rays).
/// On `V2_FLAG_FINAL_CHUNK` with all rays received, executes on Xe2 `CCS0` or CPU ref and
/// streams `MSG_VOXEL_LOS_RESP` (`0x0C`) frames via `emit_frame`.
pub fn handle_voxel_los(
    payload: &[u8],
    tel: &mut B70Telemetry,
    mut ccs: Option<&mut CcsRuntime>,
    state: &mut B70BatchState,
    now_us: impl Fn() -> u64,
    mut emit_frame: impl FnMut(&[u8]),
) {
    if payload.len() < 24 {
        return;
    }
    let req_id = read_u64(payload, 0);
    let req_realm = read_u32(payload, 8);
    if !realm_matches(tel.realm_tag, req_realm) {
        return;
    }
    let tick = read_u32(payload, 12);
    let total_rays = (read_u16(payload, 16) as usize).min(MAX_VOXEL_LOS_RAYS);
    let chunk_offset = read_u16(payload, 18) as usize;
    let chunk_count = read_u16(payload, 20) as usize;
    let flags = read_u16(payload, 22);

    if (flags & V2_FLAG_LOS_OCC_CHUNK) != 0 {
        if chunk_offset.saturating_add(chunk_count) > VOXEL_LOS_OCC_WORDS
            || payload.len() < 24 + chunk_count * 4
        {
            return;
        }
        for i in 0..chunk_count {
            state.los_occ_words[chunk_offset + i] = read_u32(payload, 24 + i * 4);
        }
        return;
    }

    if total_rays == 0
        || chunk_offset.saturating_add(chunk_count) > total_rays
        || payload.len() < 24 + chunk_count * VOXEL_LOS_RAY_IN_BYTES
    {
        return;
    }
    if state.los_req_id != req_id {
        state.los_req_id = req_id;
        state.los_total = total_rays;
        state.los_received = 0;
    }
    for i in 0..chunk_count {
        let off = 24 + i * VOXEL_LOS_RAY_IN_BYTES;
        let dst = &mut state.los_rays[chunk_offset + i];
        dst.ray_id = read_u32(payload, off);
        dst.sx = payload[off + 4];
        dst.sy = payload[off + 5];
        dst.sz = payload[off + 6];
        dst.max_steps = payload[off + 7];
        dst.ex = payload[off + 8];
        dst.ey = payload[off + 9];
        dst.ez = payload[off + 10];
        dst.flags = payload[off + 11];
        dst.reserved = read_u32(payload, off + 12);
    }
    state.los_received = state.los_received.saturating_add(chunk_count);
    if (flags & V2_FLAG_FINAL_CHUNK) == 0 || state.los_received < total_rays {
        return;
    }

    let t0 = now_us();
    let mut used_gpu = false;
    let mut gpu_us = 0u32;
    if let Some(rt) = ccs.as_deref_mut() {
        if rt.has_kernel(SLOT_VOXEL_LOS) {
            if let Ok(m) = voxel_los_gpu(
                rt,
                &state.los_rays[..total_rays],
                &state.los_occ_words,
                &mut state.los_in_words,
                &mut state.los_out_words,
                &now_us,
            ) {
                used_gpu = true;
                gpu_us = m.gpu_us;
            }
        }
    }
    if !used_gpu {
        voxel_los_cpu_ref(
            &state.los_rays[..total_rays],
            &state.los_occ_words,
            &mut state.los_out_words,
        );
    }
    let vram_hash = fnv1a_u32(&state.los_out_words[..total_rays * 2]);
    let compute_us = if used_gpu {
        tel.last_gpu_us = gpu_us;
        gpu_us
    } else {
        now_us().saturating_sub(t0) as u32
    };
    tel.jobs_served = tel.jobs_served.saturating_add(1);
    tel.last_job_us = compute_us;
    if vram_hash != 0 {
        tel.vram_checksum = vram_hash;
    }

    // Stream reply chunks (up to 1,024 × 8 B = 8,192 B + 32 B header = 8,224 B < MTU 9000).
    let mut sent = 0usize;
    while sent < total_rays {
        let take = (total_rays - sent).min(1_024);
        let is_final = sent + take >= total_rays;
        let resp_flags =
            u16::from(tel.vram_ok) | (u16::from(used_gpu) << 1) | (u16::from(is_final) << 2);
        let out = &mut state.tx_buf;
        write_u64(out, 0, req_id);
        write_u32(out, 8, tick);
        write_u16(out, 12, total_rays as u16);
        write_u16(out, 14, sent as u16);
        write_u16(out, 16, take as u16);
        write_u16(out, 18, resp_flags);
        write_u32(out, 20, compute_us);
        write_u64(out, 24, vram_hash);
        for i in 0..take {
            let idx = sent + i;
            let off = 32 + i * VOXEL_LOS_OUT_BYTES;
            write_u32(out, off, state.los_out_words[idx * 2]);
            write_u32(out, off + 4, state.los_out_words[idx * 2 + 1]);
        }
        emit_frame(&out[..32 + take * VOXEL_LOS_OUT_BYTES]);
        sent += take;
    }
}

/// Bit-exact CPU reference for `QuantizedCombatNet` (`24 -> 32 -> 24 -> 8`) matching
/// `kernels/combat_net.cl` and `nfa_sim_core::ai::combat_policy::QuantizedCombatNet` bit-for-bit.
pub fn combat_net_cpu_ref(
    weights: &[u32; COMBAT_WEIGHT_WORDS],
    in_words: &[u32],
    count: usize,
    out_words: &mut [u32],
) {
    #[inline]
    fn w_byte(w: &[u32; COMBAT_WEIGHT_WORDS], byte_off: usize) -> i32 {
        (((w[byte_off >> 2] >> ((byte_off & 3) * 8)) & 0xFF) as u8 as i8) as i32
    }
    #[inline]
    fn w_i16(w: &[u32; COMBAT_WEIGHT_WORDS], byte_off: usize) -> i32 {
        (((w[byte_off >> 2] >> ((byte_off & 3) * 8)) & 0xFFFF) as u16 as i16) as i32
    }

    let shifts = weights[464];
    let s1 = (shifts & 0xFF).min(20);
    let s2 = ((shifts >> 8) & 0xFF).min(20);
    let s3 = ((shifts >> 16) & 0xFF).min(20);
    let n = count.min(MAX_COMBAT_AGENTS);

    for idx in 0..n {
        let ib = idx * 8;
        let entity_id = in_words[ib];
        let mut legal_mask = in_words[ib + 1] & 0xFF;
        if legal_mask == 0 {
            legal_mask = 1;
        }
        let mut obs = [0i32; 24];
        for k in 0..6 {
            let word = in_words[ib + 2 + k];
            obs[k * 4] = (word & 0xFF) as u8 as i8 as i32;
            obs[k * 4 + 1] = ((word >> 8) & 0xFF) as u8 as i8 as i32;
            obs[k * 4 + 2] = ((word >> 16) & 0xFF) as u8 as i8 as i32;
            obs[k * 4 + 3] = ((word >> 24) & 0xFF) as u8 as i8 as i32;
        }

        let mut h1 = [0i32; 32];
        for o in 0..32 {
            let mut acc = w_i16(weights, 768 + o * 2) << s1;
            let row = o * 24;
            for i in 0..24 {
                acc += w_byte(weights, row + i) * obs[i];
            }
            h1[o] = (acc >> s1).clamp(0, 127);
        }

        let mut h2 = [0i32; 24];
        for o2 in 0..24 {
            let mut acc = w_i16(weights, 1600 + o2 * 2) << s2;
            let row = 832 + o2 * 32;
            for i in 0..32 {
                acc += w_byte(weights, row + i) * h1[i];
            }
            h2[o2] = (acc >> s2).clamp(0, 127);
        }

        let mut best_a = 0u32;
        let mut best_v = i32::MIN;
        let mut second_a = 0u32;
        let mut second_v = i32::MIN;
        let mut lhash = 0x811c_9dc5u32;

        for o3 in 0..8usize {
            let mut acc = w_i16(weights, 1840 + o3 * 2) << s3;
            let row = 1648 + o3 * 24;
            for i in 0..24 {
                acc += w_byte(weights, row + i) * h2[i];
            }
            let logit = acc >> s3;
            lhash ^= logit as u32;
            lhash = lhash.wrapping_mul(0x0100_0193);

            if (legal_mask & (1u32 << o3)) != 0 {
                if logit > best_v {
                    second_v = best_v;
                    second_a = best_a;
                    best_v = logit;
                    best_a = o3 as u32;
                } else if logit > second_v {
                    second_v = logit;
                    second_a = o3 as u32;
                }
            }
        }

        let ob = idx * 4;
        out_words[ob] = entity_id;
        out_words[ob + 1] = (best_a & 0xFF) | ((legal_mask & 0xFF) << 8) | ((second_a & 0xFF) << 16);
        out_words[ob + 2] = best_v as u32;
        out_words[ob + 3] = lhash;
    }
}

/// Dispatch `kernels/combat_net.cl` on Xe2 `CCS0` (up to `MAX_COMBAT_AGENTS = 2,048` NPCs).
pub fn combat_net_gpu(
    ccs: &mut CcsRuntime,
    weights: &[u32; COMBAT_WEIGHT_WORDS],
    in_words: &[u32],
    count: usize,
    out_words: &mut [u32],
    now_us: impl Fn() -> u64,
) -> Result<DispatchMetrics, CcsError> {
    let n = count.min(MAX_COMBAT_AGENTS);
    let w_va = GPU_VA_CCS_RT_ARENA_BASE + ARENA_COMBAT_WEIGHTS_OFF;
    let in_va = GPU_VA_CCS_RT_ARENA_BASE + ARENA_COMBAT_IN_OFF;
    let out_va = GPU_VA_CCS_RT_ARENA_BASE + ARENA_COMBAT_OUT_OFF;
    ccs.write_arena_u32(ARENA_COMBAT_WEIGHTS_OFF, weights)?;
    ccs.write_arena_u32(ARENA_COMBAT_IN_OFF, &in_words[..n * 8])?;
    let inline_data: [u32; 8] = [
        w_va as u32,
        (w_va >> 32) as u32,
        in_va as u32,
        (in_va >> 32) as u32,
        out_va as u32,
        (out_va >> 32) as u32,
        n as u32,
        0,
    ];
    let groups = n.div_ceil(32).max(1) as u32;
    let metrics = ccs.dispatch(
        SLOT_COMBAT_NET,
        &DispatchParams {
            num_groups: [groups, 1, 1],
            inline_data,
            indirect_data: &[],
            max_polls: 4_000_000,
        },
        now_us,
    )?;
    ccs.read_arena_u32(ARENA_COMBAT_OUT_OFF, &mut out_words[..n * 4])?;
    Ok(metrics)
}

/// Handle one chunk of `MSG_AI_COMBAT_REQ` (`0x0D`): either a `465`-word weights upload
/// (`V2_FLAG_COMBAT_WEIGHTS_CHUNK`) or a `<= 256`-agent observation chunk.
pub fn handle_ai_combat(
    payload: &[u8],
    tel: &mut B70Telemetry,
    mut ccs: Option<&mut CcsRuntime>,
    state: &mut B70BatchState,
    now_us: impl Fn() -> u64,
    mut emit_frame: impl FnMut(&[u8]),
) {
    if payload.len() < 24 {
        return;
    }
    let req_id = read_u64(payload, 0);
    let req_realm = read_u32(payload, 8);
    if !realm_matches(tel.realm_tag, req_realm) {
        return;
    }
    let tick = read_u32(payload, 12);
    let total_agents = (read_u16(payload, 16) as usize).min(MAX_COMBAT_AGENTS);
    let chunk_offset = read_u16(payload, 18) as usize;
    let chunk_count = read_u16(payload, 20) as usize;
    let flags = read_u16(payload, 22);

    if (flags & V2_FLAG_COMBAT_WEIGHTS_CHUNK) != 0 {
        if chunk_offset.saturating_add(chunk_count) > COMBAT_WEIGHT_WORDS
            || payload.len() < 24 + chunk_count * 4
        {
            return;
        }
        for i in 0..chunk_count {
            state.combat_weights[chunk_offset + i] = read_u32(payload, 24 + i * 4);
        }
        if chunk_offset + chunk_count >= COMBAT_WEIGHT_WORDS {
            state.combat_weights_loaded = true;
        }
        return;
    }

    if !state.combat_weights_loaded
        || total_agents == 0
        || chunk_offset.saturating_add(chunk_count) > total_agents
        || payload.len() < 24 + chunk_count * COMBAT_AGENT_IN_BYTES
    {
        return;
    }
    if state.combat_req_id != req_id {
        state.combat_req_id = req_id;
        state.combat_total = total_agents;
        state.combat_received = 0;
    }
    for i in 0..chunk_count {
        let off = 24 + i * COMBAT_AGENT_IN_BYTES;
        let base = (chunk_offset + i) * 8;
        for w in 0..8 {
            state.combat_in_words[base + w] = read_u32(payload, off + w * 4);
        }
    }
    state.combat_received = state.combat_received.saturating_add(chunk_count);
    if (flags & V2_FLAG_FINAL_CHUNK) == 0 || state.combat_received < total_agents {
        return;
    }

    let t0 = now_us();
    let mut used_gpu = false;
    let mut gpu_us = 0u32;
    if let Some(rt) = ccs.as_deref_mut() {
        if rt.has_kernel(SLOT_COMBAT_NET) {
            if let Ok(m) = combat_net_gpu(
                rt,
                &state.combat_weights,
                &state.combat_in_words,
                total_agents,
                &mut state.combat_out_words,
                &now_us,
            ) {
                used_gpu = true;
                gpu_us = m.gpu_us;
            }
        }
    }
    if !used_gpu {
        combat_net_cpu_ref(
            &state.combat_weights,
            &state.combat_in_words,
            total_agents,
            &mut state.combat_out_words,
        );
    }
    let vram_hash = fnv1a_u32(&state.combat_out_words[..total_agents * 4]);
    let compute_us = if used_gpu {
        tel.last_gpu_us = gpu_us;
        gpu_us
    } else {
        now_us().saturating_sub(t0) as u32
    };
    tel.jobs_served = tel.jobs_served.saturating_add(1);
    tel.last_job_us = compute_us;
    if vram_hash != 0 {
        tel.vram_checksum = vram_hash;
    }

    let mut sent = 0usize;
    while sent < total_agents {
        let take = (total_agents - sent).min(V2_OUT_CHUNK_MAX);
        let is_final = sent + take >= total_agents;
        let resp_flags =
            u16::from(tel.vram_ok) | (u16::from(used_gpu) << 1) | (u16::from(is_final) << 2);
        let out = &mut state.tx_buf;
        write_u64(out, 0, req_id);
        write_u32(out, 8, tick);
        write_u16(out, 12, total_agents as u16);
        write_u16(out, 14, sent as u16);
        write_u16(out, 16, take as u16);
        write_u16(out, 18, resp_flags);
        write_u32(out, 20, compute_us);
        write_u64(out, 24, vram_hash);
        for i in 0..take {
            let idx = sent + i;
            let off = 32 + i * COMBAT_AGENT_OUT_BYTES;
            write_u32(out, off, state.combat_out_words[idx * 4]);
            write_u32(out, off + 4, state.combat_out_words[idx * 4 + 1]);
            write_u32(out, off + 8, state.combat_out_words[idx * 4 + 2]);
            write_u32(out, off + 12, state.combat_out_words[idx * 4 + 3]);
        }
        emit_frame(&out[..32 + take * COMBAT_AGENT_OUT_BYTES]);
        sent += take;
    }
}

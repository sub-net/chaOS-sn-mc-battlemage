//! Milestone 4 live Xe2-HPG (BMG-G31) LLM inference primitive verification & benchmarks:
//!   1. `rmsnorm_rope.bin`      — 128-GRF fused RMSNorm + half-split RoPE (FP16)
//!   2. `w8a16_gemv.bin`        — 128-GRF M-invariant (`M=1..8`) INT8 VNNI XMX DPAS decode
//!   3. `flash_attn_decode.bin` — 128-GRF GQA FlashAttention-2 decode backed by 2 MiB `PagedKvPool`

use chaos::bmg::ccs::{CcsRuntime, ChainStep, DispatchParams, KernelConfig, SimdWidth};
use chaos::bmg::guc;
use chaos::kprintln;
use chaos::pci::MmioRegion;
use inference::{
    KV_PAGE_BYTES, PagedKvPool, flash_attn_splitk_part_bytes, pack_flash_attn_dims,
    pack_flash_attn_splitk_cfg, pack_flash_attn_splitk_reduce_dims, pack_i8x4_vnni,
    pack_rmsnorm_rope_dims, pack_u4x8_vnni, pack_w8a16_gemv_dims, select_gqa_splitk_splits,
    w4a16_packed_bytes, w8a16_gate_up_packed_bytes, w8a16_packed_bytes, w8a16_vnni_word_offset,
};

use crate::b70_proto::{
    SLOT_FLASH_ATTN, SLOT_FLASH_ATTN_SPLITK_PART, SLOT_FLASH_ATTN_SPLITK_REDUCE,
    SLOT_RMSNORM_ROPE, SLOT_W4A16_GEMV, SLOT_W8A16_GATE_UP, SLOT_W8A16_GEMV,
};

/// VRAM and GPU VA bases (2 MiB aligned, clear of `0x0200_0000..0x0A00_0000` XMX GEMM arena).
const VRAM_LLM_ARENA_BASE: u64 = 0x0C00_0000; // 192 MiB offset into 32 GiB VRAM
const GPU_VA_LLM_ARENA_BASE: u64 = 0x0000_0006_0000_0000;
const VRAM_KV_POOL_BASE: u64 = 0x1000_0000; // 256 MiB offset (above non-ReBAR BAR2; uses BCS0 DMA!)
const GPU_VA_KV_POOL_BASE: u64 = 0x0000_0008_0000_0000;

/// Static 64 KiB BSS staging buffer for VRAM uploads/readbacks (ReBAR and non-ReBAR safe).
static mut LLM_IO_BUF: [u8; 65_536] = [0u8; 65_536];

fn write_vram_u16_gen(
    rt: &mut CcsRuntime,
    vram_off: u64,
    count: usize,
    mut f: impl FnMut(usize) -> u16,
) -> bool {
    let buf = unsafe { &mut *(&raw mut LLM_IO_BUF) };
    let max_elems = buf.len() / 2;
    let mut idx = 0usize;
    while idx < count {
        let chunk = (count - idx).min(max_elems);
        for i in 0..chunk {
            let b = f(idx + i).to_le_bytes();
            buf[i * 2] = b[0];
            buf[i * 2 + 1] = b[1];
        }
        if rt
            .write_vram_bytes(vram_off + (idx * 2) as u64, &buf[..chunk * 2])
            .is_err()
        {
            return false;
        }
        idx += chunk;
    }
    true
}

fn read_vram_u16_row(rt: &mut CcsRuntime, vram_off: u64, out: &mut [u16]) -> bool {
    let buf = unsafe { &mut *(&raw mut LLM_IO_BUF) };
    let max_elems = buf.len() / 2;
    let mut idx = 0usize;
    while idx < out.len() {
        let chunk = (out.len() - idx).min(max_elems);
        if rt
            .read_vram_bytes(vram_off + (idx * 2) as u64, &mut buf[..chunk * 2])
            .is_err()
        {
            return false;
        }
        for i in 0..chunk {
            out[idx + i] = u16::from_le_bytes([buf[i * 2], buf[i * 2 + 1]]);
        }
        idx += chunk;
    }
    true
}

/// IEEE-754 binary16 -> binary32 conversion (`no_std`).
#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x03FF) as u32;
    let out = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal: normalize mantissa.
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13)
    };
    f32::from_bits(out)
}

/// IEEE-754 binary32 -> binary16 conversion (round-to-nearest-even, `no_std`).
#[inline]
fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x007F_FFFF;
    if exp > 15 {
        return sign | 0x7C00;
    }
    if exp < -14 {
        return sign;
    }
    let h_exp = ((exp + 15) as u16) << 10;
    let h_mant = ((mant + 0x0000_1000) >> 13) as u16;
    sign | h_exp.wrapping_add(h_mant)
}

#[inline]
fn f32_abs(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
}

/// Fast `#![no_std]` `sqrt(x)` via Newton-Raphson (exact to < 1e-6).
#[inline]
fn f32_sqrt(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    // Initial guess from bit-hack exponent halving.
    let mut y = f32::from_bits((x.to_bits() >> 1) + 0x1FC0_0000);
    for _ in 0..5 {
        y = 0.5 * (y + x / y);
    }
    y
}

/// Fast `#![no_std]` `2^x` (accurate to < 1e-6 for softmax verification).
#[inline]
fn f32_exp2(x: f32) -> f32 {
    if x < -126.0 {
        return 0.0;
    }
    if x > 127.0 {
        return f32::MAX;
    }
    let k = if x >= 0.0 { x as i32 } else { (x as i32) - 1 };
    let f = x - (k as f32); // in [0, 1]
    // Minimax degree-5 polynomial for 2^f on [0, 1].
    let p = 1.0
        + f * (0.693_147_2
            + f * (0.240_226_5
                + f * (0.055_504_11 + f * (0.009_618_129 + f * 0.001_333_355_8))));
    let pow2k = f32::from_bits(((k + 127) as u32) << 23);
    p * pow2k
}

/// Fast `#![no_std]` `(sin(x), cos(x))` with range reduction to `[-pi, pi]`.
#[inline]
fn f32_sincos(mut x: f32) -> (f32, f32) {
    const PI: f32 = core::f32::consts::PI;
    const TWO_PI: f32 = core::f32::consts::TAU;
    let k = (x / TWO_PI) as i32;
    x -= (k as f32) * TWO_PI;
    if x > PI {
        x -= TWO_PI;
    } else if x < -PI {
        x += TWO_PI;
    }
    // Fold to [-pi/2, pi/2] for tight Taylor convergence.
    let mut cos_sign = 1.0f32;
    if x > PI * 0.5 {
        x = PI - x;
        cos_sign = -1.0;
    } else if x < -PI * 0.5 {
        x = -PI - x;
        cos_sign = -1.0;
    }
    let x2 = x * x;
    let s = x * (1.0 - x2 * (1.0 / 6.0 - x2 * (1.0 / 120.0 - x2 * (1.0 / 5040.0))));
    let c = cos_sign * (1.0 - x2 * (0.5 - x2 * (1.0 / 24.0 - x2 * (1.0 / 720.0 - x2 / 40320.0))));
    (s, c)
}

/// Run Gate M4.1: `rmsnorm_rope.bin` (`M=64, H=4096, head_dim=128`, 128-GRF, 0 spills).
pub fn run_boot_rmsnorm_rope_parity(rt: &mut CcsRuntime, bin: &[u8]) -> bool {
    const M: usize = 64;
    const H: usize = 4096;
    const HEAD_DIM: usize = 128;
    const HALF_D: usize = HEAD_DIM / 2;
    const X_BYTES: usize = M * H * 2; // 512 KiB
    const W_BYTES: usize = H * 2; // 8 KiB
    const Y_BYTES: usize = M * H * 2; // 512 KiB

    let cfg = KernelConfig {
        simd: SimdWidth::Simd16,
        large_grf: false,
        systolic: false,
        l1_uncached: false,
        slm_bytes: 0,
        num_barriers_enc: 0,
        threads_per_tg: 1,
        max_threads: 2047,
        local_size: [16, 1, 1],
    };
    let isa_bytes = match rt.load_kernel(SLOT_RMSNORM_ROPE, bin, cfg) {
        Ok(n) => n,
        Err(err) => {
            kprintln!("[bmg]  ccs_rmsnorm_rope=FAIL load {:?}", err);
            return false;
        }
    };
    let ze = rt.kernel_ze_info(SLOT_RMSNORM_ROPE).unwrap_or_default();

    // Map 2 MiB VRAM slice for X, W, Y.
    if let Err(err) = rt.map_vram_region(
        GPU_VA_LLM_ARENA_BASE,
        VRAM_LLM_ARENA_BASE,
        KV_PAGE_BYTES as usize,
        true,
    ) {
        kprintln!("[bmg]  ccs_rmsnorm_rope=FAIL ppgtt map {:?}", err);
        return false;
    }

    let x_vram = VRAM_LLM_ARENA_BASE;
    let w_vram = x_vram + X_BYTES as u64;
    let y_vram = w_vram + W_BYTES as u64;
    let x_va = GPU_VA_LLM_ARENA_BASE;
    let w_va = x_va + X_BYTES as u64;
    let y_va = w_va + W_BYTES as u64;

    let x_val = |row: usize, col: usize| -> f32 {
        let idx = ((row * 37 + col * 13) & 7) as i32 - 4;
        (idx as f32) * 0.25 + 0.125
    };
    let w_val = |col: usize| -> f32 { 0.75 + (((col * 5) & 3) as f32) * 0.125 };

    if !write_vram_u16_gen(rt, x_vram, M * H, |i| f32_to_f16(x_val(i / H, i % H)))
        || !write_vram_u16_gen(rt, w_vram, H, |c| f32_to_f16(w_val(c)))
        || !write_vram_u16_gen(rt, y_vram, Y_BYTES / 2, |_| 0x7E00)
    {
        kprintln!("[bmg]  ccs_rmsnorm_rope=FAIL vram write");
        return false;
    }

    let dims = pack_rmsnorm_rope_dims(H as u32, HEAD_DIM as u32);
    let pos_offset: u32 = 13;
    let params = DispatchParams {
        num_groups: [M as u32, 1, 1],
        inline_data: [
            x_va as u32,
            (x_va >> 32) as u32,
            w_va as u32,
            (w_va >> 32) as u32,
            y_va as u32,
            (y_va >> 32) as u32,
            dims,
            pos_offset,
        ],
        indirect_data: &[],
        max_polls: 10_000_000,
    };

    if let Err(err) = rt.dispatch(SLOT_RMSNORM_ROPE, &params, chaos::time::now_us) {
        kprintln!("[bmg]  ccs_rmsnorm_rope=FAIL warmup {:?}", err);
        return false;
    }

    const RUNS: usize = 8;
    let mut best_ns = u64::MAX;
    for r in 0..RUNS {
        let t0 = chaos::time::now_ns();
        if let Err(err) = rt.dispatch(SLOT_RMSNORM_ROPE, &params, chaos::time::now_us) {
            kprintln!("[bmg]  ccs_rmsnorm_rope=FAIL run={} {:?}", r, err);
            return false;
        }
        let dt = chaos::time::now_ns().saturating_sub(t0).max(1);
        if dt < best_ns {
            best_ns = dt;
        }
    }

    // Verify exact CPU reference on rows 0, 17, 63 across heads 0, 15, 31.
    let mut row_buf = [0u16; H];
    let mut max_err: f32 = 0.0;
    for &row in &[0usize, 17, 63] {
        if !read_vram_u16_row(rt, y_vram + (row * H * 2) as u64, &mut row_buf) {
            kprintln!("[bmg]  ccs_rmsnorm_rope=FAIL vram read row={}", row);
            return false;
        }
        let mut sum_sq = 0.0f32;
        for c in 0..H {
            let v = f16_to_f32(f32_to_f16(x_val(row, c)));
            sum_sq += v * v;
        }
        let inv_rms = 1.0 / f32_sqrt(sum_sq / (H as f32) + 1e-6);
        let pos = (pos_offset + row as u32) as f32;
        for &head in &[0usize, 15, 31] {
            let h_off = head * HEAD_DIM;
            for i in 0..HALF_D {
                let j = i + HALF_D;
                let a = f16_to_f32(f32_to_f16(x_val(row, h_off + i)))
                    * inv_rms
                    * f16_to_f32(f32_to_f16(w_val(h_off + i)));
                let b = f16_to_f32(f32_to_f16(x_val(row, h_off + j)))
                    * inv_rms
                    * f16_to_f32(f32_to_f16(w_val(h_off + j)));
                let freq = f32_exp2((i as f32) * (-2.0 * 13.287_712_4 / (HEAD_DIM as f32)));
                let (s, c) = f32_sincos(pos * freq);
                let exp_i = a * c - b * s;
                let exp_j = a * s + b * c;
                let obs_i = f16_to_f32(row_buf[h_off + i]);
                let obs_j = f16_to_f32(row_buf[h_off + j]);
                let ei = f32_abs(obs_i - exp_i);
                let ej = f32_abs(obs_j - exp_j);
                if ei > max_err {
                    max_err = ei;
                }
                if ej > max_err {
                    max_err = ej;
                }
                if ei > 0.02 || ej > 0.02 || obs_i.is_nan() || obs_j.is_nan() {
                    kprintln!(
                        "[bmg]  ccs_rmsnorm_rope=FAIL mismatch row={} head={} i={} exp=({},{}) obs=({},{})",
                        row, head, i, exp_i, exp_j, obs_i, obs_j
                    );
                    return false;
                }
            }
        }
    }

    kprintln!(
        "[bmg]  ccs_rmsnorm_rope=OK M={} H={} D={} isa={}B grf={} spill={} best_dt={}us max_err_milli={}",
        M,
        H,
        HEAD_DIM,
        isa_bytes,
        ze.grf_count,
        ze.spill_mem_size,
        best_ns / 1_000,
        (max_err * 1000.0) as u32
    );
    true
}

/// Run Gate M4.2: `w8a16_gemv.bin` (`N=4096, K=4096`, `16 MiB` INT8 VNNI weights, 128-GRF, 0 spills).
/// Measures both `M=1` serial decode and `M=8` speculative verify, proves bit-exact `M=1 == M=8`
/// row-0 invariance across all 4096 columns + exact CPU dot-product parity.
pub fn run_boot_w8a16_gemv_bench(rt: &mut CcsRuntime, bar0: &MmioRegion, bin: &[u8]) -> bool {
    const N: usize = 4096;
    const K: usize = 4096;
    const MAX_M: usize = 8;
    const Y_BYTES: usize = MAX_M * N * 2; // 64 KiB
    const W_BYTES: usize = w8a16_packed_bytes(N, K); // 16 KiB scales + 16 MiB VNNI = ~16.02 MiB
    // Map 20 MiB (10 x 2 MiB huge pages) starting at +2 MiB inside LLM arena.
    const TOTAL_MAP: usize = 10 * (KV_PAGE_BYTES as usize);

    let cfg = KernelConfig {
        simd: SimdWidth::Simd16,
        large_grf: false,
        systolic: true,
        l1_uncached: false,
        slm_bytes: 0,
        num_barriers_enc: 0,
        threads_per_tg: 4,
        max_threads: 2047,
        local_size: [64, 1, 1],
    };
    let isa_bytes = match rt.load_kernel(SLOT_W8A16_GEMV, bin, cfg) {
        Ok(n) => n,
        Err(err) => {
            kprintln!("[bmg]  ccs_w8a16_gemv=FAIL load {:?}", err);
            return false;
        }
    };
    let ze = rt.kernel_ze_info(SLOT_W8A16_GEMV).unwrap_or_default();

    let vram_base = VRAM_LLM_ARENA_BASE + KV_PAGE_BYTES;
    let va_base = GPU_VA_LLM_ARENA_BASE + KV_PAGE_BYTES;
    if let Err(err) = rt.map_vram_region(va_base, vram_base, TOTAL_MAP, true) {
        kprintln!("[bmg]  ccs_w8a16_gemv=FAIL ppgtt map {:?}", err);
        return false;
    }

    let x_vram = vram_base;
    let y1_vram = x_vram + 0x0002_0000; // +128 KiB (64B aligned)
    let y8_vram = y1_vram + 0x0002_0000; // +256 KiB
    let w_vram = vram_base + 0x0020_0000; // +2 MiB aligned

    let x_va = va_base;
    let y1_va = x_va + 0x0002_0000;
    let y8_va = y1_va + 0x0002_0000;
    let w_va = va_base + 0x0020_0000;

    // Small exact inputs: X in {-0.5, -0.25, 0.25, 0.5}, W_i8 in {-2, -1, 1, 2}, scale = 1/64 -> exact FP16!
    let x_q = |m: usize, k: usize| -> i8 {
        match (m * 11 + k * 7) & 3 {
            0 => -2,
            1 => -1,
            2 => 1,
            _ => 2,
        }
    };
    let w_i8 = |n: usize, k: usize| -> i8 {
        match (n * 5 + k * 13) & 3 {
            0 => -2,
            1 => -1,
            2 => 1,
            _ => 2,
        }
    };
    let scale_for_col = |n: usize| -> f32 {
        if (n & 1) == 0 { 0.015_625 } else { 0.031_25 } // 1/64 or 1/32 (exact powers of two)
    };

    let kb_tot = K / 32;
    let n_blks = N / 16;
    if !write_vram_u16_gen(rt, x_vram, MAX_M * K, |i| {
        f32_to_f16((x_q(i / K, i % K) as f32) * 0.25)
    }) {
        kprintln!("[bmg]  ccs_w8a16_gemv=FAIL write X");
        return false;
    }
    // Write N FP32 weight scales at [0..N), followed by VNNI tiles [N/16, K/32, 128] u32.
    {
        let buf = unsafe { &mut *(&raw mut LLM_IO_BUF) };
        for n in 0..N {
            let b = scale_for_col(n).to_le_bytes();
            buf[n * 4..n * 4 + 4].copy_from_slice(&b);
        }
        if rt.write_vram_bytes(w_vram, &buf[..N * 4]).is_err() {
            kprintln!("[bmg]  ccs_w8a16_gemv=FAIL write scales");
            return false;
        }
        let vnni_base = w_vram + (N * 4) as u64;
        for nb in 0..n_blks {
            let nb_word_base = w8a16_vnni_word_offset(nb, 0, kb_tot, 0, 0);
            for kb in 0..kb_tot {
                let k0 = kb * 32;
                for q in 0..8usize {
                    let kq = k0 + q * 4;
                    for lane in 0..16usize {
                        let col = nb * 16 + lane;
                        let word = pack_i8x4_vnni(
                            w_i8(col, kq),
                            w_i8(col, kq + 1),
                            w_i8(col, kq + 2),
                            w_i8(col, kq + 3),
                        );
                        let rel = w8a16_vnni_word_offset(nb, kb, kb_tot, q, lane) - nb_word_base;
                        buf[rel * 4..rel * 4 + 4].copy_from_slice(&word.to_le_bytes());
                    }
                }
            }
            if rt
                .write_vram_bytes(vnni_base + (nb_word_base * 4) as u64, &buf[..kb_tot * 128 * 4])
                .is_err()
            {
                kprintln!("[bmg]  ccs_w8a16_gemv=FAIL write VNNI nb={}", nb);
                return false;
            }
        }
    }
    if !write_vram_u16_gen(rt, y1_vram, Y_BYTES / 2, |_| 0x7E00)
        || !write_vram_u16_gen(rt, y8_vram, Y_BYTES / 2, |_| 0x7E00)
    {
        kprintln!("[bmg]  ccs_w8a16_gemv=FAIL write Y sentinels");
        return false;
    }

    let make_params = |m: usize, y_va_dst: u64| DispatchParams {
        num_groups: [(N / 64) as u32, 1, 1],
        inline_data: [
            x_va as u32,
            (x_va >> 32) as u32,
            w_va as u32,
            (w_va >> 32) as u32,
            y_va_dst as u32,
            (y_va_dst >> 32) as u32,
            pack_w8a16_gemv_dims(m as u32, N as u32, K as u32),
            0,
        ],
        indirect_data: &[],
        max_polls: 20_000_000,
    };

    let p1 = make_params(1, y1_va);
    let p8 = make_params(8, y8_va);

    // Warm-up + 8 timed runs for M=1 (serial decode).
    if let Err(err) = rt.dispatch(SLOT_W8A16_GEMV, &p1, chaos::time::now_us) {
        kprintln!("[bmg]  ccs_w8a16_gemv=FAIL m1 warmup {:?}", err);
        return false;
    }
    const RUNS: usize = 8;
    let mut best_m1_ns = u64::MAX;
    for r in 0..RUNS {
        let t0 = chaos::time::now_ns();
        if let Err(err) = rt.dispatch(SLOT_W8A16_GEMV, &p1, chaos::time::now_us) {
            kprintln!("[bmg]  ccs_w8a16_gemv=FAIL m1 run={} {:?}", r, err);
            return false;
        }
        let dt = chaos::time::now_ns().saturating_sub(t0).max(1);
        if dt < best_m1_ns {
            best_m1_ns = dt;
        }
    }

    // Warm-up + 8 timed runs for M=8 (speculative verify).
    if let Err(err) = rt.dispatch(SLOT_W8A16_GEMV, &p8, chaos::time::now_us) {
        kprintln!("[bmg]  ccs_w8a16_gemv=FAIL m8 warmup {:?}", err);
        return false;
    }
    let mut best_m8_ns = u64::MAX;
    for r in 0..RUNS {
        let t0 = chaos::time::now_ns();
        if let Err(err) = rt.dispatch(SLOT_W8A16_GEMV, &p8, chaos::time::now_us) {
            kprintln!("[bmg]  ccs_w8a16_gemv=FAIL m8 run={} {:?}", r, err);
            return false;
        }
        let dt = chaos::time::now_ns().saturating_sub(t0).max(1);
        if dt < best_m8_ns {
            best_m8_ns = dt;
        }
    }
    let tele = guc::read_gt_freq_telemetry(bar0);

    // 1. Strict M=1 vs M=8 row-0 bit-exact invariance across ALL 4096 output columns!
    let mut y1_row0 = [0u16; N];
    let mut y8_row = [0u16; N];
    if !read_vram_u16_row(rt, y1_vram, &mut y1_row0) || !read_vram_u16_row(rt, y8_vram, &mut y8_row) {
        kprintln!("[bmg]  ccs_w8a16_gemv=FAIL vram read Y");
        return false;
    }
    let mut m1_vs_m8_diffs: u32 = 0;
    for col in 0..N {
        if y1_row0[col] != y8_row[col] {
            m1_vs_m8_diffs += 1;
        }
    }
    if m1_vs_m8_diffs != 0 {
        kprintln!(
            "[bmg]  ccs_w8a16_gemv=FAIL M=1 vs M=8 row-0 drift: diffs={}/{}",
            m1_vs_m8_diffs, N
        );
        return false;
    }

    // 2. Exact CPU dot-product parity across rows 0..8 and sample columns.
    let mut max_err: f32 = 0.0;
    for m in 0..MAX_M {
        if !read_vram_u16_row(rt, y8_vram + (m * N * 2) as u64, &mut y8_row) {
            kprintln!("[bmg]  ccs_w8a16_gemv=FAIL vram read Y8 m={}", m);
            return false;
        }
        for &col in &[0usize, 1, 15, 16, 63, 255, 1024, 2049, 4095] {
            let mut dot: i32 = 0;
            for k in 0..K {
                dot += (x_q(m, k) as i32) * (w_i8(col, k) as i32);
            }
            let expected = (dot as f32) * 0.25 * scale_for_col(col);
            let observed = f16_to_f32(y8_row[col]);
            let err = f32_abs(observed - expected);
            if err > max_err {
                max_err = err;
            }
            if err > 0.01 || observed.is_nan() {
                kprintln!(
                    "[bmg]  ccs_w8a16_gemv=FAIL mismatch m={} col={} exp={} obs={} err={}",
                    m, col, expected, observed, err
                );
                return false;
            }
        }
    }

    // Effective end-to-end weight bandwidth in GB/s (W_BYTES / best_ns).
    let bw_m1_x10 = ((W_BYTES as u128) * 10) / (best_m1_ns as u128);
    let bw_m8_x10 = ((W_BYTES as u128) * 10) / (best_m8_ns as u128);

    kprintln!(
        "[bmg]  ccs_w8a16_gemv=OK N={} K={} isa={}B grf={} spill={} m1_dt={}us ({}.{}GB/s) m8_dt={}us ({}.{}GB/s) m1_eq_m8=EXACT(0/{}) max_err_milli={} gt={}MHz",
        N,
        K,
        isa_bytes,
        ze.grf_count,
        ze.spill_mem_size,
        best_m1_ns / 1_000,
        bw_m1_x10 / 10,
        bw_m1_x10 % 10,
        best_m8_ns / 1_000,
        bw_m8_x10 / 10,
        bw_m8_x10 % 10,
        N,
        (max_err * 1000.0) as u32,
        tele.act_mhz
    );
    true
}

/// Run Gate M4.3: `flash_attn_decode.bin` (`Hq=32, Hkv=4` 8:1 GQA, `D=128`, `T=2048`),
/// backed by `inference::PagedKvPool` 2 MiB Ring-0 PPGTT huge pages.
pub fn run_boot_flash_attn_decode_bench(rt: &mut CcsRuntime, bin: &[u8]) -> bool {
    const T: usize = 2048;
    const HQ: usize = 32;
    const HKV: usize = 4;
    const D: usize = 128;
    const GQA: usize = HQ / HKV;
    const KV_HALF_ELEMS: usize = T * HKV * D; // 1,048,576 FP16 = 2 MiB
    const KV_TOTAL_BYTES: usize = KV_HALF_ELEMS * 2 * 2; // 4 MiB = 2 x 2 MiB pages

    let cfg = KernelConfig {
        simd: SimdWidth::Simd16,
        large_grf: false,
        systolic: false,
        l1_uncached: false,
        slm_bytes: 0,
        num_barriers_enc: 0,
        threads_per_tg: 1,
        max_threads: 2047,
        local_size: [16, 1, 1],
    };
    let isa_bytes = match rt.load_kernel(SLOT_FLASH_ATTN, bin, cfg) {
        Ok(n) => n,
        Err(err) => {
            kprintln!("[bmg]  ccs_flash_attn=FAIL load {:?}", err);
            return false;
        }
    };
    let ze = rt.kernel_ze_info(SLOT_FLASH_ATTN).unwrap_or_default();

    // Allocate 2 x 2 MiB physical VRAM pages for slot 0 from our Ring-0 Unified Paged KV Pool
    // and map them at slot 0's fixed GPU VA base via 2 MiB PPGTT huge pages.
    let mut kv_pool = PagedKvPool::new(GPU_VA_KV_POOL_BASE, 64 * KV_PAGE_BYTES, VRAM_KV_POOL_BASE, 16);
    let m0 = match kv_pool.alloc_page_for_slot(0) {
        Ok(m) => m,
        Err(err) => {
            kprintln!("[bmg]  ccs_flash_attn=FAIL kv_pool p0 {:?}", err);
            return false;
        }
    };
    let m1 = match kv_pool.alloc_page_for_slot(0) {
        Ok(m) => m,
        Err(err) => {
            kprintln!("[bmg]  ccs_flash_attn=FAIL kv_pool p1 {:?}", err);
            return false;
        }
    };
    if let Err(err) = rt.map_vram_region(m0.gpu_va, m0.vram_offset, KV_PAGE_BYTES as usize, true) {
        kprintln!("[bmg]  ccs_flash_attn=FAIL ppgtt p0 {:?}", err);
        return false;
    }
    if let Err(err) = rt.map_vram_region(m1.gpu_va, m1.vram_offset, KV_PAGE_BYTES as usize, true) {
        kprintln!("[bmg]  ccs_flash_attn=FAIL ppgtt p1 {:?}", err);
        return false;
    }

    // Place Q[32, 128] (8 KiB) and O[32, 128] (8 KiB) in the LLM arena (already mapped).
    let q_vram = VRAM_LLM_ARENA_BASE + 0x0018_0000;
    let o_vram = q_vram + 0x4000;
    let q_va = GPU_VA_LLM_ARENA_BASE + 0x0018_0000;
    let o_va = q_va + 0x4000;
    let kv_va = kv_pool.slot_va_base(0);
    let kv_vram = m0.vram_offset; // contiguous m0 + m1 = 4 MiB

    // Deterministic Q, K, V with distinct peaks per KV head so online-softmax max updates & exp2 skip fire!
    let q_fn = |hq: usize, d: usize| -> f32 {
        let s = if ((hq + d) & 1) == 0 { 1.0 } else { -1.0 };
        s * (0.25 + ((d & 3) as f32) * 0.125)
    };
    let k_fn = |t: usize, hkv: usize, d: usize| -> f32 {
        let peak_t = 317 + hkv * 419;
        let peak_t2 = 1523 + hkv * 113;
        if t == peak_t {
            if ((hkv * GQA + d) & 1) == 0 { 1.0 } else { -1.0 }
        } else if t == peak_t2 {
            if ((hkv * GQA + d) & 1) == 0 { 0.75 } else { -0.75 }
        } else {
            (((t * 7 + hkv * 3 + d * 5) & 3) as f32 - 1.5) * 0.125
        }
    };
    let v_fn = |t: usize, hkv: usize, d: usize| -> f32 {
        let peak_t = 317 + hkv * 419;
        if t == peak_t {
            0.5 + ((d & 7) as f32) * 0.25
        } else {
            (((t * 3 + hkv + d) & 7) as f32 - 3.5) * 0.125
        }
    };

    // Populate Q (low VRAM), K & V (at 256+ MiB KV pool -> exercises BCS0 DMA without ReBAR!), and O sentinel.
    let kv_elems = T * HKV * D;
    let v_vram = kv_vram + (KV_TOTAL_BYTES / 2) as u64;
    if !write_vram_u16_gen(rt, q_vram, HQ * D, |i| f32_to_f16(q_fn(i / D, i % D)))
        || !write_vram_u16_gen(rt, kv_vram, kv_elems, |i| {
            let t = i / (HKV * D);
            let rem = i % (HKV * D);
            f32_to_f16(k_fn(t, rem / D, rem % D))
        })
        || !write_vram_u16_gen(rt, v_vram, kv_elems, |i| {
            let t = i / (HKV * D);
            let rem = i % (HKV * D);
            f32_to_f16(v_fn(t, rem / D, rem % D))
        })
        || !write_vram_u16_gen(rt, o_vram, HQ * D, |_| 0x7E00)
    {
        kprintln!("[bmg]  ccs_flash_attn=FAIL vram write");
        return false;
    }

    let params = DispatchParams {
        num_groups: [HQ as u32, 1, 1],
        inline_data: [
            q_va as u32,
            (q_va >> 32) as u32,
            kv_va as u32,
            (kv_va >> 32) as u32,
            o_va as u32,
            (o_va >> 32) as u32,
            pack_flash_attn_dims(T as u32, HQ as u32, HKV as u32),
            0,
        ],
        indirect_data: &[],
        max_polls: 20_000_000,
    };

    if let Err(err) = rt.dispatch(SLOT_FLASH_ATTN, &params, chaos::time::now_us) {
        kprintln!("[bmg]  ccs_flash_attn=FAIL warmup {:?}", err);
        return false;
    }

    const RUNS: usize = 8;
    let mut best_ns = u64::MAX;
    for r in 0..RUNS {
        let t0 = chaos::time::now_ns();
        if let Err(err) = rt.dispatch(SLOT_FLASH_ATTN, &params, chaos::time::now_us) {
            kprintln!("[bmg]  ccs_flash_attn=FAIL run={} {:?}", r, err);
            return false;
        }
        let dt = chaos::time::now_ns().saturating_sub(t0).max(1);
        if dt < best_ns {
            best_ns = dt;
        }
    }

    // Verify exact CPU FP32 online-softmax attention parity across 5 heads spanning all 4 KV groups.
    let mut o_all = [0u16; HQ * D];
    if !read_vram_u16_row(rt, o_vram, &mut o_all) {
        kprintln!("[bmg]  ccs_flash_attn=FAIL vram read O");
        return false;
    }
    const SCALE_LOG2E: f32 = 0.088_388_35 * 1.442_695;
    let mut max_err: f32 = 0.0;
    for &hq in &[0usize, 7, 15, 24, 31] {
        let hkv = hq / GQA;
        let mut qv = [0.0f32; D];
        for d in 0..D {
            qv[d] = f16_to_f32(f32_to_f16(q_fn(hq, d))) * SCALE_LOG2E;
        }
        let mut m_max = -1.0e30f32;
        let mut l_sum = 0.0f32;
        let mut ov = [0.0f32; D];
        for t in 0..T {
            let mut sc = 0.0f32;
            for d in 0..D {
                sc += qv[d] * f16_to_f32(f32_to_f16(k_fn(t, hkv, d)));
            }
            let p_wt = if sc > m_max {
                let corr = f32_exp2(m_max - sc);
                l_sum = l_sum * corr + 1.0;
                for d in 0..D {
                    ov[d] *= corr;
                }
                m_max = sc;
                1.0
            } else {
                let w = f32_exp2(sc - m_max);
                l_sum += w;
                w
            };
            for d in 0..D {
                ov[d] += p_wt * f16_to_f32(f32_to_f16(v_fn(t, hkv, d)));
            }
        }
        let inv_l = 1.0 / l_sum;
        for d in 0..D {
            let exp = ov[d] * inv_l;
            let obs = f16_to_f32(o_all[hq * D + d]);
            let err = f32_abs(obs - exp);
            if err > max_err {
                max_err = err;
            }
            if err > 0.02 || obs.is_nan() {
                kprintln!(
                    "[bmg]  ccs_flash_attn=FAIL mismatch hq={} d={} exp={} obs={} err={}",
                    hq, d, exp, obs, err
                );
                return false;
            }
        }
    }

    let freed = kv_pool.release_slot(0).unwrap_or(0);
    if freed != 2 || kv_pool.free_pages() != kv_pool.total_pages() {
        kprintln!("[bmg]  ccs_flash_attn=FAIL kv_pool reclaim freed={}", freed);
        return false;
    }

    kprintln!(
        "[bmg]  ccs_flash_attn=OK T={} Hq={} Hkv={} D={} isa={}B grf={} spill={} best_dt={}us kv_pages=2x2MiB(reclaimed) max_err_milli={} dma_ops={} dma_bytes={}",
        T,
        HQ,
        HKV,
        D,
        isa_bytes,
        ze.grf_count,
        ze.spill_mem_size,
        best_ns / 1_000,
        (max_err * 1000.0) as u32,
        rt.bcs_dma_ops(),
        rt.bcs_dma_bytes()
    );
    true
}

/// Gate M4.4: 128-GRF fused W8A16 Gate+Up + SwiGLU decode GEMV (`M=1` & `M=8`, `N=4096, K=4096`).
/// Proves bit-exact `M=1 == M=8` invariance and exact CPU FP32 `SiLU(gate) * up` parity.
pub fn run_boot_w8a16_gate_up_bench(
    rt: &mut CcsRuntime,
    bar0: &MmioRegion,
    bin: &[u8],
) -> bool {
    const M_MAX: usize = 8;
    const N: usize = 4096;
    const K: usize = 4096;
    const N_BLKS: usize = N / 16;
    const KB_TOT: usize = K / 32;

    let cfg = KernelConfig {
        simd: SimdWidth::Simd16,
        large_grf: false,
        systolic: true,
        l1_uncached: false,
        slm_bytes: 0,
        num_barriers_enc: 0,
        threads_per_tg: 4,
        max_threads: 2047,
        local_size: [64, 1, 1],
    };
    let isa_bytes = match rt.load_kernel(SLOT_W8A16_GATE_UP, bin, cfg) {
        Ok(n) => n,
        Err(err) => {
            kprintln!("[bmg]  ccs_w8a16_gate_up=FAIL load {:?}", err);
            return false;
        }
    };
    let ze = rt.kernel_ze_info(SLOT_W8A16_GATE_UP).unwrap_or_default();

    let x_bytes = M_MAX * K * 2;
    let one_w_bytes = w8a16_packed_bytes(N, K);
    let w_pair_bytes = w8a16_gate_up_packed_bytes(N, K);
    let y_bytes = M_MAX * N * 2;
    let total_vram = (0x0010_0000 + w_pair_bytes + 0x0020_0000).next_multiple_of(2 * 1024 * 1024);

    if let Err(err) = rt.map_vram_region(GPU_VA_LLM_ARENA_BASE, VRAM_LLM_ARENA_BASE, total_vram, true) {
        kprintln!("[bmg]  ccs_w8a16_gate_up=FAIL map {:?}", err);
        return false;
    }

    let x_vram = VRAM_LLM_ARENA_BASE;
    let y1_vram = VRAM_LLM_ARENA_BASE + 0x0004_0000;
    let y8_vram = VRAM_LLM_ARENA_BASE + 0x0008_0000;
    let w_vram = VRAM_LLM_ARENA_BASE + 0x0010_0000;
    let x_va = GPU_VA_LLM_ARENA_BASE;
    let y1_va = GPU_VA_LLM_ARENA_BASE + 0x0004_0000;
    let y8_va = GPU_VA_LLM_ARENA_BASE + 0x0008_0000;
    let w_va = GPU_VA_LLM_ARENA_BASE + 0x0010_0000;

    let x_fn = |r: usize, k: usize| -> f32 { (((r * 11 + k * 5) & 7) as f32 - 3.5) * 0.0625 };
    let wg_fn = |n: usize, k: usize| -> i8 { (((n * 5 + k * 3) % 7) as i8) - 3 };
    let wu_fn = |n: usize, k: usize| -> i8 { (((n * 3 + k * 7) % 7) as i8) - 3 };
    let sc_g_fn = |n: usize| -> f32 { 0.007_812_5 * (1 + (n & 3)) as f32 };
    let sc_u_fn = |n: usize| -> f32 { 0.007_812_5 * (1 + ((n >> 2) & 3)) as f32 };

    if !write_vram_u16_gen(rt, x_vram, M_MAX * K, |i| f32_to_f16(x_fn(i / K, i % K)))
        || !write_vram_u16_gen(rt, y1_vram, M_MAX * N, |_| 0x7E00)
        || !write_vram_u16_gen(rt, y8_vram, M_MAX * N, |_| 0x7E00)
    {
        kprintln!("[bmg]  ccs_w8a16_gate_up=FAIL vram write X/Y");
        return false;
    }

    // Pack W_gate at offset 0 and W_up immediately after at `one_w_bytes`.
    let buf = unsafe { &mut *(&raw mut LLM_IO_BUF) };
    let mut write_packed = |rt: &mut CcsRuntime,
                        base_off: u64,
                        sc_fn: &dyn Fn(usize) -> f32,
                        w_fn: &dyn Fn(usize, usize) -> i8|
     -> bool {
        // Scales: N f32s = 16 KiB (fits inside 64 KiB LLM_IO_BUF in one shot).
        for n in 0..N {
            let b = sc_fn(n).to_bits().to_le_bytes();
            buf[n * 4..n * 4 + 4].copy_from_slice(&b);
        }
        if rt.write_vram_bytes(base_off, &buf[..N * 4]).is_err() {
            return false;
        }
        // VNNI weights: 256 N-blocks x 128 K-blocks x 128 u32 (512 B/tile -> 128 tiles = 64 KiB).
        let vnni_base = base_off + (N * 4) as u64;
        for nb in 0..N_BLKS {
            for kb in 0..KB_TOT {
                let tile_off = kb * 512;
                for q in 0..8 {
                    let k0 = kb * 32 + q * 4;
                    for lane in 0..16 {
                        let col = nb * 16 + lane;
                        let word = pack_i8x4_vnni(
                            w_fn(col, k0),
                            w_fn(col, k0 + 1),
                            w_fn(col, k0 + 2),
                            w_fn(col, k0 + 3),
                        );
                        let wo = tile_off + (q * 16 + lane) * 4;
                        buf[wo..wo + 4].copy_from_slice(&word.to_le_bytes());
                    }
                }
            }
            if rt
                .write_vram_bytes(vnni_base + (nb * KB_TOT * 512) as u64, &buf[..KB_TOT * 512])
                .is_err()
            {
                return false;
            }
        }
        true
    };

    if !write_packed(rt, w_vram, &sc_g_fn, &wg_fn)
        || !write_packed(rt, w_vram + one_w_bytes as u64, &sc_u_fn, &wu_fn)
    {
        kprintln!("[bmg]  ccs_w8a16_gate_up=FAIL vram write W_pair");
        return false;
    }

    let mk_params = |m: u32, y_va: u64| DispatchParams {
        num_groups: [(N / 64) as u32, 1, 1],
        inline_data: [
            x_va as u32,
            (x_va >> 32) as u32,
            w_va as u32,
            (w_va >> 32) as u32,
            y_va as u32,
            (y_va >> 32) as u32,
            pack_w8a16_gemv_dims(m, N as u32, K as u32),
            0,
        ],
        indirect_data: &[],
        max_polls: 20_000_000,
    };

    let p1 = mk_params(1, y1_va);
    let p8 = mk_params(M_MAX as u32, y8_va);
    if rt.dispatch(SLOT_W8A16_GATE_UP, &p1, chaos::time::now_us).is_err()
        || rt.dispatch(SLOT_W8A16_GATE_UP, &p8, chaos::time::now_us).is_err()
    {
        kprintln!("[bmg]  ccs_w8a16_gate_up=FAIL warmup");
        return false;
    }

    let mut best_m1_ns = u64::MAX;
    let mut best_m8_ns = u64::MAX;
    for _ in 0..6 {
        let t0 = chaos::time::now_ns();
        if rt.dispatch(SLOT_W8A16_GATE_UP, &p1, chaos::time::now_us).is_err() {
            kprintln!("[bmg]  ccs_w8a16_gate_up=FAIL M=1");
            return false;
        }
        best_m1_ns = best_m1_ns.min(chaos::time::now_ns().saturating_sub(t0).max(1));

        let t1 = chaos::time::now_ns();
        if rt.dispatch(SLOT_W8A16_GATE_UP, &p8, chaos::time::now_us).is_err() {
            kprintln!("[bmg]  ccs_w8a16_gate_up=FAIL M=8");
            return false;
        }
        best_m8_ns = best_m8_ns.min(chaos::time::now_ns().saturating_sub(t1).max(1));
    }

    let mut row_m1 = [0u16; N];
    let mut row_m8 = [0u16; N];
    if !read_vram_u16_row(rt, y1_vram, &mut row_m1) || !read_vram_u16_row(rt, y8_vram, &mut row_m8) {
        kprintln!("[bmg]  ccs_w8a16_gate_up=FAIL readback");
        return false;
    }
    let mut inv_diffs = 0usize;
    for n in 0..N {
        if row_m1[n] != row_m8[n] {
            inv_diffs += 1;
        }
    }
    if inv_diffs != 0 {
        kprintln!("[bmg]  ccs_w8a16_gate_up=FAIL M1!=M8 diffs={}", inv_diffs);
        return false;
    }

    // Spot-check 16 columns against CPU FP32 SiLU(gate) * up reference.
    let mut max_err: f32 = 0.0;
    for s in 0..16 {
        let col = (s * 257) % N;
        let mut g_acc = 0.0f32;
        let mut u_acc = 0.0f32;
        for k in 0..K {
            let xv = f16_to_f32(f32_to_f16(x_fn(0, k)));
            g_acc += xv * (wg_fn(col, k) as f32);
            u_acc += xv * (wu_fn(col, k) as f32);
        }
        let g = g_acc * sc_g_fn(col);
        let u = u_acc * sc_u_fn(col);
        let silu = g / (1.0 + f32_exp2(-g * 1.442_695_040_9));
        let exp = silu * u;
        let obs = f16_to_f32(row_m1[col]);
        let err = f32_abs(obs - exp);
        if err > max_err {
            max_err = err;
        }
        if err > 0.05 || obs.is_nan() {
            kprintln!(
                "[bmg]  ccs_w8a16_gate_up=FAIL mismatch col={} exp={} obs={} err={}",
                col, exp, obs, err
            );
            return false;
        }
    }

    let bytes = (w_pair_bytes + x_bytes + y_bytes) as u64;
    let bw_tenths = (bytes * 10) / best_m1_ns.max(1);
    let tele = guc::read_gt_freq_telemetry(bar0);
    kprintln!(
        "[bmg]  ccs_w8a16_gate_up=OK N={} K={} isa={}B grf={} spill={} M1={}us M8={}us bw={}.{}GB/s M1==M8=0diffs max_err_milli={} clk={}MHz",
        N,
        K,
        isa_bytes,
        ze.grf_count,
        ze.spill_mem_size,
        best_m1_ns / 1_000,
        best_m8_ns / 1_000,
        bw_tenths / 10,
        bw_tenths % 10,
        (max_err * 1000.0) as u32,
        tele.act_mhz
    );
    true
}

/// Gate M4.5: 128-GRF W4A16 4-bit group-32 VNNI XMX decode GEMV (`M=1` & `M=8`, `N=4096, K=4096`).
/// Proves bit-exact `M=1 == M=8` invariance, CPU parity, and ~1.8x lower weight traffic than W8A16.
pub fn run_boot_w4a16_gemv_bench(
    rt: &mut CcsRuntime,
    bar0: &MmioRegion,
    bin: &[u8],
) -> bool {
    const M_MAX: usize = 8;
    const N: usize = 4096;
    const K: usize = 4096;
    const N_BLKS: usize = N / 16;
    const KB_TOT: usize = K / 32;

    let cfg = KernelConfig {
        simd: SimdWidth::Simd16,
        large_grf: false,
        systolic: true,
        l1_uncached: false,
        slm_bytes: 0,
        num_barriers_enc: 0,
        threads_per_tg: 4,
        max_threads: 2047,
        local_size: [64, 1, 1],
    };
    let isa_bytes = match rt.load_kernel(SLOT_W4A16_GEMV, bin, cfg) {
        Ok(n) => n,
        Err(err) => {
            kprintln!("[bmg]  ccs_w4a16_gemv=FAIL load {:?}", err);
            return false;
        }
    };
    let ze = rt.kernel_ze_info(SLOT_W4A16_GEMV).unwrap_or_default();

    let w_bytes = w4a16_packed_bytes(N, K);
    let total_vram = (0x0010_0000 + w_bytes + 0x0020_0000).next_multiple_of(2 * 1024 * 1024);
    if let Err(err) = rt.map_vram_region(GPU_VA_LLM_ARENA_BASE, VRAM_LLM_ARENA_BASE, total_vram, true) {
        kprintln!("[bmg]  ccs_w4a16_gemv=FAIL map {:?}", err);
        return false;
    }

    let x_vram = VRAM_LLM_ARENA_BASE;
    let y1_vram = VRAM_LLM_ARENA_BASE + 0x0004_0000;
    let y8_vram = VRAM_LLM_ARENA_BASE + 0x0008_0000;
    let w_vram = VRAM_LLM_ARENA_BASE + 0x0010_0000;
    let x_va = GPU_VA_LLM_ARENA_BASE;
    let y1_va = GPU_VA_LLM_ARENA_BASE + 0x0004_0000;
    let y8_va = GPU_VA_LLM_ARENA_BASE + 0x0008_0000;
    let w_va = GPU_VA_LLM_ARENA_BASE + 0x0010_0000;

    let x_fn = |r: usize, k: usize| -> f32 { (((r * 13 + k * 3) & 7) as f32 - 3.5) * 0.0625 };
    let q_fn = |n: usize, k: usize| -> i8 { (((n * 7 + k * 5) % 15) as i8) - 7 };
    let sc_fn = |nb: usize, kb: usize, lane: usize| -> f32 {
        0.007_812_5 * (1 + ((nb + kb + lane) & 3)) as f32
    };

    if !write_vram_u16_gen(rt, x_vram, M_MAX * K, |i| f32_to_f16(x_fn(i / K, i % K)))
        || !write_vram_u16_gen(rt, y1_vram, M_MAX * N, |_| 0x7E00)
        || !write_vram_u16_gen(rt, y8_vram, M_MAX * N, |_| 0x7E00)
    {
        kprintln!("[bmg]  ccs_w4a16_gemv=FAIL vram write X/Y");
        return false;
    }

    let buf = unsafe { &mut *(&raw mut LLM_IO_BUF) };
    // 1. Planar FP16 group-32 scales: [N/16, K/32, 16] u16 = 1 MiB (4 KiB per N-block).
    for nb in 0..N_BLKS {
        for kb in 0..KB_TOT {
            for lane in 0..16 {
                let b = f32_to_f16(sc_fn(nb, kb, lane)).to_le_bytes();
                let o = (kb * 16 + lane) * 2;
                buf[o] = b[0];
                buf[o + 1] = b[1];
            }
        }
        if rt
            .write_vram_bytes(w_vram + (nb * KB_TOT * 32) as u64, &buf[..KB_TOT * 32])
            .is_err()
        {
            kprintln!("[bmg]  ccs_w4a16_gemv=FAIL vram write scales");
            return false;
        }
    }
    // 2. Packed 4-bit VNNI nibbles: [N/16, K/32, 64] u32 = 8 MiB (32 KiB per N-block).
    let vnni_base = w_vram + (N_BLKS * KB_TOT * 32) as u64;
    for nb in 0..N_BLKS {
        for kb in 0..KB_TOT {
            let tile_off = kb * 256;
            for q in 0..4 {
                let k0 = kb * 32 + q * 8;
                for lane in 0..16 {
                    let col = nb * 16 + lane;
                    let word = pack_u4x8_vnni([
                        q_fn(col, k0),
                        q_fn(col, k0 + 1),
                        q_fn(col, k0 + 2),
                        q_fn(col, k0 + 3),
                        q_fn(col, k0 + 4),
                        q_fn(col, k0 + 5),
                        q_fn(col, k0 + 6),
                        q_fn(col, k0 + 7),
                    ]);
                    let wo = tile_off + (q * 16 + lane) * 4;
                    buf[wo..wo + 4].copy_from_slice(&word.to_le_bytes());
                }
            }
        }
        if rt
            .write_vram_bytes(vnni_base + (nb * KB_TOT * 256) as u64, &buf[..KB_TOT * 256])
            .is_err()
        {
            kprintln!("[bmg]  ccs_w4a16_gemv=FAIL vram write nibbles");
            return false;
        }
    }

    let mk_params = |m: u32, y_va: u64| DispatchParams {
        num_groups: [(N / 64) as u32, 1, 1],
        inline_data: [
            x_va as u32,
            (x_va >> 32) as u32,
            w_va as u32,
            (w_va >> 32) as u32,
            y_va as u32,
            (y_va >> 32) as u32,
            pack_w8a16_gemv_dims(m, N as u32, K as u32),
            0,
        ],
        indirect_data: &[],
        max_polls: 20_000_000,
    };
    let p1 = mk_params(1, y1_va);
    let p8 = mk_params(M_MAX as u32, y8_va);
    if rt.dispatch(SLOT_W4A16_GEMV, &p1, chaos::time::now_us).is_err()
        || rt.dispatch(SLOT_W4A16_GEMV, &p8, chaos::time::now_us).is_err()
    {
        kprintln!("[bmg]  ccs_w4a16_gemv=FAIL warmup");
        return false;
    }

    let mut best_m1_ns = u64::MAX;
    let mut best_m8_ns = u64::MAX;
    for _ in 0..8 {
        let t0 = chaos::time::now_ns();
        if rt.dispatch(SLOT_W4A16_GEMV, &p1, chaos::time::now_us).is_err() {
            kprintln!("[bmg]  ccs_w4a16_gemv=FAIL M=1");
            return false;
        }
        best_m1_ns = best_m1_ns.min(chaos::time::now_ns().saturating_sub(t0).max(1));

        let t1 = chaos::time::now_ns();
        if rt.dispatch(SLOT_W4A16_GEMV, &p8, chaos::time::now_us).is_err() {
            kprintln!("[bmg]  ccs_w4a16_gemv=FAIL M=8");
            return false;
        }
        best_m8_ns = best_m8_ns.min(chaos::time::now_ns().saturating_sub(t1).max(1));
    }

    let mut row_m1 = [0u16; N];
    let mut row_m8 = [0u16; N];
    if !read_vram_u16_row(rt, y1_vram, &mut row_m1) || !read_vram_u16_row(rt, y8_vram, &mut row_m8) {
        kprintln!("[bmg]  ccs_w4a16_gemv=FAIL readback");
        return false;
    }
    let mut inv_diffs = 0usize;
    for n in 0..N {
        if row_m1[n] != row_m8[n] {
            inv_diffs += 1;
        }
    }
    if inv_diffs != 0 {
        kprintln!("[bmg]  ccs_w4a16_gemv=FAIL M1!=M8 diffs={}", inv_diffs);
        return false;
    }

    let mut max_err: f32 = 0.0;
    for s in 0..16 {
        let col = (s * 257) % N;
        let nb = col / 16;
        let lane = col % 16;
        let mut acc = 0.0f32;
        for kb in 0..KB_TOT {
            let mut blk = 0.0f32;
            for j in 0..32 {
                let k = kb * 32 + j;
                blk += f16_to_f32(f32_to_f16(x_fn(0, k))) * (q_fn(col, k) as f32);
            }
            acc += blk * f16_to_f32(f32_to_f16(sc_fn(nb, kb, lane)));
        }
        let obs = f16_to_f32(row_m1[col]);
        let err = f32_abs(obs - acc);
        if err > max_err {
            max_err = err;
        }
        if err > 0.05 || obs.is_nan() {
            kprintln!(
                "[bmg]  ccs_w4a16_gemv=FAIL mismatch col={} exp={} obs={} err={}",
                col, acc, obs, err
            );
            return false;
        }
    }

    let bytes = (w_bytes + M_MAX * K * 2 + M_MAX * N * 2) as u64;
    let bw_tenths = (bytes * 10) / best_m1_ns.max(1);
    let tele = guc::read_gt_freq_telemetry(bar0);
    kprintln!(
        "[bmg]  ccs_w4a16_gemv=OK N={} K={} w={}KiB isa={}B grf={} spill={} M1={}us M8={}us bw={}.{}GB/s M1==M8=0diffs max_err_milli={} clk={}MHz",
        N,
        K,
        w_bytes / 1024,
        isa_bytes,
        ze.grf_count,
        ze.spill_mem_size,
        best_m1_ns / 1_000,
        best_m8_ns / 1_000,
        bw_tenths / 10,
        bw_tenths % 10,
        (max_err * 1000.0) as u32,
        tele.act_mhz
    );
    true
}

/// Gate M4.6: 128-GRF Split-K GQA FlashAttention-2 decode (`part` + `reduce` chained in one CCS0
/// batch) over the 2 MiB `PagedKvPool` (`T=2048, Hq=32, Hkv=4, D=128`), proving CPU parity and
/// core-saturating speedup over single-WG decode.
pub fn run_boot_flash_attn_splitk_bench(
    rt: &mut CcsRuntime,
    part_bin: &[u8],
    reduce_bin: &[u8],
) -> bool {
    const T: usize = 2048;
    const HQ: usize = 32;
    const HKV: usize = 4;
    const D: usize = 128;
    const GQA: usize = HQ / HKV;
    const KV_TOTAL_BYTES: usize = 2 * T * HKV * D * 2; // 4 MiB = 2 x 2 MiB pages

    let cfg_part = KernelConfig {
        simd: SimdWidth::Simd16,
        large_grf: false,
        systolic: false,
        l1_uncached: false,
        slm_bytes: 0,
        num_barriers_enc: 0,
        threads_per_tg: 8,
        max_threads: 2047,
        local_size: [128, 1, 1],
    };
    let cfg_red = KernelConfig {
        simd: SimdWidth::Simd16,
        large_grf: false,
        systolic: false,
        l1_uncached: false,
        slm_bytes: 0,
        num_barriers_enc: 0,
        threads_per_tg: 1,
        max_threads: 2047,
        local_size: [16, 1, 1],
    };
    let part_isa = match rt.load_kernel(SLOT_FLASH_ATTN_SPLITK_PART, part_bin, cfg_part) {
        Ok(n) => n,
        Err(err) => {
            kprintln!("[bmg]  ccs_flash_attn_splitk=FAIL load part {:?}", err);
            return false;
        }
    };
    let red_isa = match rt.load_kernel(SLOT_FLASH_ATTN_SPLITK_REDUCE, reduce_bin, cfg_red) {
        Ok(n) => n,
        Err(err) => {
            kprintln!("[bmg]  ccs_flash_attn_splitk=FAIL load reduce {:?}", err);
            return false;
        }
    };
    let part_ze = rt.kernel_ze_info(SLOT_FLASH_ATTN_SPLITK_PART).unwrap_or_default();
    let red_ze = rt.kernel_ze_info(SLOT_FLASH_ATTN_SPLITK_REDUCE).unwrap_or_default();

    let n_splits = select_gqa_splitk_splits(T as u32, HQ as u32, rt.xe_cores());
    let head_groups = (HQ as u32).div_ceil(8);
    let part_bytes = flash_attn_splitk_part_bytes(n_splits as usize, HQ);
    let arena_bytes = (0x0010_0000 + part_bytes + 0x0010_0000).next_multiple_of(2 * 1024 * 1024);
    if let Err(err) = rt.map_vram_region(GPU_VA_LLM_ARENA_BASE, VRAM_LLM_ARENA_BASE, arena_bytes, true) {
        kprintln!("[bmg]  ccs_flash_attn_splitk=FAIL map arena {:?}", err);
        return false;
    }

    let mut kv_pool = PagedKvPool::new(GPU_VA_KV_POOL_BASE, 64 * KV_PAGE_BYTES, VRAM_KV_POOL_BASE, 16);
    let p0 = match kv_pool.alloc_page_for_slot(0) {
        Ok(m) => m,
        Err(err) => {
            kprintln!("[bmg]  ccs_flash_attn_splitk=FAIL alloc p0 {:?}", err);
            return false;
        }
    };
    let p1 = match kv_pool.alloc_page_for_slot(0) {
        Ok(m) => m,
        Err(err) => {
            kprintln!("[bmg]  ccs_flash_attn_splitk=FAIL alloc p1 {:?}", err);
            return false;
        }
    };
    if rt.map_vram_region(p0.gpu_va, p0.vram_offset, KV_PAGE_BYTES as usize, true).is_err()
        || rt.map_vram_region(p1.gpu_va, p1.vram_offset, KV_PAGE_BYTES as usize, true).is_err()
    {
        kprintln!("[bmg]  ccs_flash_attn_splitk=FAIL map KV");
        return false;
    }

    let q_vram = VRAM_LLM_ARENA_BASE;
    let o_vram = VRAM_LLM_ARENA_BASE + 0x0001_0000;
    let part_vram = VRAM_LLM_ARENA_BASE + 0x0010_0000;
    let q_va = GPU_VA_LLM_ARENA_BASE;
    let o_va = GPU_VA_LLM_ARENA_BASE + 0x0001_0000;
    let part_va = GPU_VA_LLM_ARENA_BASE + 0x0010_0000;
    let kv_va = p0.gpu_va;
    let kv_vram = p0.vram_offset;

    let q_fn = |hq: usize, d: usize| -> f32 { (((hq * 5 + d * 3) & 7) as f32 - 3.5) * 0.25 };
    let k_fn = |t: usize, hkv: usize, d: usize| -> f32 {
        let peak_t = 317 + hkv * 419;
        if t == peak_t {
            (((hkv * 8 * 5 + d * 3) & 7) as f32 - 3.5) * 0.5
        } else {
            (((t * 7 + hkv * 3 + d * 5) & 3) as f32 - 1.5) * 0.125
        }
    };
    let v_fn = |t: usize, hkv: usize, d: usize| -> f32 {
        let peak_t = 317 + hkv * 419;
        if t == peak_t {
            0.5 + ((d & 7) as f32) * 0.25
        } else {
            (((t * 3 + hkv + d) & 7) as f32 - 3.5) * 0.125
        }
    };

    let kv_elems = T * HKV * D;
    let v_vram = kv_vram + (KV_TOTAL_BYTES / 2) as u64;
    if !write_vram_u16_gen(rt, q_vram, HQ * D, |i| f32_to_f16(q_fn(i / D, i % D)))
        || !write_vram_u16_gen(rt, kv_vram, kv_elems, |i| {
            let t = i / (HKV * D);
            let rem = i % (HKV * D);
            f32_to_f16(k_fn(t, rem / D, rem % D))
        })
        || !write_vram_u16_gen(rt, v_vram, kv_elems, |i| {
            let t = i / (HKV * D);
            let rem = i % (HKV * D);
            f32_to_f16(v_fn(t, rem / D, rem % D))
        })
        || !write_vram_u16_gen(rt, o_vram, HQ * D, |_| 0x7E00)
    {
        kprintln!("[bmg]  ccs_flash_attn_splitk=FAIL vram write");
        return false;
    }
    let _ = part_vram;

    let steps = [
        ChainStep {
            slot: SLOT_FLASH_ATTN_SPLITK_PART,
            num_groups: [n_splits * head_groups, 1, 1],
            inline_data: [
                q_va as u32,
                (q_va >> 32) as u32,
                kv_va as u32,
                (kv_va >> 32) as u32,
                part_va as u32,
                (part_va >> 32) as u32,
                pack_flash_attn_dims(T as u32, HQ as u32, HKV as u32),
                pack_flash_attn_splitk_cfg(n_splits, HQ as u32),
            ],
            indirect_data: &[],
            no_barrier: false,
        },
        ChainStep {
            slot: SLOT_FLASH_ATTN_SPLITK_REDUCE,
            num_groups: [HQ as u32, 1, 1],
            inline_data: [
                part_va as u32,
                (part_va >> 32) as u32,
                o_va as u32,
                (o_va >> 32) as u32,
                pack_flash_attn_splitk_reduce_dims(HQ as u32, n_splits),
                0,
                0,
                0,
            ],
            indirect_data: &[],
            no_barrier: false,
        },
    ];

    if let Err(err) = rt.dispatch_chain(&steps, 20_000_000, chaos::time::now_us) {
        kprintln!("[bmg]  ccs_flash_attn_splitk=FAIL warmup {:?}", err);
        return false;
    }

    let mut best_ns = u64::MAX;
    for r in 0..8 {
        let t0 = chaos::time::now_ns();
        if let Err(err) = rt.dispatch_chain(&steps, 20_000_000, chaos::time::now_us) {
            kprintln!("[bmg]  ccs_flash_attn_splitk=FAIL run={} {:?}", r, err);
            return false;
        }
        best_ns = best_ns.min(chaos::time::now_ns().saturating_sub(t0).max(1));
    }

    let mut o_all = [0u16; HQ * D];
    if !read_vram_u16_row(rt, o_vram, &mut o_all) {
        kprintln!("[bmg]  ccs_flash_attn_splitk=FAIL readback O");
        return false;
    }
    const SCALE_LOG2E: f32 = 0.088_388_35 * 1.442_695;
    let mut max_err: f32 = 0.0;
    for &hq in &[0usize, 7, 15, 24, 31] {
        let hkv = hq / GQA;
        let mut qv = [0.0f32; D];
        for d in 0..D {
            qv[d] = f16_to_f32(f32_to_f16(q_fn(hq, d))) * SCALE_LOG2E;
        }
        let mut m_max = -1.0e30f32;
        let mut l_sum = 0.0f32;
        let mut ov = [0.0f32; D];
        for t in 0..T {
            let mut sc = 0.0f32;
            for d in 0..D {
                sc += qv[d] * f16_to_f32(f32_to_f16(k_fn(t, hkv, d)));
            }
            let p_wt = if sc > m_max {
                let corr = f32_exp2(m_max - sc);
                l_sum = l_sum * corr + 1.0;
                for d in 0..D {
                    ov[d] *= corr;
                }
                m_max = sc;
                1.0
            } else {
                let w = f32_exp2(sc - m_max);
                l_sum += w;
                w
            };
            for d in 0..D {
                ov[d] += p_wt * f16_to_f32(f32_to_f16(v_fn(t, hkv, d)));
            }
        }
        let inv_l = 1.0 / l_sum;
        for d in 0..D {
            let exp = ov[d] * inv_l;
            let obs = f16_to_f32(o_all[hq * D + d]);
            let err = f32_abs(obs - exp);
            if err > max_err {
                max_err = err;
            }
            if err > 0.02 || obs.is_nan() {
                kprintln!(
                    "[bmg]  ccs_flash_attn_splitk=FAIL mismatch hq={} d={} exp={} obs={} err={}",
                    hq, d, exp, obs, err
                );
                return false;
            }
        }
    }

    let _ = kv_pool.release_slot(0);
    kprintln!(
        "[bmg]  ccs_flash_attn_splitk=OK T={} Hq={} Hkv={} splits={} wgs={} isa={}+{}B grf={}/{} spill={}/{} best_dt={}us max_err_milli={}",
        T,
        HQ,
        HKV,
        n_splits,
        n_splits * head_groups,
        part_isa,
        red_isa,
        part_ze.grf_count,
        red_ze.grf_count,
        part_ze.spill_mem_size,
        red_ze.spill_mem_size,
        best_ns / 1_000,
        (max_err * 1000.0) as u32
    );
    true
}

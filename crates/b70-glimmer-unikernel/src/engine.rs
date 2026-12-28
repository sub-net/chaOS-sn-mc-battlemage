//! 52-layer Meta Muse Glimmer 1.5 30B NVFP4 (`CHGL4NV4` v1) + DFlash-2 `B=16` Speculative Engine
//! on Xe2 `CcsRuntime` (Intel Arc Pro B60 24 GiB `BMG-G21` with or without ReBAR & B70 32 GiB `BMG-G31`).

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use chaos::bmg::ccs::CcsError;
use glimmer_proto::{
    BatchSlotResp, DF_BLOCK_SIZE, DF_CONV_PROJ_DIM, DF_KV_DIM, DF_KV_RING_BYTES,
    DF_KV_RING_LAYER_BYTES, DF_NUM_DRAFTS, DF_NUM_LAYERS, DF_Q_DIM, DF_QKV_DIM, GATE_UP_DIM,
    GPU_VA_KV_BASE, GPU_VA_SCRATCH_BASE, GPU_VA_WEIGHTS_BASE, GPU_VA_WEIGHTS_UC_BASE,
    GlimmerHeader, HIDDEN_SIZE,
    INTERMEDIATE_SIZE, KV_ROW_BYTES, KV_ROW_BYTES_Q8, LAYER_KIND_SWA, MAX_KV_SLOTS,
    MAX_PREFILL_BATCH,
    POST_NORM_EPS, Q_DIM, QK_ATTN_SCALE_LOG2E, QKVG_DIM, RMS_NORM_EPS, ROPE_INV_STEP_500K,
    SWA_KV_BYTES, SWA_RING_SLOTS, SWA_WINDOW, SamplingConfig, VRAM_SCRATCH_BASE, kslot, scratch,
};
use inference::select_gqa_splitk_splits;

use crate::gpu_exec::{GpuExec, ceil_div, pack_u32x2};

#[inline]
pub(crate) const fn scr_va(off: u64) -> u64 {
    GPU_VA_SCRATCH_BASE + off
}

#[inline]
pub(crate) const fn wt_va(off: u64) -> u64 {
    GPU_VA_WEIGHTS_BASE + off
}

static USE_UC_WEIGHTS: AtomicBool = AtomicBool::new(true);
/// Calibrated DFlash-2 CandidateSelector logit scale (`β = 0.5` Gumbel sharpening) for Zero-Entropy
/// coupled Gumbel-Max drafting at `T > 0`: compensates for 5-layer drafter entropy vs 52-layer target
/// (live B70 `T=1.0` sweep: beats greedy on both math prompts + `+22.5%` on high-entropy haiku).
pub(crate) const DF_ZE_OUT_MULT: f32 = 2.0;

#[inline]
pub fn set_use_uc_weights(enabled: bool) {
    USE_UC_WEIGHTS.store(enabled, Ordering::Relaxed);
}

#[inline]
pub(crate) fn wt_uc_va(off: u64) -> u64 {
    if USE_UC_WEIGHTS.load(Ordering::Relaxed) {
        GPU_VA_WEIGHTS_UC_BASE + off
    } else {
        GPU_VA_WEIGHTS_BASE + off
    }
}

static ACTIVE_KV_BASE_VA: AtomicU64 = AtomicU64::new(GPU_VA_KV_BASE);
static ACTIVE_TOKEN_COUNTS_OFF: AtomicU64 = AtomicU64::new(scratch::TOKEN_COUNTS);
static SLOT_KV_BYTES_STORED: AtomicU64 = AtomicU64::new(0);
static HAS_GQA_M128_XMX: AtomicBool = AtomicBool::new(false);
static HAS_KV_Q8_KERNELS: AtomicBool = AtomicBool::new(false);
static USE_KV_Q8: AtomicBool = AtomicBool::new(false);
static HAS_TREE_KERNELS: AtomicBool = AtomicBool::new(false);
static USE_TREE_DRAFT: AtomicBool = AtomicBool::new(true);

pub fn set_has_tree_kernels(v: bool) {
    HAS_TREE_KERNELS.store(v, Ordering::Relaxed);
}

pub fn set_use_tree_draft(v: bool) {
    USE_TREE_DRAFT.store(v, Ordering::Relaxed);
}

#[inline]
pub(crate) fn use_tree_draft() -> bool {
    HAS_TREE_KERNELS.load(Ordering::Relaxed) && USE_TREE_DRAFT.load(Ordering::Relaxed)
}

#[inline]
pub fn set_has_gqa_m128_xmx(loaded: bool) {
    HAS_GQA_M128_XMX.store(loaded, Ordering::Relaxed);
}

#[inline]
pub(crate) fn has_gqa_m128_xmx() -> bool {
    HAS_GQA_M128_XMX.load(Ordering::Relaxed)
}

#[inline]
pub fn set_has_kv_q8_kernels(loaded: bool) {
    HAS_KV_Q8_KERNELS.store(loaded, Ordering::Relaxed);
}

#[inline]
pub fn has_kv_q8_kernels() -> bool {
    HAS_KV_Q8_KERNELS.load(Ordering::Relaxed)
}

#[inline]
pub fn set_use_kv_q8(enabled: bool) {
    USE_KV_Q8.store(enabled, Ordering::Relaxed);
}

#[inline]
pub(crate) fn use_kv_q8() -> bool {
    USE_KV_Q8.load(Ordering::Relaxed)
}

#[inline]
fn global_kv_row_bytes() -> u64 {
    if use_kv_q8() {
        KV_ROW_BYTES_Q8 as u64
    } else {
        KV_ROW_BYTES as u64
    }
}

/// Dispatch the `Q_TILE=128, K_TILE=32` pipelined native BF16 XMX GQA prefill kernel
/// (`b > 16`, `b <= 128`) with core-balanced Split-K (`n_splits=5` on 20-core B60 at `>=4K` ctx
/// for exact 4-wave balance, `n_splits=2` on 32-core B70 / SWA-2048 for 100% 2-WG/core occupancy).
/// Routes Global-NoPE layers to `GQA_M128_XMX_Q8` when `bmg_kv_q8=1`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_gqa_prefill_m128(
    gpu: &mut GpuExec<'_>,
    kv_va: u64,
    base_pos: u32,
    b: u32,
    is_swa: u32,
    max_seq_len: u32,
    eff_len: u32,
    xe_cores: u32,
) -> Result<(), CcsError> {
    let q8_global = is_swa == 0 && use_kv_q8();
    let kslot_m128 = if q8_global { kslot::GQA_M128_XMX_Q8 } else { kslot::GQA_M128_XMX };
    let win_or_seq = if q8_global { max_seq_len } else { SWA_WINDOW as u32 };
    let m128_splits = if eff_len < 512 {
        1u32
    } else if xe_cores <= 24 {
        if eff_len >= 4096 { 5u32 } else { 2u32 }
    } else {
        2u32
    };
    if m128_splits > 1 {
        gpu.push_op(
            kslot_m128,
            [32, 1, m128_splits],
            &[
                scr_va(scratch::GATE_UP),
                scr_va(scratch::Q_ROT),
                kv_va,
                scr_va(scratch::QKVG),
                pack_u32x2(base_pos, is_swa | 2),
                pack_u32x2(win_or_seq, QK_ATTN_SCALE_LOG2E.to_bits()),
                pack_u32x2(b, m128_splits),
            ],
        )?;
        gpu.push_op(
            kslot::GQA_REDUCE_GATE,
            [4, b, 1],
            &[
                scr_va(scratch::X_F16),
                scr_va(scratch::GATE_UP),
                scr_va(scratch::QKVG),
                pack_u32x2(m128_splits | (1u32 << 31), b),
            ],
        )?;
    } else {
        gpu.push_op(
            kslot_m128,
            [32, ceil_div(b, 128), 1],
            &[
                scr_va(scratch::X_F16),
                scr_va(scratch::Q_ROT),
                kv_va,
                scr_va(scratch::QKVG),
                pack_u32x2(base_pos, is_swa | 2),
                pack_u32x2(win_or_seq, QK_ATTN_SCALE_LOG2E.to_bits()),
                b as u64,
            ],
        )?;
    }
    Ok(())
}

#[inline]
pub fn set_active_kv_slot(slot_id: usize, slot_kv_bytes: u64) {
    SLOT_KV_BYTES_STORED.store(slot_kv_bytes, Ordering::Relaxed);
    ACTIVE_KV_BASE_VA.store(
        GPU_VA_KV_BASE + (slot_id as u64) * slot_kv_bytes,
        Ordering::Relaxed,
    );
    ACTIVE_TOKEN_COUNTS_OFF.store(scratch::token_counts_off(slot_id), Ordering::Relaxed);
}

#[inline]
pub(crate) fn slot_kv_base_va(slot_id: usize) -> u64 {
    GPU_VA_KV_BASE + (slot_id as u64) * SLOT_KV_BYTES_STORED.load(Ordering::Relaxed)
}

#[inline]
pub(crate) fn swa_layer_va_for(slot_id: usize, swa_idx: u32) -> u64 {
    slot_kv_base_va(slot_id) + (swa_idx as u64) * ((SWA_RING_SLOTS * KV_ROW_BYTES) as u64)
}

#[inline]
pub(crate) fn global_layer_va_for(slot_id: usize, global_idx: u32, max_seq_len: u32) -> u64 {
    slot_kv_base_va(slot_id)
        + SWA_KV_BYTES
        + DF_KV_RING_BYTES
        + (global_idx as u64) * ((max_seq_len as u64) * global_kv_row_bytes())
}

#[inline]
pub(crate) fn token_counts_va_for(slot_id: usize) -> u64 {
    scr_va(scratch::token_counts_off(slot_id))
}

#[inline]
pub(crate) fn active_token_counts_va() -> u64 {
    scr_va(ACTIVE_TOKEN_COUNTS_OFF.load(Ordering::Relaxed))
}

/// One active user slot inside a multi-slot continuous-batching GPU step (`total_b <= 16`).
#[derive(Clone, Copy)]
pub struct BatchUserPlan {
    pub slot_idx: usize,
    pub seq_pos: u32,
    pub anchor_tok: u32,
    pub row_off: u32,
    pub len: u32,
    pub max_emit: usize,
    pub want_df_taps: bool,
    pub inv_temp: f32,
    pub sampling: SamplingConfig,
    pub rng_seed: u64,
}

#[inline]
pub(crate) fn swa_layer_va(swa_idx: u32) -> u64 {
    ACTIVE_KV_BASE_VA.load(Ordering::Relaxed)
        + (swa_idx as u64) * ((SWA_RING_SLOTS * KV_ROW_BYTES) as u64)
}

#[inline]
pub(crate) fn df_ring_layer_va(dl: u32) -> u64 {
    ACTIVE_KV_BASE_VA.load(Ordering::Relaxed)
        + SWA_KV_BYTES
        + (dl as u64) * DF_KV_RING_LAYER_BYTES
}

#[inline]
pub(crate) fn global_layer_va(global_idx: u32, max_seq_len: u32) -> u64 {
    ACTIVE_KV_BASE_VA.load(Ordering::Relaxed)
        + SWA_KV_BYTES
        + DF_KV_RING_BYTES
        + (global_idx as u64) * ((max_seq_len as u64) * global_kv_row_bytes())
}

#[inline]
pub fn has_dflash2(hdr: &GlimmerHeader) -> bool {
    (hdr.flags & glimmer_proto::FLAG_HAS_DFLASH2) != 0 && hdr.dflash2.present != 0
}

fn push_f32_to_f16(
    gpu: &mut GpuExec<'_>,
    out_f16_va: u64,
    in_f32_va: u64,
    total_elems: u32,
    x_pre: f32,
) -> Result<(), CcsError> {
    gpu.push_op(
        kslot::F32_TO_F16,
        [ceil_div(total_elems, 1024), 1, 1],
        &[out_f16_va, in_f32_va, pack_u32x2(total_elems, x_pre.to_bits())],
    )
}

fn push_linear_m16_pre(
    gpu: &mut GpuExec<'_>,
    out_va: u64,
    x_va: u64,
    w_data_off: u64,
    w_scale_off: u64,
    w_s2: f32,
    m: u32,
    n: u32,
    k: u32,
    split_k: u32,
    x_pre: f32,
) -> Result<(), CcsError> {
    push_f32_to_f16(gpu, scr_va(scratch::X_F16), x_va, m * k, x_pre)?;
    let w_s2_eff = w_s2 / x_pre;
    // Live B70 A/B: `PAT_IDX_VRAM_UC` on `w_data` (+ WB `w_scale`) beats WB by -18 us on large
    // 1-use matrices (`w_down`, `w_gu`, `df.fc`: `n * k >= 64M`), while small matrices (`w_qkv`, `w_o`)
    // benefit from L2 residency across split-K slices.
    let data_va = if (n as u64) * (k as u64) >= 64 * 1024 * 1024 {
        wt_uc_va(w_data_off)
    } else {
        wt_va(w_data_off)
    };
    let desc = [
        out_va,
        scr_va(scratch::X_F16),
        data_va,
        wt_va(w_scale_off),
        pack_u32x2(m, n),
        pack_u32x2(k, w_s2_eff.to_bits()),
        split_k as u64,
    ];
    if split_k >= 2 && (n % 256) == 0 && (k / split_k) % 64 == 0 {
        gpu.push_op(kslot::NVFP4_GEMM_M16_256, [ceil_div(n, 256), split_k, 1], &desc)
    } else {
        gpu.push_op(kslot::NVFP4_GEMM_M16, [ceil_div(n, 128), split_k, 1], &desc)
    }
}

fn push_m16_gate_up_swiglu_f16(
    gpu: &mut GpuExec<'_>,
    out_f16_va: u64,
    x_f16_va: u64,
    w_data_off: u64,
    w_scale_off: u64,
    w_s2: f32,
    m: u32,
    inter: u32,
    k: u32,
) -> Result<(), CcsError> {
    gpu.push_op(
        kslot::NVFP4_M16_GATE_UP_SWIGLU,
        [ceil_div(inter, 128), 1, 1],
        &[
            out_f16_va,
            x_f16_va,
            wt_uc_va(w_data_off),
            wt_va(w_scale_off),
            pack_u32x2(m, inter),
            pack_u32x2(k, w_s2.to_bits()),
        ],
    )
}

/// Dispatch any `M >= 1` NVFP4 linear directly from an already-packed FP16 input buffer (`x_f16_va`),
/// avoiding any separate `gl_f32_to_f16` kernel launch or `PIPE_CONTROL` barrier!
#[allow(clippy::too_many_arguments)]
fn push_linear_f16_sk_ex(
    gpu: &mut GpuExec<'_>,
    out_va: u64,
    x_f16_va: u64,
    w_data_off: u64,
    w_scale_off: u64,
    w_s2: f32,
    m: u32,
    n: u32,
    k: u32,
    split_k: u32,
    no_barrier: bool,
) -> Result<(), CcsError> {
    let data_va = if (n as u64) * (k as u64) >= 64 * 1024 * 1024 {
        wt_uc_va(w_data_off)
    } else {
        wt_va(w_data_off)
    };
    let (slot, grid, desc) = if m <= 2 {
        let grid_x = ceil_div(n, 256);
        let desc = [
            out_va,
            x_f16_va,
            data_va,
            wt_va(w_scale_off),
            pack_u32x2(n, k),
            pack_u32x2(w_s2.to_bits(), grid_x),
            pack_u32x2(split_k, m),
        ];
        (kslot::NVFP4_MATVEC, [grid_x, m, split_k], desc)
    } else if m <= 16 {
        let desc = [
            out_va,
            x_f16_va,
            data_va,
            wt_va(w_scale_off),
            pack_u32x2(m, n),
            pack_u32x2(k, w_s2.to_bits()),
            split_k as u64,
        ];
        // Live B70 A/B: `128N` beats `256N` on short-K `w_o` (`K=4096`),
        // while `256N` 2-tile-reuse beats `128N` on all `K >= 6656` projections (`w_qkvg`, `w_down`, `df.w_qkv`, `df.w_kv`)!
        let can_256 = split_k >= 2 && (n % 256) == 0 && (k / split_k) % 64 == 0;
        let can_128 = (n % 128) == 0 && (k / split_k) % 128 == 0;
        if can_128 && (k <= 4096 || !can_256) {
            (kslot::NVFP4_GEMM_M16, [ceil_div(n, 128), split_k, 1], desc)
        } else if can_256 {
            (kslot::NVFP4_GEMM_M16_256, [ceil_div(n, 256), split_k, 1], desc)
        } else {
            (kslot::NVFP4_GEMM_M16, [ceil_div(n, 128), split_k, 1], desc)
        }
    } else if (n >= 8_192 || (n >= 6_656 && k >= 16_384))
        && (n % 256) == 0
        && (k / split_k) % 64 == 0
    {
        let desc = [
            out_va,
            x_f16_va,
            wt_va(w_data_off),
            wt_va(w_scale_off),
            pack_u32x2(m, n),
            pack_u32x2(k, w_s2.to_bits()),
            split_k as u64,
        ];
        (
            kslot::NVFP4_GEMM_PREFILL_256,
            [ceil_div(m, 128), ceil_div(n, 256), split_k],
            desc,
        )
    } else {
        let desc = [
            out_va,
            x_f16_va,
            wt_va(w_data_off),
            wt_va(w_scale_off),
            pack_u32x2(m, n),
            pack_u32x2(k, w_s2.to_bits()),
            split_k as u64,
        ];
        (
            kslot::NVFP4_GEMM_PREFILL,
            [ceil_div(m, 128), ceil_div(n, 128), split_k],
            desc,
        )
    };
    if no_barrier {
        gpu.push_op_nobarrier(slot, grid, &desc)
    } else {
        gpu.push_op(slot, grid, &desc)
    }
}

#[allow(clippy::too_many_arguments)]
fn push_linear_f16_sk(
    gpu: &mut GpuExec<'_>,
    out_va: u64,
    x_f16_va: u64,
    w_data_off: u64,
    w_scale_off: u64,
    w_s2: f32,
    m: u32,
    n: u32,
    k: u32,
    split_k: u32,
) -> Result<(), CcsError> {
    push_linear_f16_sk_ex(gpu, out_va, x_f16_va, w_data_off, w_scale_off, w_s2, m, n, k, split_k, false)
}

enum TokInput<'a> {
    Host(&'a [u32]),
    Vram { va: u64, len: usize },
}

/// Run the 52-layer target transformer body on `tok_input` (length `1..=MAX_PREFILL_BATCH`).
/// When `capture_taps` is true, copies post-layer `RES` at `hdr.dflash2.target_layers` into `DF_TAPS`.
#[allow(clippy::too_many_arguments)]
fn push_target_body(
    gpu: &mut GpuExec<'_>,
    hdr: &GlimmerHeader,
    tok_input: TokInput<'_>,
    base_pos: u32,
    max_seq_len: u32,
    need_final_norm: bool,
    capture_taps: bool,
    final_f16: bool,
    tree_mode: bool,
) -> Result<(), CcsError> {
    let (tok_va, b) = match tok_input {
        TokInput::Host(tok_ids) => {
            let mut tok_bytes = [0u8; MAX_PREFILL_BATCH * 4];
            for (i, &t) in tok_ids.iter().enumerate() {
                tok_bytes[i * 4..i * 4 + 4].copy_from_slice(&t.to_le_bytes());
            }
            gpu.rt
                .write_vram_bytes(VRAM_SCRATCH_BASE + scratch::TOK_IDS, &tok_bytes[..tok_ids.len() * 4])?;
            (scr_va(scratch::TOK_IDS), tok_ids.len() as u32)
        }
        TokInput::Vram { va, len } => (va, len as u32),
    };
    let use_xmx_attn = b >= 3;

    let n_layers = hdr.num_layers as usize;
    let h = HIDDEN_SIZE as u32;
    let inter = INTERMEDIATE_SIZE as u32;
    let q_dim = Q_DIM as u32;
    let qkvg_dim = QKVG_DIM as u32;
    let xe_cores = gpu.rt.xe_cores();

    // 1. Embed lookup + scaleless RMSNorm -> `RES`, then layer-0 `in_norm` -> FP16 `X_F16` (ALL batch sizes!).
    gpu.push_op(
        kslot::EMBED_LOOKUP,
        [b, 1, 1],
        &[
            scr_va(scratch::RES),
            tok_va,
            wt_va(hdr.embed_data_off),
            wt_va(hdr.embed_scale_off),
            pack_u32x2(hdr.embed_s2.to_bits(), 1),
            pack_u32x2(h, hdr.vocab_size),
        ],
    )?;
    gpu.push_op(
        kslot::RMS_NORM,
        [b, 1, 1],
        &[
            scr_va(scratch::X_F16),
            scr_va(scratch::RES),
            wt_va(hdr.layers[0].in_norm),
            pack_u32x2(h, RMS_NORM_EPS.to_bits()),
            pack_u32x2((1u32 << 31) | 1u32, 0),
        ],
    )?;

    // 2. 52 dense hybrid SWA-2048 / Global-NoPE transformer layers (100% direct FP16 body, ZERO `F32_TO_F16`!).
    // `B<=2` uses `qkvg_sk=4` (`272` WGs = 100% occ) & `down_sk=6` (`312` WGs = 97.5% wave balance on B70 & B60!).
    let qkvg_sk = if b <= 16 { 4u32 } else { 1u32 };
    for li in 0..n_layers {
        let l = &hdr.layers[li];
        let is_swa = if l.layer_kind == LAYER_KIND_SWA { 1u32 } else { 0u32 };
        let kv_va = if is_swa != 0 {
            swa_layer_va(l.kv_layer_idx)
        } else {
            global_layer_va(l.kv_layer_idx, max_seq_len)
        };

        push_linear_f16_sk(
            gpu,
            scr_va(scratch::QKVG),
            scr_va(scratch::X_F16),
            l.w_qkvg_data,
            l.w_qkvg_scale,
            l.w_qkvg_s2,
            b,
            qkvg_dim,
            h,
            qkvg_sk,
        )?;

        let q8_global = is_swa == 0 && use_kv_q8();
        let qk_slot = if q8_global { kslot::QK_NORM_ROPE_KV_Q8 } else { kslot::QK_NORM_ROPE_KV };
        let win_or_seq = if q8_global { max_seq_len } else { SWA_WINDOW as u32 };
        let qk_tree = tree_mode && is_swa != 0;
        let qk_flags = is_swa | if qk_tree { 2u32 } else { 0u32 };
        if qk_tree {
            gpu.push_op(
                qk_slot,
                [34, b, 1],
                &[
                    scr_va(scratch::Q_ROT),
                    kv_va,
                    scr_va(scratch::QKVG),
                    pack_u32x2(base_pos, qk_flags),
                    pack_u32x2(win_or_seq, ROPE_INV_STEP_500K.to_bits()),
                    pack_u32x2(RMS_NORM_EPS.to_bits(), qkvg_sk),
                    if qkvg_sk > 1 { (b * qkvg_dim) as u64 } else { 0u64 },
                    scr_va(scratch::DF_TREE_DEPTH),
                ],
            )?;
        } else if qkvg_sk > 1 {
            gpu.push_op(
                qk_slot,
                [34, b, 1],
                &[
                    scr_va(scratch::Q_ROT),
                    kv_va,
                    scr_va(scratch::QKVG),
                    pack_u32x2(base_pos, is_swa),
                    pack_u32x2(win_or_seq, ROPE_INV_STEP_500K.to_bits()),
                    pack_u32x2(RMS_NORM_EPS.to_bits(), qkvg_sk),
                    (b * qkvg_dim) as u64,
                ],
            )?;
        } else {
            gpu.push_op(
                qk_slot,
                [34, b, 1],
                &[
                    scr_va(scratch::Q_ROT),
                    kv_va,
                    scr_va(scratch::QKVG),
                    pack_u32x2(base_pos, is_swa),
                    pack_u32x2(win_or_seq, ROPE_INV_STEP_500K.to_bits()),
                    RMS_NORM_EPS.to_bits() as u64,
                ],
            )?;
        }

        if b == 1 {
            let eff_len = if is_swa != 0 {
                (base_pos + 1).min(SWA_WINDOW as u32)
            } else {
                base_pos + 1
            };
            let n_splits = select_gqa_splitk_splits(eff_len, 32, xe_cores);
            if n_splits <= 1 && !q8_global {
                gpu.push_op(
                    kslot::GQA_PREFILL,
                    [4, 1, 1],
                    &[
                        scr_va(scratch::X_F16),
                        scr_va(scratch::Q_ROT),
                        kv_va,
                        scr_va(scratch::QKVG),
                        pack_u32x2(base_pos, is_swa | 2),
                        pack_u32x2(SWA_WINDOW as u32, QK_ATTN_SCALE_LOG2E.to_bits()),
                    ],
                )?;
            } else {
                let sp = n_splits.max(1);
                let part_slot = if q8_global { kslot::GQA_SPLITK_PART_Q8 } else { kslot::GQA_SPLITK_PART };
                gpu.push_op(
                    part_slot,
                    [sp * 4, 1, 1],
                    &[
                        scr_va(scratch::GQA_PART),
                        scr_va(scratch::Q_ROT),
                        kv_va,
                        pack_u32x2(base_pos, is_swa),
                        pack_u32x2(win_or_seq, sp),
                        QK_ATTN_SCALE_LOG2E.to_bits() as u64,
                    ],
                )?;
                gpu.push_op(
                    kslot::GQA_REDUCE_GATE,
                    [4, 1, 1],
                    &[
                        scr_va(scratch::X_F16),
                        scr_va(scratch::GQA_PART),
                        scr_va(scratch::QKVG),
                        (sp | (1u32 << 31)) as u64,
                    ],
                )?;
            }
        } else if use_xmx_attn || q8_global {
            let eff_len = if is_swa != 0 {
                (base_pos + b).min(SWA_WINDOW as u32)
            } else {
                base_pos + b
            };
            if b > 16 && has_gqa_m128_xmx() {
                push_gqa_prefill_m128(gpu, kv_va, base_pos, b, is_swa, max_seq_len, eff_len, xe_cores)?;
            } else {
                let m16_slot = if q8_global { kslot::GQA_M16_XMX_Q8 } else { kslot::GQA_M16_XMX };
                let gqa_m16_splits = if b <= 16 && eff_len >= 512 {
                    if xe_cores <= 24 {
                        if eff_len >= 4096 { 10u32 } else { 5u32 }
                    } else if eff_len >= 2048 {
                        8u32
                    } else {
                        4u32
                    }
                } else {
                    1u32
                };
                let m16_flags = is_swa | 2u32 | if tree_mode { 4u32 } else { 0u32 };
                if gqa_m16_splits > 1 {
                    if tree_mode {
                        gpu.push_op(
                            m16_slot,
                            [32, 1, gqa_m16_splits],
                            &[
                                scr_va(scratch::GATE_UP),
                                scr_va(scratch::Q_ROT),
                                kv_va,
                                scr_va(scratch::QKVG),
                                pack_u32x2(base_pos, m16_flags),
                                pack_u32x2(win_or_seq, QK_ATTN_SCALE_LOG2E.to_bits()),
                                pack_u32x2(b, gqa_m16_splits),
                                scr_va(scratch::DF_TREE_ANC_MASK),
                                scr_va(scratch::DF_TREE_DEPTH),
                            ],
                        )?;
                    } else {
                        gpu.push_op(
                            m16_slot,
                            [32, 1, gqa_m16_splits],
                            &[
                                scr_va(scratch::GATE_UP),
                                scr_va(scratch::Q_ROT),
                                kv_va,
                                scr_va(scratch::QKVG),
                                pack_u32x2(base_pos, m16_flags),
                                pack_u32x2(win_or_seq, QK_ATTN_SCALE_LOG2E.to_bits()),
                                pack_u32x2(b, gqa_m16_splits),
                            ],
                        )?;
                    }
                    gpu.push_op(
                        kslot::GQA_REDUCE_GATE,
                        [4, b, 1],
                        &[
                            scr_va(scratch::X_F16),
                            scr_va(scratch::GATE_UP),
                            scr_va(scratch::QKVG),
                            pack_u32x2(gqa_m16_splits | (1u32 << 31), b),
                        ],
                    )?;
                } else if tree_mode {
                    gpu.push_op(
                        m16_slot,
                        [32, ceil_div(b, 16), 1],
                        &[
                            scr_va(scratch::X_F16),
                            scr_va(scratch::Q_ROT),
                            kv_va,
                            scr_va(scratch::QKVG),
                            pack_u32x2(base_pos, m16_flags),
                            pack_u32x2(win_or_seq, QK_ATTN_SCALE_LOG2E.to_bits()),
                            b as u64,
                            scr_va(scratch::DF_TREE_ANC_MASK),
                            scr_va(scratch::DF_TREE_DEPTH),
                        ],
                    )?;
                } else {
                    gpu.push_op(
                        m16_slot,
                        [32, ceil_div(b, 16), 1],
                        &[
                            scr_va(scratch::X_F16),
                            scr_va(scratch::Q_ROT),
                            kv_va,
                            scr_va(scratch::QKVG),
                            pack_u32x2(base_pos, m16_flags),
                            pack_u32x2(win_or_seq, QK_ATTN_SCALE_LOG2E.to_bits()),
                            b as u64,
                        ],
                    )?;
                }
            }
        } else {
            gpu.push_op(
                kslot::GQA_PREFILL,
                [4, b, 1],
                &[
                    scr_va(scratch::X_F16),
                    scr_va(scratch::Q_ROT),
                    kv_va,
                    scr_va(scratch::QKVG),
                    pack_u32x2(base_pos, is_swa | 2),
                    pack_u32x2(SWA_WINDOW as u32, QK_ATTN_SCALE_LOG2E.to_bits()),
                ],
            )?;
        }

        let wo_sk = if b <= 16 { 4u32 } else { 2u32 };
        push_linear_f16_sk(
            gpu,
            scr_va(scratch::SPLIT_DELTA),
            scr_va(scratch::X_F16),
            l.w_o_data,
            l.w_o_scale,
            l.w_o_s2,
            b,
            h,
            q_dim,
            wo_sk,
        )?;

        gpu.push_op(
            kslot::POST_ADD_PRE_NORM,
            [b, 1, 1],
            &[
                scr_va(scratch::RES),
                scr_va(scratch::X_F16),
                scr_va(scratch::SPLIT_DELTA),
                wt_va(l.post_attn_norm),
                wt_va(l.pre_ffn_norm),
                pack_u32x2(h, 2),
                pack_u32x2(POST_NORM_EPS.to_bits(), RMS_NORM_EPS.to_bits()),
                pack_u32x2(wo_sk, b * h),
            ],
        )?;

        let (down_sk, down_part_va) = if b <= 16 {
            (6u32, scr_va(scratch::SPLIT_DELTA))
        } else {
            // Prefill uses fused `NVFP4_PREFILL_GATE_UP_SWIGLU -> FFN_ACT`, leaving the 20 MiB `GATE_UP`
            // slot free for 4-way Split-K (`4 * 128 * 6656 * 4 = 13.0 MiB <= 20 MiB`, `104` 256N WGs!).
            (4u32, scr_va(scratch::GATE_UP))
        };
        if b <= 2 {
            let gu_grid = ceil_div(inter, 128);
            gpu.push_op(
                kslot::NVFP4_GATE_UP_SWIGLU,
                [gu_grid, b, 1],
                &[
                    scr_va(scratch::FFN_ACT),
                    scr_va(scratch::X_F16),
                    wt_va(l.w_gu_data),
                    wt_va(l.w_gu_scale),
                    pack_u32x2(inter, h),
                    pack_u32x2(l.w_gu_s2.to_bits(), gu_grid),
                ],
            )?;
            push_linear_f16_sk(
                gpu,
                down_part_va,
                scr_va(scratch::FFN_ACT),
                l.w_down_data,
                l.w_down_scale,
                l.w_down_s2,
                b,
                h,
                inter,
                down_sk,
            )?;
        } else if b <= 16 {
            push_m16_gate_up_swiglu_f16(
                gpu,
                scr_va(scratch::FFN_ACT),
                scr_va(scratch::X_F16),
                l.w_gu_data,
                l.w_gu_scale,
                l.w_gu_s2,
                b,
                inter,
                h,
            )?;
            push_linear_f16_sk(
                gpu,
                down_part_va,
                scr_va(scratch::FFN_ACT),
                l.w_down_data,
                l.w_down_scale,
                l.w_down_s2,
                b,
                h,
                inter,
                down_sk,
            )?;
        } else {
            // Fused 256-GRF prefill Gate+Up+SwiGLU -> FP16 `FFN_ACT` (eliminates 40.9 MB/layer GATE_UP round-trip!).
            gpu.push_op(
                kslot::NVFP4_PREFILL_GATE_UP_SWIGLU,
                [ceil_div(b, 128), ceil_div(inter, 128), 1],
                &[
                    scr_va(scratch::FFN_ACT),
                    scr_va(scratch::X_F16),
                    wt_va(l.w_gu_data),
                    wt_va(l.w_gu_scale),
                    pack_u32x2(b, inter),
                    pack_u32x2(h, l.w_gu_s2.to_bits()),
                ],
            )?;
            push_linear_f16_sk(
                gpu,
                down_part_va,
                scr_va(scratch::FFN_ACT),
                l.w_down_data,
                l.w_down_scale,
                l.w_down_s2,
                b,
                h,
                inter,
                down_sk,
            )?;
        }

        let (write_pre, pre_dst_va, next_norm_off) = if li + 1 < n_layers {
            (2u32, scr_va(scratch::X_F16), hdr.layers[li + 1].in_norm)
        } else if need_final_norm {
            // Always write FP16: `speculative_step` reads `X_F16`; `forward_chunk` stores into `NORM_OUT`
            // so `df_commit_taps` (which uses `X_F16` as scratch) cannot clobber it before `LM_HEAD_PART`!
            (
                2u32,
                if final_f16 { scr_va(scratch::X_F16) } else { scr_va(scratch::NORM_OUT) },
                hdr.final_norm_off,
            )
        } else {
            (0u32, scr_va(scratch::NORM_OUT), hdr.final_norm_off)
        };
        gpu.push_op(
            kslot::POST_ADD_PRE_NORM,
            [b, 1, 1],
            &[
                scr_va(scratch::RES),
                pre_dst_va,
                down_part_va,
                wt_va(l.post_ffn_norm),
                wt_va(next_norm_off),
                pack_u32x2(h, write_pre),
                pack_u32x2(POST_NORM_EPS.to_bits(), RMS_NORM_EPS.to_bits()),
                pack_u32x2(down_sk, b * h),
            ],
        )?;

        if capture_taps {
            for (slot_idx, &tl) in hdr.dflash2.target_layers.iter().enumerate() {
                if li as u32 == tl {
                    let desc = [
                        scr_va(scratch::DF_TAPS),
                        scr_va(scratch::RES),
                        pack_u32x2(slot_idx as u32, h),
                    ];
                    // Overlaps `DF_TAP_COPY` (reads RES, writes DF_TAPS) with layer `li+1`'s
                    // `w_qkvg` (reads X_F16, writes QKVG) — zero hazard, eliminates 5 barriers!
                    if li + 1 < n_layers {
                        gpu.push_op_nobarrier(kslot::DF_TAP_COPY, [b, 1, 1], &desc)?;
                    } else {
                        gpu.push_op(kslot::DF_TAP_COPY, [b, 1, 1], &desc)?;
                    }
                }
            }
        }

        // Flush after each global-attention layer (every 4 layers) during long-context prefill
        // so individual CCS0 submissions stay bounded even at 85K-128K context.
        if b > 16 && base_pos >= 8192 && is_swa == 0 && li + 1 < n_layers {
            gpu.flush()?;
        }
    }

    Ok(())
}

/// Commit `count` rows (`1..=MAX_PREFILL_BATCH`) from `DF_TAPS[0..count]` starting at sequence
/// position `base_pos` into DFlash-2's 5-layer lossless BF16 KV ring (`DF_TAPS -> fc -> hidden_norm -> 5L KV`).
pub fn df_commit_taps(
    gpu: &mut GpuExec<'_>,
    hdr: &GlimmerHeader,
    count: u32,
    base_pos: u32,
) -> Result<(), CcsError> {
    if count == 0 || !has_dflash2(hdr) {
        return Ok(());
    }
    df_commit_taps_dfh(gpu, &hdr.dflash2, count, base_pos)
}

pub(crate) fn df_commit_taps_dfh(
    gpu: &mut GpuExec<'_>,
    dfh: &glimmer_proto::GlimmerDFlash2Offsets,
    count: u32,
    base_pos: u32,
) -> Result<(), CcsError> {
    df_commit_taps_dfh_at(
        gpu,
        dfh,
        ACTIVE_KV_BASE_VA.load(Ordering::Relaxed),
        scr_va(scratch::DF_TAPS),
        count,
        base_pos,
    )
}

pub(crate) fn df_commit_taps_dfh_at(
    gpu: &mut GpuExec<'_>,
    dfh: &glimmer_proto::GlimmerDFlash2Offsets,
    kv_slot_base_va: u64,
    taps_in_va: u64,
    count: u32,
    base_pos: u32,
) -> Result<(), CcsError> {
    if count == 0 || dfh.present == 0 {
        return Ok(());
    }
    let h = HIDDEN_SIZE as u32;
    let taps_k = h * 5;
    let kv_out = (2 * DF_KV_DIM) as u32; // 2048
    let kv_row_data_off = (DF_Q_DIM as u64) * ((HIDDEN_SIZE / 2) as u64);
    let kv_row_scale_off = (DF_Q_DIM as u64) * ((HIDDEN_SIZE / 16) as u64);

    // For prefill chunks (`count > 16`), run ONE `NVFP4_GEMM_PREFILL` (`x_pre = 1/64`, `sk = 1`) + ONE `RMS_NORM`
    // instead of up to 8 serial `m=16` slices (`24` launches -> `3` launches!).
    // For `count <= 16`, use `sk = 5` with `x_pre = 1/64` so un-normed layer-49 outliers never overflow FP16 DPAS.
    if count > 16 {
        let x_pre = 1.0f32 / 64.0f32;
        push_f32_to_f16(gpu, scr_va(scratch::X_F16), taps_in_va, count * taps_k, x_pre)?;
        let w_s2_eff = dfh.fc_s2 / x_pre;
        gpu.push_op(
            kslot::NVFP4_GEMM_PREFILL,
            [ceil_div(count, 128), ceil_div(h, 128), 1],
            &[
                scr_va(scratch::DF_CTX_SPLIT),
                scr_va(scratch::X_F16),
                wt_va(dfh.fc_data),
                wt_va(dfh.fc_scale),
                pack_u32x2(count, h),
                pack_u32x2(taps_k, w_s2_eff.to_bits()),
                1u64,
            ],
        )?;
        gpu.push_op(
            kslot::RMS_NORM,
            [count, 1, 1],
            &[
                scr_va(scratch::DF_CTX),
                scr_va(scratch::DF_CTX_SPLIT),
                wt_va(dfh.hidden_norm),
                pack_u32x2(h, RMS_NORM_EPS.to_bits()),
                pack_u32x2((1u32 << 31) | 1u32, count * h),
            ],
        )?;
    } else {
        let ctx_va = scr_va(scratch::DF_CTX);
        push_linear_m16_pre(
            gpu,
            scr_va(scratch::DF_CTX_SPLIT),
            taps_in_va,
            dfh.fc_data,
            dfh.fc_scale,
            dfh.fc_s2,
            count,
            h,
            taps_k,
            5,
            1.0 / 64.0,
        )?;
        gpu.push_op(
            kslot::RMS_NORM,
            [count, 1, 1],
            &[
                ctx_va,
                scr_va(scratch::DF_CTX_SPLIT),
                wt_va(dfh.hidden_norm),
                pack_u32x2(h, RMS_NORM_EPS.to_bits()),
                pack_u32x2((1u32 << 31) | 5u32, count * h),
            ],
        )?;
    }

    // Project K|V for all 5 DFlash-2 layers concurrently into 5 disjoint slices of `GATE_UP`
    // (`5 x 1 MiB = 5 MiB <= 20 MiB` for `count<=16`, `5 x 4 MiB = 20 MiB` for `count<=128, sk=4`),
    // sharing L2-hot `DF_CTX` across 320 concurrent WGs and eliminating 8 of 10 `PIPE_CONTROL` barriers!
    let kv_sk = if count <= 2 {
        4u32
    } else if count <= 16 {
        8u32
    } else {
        4u32
    };
    let kv_slice_bytes: u64 = if count <= 16 { 1024 * 1024 } else { 4 * 1024 * 1024 };
    for dl in 0..DF_NUM_LAYERS {
        let dlo = &dfh.layers[dl];
        let qkv_va = scr_va(scratch::GATE_UP) + (dl as u64) * kv_slice_bytes;
        push_linear_f16_sk_ex(
            gpu,
            qkv_va,
            scr_va(scratch::DF_CTX),
            dlo.w_qkv_data + kv_row_data_off,
            dlo.w_qkv_scale + kv_row_scale_off,
            dlo.w_qkv_s2,
            count,
            kv_out,
            h,
            kv_sk,
            dl + 1 < DF_NUM_LAYERS,
        )?;
    }
    for dl in 0..DF_NUM_LAYERS {
        let dlo = &dfh.layers[dl];
        let ring_va = kv_slot_base_va + SWA_KV_BYTES + (dl as u64) * DF_KV_RING_LAYER_BYTES;
        let qkv_va = scr_va(scratch::GATE_UP) + (dl as u64) * kv_slice_bytes;
        let desc = [
            scr_va(scratch::DF_Q_ROT),
            scr_va(scratch::DF_K_BLK),
            scr_va(scratch::DF_V_BLK),
            ring_va,
            qkv_va,
            wt_va(dlo.q_norm),
            wt_va(dlo.k_norm),
            pack_u32x2(base_pos, 1),
            pack_u32x2(kv_out, ROPE_INV_STEP_500K.to_bits()),
            pack_u32x2(RMS_NORM_EPS.to_bits(), kv_sk),
            (count * kv_out) as u64,
        ];
        if dl + 1 < DF_NUM_LAYERS {
            gpu.push_op_nobarrier(kslot::DF_QK_ROPE_RING, [8, count, 1], &desc)?;
        } else {
            gpu.push_op(kslot::DF_QK_ROPE_RING, [8, count, 1], &desc)?;
        }
    }

    Ok(())
}

/// Batched DFlash-2 target tap commit across `1..=4` active users (`total_b <= 16`) in ONE single
/// `fc` (`110 MB`) + `RMS_NORM` + 5-layer `w_kv` (`34 MB`) GDDR6 weight pass, followed by concurrent
/// `no_barrier` per-slot `DF_QK_ROPE_RING` commits into each user's own `DF_KV_RING`!
pub(crate) fn df_commit_taps_batch(
    gpu: &mut GpuExec<'_>,
    dfh: &glimmer_proto::GlimmerDFlash2Offsets,
    plans: &[BatchUserPlan],
    accs: &[u32],
    total_b: u32,
) -> Result<(), CcsError> {
    if dfh.present == 0 || total_b == 0 {
        return Ok(());
    }
    let Some(last_ui) = plans
        .iter()
        .enumerate()
        .rev()
        .find(|&(ui, p)| p.want_df_taps && accs[ui] > 0)
        .map(|(ui, _)| ui)
    else {
        return Ok(());
    };

    let h = HIDDEN_SIZE as u32;
    let taps_k = h * 5;
    let kv_out = (2 * DF_KV_DIM) as u32; // 2048
    let kv_row_data_off = (DF_Q_DIM as u64) * ((HIDDEN_SIZE / 2) as u64);
    let kv_row_scale_off = (DF_Q_DIM as u64) * ((HIDDEN_SIZE / 16) as u64);

    push_linear_m16_pre(
        gpu,
        scr_va(scratch::DF_CTX_SPLIT),
        scr_va(scratch::DF_TAPS),
        dfh.fc_data,
        dfh.fc_scale,
        dfh.fc_s2,
        total_b,
        h,
        taps_k,
        5,
        1.0 / 64.0,
    )?;
    gpu.push_op(
        kslot::RMS_NORM,
        [total_b, 1, 1],
        &[
            scr_va(scratch::DF_CTX),
            scr_va(scratch::DF_CTX_SPLIT),
            wt_va(dfh.hidden_norm),
            pack_u32x2(h, RMS_NORM_EPS.to_bits()),
            pack_u32x2((1u32 << 31) | 5u32, total_b * h),
        ],
    )?;

    let kv_sk = if total_b <= 2 { 4u32 } else { 8u32 };
    const KV_SLICE_BYTES: u64 = 1024 * 1024; // 5 x 1 MiB = 5 MiB <= 20 MiB GATE_UP
    for dl in 0..DF_NUM_LAYERS {
        let dlo = &dfh.layers[dl];
        let qkv_base_va = scr_va(scratch::GATE_UP) + (dl as u64) * KV_SLICE_BYTES;
        push_linear_f16_sk_ex(
            gpu,
            qkv_base_va,
            scr_va(scratch::DF_CTX),
            dlo.w_qkv_data + kv_row_data_off,
            dlo.w_qkv_scale + kv_row_scale_off,
            dlo.w_qkv_s2,
            total_b,
            kv_out,
            h,
            kv_sk,
            dl + 1 < DF_NUM_LAYERS,
        )?;
    }
    for dl in 0..DF_NUM_LAYERS {
        let dlo = &dfh.layers[dl];
        let qkv_base_va = scr_va(scratch::GATE_UP) + (dl as u64) * KV_SLICE_BYTES;
        for (ui, p) in plans.iter().enumerate() {
            if !p.want_df_taps || accs[ui] == 0 {
                continue;
            }
            let ring_va = slot_kv_base_va(p.slot_idx) + SWA_KV_BYTES + (dl as u64) * DF_KV_RING_LAYER_BYTES;
            let qkv_va = qkv_base_va + (p.row_off as u64) * (kv_out as u64) * 4;
            let desc = [
                scr_va(scratch::DF_Q_ROT),
                scr_va(scratch::DF_K_BLK),
                scr_va(scratch::DF_V_BLK),
                ring_va,
                qkv_va,
                wt_va(dlo.q_norm),
                wt_va(dlo.k_norm),
                pack_u32x2(p.seq_pos, 1),
                pack_u32x2(kv_out, ROPE_INV_STEP_500K.to_bits()),
                pack_u32x2(RMS_NORM_EPS.to_bits(), kv_sk),
                (total_b * kv_out) as u64,
            ];
            let is_very_last = dl + 1 == DF_NUM_LAYERS && ui == last_ui;
            if !is_very_last {
                gpu.push_op_nobarrier(kslot::DF_QK_ROPE_RING, [8, accs[ui], 1], &desc)?;
            } else {
                gpu.push_op(kslot::DF_QK_ROPE_RING, [8, accs[ui], 1], &desc)?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn push_lm_head_m16_sample(
    gpu: &mut GpuExec<'_>,
    out_vals_va: u64,
    out_ids_va: u64,
    lm_grid: u32,
    b: u32,
    out_mult: f32,
    softcap: f32,
    inv_temp: f32,
    sampling: SamplingConfig,
    rng_seed: u64,
    base_pos: u32,
    tree_depth_va: u64,
) -> Result<(), CcsError> {
    let tok_counts_va = if sampling.has_penalties() {
        scr_va(ACTIVE_TOKEN_COUNTS_OFF.load(Ordering::Relaxed))
    } else {
        0u64
    };
    push_lm_head_m16_sample_ex(
        gpu,
        out_vals_va,
        out_ids_va,
        scr_va(scratch::DF_LM_PART_VALS),
        scr_va(scratch::DF_LM_PART_IDS),
        tok_counts_va,
        lm_grid,
        b,
        out_mult,
        softcap,
        inv_temp,
        sampling,
        rng_seed,
        base_pos,
        tree_depth_va,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn push_lm_head_m16_sample_at(
    gpu: &mut GpuExec<'_>,
    out_vals_va: u64,
    out_ids_va: u64,
    part_vals_va: u64,
    part_ids_va: u64,
    tok_counts_va: u64,
    lm_grid: u32,
    b: u32,
    out_mult: f32,
    softcap: f32,
    inv_temp: f32,
    sampling: SamplingConfig,
    rng_seed: u64,
    base_pos: u32,
    tree_depth_va: u64,
    no_barrier: bool,
) -> Result<(), CcsError> {
    push_lm_head_m16_sample_ex(
        gpu,
        out_vals_va,
        out_ids_va,
        part_vals_va,
        part_ids_va,
        tok_counts_va,
        lm_grid,
        b,
        out_mult,
        softcap,
        inv_temp,
        sampling,
        rng_seed,
        base_pos,
        tree_depth_va,
        no_barrier,
    )
}

#[allow(clippy::too_many_arguments)]
fn push_lm_head_m16_sample_ex(
    gpu: &mut GpuExec<'_>,
    out_vals_va: u64,
    out_ids_va: u64,
    part_vals_va: u64,
    part_ids_va: u64,
    tok_counts_va: u64,
    lm_grid: u32,
    b: u32,
    out_mult: f32,
    softcap: f32,
    inv_temp: f32,
    sampling: SamplingConfig,
    rng_seed: u64,
    base_pos: u32,
    tree_depth_va: u64,
    no_barrier: bool,
) -> Result<(), CcsError> {
    let mode = 2u32 | if tree_depth_va != 0 { 1u32 << 31 } else { 0u32 };
    let desc = [
        out_vals_va,
        out_ids_va,
        part_vals_va,
        part_ids_va,
        pack_u32x2(lm_grid, mode),
        pack_u32x2(out_mult.to_bits(), softcap.to_bits()),
        pack_u32x2(inv_temp.to_bits(), sampling.top_k),
        pack_u32x2(sampling.top_p.to_bits(), sampling.min_p.to_bits()),
        pack_u32x2(
            sampling.presence_penalty.to_bits(),
            sampling.frequency_penalty.to_bits(),
        ),
        tok_counts_va,
        rng_seed,
        base_pos as u64,
        tree_depth_va,
    ];
    let slice = if tree_depth_va != 0 { &desc[..13] } else { &desc[..12] };
    if no_barrier {
        gpu.push_op_nobarrier(kslot::LM_HEAD_M16_REDUCE, [b, 1, 1], slice)
    } else {
        gpu.push_op(kslot::LM_HEAD_M16_REDUCE, [b, 1, 1], slice)
    }
}

/// Shared multi-slot QK-Norm/RoPE/KV-Write + GQA Attention across `plans` (`total_b <= 16`).
/// Launches all `plans.len()` users concurrently via `no_barrier` walkers (ZERO kernel changes!).
/// When `use_tree` is true, every user with `p.len >= 3` uses its own 64-byte slot inside
/// `DF_TREE_DEPTH` and `DF_TREE_ANC_MASK` for Verify-16 ZE+PASTree tree attention!
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_batch_qk_and_gqa(
    gpu: &mut GpuExec<'_>,
    plans: &[BatchUserPlan],
    total_b: u32,
    is_swa: u32,
    kv_layer_idx: u32,
    max_seq_len: u32,
    qkvg_sk: u32,
    xe_cores: u32,
    use_tree: bool,
) -> Result<(), CcsError> {
    let q_dim = Q_DIM as u32;
    let qkvg_dim = QKVG_DIM as u32;
    let n_users = plans.len();

    // 1. Concurrent QK-Norm + RoPE + BF16 KV Write + Gate Reduce across all active users.
    for (ui, p) in plans.iter().enumerate() {
        let kv_va = if is_swa != 0 {
            swa_layer_va_for(p.slot_idx, kv_layer_idx)
        } else {
            global_layer_va_for(p.slot_idx, kv_layer_idx, max_seq_len)
        };
        let q_rot_va = scr_va(scratch::Q_ROT) + (p.row_off as u64) * (q_dim as u64) * 4;
        let qkvg_va = scr_va(scratch::QKVG) + (p.row_off as u64) * (qkvg_dim as u64) * 4;
        let q8_global = is_swa == 0 && use_kv_q8();
        let qk_slot = if q8_global { kslot::QK_NORM_ROPE_KV_Q8 } else { kslot::QK_NORM_ROPE_KV };
        let win_or_seq = if q8_global { max_seq_len } else { SWA_WINDOW as u32 };
        let qk_tree = use_tree && p.len >= 3 && is_swa != 0;
        let nb = ui + 1 < n_users;
        if qk_tree {
            let tdepth_va = scr_va(scratch::DF_TREE_DEPTH) + (ui as u64) * 64;
            let desc = [
                q_rot_va,
                kv_va,
                qkvg_va,
                pack_u32x2(p.seq_pos, is_swa | 2u32),
                pack_u32x2(win_or_seq, ROPE_INV_STEP_500K.to_bits()),
                pack_u32x2(RMS_NORM_EPS.to_bits(), qkvg_sk),
                if qkvg_sk > 1 { (total_b * qkvg_dim) as u64 } else { 0u64 },
                tdepth_va,
            ];
            if nb {
                gpu.push_op_nobarrier(qk_slot, [34, p.len, 1], &desc)?;
            } else {
                gpu.push_op(qk_slot, [34, p.len, 1], &desc)?;
            }
        } else if qkvg_sk > 1 {
            let desc = [
                q_rot_va,
                kv_va,
                qkvg_va,
                pack_u32x2(p.seq_pos, is_swa),
                pack_u32x2(win_or_seq, ROPE_INV_STEP_500K.to_bits()),
                pack_u32x2(RMS_NORM_EPS.to_bits(), qkvg_sk),
                (total_b * qkvg_dim) as u64,
            ];
            if nb {
                gpu.push_op_nobarrier(qk_slot, [34, p.len, 1], &desc)?;
            } else {
                gpu.push_op(qk_slot, [34, p.len, 1], &desc)?;
            }
        } else {
            let desc = [
                q_rot_va,
                kv_va,
                qkvg_va,
                pack_u32x2(p.seq_pos, is_swa),
                pack_u32x2(win_or_seq, ROPE_INV_STEP_500K.to_bits()),
                RMS_NORM_EPS.to_bits() as u64,
            ];
            if nb {
                gpu.push_op_nobarrier(qk_slot, [34, p.len, 1], &desc)?;
            } else {
                gpu.push_op(qk_slot, [34, p.len, 1], &desc)?;
            }
        }
    }

    // 2. Concurrent GQA Attention Pass 1 (all users in parallel; split-K users use disjoint 4 MiB slices of GATE_UP).
    let q8_global = is_swa == 0 && use_kv_q8();
    let win_or_seq = if q8_global { max_seq_len } else { SWA_WINDOW as u32 };
    let mut split_counts = [1u32; MAX_KV_SLOTS];
    let mut needs_reduce = [false; MAX_KV_SLOTS];
    let mut any_split = false;
    for (ui, p) in plans.iter().enumerate() {
        let eff_len = if is_swa != 0 {
            (p.seq_pos + p.len).min(SWA_WINDOW as u32)
        } else {
            p.seq_pos + p.len
        };
        let sp = if p.len == 1 {
            select_gqa_splitk_splits(eff_len, 4, xe_cores).min(32)
        } else if (p.len >= 3 || q8_global) && eff_len >= 512 {
            if xe_cores <= 24 {
                if eff_len >= 4096 { 10u32 } else { 5u32 }
            } else if eff_len >= 2048 {
                8u32
            } else {
                4u32
            }
        } else {
            1u32
        };
        split_counts[ui] = sp.max(1);
        let nr = sp > 1 || (p.len == 1 && q8_global);
        needs_reduce[ui] = nr;
        if nr {
            any_split = true;
        }
    }

    const GQA_PART_SLICE_BYTES: u64 = 4 * 1024 * 1024; // 4 x 4 MiB = 16 MiB <= 20 MiB GATE_UP
    for (ui, p) in plans.iter().enumerate() {
        let kv_va = if is_swa != 0 {
            swa_layer_va_for(p.slot_idx, kv_layer_idx)
        } else {
            global_layer_va_for(p.slot_idx, kv_layer_idx, max_seq_len)
        };
        let out_va = scr_va(scratch::X_F16) + (p.row_off as u64) * (q_dim as u64) * 2;
        let q_rot_va = scr_va(scratch::Q_ROT) + (p.row_off as u64) * (q_dim as u64) * 4;
        let qkvg_va = scr_va(scratch::QKVG) + (p.row_off as u64) * (qkvg_dim as u64) * 4;
        let part_va = scr_va(scratch::GATE_UP) + (ui as u64) * GQA_PART_SLICE_BYTES;
        let sp = split_counts[ui];
        let nb = ui + 1 < n_users;

        if p.len == 1 {
            if sp <= 1 && !q8_global {
                let desc = [
                    out_va,
                    q_rot_va,
                    kv_va,
                    qkvg_va,
                    pack_u32x2(p.seq_pos, is_swa | 2),
                    pack_u32x2(SWA_WINDOW as u32, QK_ATTN_SCALE_LOG2E.to_bits()),
                ];
                if nb {
                    gpu.push_op_nobarrier(kslot::GQA_PREFILL, [4, 1, 1], &desc)?;
                } else {
                    gpu.push_op(kslot::GQA_PREFILL, [4, 1, 1], &desc)?;
                }
            } else {
                let part_slot = if q8_global { kslot::GQA_SPLITK_PART_Q8 } else { kslot::GQA_SPLITK_PART };
                let desc = [
                    part_va,
                    q_rot_va,
                    kv_va,
                    pack_u32x2(p.seq_pos, is_swa),
                    pack_u32x2(win_or_seq, sp),
                    QK_ATTN_SCALE_LOG2E.to_bits() as u64,
                ];
                if nb {
                    gpu.push_op_nobarrier(part_slot, [sp * 4, 1, 1], &desc)?;
                } else {
                    gpu.push_op(part_slot, [sp * 4, 1, 1], &desc)?;
                }
            }
        } else if p.len >= 3 || q8_global {
            let m16_slot = if q8_global { kslot::GQA_M16_XMX_Q8 } else { kslot::GQA_M16_XMX };
            let user_tree = use_tree && p.len >= 3;
            let m16_flags = is_swa | 2u32 | if user_tree { 4u32 } else { 0u32 };
            let anc_va = scr_va(scratch::DF_TREE_ANC_MASK) + (ui as u64) * 64;
            let dep_va = scr_va(scratch::DF_TREE_DEPTH) + (ui as u64) * 64;
            if sp > 1 {
                let desc = [
                    part_va,
                    q_rot_va,
                    kv_va,
                    qkvg_va,
                    pack_u32x2(p.seq_pos, m16_flags),
                    pack_u32x2(win_or_seq, QK_ATTN_SCALE_LOG2E.to_bits()),
                    pack_u32x2(p.len, sp),
                    anc_va,
                    dep_va,
                ];
                let slice = if user_tree { &desc[..9] } else { &desc[..7] };
                if nb {
                    gpu.push_op_nobarrier(m16_slot, [32, 1, sp], slice)?;
                } else {
                    gpu.push_op(m16_slot, [32, 1, sp], slice)?;
                }
            } else {
                let desc = [
                    out_va,
                    q_rot_va,
                    kv_va,
                    qkvg_va,
                    pack_u32x2(p.seq_pos, m16_flags),
                    pack_u32x2(win_or_seq, QK_ATTN_SCALE_LOG2E.to_bits()),
                    p.len as u64,
                    anc_va,
                    dep_va,
                ];
                let slice = if user_tree { &desc[..9] } else { &desc[..7] };
                if nb {
                    gpu.push_op_nobarrier(m16_slot, [32, 1, 1], slice)?;
                } else {
                    gpu.push_op(m16_slot, [32, 1, 1], slice)?;
                }
            }
        } else {
            let desc = [
                out_va,
                q_rot_va,
                kv_va,
                qkvg_va,
                pack_u32x2(p.seq_pos, is_swa | 2),
                pack_u32x2(SWA_WINDOW as u32, QK_ATTN_SCALE_LOG2E.to_bits()),
            ];
            if nb {
                gpu.push_op_nobarrier(kslot::GQA_PREFILL, [4, p.len, 1], &desc)?;
            } else {
                gpu.push_op(kslot::GQA_PREFILL, [4, p.len, 1], &desc)?;
            }
        }
    }

    // 3. Concurrent GQA Split-K Reduce Pass 2 (for users with `sp > 1` or Q8_0 B=1).
    if any_split {
        let last_sp_ui = (0..n_users).rev().find(|&i| needs_reduce[i]).unwrap_or(0);
        for (ui, p) in plans.iter().enumerate() {
            if !needs_reduce[ui] {
                continue;
            }
            let sp = split_counts[ui];
            let out_va = scr_va(scratch::X_F16) + (p.row_off as u64) * (q_dim as u64) * 2;
            let qkvg_va = scr_va(scratch::QKVG) + (p.row_off as u64) * (qkvg_dim as u64) * 4;
            let part_va = scr_va(scratch::GATE_UP) + (ui as u64) * GQA_PART_SLICE_BYTES;
            let flags_and_b = if p.len == 1 {
                (sp | (1u32 << 31)) as u64
            } else {
                pack_u32x2(sp | (1u32 << 31), p.len)
            };
            let desc = [out_va, part_va, qkvg_va, flags_and_b];
            if ui < last_sp_ui {
                gpu.push_op_nobarrier(kslot::GQA_REDUCE_GATE, [4, p.len, 1], &desc)?;
            } else {
                gpu.push_op(kslot::GQA_REDUCE_GATE, [4, p.len, 1], &desc)?;
            }
        }
    }
    Ok(())
}

/// Run `tok_ids` (length `1..=MAX_PREFILL_BATCH`) starting at sequence position `base_pos`.
/// When `commit_df` is true and DFlash-2 is present, captures target taps and commits them to the ring.
pub fn forward_chunk(
    gpu: &mut GpuExec<'_>,
    hdr: &GlimmerHeader,
    tok_ids: &[u32],
    base_pos: u32,
    max_seq_len: u32,
    sample_last: bool,
    commit_df: bool,
    inv_temp: f32,
    sampling: SamplingConfig,
    rng_seed: u64,
) -> Result<Option<u32>, CcsError> {
    let b = tok_ids.len() as u32;
    if b == 0 || tok_ids.len() > MAX_PREFILL_BATCH {
        return Err(CcsError::InvalidVramRange);
    }
    if base_pos.saturating_add(b) > max_seq_len {
        return Err(CcsError::InvalidVramRange);
    }

    let do_df = commit_df && has_dflash2(hdr);
    push_target_body(gpu, hdr, TokInput::Host(tok_ids), base_pos, max_seq_len, sample_last, do_df, false, false)?;

    if do_df {
        df_commit_taps(gpu, hdr, b, base_pos)?;
    }

    if !sample_last {
        gpu.flush()?;
        return Ok(None);
    }

    let h = HIDDEN_SIZE as u32;
    let lm_grid = ceil_div(hdr.vocab_size, 512);
    let last_row_va = scr_va(scratch::NORM_OUT) + ((b - 1) as u64) * (h as u64) * 2;
    let use_stage2_sampler = inv_temp > 0.0 || sampling.has_penalties();
    if use_stage2_sampler {
        gpu.push_op(
            kslot::LM_HEAD_M16_PART,
            [lm_grid, 1, 1],
            &[
                scr_va(scratch::DF_LM_PART_VALS),
                scr_va(scratch::DF_LM_PART_IDS),
                last_row_va,
                wt_va(hdr.lm_head_data_off),
                wt_va(hdr.lm_head_scale_off),
                pack_u32x2(hdr.vocab_size, h),
                pack_u32x2(lm_grid, hdr.lm_head_s2.to_bits()),
                pack_u32x2(hdr.output_multiplier.to_bits(), hdr.final_logit_softcapping.to_bits()),
                pack_u32x2(0u32, 1u32), // M=1, unperturbed raw top-16/WG
                0u64,
                1u64, // mode 1 = RAW top-16/WG
            ],
        )?;
        push_lm_head_m16_sample(
            gpu,
            scr_va(scratch::OUT_LOGIT),
            scr_va(scratch::OUT_TOK),
            lm_grid,
            1,
            hdr.output_multiplier,
            hdr.final_logit_softcapping,
            inv_temp,
            sampling,
            rng_seed,
            base_pos + b - 1,
            0u64,
        )?;
    } else {
        gpu.push_op(
            kslot::LM_HEAD_PART,
            [lm_grid, 1, 1],
            &[
                scr_va(scratch::LM_PART_VALS),
                scr_va(scratch::LM_PART_IDS),
                last_row_va,
                wt_va(hdr.lm_head_data_off),
                wt_va(hdr.lm_head_scale_off),
                pack_u32x2(hdr.vocab_size, h),
                pack_u32x2(lm_grid, hdr.lm_head_s2.to_bits()),
                pack_u32x2(hdr.output_multiplier.to_bits(), hdr.final_logit_softcapping.to_bits()),
                0u64,
                0u64,
            ],
        )?;
        gpu.push_op(
            kslot::LM_HEAD_REDUCE,
            [1, 1, 1],
            &[
                scr_va(scratch::OUT_TOK),
                scr_va(scratch::OUT_LOGIT),
                scr_va(scratch::LM_PART_VALS),
                scr_va(scratch::LM_PART_IDS),
                lm_grid as u64,
            ],
        )?;
    }
    gpu.flush()?;

    let mut out_bytes = [0u8; 8];
    gpu.rt
        .read_vram_bytes(VRAM_SCRATCH_BASE + scratch::OUT_TOK, &mut out_bytes)?;
    let tok = u32::from_le_bytes([out_bytes[0], out_bytes[1], out_bytes[2], out_bytes[3]]);
    Ok(Some(tok))
}

/// Queue the 5-layer DFlash-2 drafter + CandidateSelector into `gpu` (ZERO `F32_TO_F16` launches,
/// ZERO `gpu.flush()` — writes `DF_DRAFT_IDS` in VRAM for immediate consumption by `push_target_body`!).
#[allow(clippy::too_many_arguments)]
fn push_df_draft_b16(
    gpu: &mut GpuExec<'_>,
    hdr: &GlimmerHeader,
    anchor_tok: u32,
    seq_pos: u32,
    ctx_len: u32,
    inv_temp: f32,
    sampling: SamplingConfig,
    rng_seed: u64,
    tree_size: Option<u32>,
) -> Result<(), CcsError> {
    let dfh = &hdr.dflash2;
    let h = HIDDEN_SIZE as u32;
    let b_df = DF_BLOCK_SIZE as u32;
    let n_drafts = DF_NUM_DRAFTS as u32;

    // 1. Upload [anchor_tok, mask, mask, ..., mask] and lookup RAW un-normed NVFP4 embeddings!
    let mut init_bytes = [0u8; DF_BLOCK_SIZE * 4];
    init_bytes[0..4].copy_from_slice(&anchor_tok.to_le_bytes());
    let mask_b = dfh.mask_token_id.to_le_bytes();
    for i in 1..DF_BLOCK_SIZE {
        init_bytes[i * 4..i * 4 + 4].copy_from_slice(&mask_b);
    }
    gpu.rt
        .write_vram_bytes(VRAM_SCRATCH_BASE + scratch::TOK_IDS, &init_bytes)?;

    gpu.push_op(
        kslot::EMBED_LOOKUP,
        [b_df, 1, 1],
        &[
            scr_va(scratch::DF_X),
            scr_va(scratch::TOK_IDS),
            wt_va(hdr.embed_data_off),
            wt_va(hdr.embed_scale_off),
            pack_u32x2(hdr.embed_s2.to_bits(), 0), // apply_norm = 0 (RAW embeddings!)
            pack_u32x2(h, hdr.vocab_size),
        ],
    )?;
    push_df_draft_b16_body(gpu, dfh, seq_pos, ctx_len)?;

    // 3. Batched full-vocab RAW top-16 LM head on `X_F16` (`DF_XN[1..16]`) + CandidateSelector bilinear walk.
    let lm_grid = ceil_div(hdr.vocab_size, 512);
    gpu.push_op(
        kslot::LM_HEAD_M16_PART,
        [lm_grid, 1, 1],
        &[
            scr_va(scratch::DF_LM_PART_VALS),
            scr_va(scratch::DF_LM_PART_IDS),
            scr_va(scratch::X_F16),
            wt_va(hdr.lm_head_data_off),
            wt_va(hdr.lm_head_scale_off),
            pack_u32x2(hdr.vocab_size, h),
            pack_u32x2(lm_grid, hdr.lm_head_s2.to_bits()),
            pack_u32x2(hdr.output_multiplier.to_bits(), hdr.final_logit_softcapping.to_bits()),
            pack_u32x2(inv_temp.to_bits(), n_drafts),
            rng_seed,
            1u64, // mode 1 = RAW unary top-16
        ],
    )?;
    if let Some(ts) = tree_size {
        push_df_tree_tail(
            gpu,
            dfh,
            anchor_tok,
            ts,
            DF_ZE_OUT_MULT,
            inv_temp,
            sampling,
            rng_seed,
            seq_pos,
            lm_grid,
        )
    } else {
        push_df_selector_tail(
            gpu,
            dfh,
            anchor_tok,
            DF_ZE_OUT_MULT,
            0.0,
            inv_temp,
            sampling,
            rng_seed,
            seq_pos,
            lm_grid,
        )
    }
}

pub(crate) fn bench_df2_layer0_ops(
    gpu: &mut GpuExec<'_>,
    dfh: &glimmer_proto::GlimmerDFlash2Offsets,
) -> Result<(), CcsError> {
    let h = HIDDEN_SIZE as u32;
    let inter = INTERMEDIATE_SIZE as u32;
    let b_df = DF_BLOCK_SIZE as u32;
    let conv_proj_dim = DF_CONV_PROJ_DIM as u32;
    let df_qkv_dim = DF_QKV_DIM as u32;
    let df_q_dim = DF_Q_DIM as u32;
    let dlo = &dfh.layers[0];
    let ring_va = df_ring_layer_va(0);
    const ITERS: u32 = 8;

    let mut meas = |name: &str, f: &mut dyn FnMut(&mut GpuExec<'_>) -> Result<(), CcsError>| -> Result<(), CcsError> {
        f(gpu)?;
        gpu.flush()?;
        let t0 = chaos::time::now_us();
        for _ in 0..ITERS {
            f(gpu)?;
        }
        gpu.flush()?;
        let avg = chaos::time::now_us().saturating_sub(t0) / (ITERS as u64);
        chaos::kprintln!("[bench] {:<24} avg={:5}us", name, avg);
        Ok(())
    };
    meas("df_L0_conv2_proj(sk8)", &mut |g| {
        g.push_op(
            kslot::DF_CONV2_PROJ_PRE,
            [ceil_div(conv_proj_dim, 128), 8, 1],
            &[scr_va(scratch::DF_CONV_PART), scr_va(scratch::X_F16), wt_va(dlo.attn_conv_proj), pack_u32x2(b_df, conv_proj_dim), pack_u32x2(h, 8)],
        )
    })?;
    meas("df_L0_conv2_apply", &mut |g| {
        g.push_op(
            kslot::DF_CONV2_APPLY,
            [b_df, 1, 1],
            &[scr_va(scratch::DF_CONV_OUT), scr_va(scratch::DF_CONV_COEFF), scr_va(scratch::DF_CONV_PART), scr_va(scratch::DF_XN), wt_va(dlo.attn_conv_base), pack_u32x2(h, (1u32 << 31) | 8)],
        )
    })?;
    meas("df_L0_w_qkv(sk4)", &mut |g| {
        push_linear_f16_sk(g, scr_va(scratch::DF_QKV), scr_va(scratch::DF_CONV_OUT), dlo.w_qkv_data, dlo.w_qkv_scale, dlo.w_qkv_s2, b_df, df_qkv_dim, h, 4)
    })?;
    meas("df_L0_w_qkv(sk8)", &mut |g| {
        push_linear_f16_sk(g, scr_va(scratch::DF_QKV), scr_va(scratch::DF_CONV_OUT), dlo.w_qkv_data, dlo.w_qkv_scale, dlo.w_qkv_s2, b_df, df_qkv_dim, h, 8)
    })?;
    meas("df_L0_qk_rope", &mut |g| {
        g.push_op(
            kslot::DF_QK_ROPE_RING,
            [40, b_df, 1],
            &[scr_va(scratch::DF_Q_ROT), scr_va(scratch::DF_K_BLK), scr_va(scratch::DF_V_BLK), ring_va, scr_va(scratch::DF_QKV), wt_va(dlo.q_norm), wt_va(dlo.k_norm), pack_u32x2(64, 0), pack_u32x2(df_qkv_dim, ROPE_INV_STEP_500K.to_bits()), pack_u32x2(RMS_NORM_EPS.to_bits(), 4), (b_df * df_qkv_dim) as u64],
        )
    })?;
    meas("df_L0_win_gqa(ctx=64)", &mut |g| {
        g.push_op(
            kslot::DF_WINDOW_GQA,
            [32, 1, 1],
            &[scr_va(scratch::DF_ATTN_OUT), scr_va(scratch::DF_Q_ROT), scr_va(scratch::DF_K_BLK), scr_va(scratch::DF_V_BLK), ring_va, pack_u32x2(64, (1u32 << 31) | b_df), 1u64],
        )
    })?;
    meas("df_L0_w_o(sk4)", &mut |g| {
        push_linear_f16_sk(g, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::DF_ATTN_OUT), dlo.w_o_data, dlo.w_o_scale, dlo.w_o_s2, b_df, h, df_q_dim, 4)
    })?;
    meas("df_L0_w_o(sk8)", &mut |g| {
        push_linear_f16_sk(g, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::DF_ATTN_OUT), dlo.w_o_data, dlo.w_o_scale, dlo.w_o_s2, b_df, h, df_q_dim, 8)
    })?;
    meas("df_L0_post_add_norm", &mut |g| {
        g.push_op(
            kslot::DF_CONV2_POST_ADD_NORM,
            [b_df, 1, 1],
            &[scr_va(scratch::DF_X), scr_va(scratch::DF_XN), scr_va(scratch::SPLIT_DELTA), scr_va(scratch::DF_CONV_COEFF), wt_va(dlo.attn_conv_base), wt_va(dlo.post_attn_norm), pack_u32x2(h, RMS_NORM_EPS.to_bits()), pack_u32x2((1u32 << 30) | 4u32, b_df * h), scr_va(scratch::X_F16)],
        )
    })?;
    meas("df_L0_w_gu_swiglu", &mut |g| {
        push_m16_gate_up_swiglu_f16(g, scr_va(scratch::DF_FFN_ACT), scr_va(scratch::DF_CONV_OUT), dlo.w_gu_data, dlo.w_gu_scale, dlo.w_gu_s2, b_df, inter, h)
    })?;
    meas("df_L0_w_down(sk6)", &mut |g| {
        push_linear_f16_sk(g, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::DF_FFN_ACT), dlo.w_down_data, dlo.w_down_scale, dlo.w_down_s2, b_df, h, inter, 6)
    })?;
    meas("df_L0_w_down(sk8)", &mut |g| {
        push_linear_f16_sk(g, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::DF_FFN_ACT), dlo.w_down_data, dlo.w_down_scale, dlo.w_down_s2, b_df, h, inter, 8)
    })?;
    meas("df_L0_w_down(sk12)", &mut |g| {
        push_linear_f16_sk(g, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::DF_FFN_ACT), dlo.w_down_data, dlo.w_down_scale, dlo.w_down_s2, b_df, h, inter, 12)
    })?;
    meas("df_L0_w_down(sk13)", &mut |g| {
        push_linear_f16_sk(g, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::DF_FFN_ACT), dlo.w_down_data, dlo.w_down_scale, dlo.w_down_s2, b_df, h, inter, 13)
    })?;
    meas("df_fc_m8(sk5)", &mut |g| {
        push_linear_m16_pre(g, scr_va(scratch::DF_CTX_SPLIT), scr_va(scratch::DF_TAPS), dfh.fc_data, dfh.fc_scale, dfh.fc_s2, 8, h, h * 5, 5, 1.0 / 64.0)
    })?;
    meas("df_fc_m8(sk8)", &mut |g| {
        push_linear_m16_pre(g, scr_va(scratch::DF_CTX_SPLIT), scr_va(scratch::DF_TAPS), dfh.fc_data, dfh.fc_scale, dfh.fc_s2, 8, h, h * 5, 8, 1.0 / 64.0)
    })?;
    Ok(())
}

pub(crate) fn push_df_draft_b16_body(
    gpu: &mut GpuExec<'_>,
    dfh: &glimmer_proto::GlimmerDFlash2Offsets,
    seq_pos: u32,
    ctx_len: u32,
) -> Result<(), CcsError> {
    push_df_draft_b16_body_into(
        gpu,
        dfh,
        ACTIVE_KV_BASE_VA.load(Ordering::Relaxed),
        seq_pos,
        ctx_len,
        scr_va(scratch::X_F16),
    )
}

pub(crate) fn push_df_draft_b16_body_into(
    gpu: &mut GpuExec<'_>,
    dfh: &glimmer_proto::GlimmerDFlash2Offsets,
    kv_slot_base_va: u64,
    seq_pos: u32,
    ctx_len: u32,
    final_f16_out_va: u64,
) -> Result<(), CcsError> {
    let h = HIDDEN_SIZE as u32;
    let inter = INTERMEDIATE_SIZE as u32;
    let b_df = DF_BLOCK_SIZE as u32;
    // Bit 30 writes FP32 `DF_XN` AND BF16 `X_F16` for layer-0 zero-barrier `DF_CONV2_PROJ_PRE`!
    gpu.push_op(
        kslot::RMS_NORM,
        [b_df, 1, 1],
        &[
            scr_va(scratch::DF_XN),
            scr_va(scratch::DF_X),
            wt_va(dfh.layers[0].in_norm),
            pack_u32x2(h, RMS_NORM_EPS.to_bits()),
            pack_u32x2((1u32 << 30) | 1u32, 0),
            scr_va(scratch::X_F16),
        ],
    )?;

    // 2. Five DFlash-2 layers (ZERO `F32_TO_F16` launches, zero-barrier BF16 conv2, XMX FP16 window GQA!).
    let conv_proj_dim = DF_CONV_PROJ_DIM as u32;
    let df_qkv_dim = DF_QKV_DIM as u32;
    let df_q_dim = DF_Q_DIM as u32;
    const CONV_SK: u32 = 8;

    let df_win_splits = if ctx_len >= 512 {
        let xe = gpu.rt.xe_cores();
        if xe <= 24 {
            if ctx_len >= 1536 { 10u32 } else { 5u32 }
        } else if ctx_len >= 1536 {
            8u32
        } else {
            4u32
        }
    } else {
        1u32
    };

    for dl in 0..DF_NUM_LAYERS {
        let dlo = &dfh.layers[dl];
        let ring_va = kv_slot_base_va + SWA_KV_BYTES + (dl as u64) * DF_KV_RING_LAYER_BYTES;

        // Attention sublayer
        gpu.push_op(
            kslot::DF_CONV2_PROJ_PRE,
            [ceil_div(conv_proj_dim, 128), CONV_SK, 1],
            &[
                scr_va(scratch::DF_CONV_PART),
                scr_va(scratch::X_F16),
                wt_va(dlo.attn_conv_proj),
                pack_u32x2(b_df, conv_proj_dim),
                pack_u32x2(h, CONV_SK),
            ],
        )?;
        gpu.push_op(
            kslot::DF_CONV2_APPLY,
            [b_df, 1, 1],
            &[
                scr_va(scratch::DF_CONV_OUT),
                scr_va(scratch::DF_CONV_COEFF),
                scr_va(scratch::DF_CONV_PART),
                scr_va(scratch::DF_XN),
                wt_va(dlo.attn_conv_base),
                pack_u32x2(h, (1u32 << 31) | CONV_SK),
            ],
        )?;
        push_linear_f16_sk(
            gpu,
            scr_va(scratch::DF_QKV),
            scr_va(scratch::DF_CONV_OUT),
            dlo.w_qkv_data,
            dlo.w_qkv_scale,
            dlo.w_qkv_s2,
            b_df,
            df_qkv_dim,
            h,
            8,
        )?;
        gpu.push_op(
            kslot::DF_QK_ROPE_RING,
            [40, b_df, 1],
            &[
                scr_va(scratch::DF_Q_ROT),
                scr_va(scratch::DF_K_BLK),
                scr_va(scratch::DF_V_BLK),
                ring_va,
                scr_va(scratch::DF_QKV),
                wt_va(dlo.q_norm),
                wt_va(dlo.k_norm),
                pack_u32x2(seq_pos, 0),
                pack_u32x2(df_qkv_dim, ROPE_INV_STEP_500K.to_bits()),
                pack_u32x2(RMS_NORM_EPS.to_bits(), 8),
                (b_df * df_qkv_dim) as u64,
            ],
        )?;
        if df_win_splits > 1 {
            gpu.push_op(
                kslot::DF_WINDOW_GQA,
                [32, 1, df_win_splits],
                &[
                    scr_va(scratch::DF_GATE_UP),
                    scr_va(scratch::DF_Q_ROT),
                    scr_va(scratch::DF_K_BLK),
                    scr_va(scratch::DF_V_BLK),
                    ring_va,
                    pack_u32x2(ctx_len, (1u32 << 31) | b_df),
                    df_win_splits as u64,
                ],
            )?;
            gpu.push_op(
                kslot::GQA_REDUCE_GATE,
                [4, b_df, 1],
                &[
                    scr_va(scratch::DF_ATTN_OUT),
                    scr_va(scratch::DF_GATE_UP),
                    0u64,
                    pack_u32x2(df_win_splits | (1u32 << 30) | (1u32 << 31), b_df),
                ],
            )?;
        } else {
            gpu.push_op(
                kslot::DF_WINDOW_GQA,
                [32, 1, 1],
                &[
                    scr_va(scratch::DF_ATTN_OUT),
                    scr_va(scratch::DF_Q_ROT),
                    scr_va(scratch::DF_K_BLK),
                    scr_va(scratch::DF_V_BLK),
                    ring_va,
                    pack_u32x2(ctx_len, (1u32 << 31) | b_df),
                    1u64,
                ],
            )?;
        }
        push_linear_f16_sk(
            gpu,
            scr_va(scratch::SPLIT_DELTA),
            scr_va(scratch::DF_ATTN_OUT),
            dlo.w_o_data,
            dlo.w_o_scale,
            dlo.w_o_s2,
            b_df,
            h,
            df_q_dim,
            4,
        )?;
        gpu.push_op(
            kslot::DF_CONV2_POST_ADD_NORM,
            [b_df, 1, 1],
            &[
                scr_va(scratch::DF_X),
                scr_va(scratch::DF_XN),
                scr_va(scratch::SPLIT_DELTA),
                scr_va(scratch::DF_CONV_COEFF),
                wt_va(dlo.attn_conv_base),
                wt_va(dlo.post_attn_norm),
                pack_u32x2(h, RMS_NORM_EPS.to_bits()),
                pack_u32x2((1u32 << 30) | 4u32, b_df * h),
                scr_va(scratch::X_F16),
            ],
        )?;

        // MLP sublayer
        gpu.push_op(
            kslot::DF_CONV2_PROJ_PRE,
            [ceil_div(conv_proj_dim, 128), CONV_SK, 1],
            &[
                scr_va(scratch::DF_CONV_PART),
                scr_va(scratch::X_F16),
                wt_va(dlo.mlp_conv_proj),
                pack_u32x2(b_df, conv_proj_dim),
                pack_u32x2(h, CONV_SK),
            ],
        )?;
        gpu.push_op(
            kslot::DF_CONV2_APPLY,
            [b_df, 1, 1],
            &[
                scr_va(scratch::DF_CONV_OUT),
                scr_va(scratch::DF_CONV_COEFF),
                scr_va(scratch::DF_CONV_PART),
                scr_va(scratch::DF_XN),
                wt_va(dlo.mlp_conv_base),
                pack_u32x2(h, (1u32 << 31) | CONV_SK),
            ],
        )?;
        push_m16_gate_up_swiglu_f16(
            gpu,
            scr_va(scratch::DF_FFN_ACT),
            scr_va(scratch::DF_CONV_OUT),
            dlo.w_gu_data,
            dlo.w_gu_scale,
            dlo.w_gu_s2,
            b_df,
            inter,
            h,
        )?;
        push_linear_f16_sk(
            gpu,
            scr_va(scratch::SPLIT_DELTA),
            scr_va(scratch::DF_FFN_ACT),
            dlo.w_down_data,
            dlo.w_down_scale,
            dlo.w_down_s2,
            b_df,
            h,
            inter,
            6,
        )?;
        let (next_norm, aux_mode, aux_dst_va) = if dl + 1 < DF_NUM_LAYERS {
            (dfh.layers[dl + 1].in_norm, 1u32, scr_va(scratch::X_F16))
        } else {
            (dfh.final_norm, 2u32, final_f16_out_va)
        };
        gpu.push_op(
            kslot::DF_CONV2_POST_ADD_NORM,
            [b_df, 1, 1],
            &[
                scr_va(scratch::DF_X),
                scr_va(scratch::DF_XN),
                scr_va(scratch::SPLIT_DELTA),
                scr_va(scratch::DF_CONV_COEFF),
                wt_va(dlo.mlp_conv_base),
                wt_va(next_norm),
                pack_u32x2(h, RMS_NORM_EPS.to_bits()),
                pack_u32x2((aux_mode << 30) | 6u32, b_df * h),
                aux_dst_va,
            ],
        )?;
    }
    Ok(())
}

/// Batched 5-layer DFlash-2 draft body across `1..=4` drafting users packed into `DF_X[0..16]`.
/// Runs ALL 6 weight projections per layer (`attn_conv_proj`, `w_qkv`, `w_o`, `mlp_conv_proj`,
/// `w_gu_swiglu`, `w_down`) ONCE at `M=16` instead of `N` sequential passes (saving `(N-1) * ~3.2 ms`!),
/// while `DF_CONV2_APPLY`, `DF_QK_ROPE_RING`, `DF_WINDOW_GQA`, and `DF_CONV2_POST_ADD_NORM` run
/// concurrently (`no_barrier`) per user with strict per-user conv boundaries & KV rings, writing the
/// final layer's `p.len - 1` draft rows contiguously into `NORM_OUT[draft_offs[ui]..]`!
pub(crate) fn push_df_draft_batch_body(
    gpu: &mut GpuExec<'_>,
    dfh: &glimmer_proto::GlimmerDFlash2Offsets,
    plans: &[BatchUserPlan],
    df_blk_offs: &[u32],
    draft_offs: &[u32],
) -> Result<(), CcsError> {
    let Some(last_df_ui) = plans
        .iter()
        .enumerate()
        .rev()
        .find(|&(_, p)| p.len > 1)
        .map(|(ui, _)| ui)
    else {
        return Ok(());
    };

    let h = HIDDEN_SIZE as u32;
    let inter = INTERMEDIATE_SIZE as u32;
    let b_df = DF_BLOCK_SIZE as u32;
    let conv_proj_dim = DF_CONV_PROJ_DIM as u32;
    let df_qkv_dim = DF_QKV_DIM as u32;
    let df_q_dim = DF_Q_DIM as u32;
    const CONV_SK: u32 = 8;
    const GQA_PART_SLICE_BYTES: u64 = 4 * 1024 * 1024; // 4 x 4 MiB <= 20 MiB GATE_UP

    gpu.push_op(
        kslot::RMS_NORM,
        [b_df, 1, 1],
        &[
            scr_va(scratch::DF_XN),
            scr_va(scratch::DF_X),
            wt_va(dfh.layers[0].in_norm),
            pack_u32x2(h, RMS_NORM_EPS.to_bits()),
            pack_u32x2((1u32 << 30) | 1u32, 0),
            scr_va(scratch::X_F16),
        ],
    )?;

    let xe = gpu.rt.xe_cores();
    let mut win_splits = [1u32; MAX_KV_SLOTS];
    let mut any_split = false;
    for (ui, p) in plans.iter().enumerate() {
        if p.len <= 1 {
            continue;
        }
        let sp = if p.seq_pos >= 512 {
            if xe <= 24 {
                if p.seq_pos >= 1536 { 10u32 } else { 5u32 }
            } else if p.seq_pos >= 1536 {
                8u32
            } else {
                4u32
            }
        } else {
            1u32
        };
        win_splits[ui] = sp;
        if sp > 1 {
            any_split = true;
        }
    }

    for dl in 0..DF_NUM_LAYERS {
        let dlo = &dfh.layers[dl];

        // 1. Attention dynamic conv2: ONE shared BF16 proj + concurrent per-user conv apply!
        gpu.push_op(
            kslot::DF_CONV2_PROJ_PRE,
            [ceil_div(conv_proj_dim, 128), CONV_SK, 1],
            &[
                scr_va(scratch::DF_CONV_PART),
                scr_va(scratch::X_F16),
                wt_va(dlo.attn_conv_proj),
                pack_u32x2(b_df, conv_proj_dim),
                pack_u32x2(h, CONV_SK),
            ],
        )?;
        for (ui, p) in plans.iter().enumerate() {
            if p.len <= 1 {
                continue;
            }
            let bo = df_blk_offs[ui] as u64;
            let desc = [
                scr_va(scratch::DF_CONV_OUT) + bo * (h as u64) * 2,
                scr_va(scratch::DF_CONV_COEFF) + bo * (conv_proj_dim as u64) * 4,
                scr_va(scratch::DF_CONV_PART) + bo * (conv_proj_dim as u64) * 4,
                scr_va(scratch::DF_XN) + bo * (h as u64) * 4,
                wt_va(dlo.attn_conv_base),
                pack_u32x2(h, (1u32 << 31) | CONV_SK),
            ];
            if ui < last_df_ui {
                gpu.push_op_nobarrier(kslot::DF_CONV2_APPLY, [p.len, 1, 1], &desc)?;
            } else {
                gpu.push_op(kslot::DF_CONV2_APPLY, [p.len, 1, 1], &desc)?;
            }
        }

        // 2. ONE shared `w_qkv` + concurrent per-user `DF_QK_ROPE_RING` & `DF_WINDOW_GQA`!
        push_linear_f16_sk(
            gpu,
            scr_va(scratch::DF_QKV),
            scr_va(scratch::DF_CONV_OUT),
            dlo.w_qkv_data,
            dlo.w_qkv_scale,
            dlo.w_qkv_s2,
            b_df,
            df_qkv_dim,
            h,
            8,
        )?;
        for (ui, p) in plans.iter().enumerate() {
            if p.len <= 1 {
                continue;
            }
            let bo = df_blk_offs[ui] as u64;
            let ring_va = slot_kv_base_va(p.slot_idx) + SWA_KV_BYTES + (dl as u64) * DF_KV_RING_LAYER_BYTES;
            let desc = [
                scr_va(scratch::DF_Q_ROT) + bo * (df_q_dim as u64) * 4,
                scr_va(scratch::DF_K_BLK) + bo * (DF_KV_DIM as u64) * 4,
                scr_va(scratch::DF_V_BLK) + bo * (DF_KV_DIM as u64) * 4,
                ring_va,
                scr_va(scratch::DF_QKV) + bo * (df_qkv_dim as u64) * 4,
                wt_va(dlo.q_norm),
                wt_va(dlo.k_norm),
                pack_u32x2(p.seq_pos, 0),
                pack_u32x2(df_qkv_dim, ROPE_INV_STEP_500K.to_bits()),
                pack_u32x2(RMS_NORM_EPS.to_bits(), 8),
                (b_df * df_qkv_dim) as u64,
            ];
            if ui < last_df_ui {
                gpu.push_op_nobarrier(kslot::DF_QK_ROPE_RING, [40, p.len, 1], &desc)?;
            } else {
                gpu.push_op(kslot::DF_QK_ROPE_RING, [40, p.len, 1], &desc)?;
            }
        }
        for (ui, p) in plans.iter().enumerate() {
            if p.len <= 1 {
                continue;
            }
            let bo = df_blk_offs[ui] as u64;
            let ring_va = slot_kv_base_va(p.slot_idx) + SWA_KV_BYTES + (dl as u64) * DF_KV_RING_LAYER_BYTES;
            let sp = win_splits[ui];
            let dst_va = if sp > 1 {
                scr_va(scratch::GATE_UP) + (ui as u64) * GQA_PART_SLICE_BYTES
            } else {
                scr_va(scratch::DF_ATTN_OUT) + bo * (df_q_dim as u64) * 2
            };
            let desc = [
                dst_va,
                scr_va(scratch::DF_Q_ROT) + bo * (df_q_dim as u64) * 4,
                scr_va(scratch::DF_K_BLK) + bo * (DF_KV_DIM as u64) * 4,
                scr_va(scratch::DF_V_BLK) + bo * (DF_KV_DIM as u64) * 4,
                ring_va,
                pack_u32x2(p.seq_pos, (1u32 << 31) | p.len),
                sp as u64,
            ];
            if ui < last_df_ui {
                gpu.push_op_nobarrier(kslot::DF_WINDOW_GQA, [32, 1, sp], &desc)?;
            } else {
                gpu.push_op(kslot::DF_WINDOW_GQA, [32, 1, sp], &desc)?;
            }
        }
        if any_split {
            let last_sp_ui = (0..plans.len())
                .rev()
                .find(|&i| plans[i].len > 1 && win_splits[i] > 1)
                .unwrap_or(0);
            for (ui, p) in plans.iter().enumerate() {
                let sp = win_splits[ui];
                if p.len <= 1 || sp <= 1 {
                    continue;
                }
                let bo = df_blk_offs[ui] as u64;
                let desc = [
                    scr_va(scratch::DF_ATTN_OUT) + bo * (df_q_dim as u64) * 2,
                    scr_va(scratch::GATE_UP) + (ui as u64) * GQA_PART_SLICE_BYTES,
                    0u64,
                    pack_u32x2(sp | (1u32 << 30) | (1u32 << 31), p.len),
                ];
                if ui < last_sp_ui {
                    gpu.push_op_nobarrier(kslot::GQA_REDUCE_GATE, [4, p.len, 1], &desc)?;
                } else {
                    gpu.push_op(kslot::GQA_REDUCE_GATE, [4, p.len, 1], &desc)?;
                }
            }
        }

        // 3. ONE shared `w_o` + concurrent per-user attention post-conv/add/norm!
        push_linear_f16_sk(
            gpu,
            scr_va(scratch::SPLIT_DELTA),
            scr_va(scratch::DF_ATTN_OUT),
            dlo.w_o_data,
            dlo.w_o_scale,
            dlo.w_o_s2,
            b_df,
            h,
            df_q_dim,
            4,
        )?;
        for (ui, p) in plans.iter().enumerate() {
            if p.len <= 1 {
                continue;
            }
            let bo = df_blk_offs[ui] as u64;
            let desc = [
                scr_va(scratch::DF_X) + bo * (h as u64) * 4,
                scr_va(scratch::DF_XN) + bo * (h as u64) * 4,
                scr_va(scratch::SPLIT_DELTA) + bo * (h as u64) * 4,
                scr_va(scratch::DF_CONV_COEFF) + bo * (conv_proj_dim as u64) * 4,
                wt_va(dlo.attn_conv_base),
                wt_va(dlo.post_attn_norm),
                pack_u32x2(h, RMS_NORM_EPS.to_bits()),
                pack_u32x2((1u32 << 30) | 4u32, b_df * h),
                scr_va(scratch::X_F16) + bo * (h as u64) * 2,
            ];
            if ui < last_df_ui {
                gpu.push_op_nobarrier(kslot::DF_CONV2_POST_ADD_NORM, [p.len, 1, 1], &desc)?;
            } else {
                gpu.push_op(kslot::DF_CONV2_POST_ADD_NORM, [p.len, 1, 1], &desc)?;
            }
        }

        // 4. MLP dynamic conv2 + ONE shared Gate+Up+SwiGLU + ONE shared Down + concurrent post-norm!
        gpu.push_op(
            kslot::DF_CONV2_PROJ_PRE,
            [ceil_div(conv_proj_dim, 128), CONV_SK, 1],
            &[
                scr_va(scratch::DF_CONV_PART),
                scr_va(scratch::X_F16),
                wt_va(dlo.mlp_conv_proj),
                pack_u32x2(b_df, conv_proj_dim),
                pack_u32x2(h, CONV_SK),
            ],
        )?;
        for (ui, p) in plans.iter().enumerate() {
            if p.len <= 1 {
                continue;
            }
            let bo = df_blk_offs[ui] as u64;
            let desc = [
                scr_va(scratch::DF_CONV_OUT) + bo * (h as u64) * 2,
                scr_va(scratch::DF_CONV_COEFF) + bo * (conv_proj_dim as u64) * 4,
                scr_va(scratch::DF_CONV_PART) + bo * (conv_proj_dim as u64) * 4,
                scr_va(scratch::DF_XN) + bo * (h as u64) * 4,
                wt_va(dlo.mlp_conv_base),
                pack_u32x2(h, (1u32 << 31) | CONV_SK),
            ];
            if ui < last_df_ui {
                gpu.push_op_nobarrier(kslot::DF_CONV2_APPLY, [p.len, 1, 1], &desc)?;
            } else {
                gpu.push_op(kslot::DF_CONV2_APPLY, [p.len, 1, 1], &desc)?;
            }
        }
        push_m16_gate_up_swiglu_f16(
            gpu,
            scr_va(scratch::DF_FFN_ACT),
            scr_va(scratch::DF_CONV_OUT),
            dlo.w_gu_data,
            dlo.w_gu_scale,
            dlo.w_gu_s2,
            b_df,
            inter,
            h,
        )?;
        push_linear_f16_sk(
            gpu,
            scr_va(scratch::SPLIT_DELTA),
            scr_va(scratch::DF_FFN_ACT),
            dlo.w_down_data,
            dlo.w_down_scale,
            dlo.w_down_s2,
            b_df,
            h,
            inter,
            6,
        )?;
        let (next_norm, aux_mode) = if dl + 1 < DF_NUM_LAYERS {
            (dfh.layers[dl + 1].in_norm, 1u32)
        } else {
            (dfh.final_norm, 2u32)
        };
        for (ui, p) in plans.iter().enumerate() {
            if p.len <= 1 {
                continue;
            }
            let bo = df_blk_offs[ui] as u64;
            let aux_dst_va = if aux_mode == 1 {
                scr_va(scratch::X_F16) + bo * (h as u64) * 2
            } else {
                scr_va(scratch::NORM_OUT) + (draft_offs[ui] as u64) * (h as u64) * 2
            };
            let desc = [
                scr_va(scratch::DF_X) + bo * (h as u64) * 4,
                scr_va(scratch::DF_XN) + bo * (h as u64) * 4,
                scr_va(scratch::SPLIT_DELTA) + bo * (h as u64) * 4,
                scr_va(scratch::DF_CONV_COEFF) + bo * (conv_proj_dim as u64) * 4,
                wt_va(dlo.mlp_conv_base),
                wt_va(next_norm),
                pack_u32x2(h, RMS_NORM_EPS.to_bits()),
                pack_u32x2((aux_mode << 30) | 6u32, b_df * h),
                aux_dst_va,
            ];
            if ui < last_df_ui {
                gpu.push_op_nobarrier(kslot::DF_CONV2_POST_ADD_NORM, [p.len, 1, 1], &desc)?;
            } else {
                gpu.push_op(kslot::DF_CONV2_POST_ADD_NORM, [p.len, 1, 1], &desc)?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn push_df_selector_tail(
    gpu: &mut GpuExec<'_>,
    dfh: &glimmer_proto::GlimmerDFlash2Offsets,
    anchor_tok: u32,
    out_mult: f32,
    softcap: f32,
    inv_temp: f32,
    sampling: SamplingConfig,
    rng_seed: u64,
    base_pos: u32,
    lm_grid: u32,
) -> Result<(), CcsError> {
    push_df_selector_tail_at(
        gpu,
        dfh,
        anchor_tok,
        DF_NUM_DRAFTS as u32,
        scr_va(scratch::DF_LM_PART_VALS),
        scr_va(scratch::DF_LM_PART_IDS),
        scr_va(scratch::X_F16),
        scr_va(scratch::DF_DRAFT_IDS),
        out_mult,
        softcap,
        inv_temp,
        sampling,
        rng_seed,
        base_pos,
        lm_grid,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn push_df_selector_from_cands_at(
    gpu: &mut GpuExec<'_>,
    dfh: &glimmer_proto::GlimmerDFlash2Offsets,
    anchor_tok: u32,
    n_drafts: u32,
    x_f16_va: u64,
    draft_ids_out_va: u64,
    out_mult: f32,
    softcap: f32,
    inv_temp: f32,
    sampling: SamplingConfig,
    rng_seed: u64,
    base_pos: u32,
) -> Result<(), CcsError> {
    let h = HIDDEN_SIZE as u32;
    let rank = dfh.selector_rank;
    gpu.push_op(
        kslot::DF_HIDDEN_PROJ,
        [ceil_div(rank, 2), 1, 1],
        &[
            scr_va(scratch::DF_SEL_H),
            x_f16_va,
            wt_va(dfh.sel_hidden_proj),
            pack_u32x2(n_drafts, h),
            rank as u64,
        ],
    )?;
    gpu.push_op(
        kslot::DF_PAIR_SCORES,
        [n_drafts, 16, 1],
        &[
            scr_va(scratch::DF_PAIR_SCORES),
            scr_va(scratch::DF_CAND_VALS),
            scr_va(scratch::DF_CAND_IDS),
            scr_va(scratch::DF_SEL_H),
            wt_va(dfh.sel_pred_codebook),
            wt_va(dfh.sel_succ_codebook),
            pack_u32x2(anchor_tok, n_drafts),
            rank as u64,
        ],
    )?;
    gpu.push_op(
        kslot::DF_SELECT_WALK,
        [1, 1, 1],
        &[
            draft_ids_out_va,
            scr_va(scratch::DF_PAIR_SCORES),
            scr_va(scratch::DF_CAND_IDS),
            pack_u32x2(anchor_tok, n_drafts),
            pack_u32x2(out_mult.to_bits(), softcap.to_bits()),
            pack_u32x2(inv_temp.to_bits(), sampling.top_k),
            rng_seed,
            base_pos as u64,
            pack_u32x2(sampling.top_p.to_bits(), sampling.min_p.to_bits()),
        ],
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn push_df_selector_tail_at(
    gpu: &mut GpuExec<'_>,
    dfh: &glimmer_proto::GlimmerDFlash2Offsets,
    anchor_tok: u32,
    n_drafts: u32,
    part_vals_va: u64,
    part_ids_va: u64,
    x_f16_va: u64,
    draft_ids_out_va: u64,
    out_mult: f32,
    softcap: f32,
    inv_temp: f32,
    sampling: SamplingConfig,
    rng_seed: u64,
    base_pos: u32,
    lm_grid: u32,
) -> Result<(), CcsError> {
    // `LM_HEAD_M16_REDUCE` (15 WGs) writes `DF_CAND_*`; overlaps directly with `DF_HIDDEN_PROJ`
    // (128 WGs, reads `x_f16_va`, writes `DF_SEL_H`) — zero hazard, eliminates 1 barrier!
    gpu.push_op_nobarrier(
        kslot::LM_HEAD_M16_REDUCE,
        [n_drafts, 1, 1],
        &[
            scr_va(scratch::DF_CAND_VALS),
            scr_va(scratch::DF_CAND_IDS),
            part_vals_va,
            part_ids_va,
            pack_u32x2(lm_grid, 1),
        ],
    )?;
    push_df_selector_from_cands_at(
        gpu,
        dfh,
        anchor_tok,
        n_drafts,
        x_f16_va,
        draft_ids_out_va,
        out_mult,
        softcap,
        inv_temp,
        sampling,
        rng_seed,
        base_pos,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn push_df_tree_from_cands_at(
    gpu: &mut GpuExec<'_>,
    dfh: &glimmer_proto::GlimmerDFlash2Offsets,
    anchor_tok: u32,
    n_drafts: u32,
    tree_size: u32,
    x_f16_va: u64,
    draft_ids_out_va: u64,
    tree_slot_idx: usize,
    out_mult: f32,
    inv_temp: f32,
    sampling: SamplingConfig,
    rng_seed: u64,
    base_pos: u32,
) -> Result<(), CcsError> {
    let h = HIDDEN_SIZE as u32;
    let rank = dfh.selector_rank;
    let meta_off = (tree_slot_idx as u64) * 64;
    gpu.push_op(
        kslot::DF_HIDDEN_PROJ,
        [ceil_div(rank, 2), 1, 1],
        &[
            scr_va(scratch::DF_SEL_H),
            x_f16_va,
            wt_va(dfh.sel_hidden_proj),
            pack_u32x2(n_drafts, h),
            rank as u64,
        ],
    )?;
    gpu.push_op(
        kslot::DF_PAIR_SCORES,
        [n_drafts, 16, 1],
        &[
            scr_va(scratch::DF_PAIR_SCORES),
            scr_va(scratch::DF_CAND_VALS),
            scr_va(scratch::DF_CAND_IDS),
            scr_va(scratch::DF_SEL_H),
            wt_va(dfh.sel_pred_codebook),
            wt_va(dfh.sel_succ_codebook),
            pack_u32x2(anchor_tok, n_drafts),
            rank as u64,
        ],
    )?;
    let eff_slots = (tree_size.saturating_sub(1)).min(n_drafts);
    gpu.push_op(
        kslot::DF_TREE_BUILD,
        [1, 1, 1],
        &[
            draft_ids_out_va,
            scr_va(scratch::DF_TREE_PARENT) + meta_off,
            scr_va(scratch::DF_TREE_DEPTH) + meta_off,
            scr_va(scratch::DF_TREE_ANC_MASK) + meta_off,
            scr_va(scratch::DF_PAIR_SCORES),
            scr_va(scratch::DF_CAND_IDS),
            pack_u32x2(anchor_tok, eff_slots),
            pack_u32x2(tree_size, out_mult.to_bits()),
            pack_u32x2(inv_temp.to_bits(), sampling.top_k),
            rng_seed,
            base_pos as u64,
            pack_u32x2(sampling.top_p.to_bits(), sampling.min_p.to_bits()),
        ],
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn push_df_tree_from_cands(
    gpu: &mut GpuExec<'_>,
    dfh: &glimmer_proto::GlimmerDFlash2Offsets,
    anchor_tok: u32,
    n_drafts: u32,
    tree_size: u32,
    x_f16_va: u64,
    out_mult: f32,
    inv_temp: f32,
    sampling: SamplingConfig,
    rng_seed: u64,
    base_pos: u32,
) -> Result<(), CcsError> {
    push_df_tree_from_cands_at(
        gpu,
        dfh,
        anchor_tok,
        n_drafts,
        tree_size,
        x_f16_va,
        scr_va(scratch::DF_DRAFT_IDS),
        0,
        out_mult,
        inv_temp,
        sampling,
        rng_seed,
        base_pos,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn push_df_tree_tail_at(
    gpu: &mut GpuExec<'_>,
    dfh: &glimmer_proto::GlimmerDFlash2Offsets,
    anchor_tok: u32,
    n_drafts: u32,
    tree_size: u32,
    part_vals_va: u64,
    part_ids_va: u64,
    x_f16_va: u64,
    draft_ids_out_va: u64,
    tree_slot_idx: usize,
    out_mult: f32,
    inv_temp: f32,
    sampling: SamplingConfig,
    rng_seed: u64,
    base_pos: u32,
    lm_grid: u32,
) -> Result<(), CcsError> {
    gpu.push_op_nobarrier(
        kslot::LM_HEAD_M16_REDUCE,
        [n_drafts, 1, 1],
        &[
            scr_va(scratch::DF_CAND_VALS),
            scr_va(scratch::DF_CAND_IDS),
            part_vals_va,
            part_ids_va,
            pack_u32x2(lm_grid, 1),
        ],
    )?;
    push_df_tree_from_cands_at(
        gpu,
        dfh,
        anchor_tok,
        n_drafts,
        tree_size,
        x_f16_va,
        draft_ids_out_va,
        tree_slot_idx,
        out_mult,
        inv_temp,
        sampling,
        rng_seed,
        base_pos,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn push_df_tree_tail(
    gpu: &mut GpuExec<'_>,
    dfh: &glimmer_proto::GlimmerDFlash2Offsets,
    anchor_tok: u32,
    tree_size: u32,
    out_mult: f32,
    inv_temp: f32,
    sampling: SamplingConfig,
    rng_seed: u64,
    base_pos: u32,
    lm_grid: u32,
) -> Result<(), CcsError> {
    push_df_tree_tail_at(
        gpu,
        dfh,
        anchor_tok,
        DF_NUM_DRAFTS as u32,
        tree_size,
        scr_va(scratch::DF_LM_PART_VALS),
        scr_va(scratch::DF_LM_PART_IDS),
        scr_va(scratch::X_F16),
        scr_va(scratch::DF_DRAFT_IDS),
        0,
        out_mult,
        inv_temp,
        sampling,
        rng_seed,
        base_pos,
        lm_grid,
    )
}

/// Walk the accepted path in a Verify-16 tree (`parent[c] < c`) and return `(acc, emitted, acc_nodes, need_compact)`.
pub(crate) fn walk_accepted_tree_path(
    tree_tok: &[u32; DF_BLOCK_SIZE],
    tree_parent: &[u32; DF_BLOCK_SIZE],
    target_toks: &[u32; DF_BLOCK_SIZE],
    b_ver: usize,
    cap: usize,
) -> (usize, [u32; DF_BLOCK_SIZE], [u32; DF_BLOCK_SIZE], bool) {
    let mut emitted = [0u32; DF_BLOCK_SIZE];
    let mut acc_nodes = [0u32; DF_BLOCK_SIZE];
    emitted[0] = target_toks[0];
    acc_nodes[0] = 0;
    let mut acc = 1usize;
    let mut cur = 0u32;
    while acc < cap {
        let want = target_toks[cur as usize];
        let mut found = None;
        for c in (cur as usize + 1)..b_ver {
            if tree_parent[c] == cur && tree_tok[c] == want {
                found = Some(c as u32);
                break;
            }
        }
        if let Some(child) = found {
            acc_nodes[acc] = child;
            emitted[acc] = target_toks[child as usize];
            cur = child;
            acc += 1;
        } else {
            break;
        }
    }
    let need_compact = (0..acc).any(|k| acc_nodes[k] as usize != k);
    (acc, emitted, acc_nodes, need_compact)
}

/// Queue 1-dispatch GPU compaction of accepted non-spine tree KV rows (all 39 SWA + 13 Global layers)
/// and optionally `DF_TAPS` (`taps_va != 0`) into contiguous `[base_pos .. base_pos + acc)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_tree_kv_compact_at(
    gpu: &mut GpuExec<'_>,
    kv_slot_base_va: u64,
    taps_va: u64,
    tree_slot_idx: usize,
    acc_nodes: &[u32; DF_BLOCK_SIZE],
    acc: usize,
    base_pos: u32,
    max_seq_len: u32,
    no_barrier: bool,
) -> Result<(), CcsError> {
    let meta_off = (tree_slot_idx as u64) * 64;
    let mut map_bytes = [0u8; DF_BLOCK_SIZE * 4];
    for i in 0..acc {
        map_bytes[i * 4..i * 4 + 4].copy_from_slice(&acc_nodes[i].to_le_bytes());
    }
    gpu.rt
        .write_vram_bytes(VRAM_SCRATCH_BASE + scratch::DF_TREE_ACC_MAP + meta_off, &map_bytes[..acc * 4])?;
    let grid_x = if taps_va != 0 { 57u32 } else { 52u32 };
    let desc = [
        kv_slot_base_va,
        taps_va,
        scr_va(scratch::DF_TREE_ACC_MAP) + meta_off,
        pack_u32x2(base_pos, acc as u32),
        pack_u32x2(max_seq_len, if use_kv_q8() { 1u32 } else { 0u32 }),
        SWA_KV_BYTES + DF_KV_RING_BYTES,
    ];
    if no_barrier {
        gpu.push_op_nobarrier(kslot::TREE_KV_COMPACT, [grid_x, 1, 1], &desc)
    } else {
        gpu.push_op(kslot::TREE_KV_COMPACT, [grid_x, 1, 1], &desc)
    }
}

pub(crate) fn push_tree_kv_compact(
    gpu: &mut GpuExec<'_>,
    acc_nodes: &[u32; DF_BLOCK_SIZE],
    acc: usize,
    base_pos: u32,
    max_seq_len: u32,
    compact_taps: bool,
) -> Result<(), CcsError> {
    push_tree_kv_compact_at(
        gpu,
        ACTIVE_KV_BASE_VA.load(Ordering::Relaxed),
        if compact_taps { scr_va(scratch::DF_TAPS) } else { 0u64 },
        0,
        acc_nodes,
        acc,
        base_pos,
        max_seq_len,
        false,
    )
}

/// Run a full DFlash-2 `B=16` speculative step in ONE GPU sync:
/// (optional queued prev commit) -> draft 15 tokens -> verify 16 tokens in target reading `DF_DRAFT_IDS`
/// directly on GPU -> ONE `gpu.flush()` -> accept exact lossless prefix -> queue `df_commit_taps` for
/// seamless execution into the next step!
pub fn speculative_step(
    gpu: &mut GpuExec<'_>,
    hdr: &GlimmerHeader,
    anchor_tok: u32,
    seq_pos: u32,
    ctx_len: u32,
    max_seq_len: u32,
    max_emit: usize,
    inv_temp: f32,
    sampling: SamplingConfig,
    rng_seed: u64,
) -> Result<(usize, [u32; DF_BLOCK_SIZE]), CcsError> {
    let room = max_seq_len.saturating_sub(seq_pos) as usize;
    if room == 0 {
        return Err(CcsError::InvalidVramRange);
    }
    let b_ver = DF_BLOCK_SIZE.min(room);
    if b_ver < 2 || max_emit <= 1 || !has_dflash2(hdr) {
        let tok = forward_chunk(
            gpu,
            hdr,
            &[anchor_tok],
            seq_pos,
            max_seq_len,
            true,
            true,
            inv_temp,
            sampling,
            rng_seed,
        )?
        .ok_or(CcsError::InvalidVramRange)?;
        let mut out = [0u32; DF_BLOCK_SIZE];
        out[0] = tok;
        return Ok((1, out));
    }

    // 1. Draft up to 15 speculative tokens via Verify-16 ZE+PASTree tree (or chain when b_ver < 3).
    let use_tree = b_ver >= 3 && use_tree_draft();
    push_df_draft_b16(
        gpu,
        hdr,
        anchor_tok,
        seq_pos,
        ctx_len,
        inv_temp,
        sampling,
        rng_seed,
        if use_tree { Some(b_ver as u32) } else { None },
    )?;

    // 2. Verify all `b_ver` (16) tokens in ONE batched target forward pass reading `DF_DRAFT_IDS` directly on GPU!
    push_target_body(
        gpu,
        hdr,
        TokInput::Vram {
            va: scr_va(scratch::DF_DRAFT_IDS),
            len: b_ver,
        },
        seq_pos,
        max_seq_len,
        true,
        true,
        true,
        use_tree,
    )?;

    // 3. Batched full-vocab target LM head over all `b_ver` (16) rows in ONE GDDR6 pass (reads X_F16 directly!).
    let h = HIDDEN_SIZE as u32;
    let lm_grid = ceil_div(hdr.vocab_size, 512);
    let use_stage2_sampler = inv_temp > 0.0 || sampling.has_penalties();
    if use_stage2_sampler {
        gpu.push_op(
            kslot::LM_HEAD_M16_PART,
            [lm_grid, 1, 1],
            &[
                scr_va(scratch::DF_LM_PART_VALS),
                scr_va(scratch::DF_LM_PART_IDS),
                scr_va(scratch::X_F16),
                wt_va(hdr.lm_head_data_off),
                wt_va(hdr.lm_head_scale_off),
                pack_u32x2(hdr.vocab_size, h),
                pack_u32x2(lm_grid, hdr.lm_head_s2.to_bits()),
                pack_u32x2(hdr.output_multiplier.to_bits(), hdr.final_logit_softcapping.to_bits()),
                pack_u32x2(0u32, b_ver as u32),
                0u64,
                1u64, // mode 1 = RAW top-16/WG
            ],
        )?;
        push_lm_head_m16_sample(
            gpu,
            0u64,
            scr_va(scratch::DF_VERIFY_TOKS),
            lm_grid,
            b_ver as u32,
            hdr.output_multiplier,
            hdr.final_logit_softcapping,
            inv_temp,
            sampling,
            rng_seed,
            seq_pos,
            if use_tree { scr_va(scratch::DF_TREE_DEPTH) } else { 0u64 },
        )?;
    } else {
        gpu.push_op(
            kslot::LM_HEAD_M16_PART,
            [lm_grid, 1, 1],
            &[
                scr_va(scratch::DF_LM_PART_VALS),
                scr_va(scratch::DF_LM_PART_IDS),
                scr_va(scratch::X_F16),
                wt_va(hdr.lm_head_data_off),
                wt_va(hdr.lm_head_scale_off),
                pack_u32x2(hdr.vocab_size, h),
                pack_u32x2(lm_grid, hdr.lm_head_s2.to_bits()),
                pack_u32x2(hdr.output_multiplier.to_bits(), hdr.final_logit_softcapping.to_bits()),
                pack_u32x2(0u32, b_ver as u32),
                0u64,
                0u64, // mode 0 = greedy argmax
            ],
        )?;
        gpu.push_op(
            kslot::LM_HEAD_M16_REDUCE,
            [b_ver as u32, 1, 1],
            &[
                0u64,
                scr_va(scratch::DF_VERIFY_TOKS),
                scr_va(scratch::DF_LM_PART_VALS),
                scr_va(scratch::DF_LM_PART_IDS),
                pack_u32x2(lm_grid, 0),
            ],
        )?;
    }
    gpu.flush()?;

    let mut raw_draft = [0u8; DF_BLOCK_SIZE * 4];
    let mut raw_ver = [0u8; DF_BLOCK_SIZE * 4];
    gpu.rt
        .read_vram_bytes(VRAM_SCRATCH_BASE + scratch::DF_DRAFT_IDS, &mut raw_draft[..b_ver * 4])?;
    gpu.rt
        .read_vram_bytes(VRAM_SCRATCH_BASE + scratch::DF_VERIFY_TOKS, &mut raw_ver[..b_ver * 4])?;
    let mut draft_ids = [0u32; DF_BLOCK_SIZE];
    let mut target_toks = [0u32; DF_BLOCK_SIZE];
    for i in 0..b_ver {
        draft_ids[i] = u32::from_le_bytes([
            raw_draft[i * 4],
            raw_draft[i * 4 + 1],
            raw_draft[i * 4 + 2],
            raw_draft[i * 4 + 3],
        ]);
        target_toks[i] = u32::from_le_bytes([
            raw_ver[i * 4],
            raw_ver[i * 4 + 1],
            raw_ver[i * 4 + 2],
            raw_ver[i * 4 + 3],
        ]);
    }

    // 4. Lossless prefix / tree-path acceptance (`1..=min(b_ver, max_emit)`):
    let cap = b_ver.min(max_emit);
    let (acc, emitted, acc_nodes, need_compact) = if use_tree {
        let mut raw_par = [0u8; DF_BLOCK_SIZE * 4];
        gpu.rt
            .read_vram_bytes(VRAM_SCRATCH_BASE + scratch::DF_TREE_PARENT, &mut raw_par[..b_ver * 4])?;
        let mut tree_parent = [0u32; DF_BLOCK_SIZE];
        for i in 0..b_ver {
            tree_parent[i] = u32::from_le_bytes([
                raw_par[i * 4],
                raw_par[i * 4 + 1],
                raw_par[i * 4 + 2],
                raw_par[i * 4 + 3],
            ]);
        }
        walk_accepted_tree_path(&draft_ids, &tree_parent, &target_toks, b_ver, cap)
    } else {
        let mut em = [0u32; DF_BLOCK_SIZE];
        em[0] = target_toks[0];
        let mut a = 1usize;
        while a < cap && target_toks[a - 1] == draft_ids[a] {
            em[a] = target_toks[a];
            a += 1;
        }
        (a, em, [0u32; DF_BLOCK_SIZE], false)
    };
    let last_tok = emitted[acc - 1];
    let is_eos = last_tok == glimmer_proto::EOS_TOKEN_ID
        || last_tok == glimmer_proto::EOT_TOKEN_ID
        || last_tok == glimmer_proto::EOM_TOKEN_ID;

    // 5. Queue optional 1-dispatch tree KV+tap compaction and accepted tap commit!
    if need_compact {
        push_tree_kv_compact(gpu, &acc_nodes, acc, seq_pos, max_seq_len, !is_eos)?;
    }
    if !is_eos {
        df_commit_taps(gpu, hdr, acc as u32, seq_pos)?;
    }

    Ok((acc, emitted))
}

/// Multi-slot continuous-batching decode / speculative-verify step for `CHGL4NV4` (`1..=4` users, `total_b <= 16`).
pub fn decode_batch(
    gpu: &mut GpuExec<'_>,
    hdr: &GlimmerHeader,
    plans: &[BatchUserPlan],
    max_seq_len: u32,
) -> Result<[BatchSlotResp; MAX_KV_SLOTS], CcsError> {
    let h = HIDDEN_SIZE as u32;
    let inter = INTERMEDIATE_SIZE as u32;
    let q_dim = Q_DIM as u32;
    let qkvg_dim = QKVG_DIM as u32;
    let lm_grid = ceil_div(hdr.vocab_size, 512);
    let n_layers = hdr.num_layers as usize;
    let has_df = has_dflash2(hdr);
    let any_df_taps = has_df && plans.iter().any(|p| p.want_df_taps);
    let dfh = &hdr.dflash2;

    let mut total_b = 0u32;
    let mut total_drafts = 0u32;
    let mut draft_blk_b = 0u32;
    let mut df_blk_offs = [0u32; MAX_KV_SLOTS];
    let mut draft_offs = [0u32; MAX_KV_SLOTS];
    for (ui, p) in plans.iter().enumerate() {
        if p.len == 0 || p.seq_pos.saturating_add(p.len) > max_seq_len {
            return Err(CcsError::InvalidVramRange);
        }
        total_b += p.len;
        if p.len > 1 && has_df {
            df_blk_offs[ui] = draft_blk_b;
            draft_blk_b += p.len;
            draft_offs[ui] = total_drafts;
            total_drafts += p.len - 1;
        }
    }
    if total_b == 0 || total_b > DF_BLOCK_SIZE as u32 {
        return Err(CcsError::InvalidVramRange);
    }

    // 1. Pre-write CPU token IDs: pack ALL drafting users' `[anchor, mask...]` into ONE 64-byte `TOK_IDS[0..16]`
    //    write (tail padded with `mask_token_id` so `M=16` DPAS stays clean), non-drafting directly into `DF_DRAFT_IDS`.
    if total_drafts > 0 {
        let mask_b = dfh.mask_token_id.to_le_bytes();
        let mut init_bytes = [0u8; DF_BLOCK_SIZE * 4];
        for i in 0..DF_BLOCK_SIZE {
            init_bytes[i * 4..i * 4 + 4].copy_from_slice(&mask_b);
        }
        for (ui, p) in plans.iter().enumerate() {
            if p.len > 1 {
                let bo = df_blk_offs[ui] as usize;
                init_bytes[bo * 4..bo * 4 + 4].copy_from_slice(&p.anchor_tok.to_le_bytes());
            } else {
                gpu.rt.write_vram_bytes(
                    VRAM_SCRATCH_BASE + scratch::DF_DRAFT_IDS + (p.row_off as u64) * 4,
                    &p.anchor_tok.to_le_bytes(),
                )?;
            }
        }
        gpu.rt.write_vram_bytes(VRAM_SCRATCH_BASE + scratch::TOK_IDS, &init_bytes)?;
    } else {
        for p in plans.iter() {
            gpu.rt.write_vram_bytes(
                VRAM_SCRATCH_BASE + scratch::DF_DRAFT_IDS + (p.row_off as u64) * 4,
                &p.anchor_tok.to_le_bytes(),
            )?;
        }
    }

    // 2. Phase A: ONE batched 5-layer DFlash-2 draft across all drafting users into packed `NORM_OUT[0..total_drafts]`,
    //    followed by ONE shared `LM_HEAD_M16_PART` and per-user `CandidateSelector` walks!
    if total_drafts > 0 {
        let b_df = DF_BLOCK_SIZE as u32;
        gpu.push_op(
            kslot::EMBED_LOOKUP,
            [b_df, 1, 1],
            &[
                scr_va(scratch::DF_X),
                scr_va(scratch::TOK_IDS),
                wt_va(hdr.embed_data_off),
                wt_va(hdr.embed_scale_off),
                pack_u32x2(hdr.embed_s2.to_bits(), 0),
                pack_u32x2(h, hdr.vocab_size),
            ],
        )?;
        push_df_draft_batch_body(gpu, dfh, plans, &df_blk_offs, &draft_offs)?;

        gpu.push_op(
            kslot::LM_HEAD_M16_PART,
            [lm_grid, 1, 1],
            &[
                scr_va(scratch::DF_LM_PART_VALS),
                scr_va(scratch::DF_LM_PART_IDS),
                scr_va(scratch::NORM_OUT),
                wt_va(hdr.lm_head_data_off),
                wt_va(hdr.lm_head_scale_off),
                pack_u32x2(hdr.vocab_size, h),
                pack_u32x2(lm_grid, hdr.lm_head_s2.to_bits()),
                pack_u32x2(hdr.output_multiplier.to_bits(), hdr.final_logit_softcapping.to_bits()),
                pack_u32x2(0u32, total_drafts),
                0u64,
                1u64,
            ],
        )?;

        let use_tree = use_tree_draft();
        for (ui, p) in plans.iter().enumerate() {
            if p.len <= 1 {
                continue;
            }
            let n_d = p.len - 1;
            let part_off = (draft_offs[ui] as u64) * (lm_grid as u64) * 16 * 4;
            let x_va = scr_va(scratch::NORM_OUT) + (draft_offs[ui] as u64) * (h as u64) * 2;
            let dst_va = scr_va(scratch::DF_DRAFT_IDS) + (p.row_off as u64) * 4;
            if use_tree && p.len >= 3 {
                push_df_tree_tail_at(
                    gpu,
                    dfh,
                    p.anchor_tok,
                    n_d,
                    p.len,
                    scr_va(scratch::DF_LM_PART_VALS) + part_off,
                    scr_va(scratch::DF_LM_PART_IDS) + part_off,
                    x_va,
                    dst_va,
                    ui,
                    DF_ZE_OUT_MULT,
                    p.inv_temp,
                    p.sampling,
                    p.rng_seed,
                    p.seq_pos,
                    lm_grid,
                )?;
            } else {
                push_df_selector_tail_at(
                    gpu,
                    dfh,
                    p.anchor_tok,
                    n_d,
                    scr_va(scratch::DF_LM_PART_VALS) + part_off,
                    scr_va(scratch::DF_LM_PART_IDS) + part_off,
                    x_va,
                    dst_va,
                    DF_ZE_OUT_MULT,
                    0.0,
                    p.inv_temp,
                    p.sampling,
                    p.rng_seed,
                    p.seq_pos,
                    lm_grid,
                )?;
            }
        }
    }

    // 3. Phase B: ONE shared 52-layer NVFP4 target forward pass over all `total_b` (`<= 16`) packed tokens!
    gpu.push_op(
        kslot::EMBED_LOOKUP,
        [total_b, 1, 1],
        &[
            scr_va(scratch::RES),
            scr_va(scratch::DF_DRAFT_IDS),
            wt_va(hdr.embed_data_off),
            wt_va(hdr.embed_scale_off),
            pack_u32x2(hdr.embed_s2.to_bits(), 1),
            pack_u32x2(h, hdr.vocab_size),
        ],
    )?;
    gpu.push_op(
        kslot::RMS_NORM,
        [total_b, 1, 1],
        &[
            scr_va(scratch::X_F16),
            scr_va(scratch::RES),
            wt_va(hdr.layers[0].in_norm),
            pack_u32x2(h, RMS_NORM_EPS.to_bits()),
            pack_u32x2((1u32 << 31) | 1u32, 0),
        ],
    )?;

    let qkvg_sk = 4u32;
    let wo_sk = 4u32;
    let down_sk = 6u32;
    let xe_cores = gpu.rt.xe_cores();
    let use_tree = has_df && use_tree_draft();

    for li in 0..n_layers {
        let l = &hdr.layers[li];
        let is_swa = if l.layer_kind == LAYER_KIND_SWA { 1u32 } else { 0u32 };

        push_linear_f16_sk(
            gpu,
            scr_va(scratch::QKVG),
            scr_va(scratch::X_F16),
            l.w_qkvg_data,
            l.w_qkvg_scale,
            l.w_qkvg_s2,
            total_b,
            qkvg_dim,
            h,
            qkvg_sk,
        )?;
        push_batch_qk_and_gqa(
            gpu,
            plans,
            total_b,
            is_swa,
            l.kv_layer_idx,
            max_seq_len,
            qkvg_sk,
            xe_cores,
            use_tree,
        )?;
        push_linear_f16_sk(
            gpu,
            scr_va(scratch::SPLIT_DELTA),
            scr_va(scratch::X_F16),
            l.w_o_data,
            l.w_o_scale,
            l.w_o_s2,
            total_b,
            h,
            q_dim,
            wo_sk,
        )?;
        gpu.push_op(
            kslot::POST_ADD_PRE_NORM,
            [total_b, 1, 1],
            &[
                scr_va(scratch::RES),
                scr_va(scratch::X_F16),
                scr_va(scratch::SPLIT_DELTA),
                wt_va(l.post_attn_norm),
                wt_va(l.pre_ffn_norm),
                pack_u32x2(h, 2),
                pack_u32x2(POST_NORM_EPS.to_bits(), RMS_NORM_EPS.to_bits()),
                pack_u32x2(wo_sk, total_b * h),
            ],
        )?;
        if total_b <= 2 {
            let gu_grid = ceil_div(inter, 128);
            gpu.push_op(
                kslot::NVFP4_GATE_UP_SWIGLU,
                [gu_grid, total_b, 1],
                &[
                    scr_va(scratch::FFN_ACT),
                    scr_va(scratch::X_F16),
                    wt_va(l.w_gu_data),
                    wt_va(l.w_gu_scale),
                    pack_u32x2(inter, h),
                    pack_u32x2(l.w_gu_s2.to_bits(), gu_grid),
                ],
            )?;
        } else {
            push_m16_gate_up_swiglu_f16(
                gpu,
                scr_va(scratch::FFN_ACT),
                scr_va(scratch::X_F16),
                l.w_gu_data,
                l.w_gu_scale,
                l.w_gu_s2,
                total_b,
                inter,
                h,
            )?;
        }
        push_linear_f16_sk(
            gpu,
            scr_va(scratch::SPLIT_DELTA),
            scr_va(scratch::FFN_ACT),
            l.w_down_data,
            l.w_down_scale,
            l.w_down_s2,
            total_b,
            h,
            inter,
            down_sk,
        )?;
        let next_norm_off = if li + 1 < n_layers {
            hdr.layers[li + 1].in_norm
        } else {
            hdr.final_norm_off
        };
        gpu.push_op(
            kslot::POST_ADD_PRE_NORM,
            [total_b, 1, 1],
            &[
                scr_va(scratch::RES),
                scr_va(scratch::X_F16),
                scr_va(scratch::SPLIT_DELTA),
                wt_va(l.post_ffn_norm),
                wt_va(next_norm_off),
                pack_u32x2(h, 2),
                pack_u32x2(POST_NORM_EPS.to_bits(), RMS_NORM_EPS.to_bits()),
                pack_u32x2(down_sk, total_b * h),
            ],
        )?;
        if any_df_taps {
            for (slot_idx, &tap_layer) in dfh.target_layers.iter().enumerate() {
                if li as u32 == tap_layer {
                    let desc = [
                        scr_va(scratch::DF_TAPS),
                        scr_va(scratch::RES),
                        pack_u32x2(slot_idx as u32, h),
                    ];
                    if li + 1 < n_layers {
                        gpu.push_op_nobarrier(kslot::DF_TAP_COPY, [total_b, 1, 1], &desc)?;
                    } else {
                        gpu.push_op(kslot::DF_TAP_COPY, [total_b, 1, 1], &desc)?;
                    }
                    break;
                }
            }
        }
    }

    // 4. ONE shared Stage-1 `LM_HEAD_M16_PART` (mode=1 unperturbed top-16) + per-user Stage-2 exact sampler!
    gpu.push_op(
        kslot::LM_HEAD_M16_PART,
        [lm_grid, 1, 1],
        &[
            scr_va(scratch::DF_LM_PART_VALS),
            scr_va(scratch::DF_LM_PART_IDS),
            scr_va(scratch::X_F16),
            wt_va(hdr.lm_head_data_off),
            wt_va(hdr.lm_head_scale_off),
            pack_u32x2(hdr.vocab_size, h),
            pack_u32x2(lm_grid, hdr.lm_head_s2.to_bits()),
            pack_u32x2(hdr.output_multiplier.to_bits(), hdr.final_logit_softcapping.to_bits()),
            pack_u32x2(0u32, total_b),
            0u64,
            1u64,
        ],
    )?;
    for (ui, p) in plans.iter().enumerate() {
        let part_off = (p.row_off as u64) * (lm_grid as u64) * 16 * 4;
        let out_va = scr_va(scratch::DF_VERIFY_TOKS) + (p.row_off as u64) * 4;
        let counts_va = if p.sampling.has_penalties() {
            token_counts_va_for(p.slot_idx)
        } else {
            0u64
        };
        let tree_depth_va = if use_tree && p.len >= 3 {
            scr_va(scratch::DF_TREE_DEPTH) + (ui as u64) * 64
        } else {
            0u64
        };
        push_lm_head_m16_sample_at(
            gpu,
            0u64,
            out_va,
            scr_va(scratch::DF_LM_PART_VALS) + part_off,
            scr_va(scratch::DF_LM_PART_IDS) + part_off,
            counts_va,
            lm_grid,
            p.len,
            hdr.output_multiplier,
            hdr.final_logit_softcapping,
            p.inv_temp,
            p.sampling,
            p.rng_seed,
            p.seq_pos,
            tree_depth_va,
            ui + 1 < plans.len(),
        )?;
    }
    gpu.flush()?;

    // 5. Phase C: Verify lossless acceptance per user, compact non-spine tree branches, and queue tap commits!
    let mut raw_draft = [0u8; DF_BLOCK_SIZE * 4];
    let mut raw_ver = [0u8; DF_BLOCK_SIZE * 4];
    gpu.rt.read_vram_bytes(VRAM_SCRATCH_BASE + scratch::DF_DRAFT_IDS, &mut raw_draft[..(total_b as usize) * 4])?;
    gpu.rt.read_vram_bytes(VRAM_SCRATCH_BASE + scratch::DF_VERIFY_TOKS, &mut raw_ver[..(total_b as usize) * 4])?;
    let any_tree = use_tree && plans.iter().any(|p| p.len >= 3);
    let mut raw_par = [0u8; MAX_KV_SLOTS * DF_BLOCK_SIZE * 4];
    if any_tree {
        gpu.rt.read_vram_bytes(
            VRAM_SCRATCH_BASE + scratch::DF_TREE_PARENT,
            &mut raw_par[..plans.len() * DF_BLOCK_SIZE * 4],
        )?;
    }
    let mut out = [BatchSlotResp::default(); MAX_KV_SLOTS];
    let mut accs = [0u32; MAX_KV_SLOTS];
    let mut need_compacts = [false; MAX_KV_SLOTS];
    let mut compact_taps_flags = [false; MAX_KV_SLOTS];
    let mut compact_accs = [0usize; MAX_KV_SLOTS];
    let mut compact_nodes = [[0u32; DF_BLOCK_SIZE]; MAX_KV_SLOTS];
    for (ui, p) in plans.iter().enumerate() {
        let ro = p.row_off as usize;
        let len = p.len as usize;
        let mut drafts = [0u32; DF_BLOCK_SIZE];
        let mut vers = [0u32; DF_BLOCK_SIZE];
        for i in 0..len {
            let o = (ro + i) * 4;
            drafts[i] = u32::from_le_bytes([raw_draft[o], raw_draft[o + 1], raw_draft[o + 2], raw_draft[o + 3]]);
            vers[i] = u32::from_le_bytes([raw_ver[o], raw_ver[o + 1], raw_ver[o + 2], raw_ver[o + 3]]);
        }
        let cap = len.min(p.max_emit).max(1);
        let (acc, emitted, acc_nodes, need_compact) = if use_tree && len >= 3 {
            let mut tree_parent = [0u32; DF_BLOCK_SIZE];
            let pbase = ui * DF_BLOCK_SIZE * 4;
            for i in 0..len {
                let o = pbase + i * 4;
                tree_parent[i] = u32::from_le_bytes([raw_par[o], raw_par[o + 1], raw_par[o + 2], raw_par[o + 3]]);
            }
            walk_accepted_tree_path(&drafts, &tree_parent, &vers, len, cap)
        } else {
            let mut em = [0u32; DF_BLOCK_SIZE];
            em[0] = vers[0];
            let mut a = 1usize;
            while a < cap && vers[a - 1] == drafts[a] {
                em[a] = vers[a];
                a += 1;
            }
            (a, em, [0u32; DF_BLOCK_SIZE], false)
        };
        out[ui].tokens[..acc].copy_from_slice(&emitted[..acc]);
        out[ui].acc = acc as u32;
        out[ui].new_pos = p.seq_pos.saturating_add(acc as u32);
        let last_tok = emitted[acc - 1];
        let finished = last_tok == glimmer_proto::EOS_TOKEN_ID
            || last_tok == glimmer_proto::EOT_TOKEN_ID
            || last_tok == glimmer_proto::EOM_TOKEN_ID;
        accs[ui] = if finished { 0 } else { acc as u32 };
        if need_compact {
            need_compacts[ui] = true;
            compact_taps_flags[ui] = !finished && p.want_df_taps && has_df;
            compact_accs[ui] = acc;
            compact_nodes[ui] = acc_nodes;
        }
    }
    if let Some(last_c_ui) = (0..plans.len()).rev().find(|&i| need_compacts[i]) {
        for (ui, p) in plans.iter().enumerate() {
            if !need_compacts[ui] {
                continue;
            }
            let taps_va = if compact_taps_flags[ui] {
                scr_va(scratch::DF_TAPS) + (p.row_off as u64) * 5 * (h as u64) * 4
            } else {
                0u64
            };
            push_tree_kv_compact_at(
                gpu,
                slot_kv_base_va(p.slot_idx),
                taps_va,
                ui,
                &compact_nodes[ui],
                compact_accs[ui],
                p.seq_pos,
                max_seq_len,
                ui < last_c_ui,
            )?;
        }
    }
    if any_df_taps {
        df_commit_taps_batch(gpu, dfh, plans, &accs[..plans.len()], total_b)?;
    }
    Ok(out)
}

/// Time individual Layer-0 decode (`B=1`), verify (`B=16`), prefill (`B=prefill_m`), and LM head
/// kernels on live hardware and print exact microseconds + effective GB/s / TFLOPS to serial console.
pub fn bench_breakdown(
    gpu: &mut GpuExec<'_>,
    hdr: &GlimmerHeader,
    prefill_m: u32,
) -> Result<(), CcsError> {
    use chaos::{kprintln, time};

    let l = &hdr.layers[0];
    let h = HIDDEN_SIZE as u32;
    let inter = INTERMEDIATE_SIZE as u32;
    let q_dim = Q_DIM as u32;
    let qkvg_dim = QKVG_DIM as u32;
    let gu_dim = GATE_UP_DIM as u32;
    let pm = prefill_m.clamp(4, MAX_PREFILL_BATCH as u32);
    let lm_grid = ceil_div(hdr.vocab_size, 512);

    const ITERS: u32 = 8;

    fn measure<F: FnMut(&mut GpuExec<'_>) -> Result<(), CcsError>>(
        gpu: &mut GpuExec<'_>,
        name: &str,
        bytes_per_call: u64,
        flops_per_call: u64,
        mut f: F,
    ) -> Result<(), CcsError> {
        f(gpu)?;
        gpu.flush()?;
        let t0 = time::now_us();
        for _ in 0..ITERS {
            f(gpu)?;
        }
        gpu.flush()?;
        let dt = time::now_us().saturating_sub(t0);
        let avg_us = dt / (ITERS as u64);
        let gbps_x10 = if avg_us > 0 { (bytes_per_call * 10) / (avg_us * 1000) } else { 0 };
        let tflops_x10 = if avg_us > 0 { (flops_per_call / 100_000) / avg_us } else { 0 };
        kprintln!(
            "[bench] {:<22} avg={:5}us  bw={:3}.{} GB/s  perf={:2}.{} TFLOPS",
            name,
            avg_us,
            gbps_x10 / 10,
            gbps_x10 % 10,
            tflops_x10 / 10,
            tflops_x10 % 10
        );
        Ok(())
    }

    // Seed scratch activations with clean finite values so no benchmark hits uninitialized NaNs.
    let seed_toks = [1u32; MAX_PREFILL_BATCH];
    let mut seed_bytes = [0u8; MAX_PREFILL_BATCH * 4];
    for (i, &t) in seed_toks.iter().enumerate() {
        seed_bytes[i * 4..i * 4 + 4].copy_from_slice(&t.to_le_bytes());
    }
    gpu.rt.write_vram_bytes(VRAM_SCRATCH_BASE + scratch::TOK_IDS, &seed_bytes[..(pm as usize) * 4])?;
    gpu.push_op(
        kslot::EMBED_LOOKUP,
        [pm, 1, 1],
        &[
            scr_va(scratch::RES),
            scr_va(scratch::TOK_IDS),
            wt_va(hdr.embed_data_off),
            wt_va(hdr.embed_scale_off),
            pack_u32x2(hdr.embed_s2.to_bits(), 1),
            pack_u32x2(h, hdr.vocab_size),
        ],
    )?;
    gpu.push_op(
        kslot::RMS_NORM,
        [pm, 1, 1],
        &[
            scr_va(scratch::NORM_OUT),
            scr_va(scratch::RES),
            wt_va(l.in_norm),
            pack_u32x2(h, RMS_NORM_EPS.to_bits()),
            pack_u32x2(1, 0),
        ],
    )?;
    gpu.push_op(
        kslot::RMS_NORM,
        [pm, 1, 1],
        &[
            scr_va(scratch::ATTN_OUT),
            scr_va(scratch::RES),
            wt_va(l.in_norm),
            pack_u32x2(q_dim, RMS_NORM_EPS.to_bits()),
            pack_u32x2(1, 0),
        ],
    )?;
    push_f32_to_f16(gpu, scr_va(scratch::X_F16), scr_va(scratch::NORM_OUT), pm * h, 1.0)?;
    push_linear_f16_sk(gpu, scr_va(scratch::GATE_UP), scr_va(scratch::X_F16), l.w_gu_data, l.w_gu_scale, l.w_gu_s2, pm, gu_dim, h, 1)?;
    gpu.push_op(
        kslot::SWIGLU,
        [ceil_div(inter, 256), pm, 1],
        &[scr_va(scratch::FFN_ACT), scr_va(scratch::GATE_UP), pack_u32x2(inter, 1)],
    )?;
    gpu.flush()?;

    let nvfp4_bytes = |n: u32, k: u32| -> u64 { ((n as u64) * (k as u64) * 9) / 16 };

    measure(gpu, "dec_qkvg (256N,sk4)", nvfp4_bytes(qkvg_dim, h), 2 * (qkvg_dim as u64) * (h as u64), |g| {
        push_linear_f16_sk(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_qkvg_data, l.w_qkvg_scale, l.w_qkvg_s2, 1, qkvg_dim, h, 4)
    })?;
    measure(gpu, "dec_wo   (256N,sk4)", nvfp4_bytes(h, q_dim), 2 * (h as u64) * (q_dim as u64), |g| {
        push_linear_f16_sk(g, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::X_F16), l.w_o_data, l.w_o_scale, l.w_o_s2, 1, h, q_dim, 4)
    })?;
    measure(gpu, "dec_gu_swiglu (39936)", nvfp4_bytes(gu_dim, h), 2 * (gu_dim as u64) * (h as u64), |g| {
        let gu_grid = ceil_div(inter, 128);
        g.push_op(
            kslot::NVFP4_GATE_UP_SWIGLU,
            [gu_grid, 1, 1],
            &[
                scr_va(scratch::FFN_ACT),
                scr_va(scratch::X_F16),
                wt_va(l.w_gu_data),
                wt_va(l.w_gu_scale),
                pack_u32x2(inter, h),
                pack_u32x2(l.w_gu_s2.to_bits(), gu_grid),
            ],
        )
    })?;
    measure(gpu, "dec_down (256N,sk6)", nvfp4_bytes(h, inter), 2 * (h as u64) * (inter as u64), |g| {
        push_linear_f16_sk(g, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::FFN_ACT), l.w_down_data, l.w_down_scale, l.w_down_s2, 1, h, inter, 6)
    })?;
    measure(gpu, "dec_lm_head (202048)", nvfp4_bytes(hdr.vocab_size, h), 2 * (hdr.vocab_size as u64) * (h as u64), |g| {
        g.push_op(
            kslot::LM_HEAD_PART,
            [lm_grid, 1, 1],
            &[
                scr_va(scratch::LM_PART_VALS),
                scr_va(scratch::LM_PART_IDS),
                scr_va(scratch::X_F16),
                wt_va(hdr.lm_head_data_off),
                wt_va(hdr.lm_head_scale_off),
                pack_u32x2(hdr.vocab_size, h),
                pack_u32x2(lm_grid, hdr.lm_head_s2.to_bits()),
                pack_u32x2(hdr.output_multiplier.to_bits(), hdr.final_logit_softcapping.to_bits()),
                0u64,
                0u64,
            ],
        )
    })?;
    let lm_m16_grid = ceil_div(hdr.vocab_size, 512);
    measure(gpu, "m16_qkvg (256N,sk4)", nvfp4_bytes(qkvg_dim, h), 32 * (qkvg_dim as u64) * (h as u64), |g| {
        push_linear_f16_sk(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_qkvg_data, l.w_qkvg_scale, l.w_qkvg_s2, 16, qkvg_dim, h, 4)
    })?;
    measure(gpu, "m16_wo   (128N,sk4)", nvfp4_bytes(h, q_dim), 32 * (h as u64) * (q_dim as u64), |g| {
        push_linear_f16_sk(g, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::X_F16), l.w_o_data, l.w_o_scale, l.w_o_s2, 16, h, q_dim, 4)
    })?;
    measure(gpu, "m16_gu_swi (16,39936)", nvfp4_bytes(gu_dim, h), 32 * (gu_dim as u64) * (h as u64), |g| {
        push_m16_gate_up_swiglu_f16(g, scr_va(scratch::FFN_ACT), scr_va(scratch::X_F16), l.w_gu_data, l.w_gu_scale, l.w_gu_s2, 16, inter, h)
    })?;
    measure(gpu, "m16_down (256N,sk6)", nvfp4_bytes(h, inter), 32 * (h as u64) * (inter as u64), |g| {
        push_linear_f16_sk(g, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::FFN_ACT), l.w_down_data, l.w_down_scale, l.w_down_s2, 16, h, inter, 6)
    })?;
    measure(gpu, "m16_lm_m0 (5K,395)", nvfp4_bytes(hdr.vocab_size, h), 32 * (hdr.vocab_size as u64) * (h as u64), |g| {
        g.push_op(
            kslot::LM_HEAD_M16_PART,
            [lm_m16_grid, 1, 1],
            &[
                scr_va(scratch::DF_LM_PART_VALS),
                scr_va(scratch::DF_LM_PART_IDS),
                scr_va(scratch::X_F16),
                wt_va(hdr.lm_head_data_off),
                wt_va(hdr.lm_head_scale_off),
                pack_u32x2(hdr.vocab_size, h),
                pack_u32x2(lm_m16_grid, hdr.lm_head_s2.to_bits()),
                pack_u32x2(hdr.output_multiplier.to_bits(), hdr.final_logit_softcapping.to_bits()),
                pack_u32x2(0u32, 16),
                0u64,
                0u64,
            ],
        )
    })?;
    measure(gpu, "m16_lm_m1 (5K,395)", nvfp4_bytes(hdr.vocab_size, h), 32 * (hdr.vocab_size as u64) * (h as u64), |g| {
        g.push_op(
            kslot::LM_HEAD_M16_PART,
            [lm_m16_grid, 1, 1],
            &[
                scr_va(scratch::DF_LM_PART_VALS),
                scr_va(scratch::DF_LM_PART_IDS),
                scr_va(scratch::X_F16),
                wt_va(hdr.lm_head_data_off),
                wt_va(hdr.lm_head_scale_off),
                pack_u32x2(hdr.vocab_size, h),
                pack_u32x2(lm_m16_grid, hdr.lm_head_s2.to_bits()),
                pack_u32x2(hdr.output_multiplier.to_bits(), hdr.final_logit_softcapping.to_bits()),
                pack_u32x2(0u32, 16),
                0u64,
                1u64,
            ],
        )
    })?;
    let kv0_va = swa_layer_va(l.kv_layer_idx);
    measure(gpu, "qk_rope_m16 (sk4)", 16 * 4 * (qkvg_dim as u64) * 4, 1, |g| {
        g.push_op(
            kslot::QK_NORM_ROPE_KV,
            [34, 16, 1],
            &[
                scr_va(scratch::Q_ROT),
                kv0_va,
                scr_va(scratch::QKVG),
                pack_u32x2(128, 1),
                pack_u32x2(SWA_WINDOW as u32, ROPE_INV_STEP_500K.to_bits()),
                pack_u32x2(RMS_NORM_EPS.to_bits(), 4),
                (16 * qkvg_dim) as u64,
            ],
        )
    })?;
    measure(gpu, "gqa_xmx (T=128,sk1)", 128 * 1024, 16 * 128 * 32 * 128 * 4, |g| {
        g.push_op(
            kslot::GQA_M16_XMX,
            [32, 1, 1],
            &[
                scr_va(scratch::X_F16),
                scr_va(scratch::Q_ROT),
                kv0_va,
                scr_va(scratch::QKVG),
                pack_u32x2(128, 3),
                pack_u32x2(SWA_WINDOW as u32, QK_ATTN_SCALE_LOG2E.to_bits()),
                16u64,
            ],
        )
    })?;
    measure(gpu, "gqa_xmx (T=2048,sk1)", 2048 * 1024, 16 * 2048 * 32 * 128 * 4, |g| {
        g.push_op(
            kslot::GQA_M16_XMX,
            [32, 1, 1],
            &[
                scr_va(scratch::X_F16),
                scr_va(scratch::Q_ROT),
                kv0_va,
                scr_va(scratch::QKVG),
                pack_u32x2(2048, 3),
                pack_u32x2(SWA_WINDOW as u32, QK_ATTN_SCALE_LOG2E.to_bits()),
                16u64,
            ],
        )
    })?;
    measure(gpu, "gqa_xmx (T=2048,sk8)", 2048 * 1024, 16 * 2048 * 32 * 128 * 4, |g| {
        g.push_op(
            kslot::GQA_M16_XMX,
            [32, 1, 8],
            &[
                scr_va(scratch::GATE_UP),
                scr_va(scratch::Q_ROT),
                kv0_va,
                scr_va(scratch::QKVG),
                pack_u32x2(2048, 3),
                pack_u32x2(SWA_WINDOW as u32, QK_ATTN_SCALE_LOG2E.to_bits()),
                pack_u32x2(16, 8),
            ],
        )?;
        g.push_op(
            kslot::GQA_REDUCE_GATE,
            [4, 16, 1],
            &[
                scr_va(scratch::X_F16),
                scr_va(scratch::GATE_UP),
                scr_va(scratch::QKVG),
                pack_u32x2(8u32 | (1u32 << 31), 16),
            ],
        )
    })?;
    measure(gpu, "post_pre_m16 (sk6)", 16 * 8 * (h as u64) * 4, 1, |g| {
        g.push_op(
            kslot::POST_ADD_PRE_NORM,
            [16, 1, 1],
            &[
                scr_va(scratch::RES),
                scr_va(scratch::X_F16),
                scr_va(scratch::SPLIT_DELTA),
                wt_va(l.post_ffn_norm),
                wt_va(l.in_norm),
                pack_u32x2(h, 2),
                pack_u32x2(POST_NORM_EPS.to_bits(), RMS_NORM_EPS.to_bits()),
                pack_u32x2(6, 16 * h),
            ],
        )
    })?;
    if has_dflash2(hdr) {
        let dfh = &hdr.dflash2;
        measure(gpu, "df_conv2_proj (sk8)", (DF_CONV_PROJ_DIM as u64) * (h as u64) * 2, 32 * (DF_CONV_PROJ_DIM as u64) * (h as u64), |g| {
            g.push_op(
                kslot::DF_CONV2_PROJ_PRE,
                [ceil_div(DF_CONV_PROJ_DIM as u32, 128), 8, 1],
                &[
                    scr_va(scratch::DF_CONV_PART),
                    scr_va(scratch::X_F16),
                    wt_va(dfh.layers[0].attn_conv_proj),
                    pack_u32x2(16, DF_CONV_PROJ_DIM as u32),
                    pack_u32x2(h, 8),
                ],
            )
        })?;
        let ring0_va = df_ring_layer_va(0);
        measure(gpu, "df_win_gqa (T=128)", 128 * 4096, 16 * 144 * 32 * 128 * 4, |g| {
            g.push_op(
                kslot::DF_WINDOW_GQA,
                [32, 1, 1],
                &[
                    scr_va(scratch::DF_ATTN_OUT),
                    scr_va(scratch::DF_Q_ROT),
                    scr_va(scratch::DF_K_BLK),
                    scr_va(scratch::DF_V_BLK),
                    ring0_va,
                    pack_u32x2(128, (1u32 << 31) | 16u32),
                    1u64,
                ],
            )
        })?;
        measure(gpu, "df_win_gqa (T=2048,s1)", 2048 * 4096, 16 * 2064 * 32 * 128 * 4, |g| {
            g.push_op(
                kslot::DF_WINDOW_GQA,
                [32, 1, 1],
                &[
                    scr_va(scratch::DF_ATTN_OUT),
                    scr_va(scratch::DF_Q_ROT),
                    scr_va(scratch::DF_K_BLK),
                    scr_va(scratch::DF_V_BLK),
                    ring0_va,
                    pack_u32x2(2048, (1u32 << 31) | 16u32),
                    1u64,
                ],
            )
        })?;
        measure(gpu, "df_win_gqa (T=2048,s8)", 2048 * 4096, 16 * 2064 * 32 * 128 * 4, |g| {
            g.push_op(
                kslot::DF_WINDOW_GQA,
                [32, 1, 8],
                &[
                    scr_va(scratch::DF_GATE_UP),
                    scr_va(scratch::DF_Q_ROT),
                    scr_va(scratch::DF_K_BLK),
                    scr_va(scratch::DF_V_BLK),
                    ring0_va,
                    pack_u32x2(2048, (1u32 << 31) | 16u32),
                    8u64,
                ],
            )?;
            g.push_op(
                kslot::GQA_REDUCE_GATE,
                [4, 16, 1],
                &[
                    scr_va(scratch::DF_ATTN_OUT),
                    scr_va(scratch::DF_GATE_UP),
                    0u64,
                    pack_u32x2(8u32 | (1u32 << 30) | (1u32 << 31), 16),
                ],
            )
        })?;
        // Single-shot timing of full DFlash-2 draft + commit stages.
        let t_df = time::now_us();
        push_df_draft_b16(gpu, hdr, 1, 128, 128, 0.0, SamplingConfig::GREEDY, 1, None)?;
        gpu.flush()?;
        let df_us = time::now_us().saturating_sub(t_df);
        let t_cm = time::now_us();
        df_commit_taps(gpu, hdr, 8, 128)?;
        gpu.flush()?;
        let cm_us = time::now_us().saturating_sub(t_cm);
        kprintln!("[bench] {:<22} avg={:5}us  (full 5L draft + top16 LM + selector)", "df_draft_b16 (full)", df_us);
        kprintln!("[bench] {:<22} avg={:5}us  (fc + 5L KV ring commit)", "df_commit_taps (8)", cm_us);
    }
    push_f32_to_f16(gpu, scr_va(scratch::X_F16), scr_va(scratch::NORM_OUT), pm * h, 1.0)?;
    measure(gpu, "pf_qkvg (M,8704)", nvfp4_bytes(qkvg_dim, h), 2 * (pm as u64) * (qkvg_dim as u64) * (h as u64), |g| {
        push_linear_f16_sk(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_qkvg_data, l.w_qkvg_scale, l.w_qkvg_s2, pm, qkvg_dim, h, 1)
    })?;
    measure(gpu, "pf_gu256 (M,39936)", nvfp4_bytes(gu_dim, h), 2 * (pm as u64) * (gu_dim as u64) * (h as u64), |g| {
        push_linear_f16_sk(g, scr_va(scratch::GATE_UP), scr_va(scratch::X_F16), l.w_gu_data, l.w_gu_scale, l.w_gu_s2, pm, gu_dim, h, 1)
    })?;
    measure(gpu, "pf_gu_swi (M,fused)", nvfp4_bytes(gu_dim, h), 2 * (pm as u64) * (gu_dim as u64) * (h as u64), |g| {
        g.push_op(
            kslot::NVFP4_PREFILL_GATE_UP_SWIGLU,
            [ceil_div(pm, 128), ceil_div(inter, 128), 1],
            &[
                scr_va(scratch::FFN_ACT),
                scr_va(scratch::X_F16),
                wt_va(l.w_gu_data),
                wt_va(l.w_gu_scale),
                pack_u32x2(pm, inter),
                pack_u32x2(h, l.w_gu_s2.to_bits()),
            ],
        )
    })?;
    measure(gpu, "pf_down (256N,sk4)", nvfp4_bytes(h, inter), 2 * (pm as u64) * (h as u64) * (inter as u64), |g| {
        push_linear_f16_sk(g, scr_va(scratch::GATE_UP), scr_va(scratch::FFN_ACT), l.w_down_data, l.w_down_scale, l.w_down_s2, pm, h, inter, 4)
    })?;

    Ok(())
}

/// Repack one row-major NVFP4 matrix `[N, K]` (`N % 16 == 0`, `K % 64 == 0`) in-place on GPU into
/// Xe2 hardware-native `Tile16x32` layout using `SCRATCH[0..72 MiB]` as temporary buffer.
fn repack_matrix_tile16(
    gpu: &mut GpuExec<'_>,
    data_off: u64,
    scale_off: u64,
    n: u32,
    k: u32,
) -> Result<(), CcsError> {
    const CHUNK_DATA_MAX: u64 = 64 * 1024 * 1024;
    let tmp_data = scr_va(0);
    let tmp_scale = scr_va(CHUNK_DATA_MAX);

    let total_tiles = n / 16;
    let bytes_per_tile_data = 8 * (k as u64);
    let bytes_per_tile_scale = k as u64;
    let max_tiles = (CHUNK_DATA_MAX / bytes_per_tile_data).max(1) as u32;

    let mut done = 0u32;
    while done < total_tiles {
        let nt = (total_tiles - done).min(max_tiles);
        let d_va = wt_va(data_off) + (done as u64) * bytes_per_tile_data;
        let s_va = wt_va(scale_off) + (done as u64) * bytes_per_tile_scale;
        let d_u32 = ((nt as u64) * bytes_per_tile_data / 4) as u32;
        let s_u32 = ((nt as u64) * bytes_per_tile_scale / 4) as u32;

        // Pass 1: Row-major -> Tile16x32 into SCRATCH[0..72 MiB].
        gpu.push_op(
            kslot::REPACK_NVFP4_TILE16,
            [nt, 1, 1],
            &[tmp_data, tmp_scale, d_va, s_va, pack_u32x2(nt, k), 0],
        )?;
        // Pass 2: Fast uint4 commit back to VRAM in-place (weights + scales).
        gpu.push_op(
            kslot::REPACK_NVFP4_TILE16,
            [ceil_div(d_u32, 1024), 1, 1],
            &[d_va, 0, tmp_data, 0, d_u32 as u64, 1],
        )?;
        gpu.push_op(
            kslot::REPACK_NVFP4_TILE16,
            [ceil_div(s_u32, 1024), 1, 1],
            &[s_va, 0, tmp_scale, 0, s_u32 as u64, 1],
        )?;
        done += nt;
    }
    Ok(())
}

/// Repack one row-major BF16 matrix `[N, K]` (`N % 16 == 0`, `K % 32 == 0`) in-place on GPU into
/// Xe2 hardware-native `Tile16x16` BF16 VNNI layout (`[N/16, K/16, 8, 16]` uint) using `SCRATCH[0..64 MiB]`.
fn repack_bf16_tile16(
    gpu: &mut GpuExec<'_>,
    data_off: u64,
    n: u32,
    k: u32,
) -> Result<(), CcsError> {
    let tmp_data = scr_va(0);
    let nt = n / 16;
    let d_va = wt_va(data_off);
    let d_u32 = ((n as u64) * (k as u64) / 2) as u32;
    gpu.push_op(
        kslot::REPACK_NVFP4_TILE16,
        [nt, 1, 1],
        &[tmp_data, 0, d_va, 0, pack_u32x2(nt, k), 2],
    )?;
    gpu.push_op(
        kslot::REPACK_NVFP4_TILE16,
        [ceil_div(d_u32, 1024), 1, 1],
        &[d_va, 0, tmp_data, 0, d_u32 as u64, 1],
    )?;
    Ok(())
}

/// One-time on-GPU repack of all 230 linear + `lm_head` NVFP4 matrices and 10 DFlash-2 BF16 conv2
/// projection weights (keeping `embed` row-major and `CHGL4NV4` v1 100% unchanged on disk!).
pub fn repack_all_weights_tile16(
    gpu: &mut GpuExec<'_>,
    hdr: &GlimmerHeader,
) -> Result<(), CcsError> {
    let h = HIDDEN_SIZE as u32;
    let inter = INTERMEDIATE_SIZE as u32;
    let q_dim = Q_DIM as u32;
    let qkvg_dim = QKVG_DIM as u32;
    let gu_dim = GATE_UP_DIM as u32;

    repack_matrix_tile16(gpu, hdr.lm_head_data_off, hdr.lm_head_scale_off, hdr.vocab_size, h)?;
    for li in 0..(hdr.num_layers as usize) {
        let l = &hdr.layers[li];
        repack_matrix_tile16(gpu, l.w_qkvg_data, l.w_qkvg_scale, qkvg_dim, h)?;
        repack_matrix_tile16(gpu, l.w_o_data, l.w_o_scale, h, q_dim)?;
        repack_matrix_tile16(gpu, l.w_gu_data, l.w_gu_scale, gu_dim, h)?;
        repack_matrix_tile16(gpu, l.w_down_data, l.w_down_scale, h, inter)?;
    }

    if has_dflash2(hdr) {
        repack_dflash2_tile16(gpu, &hdr.dflash2)?;
    }

    gpu.flush()?;
    Ok(())
}

pub(crate) fn repack_dflash2_tile16(
    gpu: &mut GpuExec<'_>,
    dfh: &glimmer_proto::GlimmerDFlash2Offsets,
) -> Result<(), CcsError> {
    if dfh.present == 0 {
        return Ok(());
    }
    let h = HIDDEN_SIZE as u32;
    let inter = INTERMEDIATE_SIZE as u32;
    let gu_dim = GATE_UP_DIM as u32;
    repack_matrix_tile16(gpu, dfh.fc_data, dfh.fc_scale, h, h * 5)?;
    for dl in 0..DF_NUM_LAYERS {
        let dlo = &dfh.layers[dl];
        repack_bf16_tile16(gpu, dlo.attn_conv_proj, DF_CONV_PROJ_DIM as u32, h)?;
        repack_bf16_tile16(gpu, dlo.mlp_conv_proj, DF_CONV_PROJ_DIM as u32, h)?;
        repack_matrix_tile16(gpu, dlo.w_qkv_data, dlo.w_qkv_scale, DF_QKV_DIM as u32, h)?;
        repack_matrix_tile16(gpu, dlo.w_o_data, dlo.w_o_scale, h, DF_Q_DIM as u32)?;
        repack_matrix_tile16(gpu, dlo.w_gu_data, dlo.w_gu_scale, gu_dim, h)?;
        repack_matrix_tile16(gpu, dlo.w_down_data, dlo.w_down_scale, h, inter)?;
    }
    Ok(())
}

//! 52-layer Meta Muse Glimmer 1.5 30B GSQ-RCO Mixed-Precision GGML (`CHGL3RCO` v1) + DFlash-2 Engine
//! on Xe2 `CcsRuntime` (Intel Arc Pro B60 24 GiB & B70 32 GiB, with or without ReBAR).

use core::sync::atomic::{AtomicU64, Ordering};

use chaos::bmg::ccs::CcsError;
use glimmer_proto::{
    BatchSlotResp, DF_BLOCK_SIZE, DF_NUM_DRAFTS, FLAG_HAS_DFLASH2, GATE_UP_DIM, HIDDEN_SIZE,
    INTERMEDIATE_SIZE, KV_DIM, LAYER_KIND_SWA, MAX_KV_SLOTS, MAX_PREFILL_BATCH, POST_NORM_EPS,
    Q_DIM, QK_ATTN_SCALE_LOG2E, QKVG_DIM, RMS_NORM_EPS, ROPE_INV_STEP_500K, RcoHeader,
    RcoMatrixDesc, SWA_WINDOW, SamplingConfig, VRAM_SCRATCH_BASE, VRAM_WEIGHTS_BASE, kslot,
    rco_qtype, scratch,
};
use inference::select_gqa_splitk_splits;

use crate::engine::{
    BatchUserPlan, bench_df2_layer0_ops, df_commit_taps_batch, df_commit_taps_dfh,
    global_layer_va, has_gqa_m128_xmx, push_batch_qk_and_gqa, push_df_draft_b16_body,
    push_df_draft_batch_body, push_df_selector_from_cands_at, push_df_selector_tail,
    push_df_selector_tail_at, push_df_tree_from_cands, push_df_tree_from_cands_at,
    push_df_tree_tail, push_df_tree_tail_at, push_gqa_prefill_m128, push_lm_head_m16_sample,
    push_lm_head_m16_sample_at, push_tree_kv_compact, push_tree_kv_compact_at,
    repack_dflash2_tile16, scr_va, slot_kv_base_va, swa_layer_va, token_counts_va_for, use_kv_q8,
    use_tree_draft, walk_accepted_tree_path, wt_va,
};
use crate::gpu_exec::{GpuExec, ceil_div, pack_u32x2};

static LM_Q2_OFF: AtomicU64 = AtomicU64::new(0);

#[inline]
pub fn set_lm_q2_off(off: u64) {
    LM_Q2_OFF.store(off, Ordering::Relaxed);
}

#[inline]
fn lm_q2_va() -> u64 {
    let off = LM_Q2_OFF.load(Ordering::Relaxed);
    if off == 0 { 0 } else { wt_va(off) }
}

#[inline]
pub fn has_dflash2_rco(hdr: &RcoHeader) -> bool {
    (hdr.flags & FLAG_HAS_DFLASH2) != 0 && hdr.dflash2.present != 0
}

#[inline]
fn u8_to_f16_bits(v: u8) -> u16 {
    if v == 0 {
        return 0;
    }
    let exp = 7 - v.leading_zeros();
    let mant = ((v as u32) << (10 - exp)) & 0x3FF;
    (((exp + 15) << 10) | mant) as u16
}

fn expand_rco_tables_fp16(gpu: &mut GpuExec<'_>, hdr: &RcoHeader) -> Result<(), CcsError> {
    // 1. Expand first 17,408 bytes (iq3xxs, iq3s, iq2xxs, iq2xs, iq2s) 1:1 into 34,816 B FP16.
    let mut raw = [0u8; 1024];
    let mut out2 = [0u8; 2048];
    for chunk in 0..17u64 {
        gpu.rt.read_vram_bytes(VRAM_WEIGHTS_BASE + hdr.tables_off + chunk * 1024, &mut raw)?;
        for (i, &b) in raw.iter().enumerate() {
            let h = u8_to_f16_bits(b).to_le_bytes();
            out2[i * 2] = h[0];
            out2[i * 2 + 1] = h[1];
        }
        gpu.rt.write_vram_bytes(VRAM_SCRATCH_BASE + scratch::RCO_TABLES_FP16 + chunk * 2048, &out2)?;
    }
    // 2. Expand 8,192 bytes (iq1s_grid_gpu[2048] packed 8x4b) into 32,768 B FP16 (g0 lo4 then g1 hi4).
    let mut out4 = [0u8; 4096];
    for chunk in 0..8u64 {
        gpu.rt.read_vram_bytes(VRAM_WEIGHTS_BASE + hdr.tables_off + 0x4400 + chunk * 1024, &mut raw)?;
        for j in 0..256usize {
            let w = u32::from_le_bytes([raw[j * 4], raw[j * 4 + 1], raw[j * 4 + 2], raw[j * 4 + 3]]);
            let nibs = [
                (w & 0xF) as u8,
                ((w >> 8) & 0xF) as u8,
                ((w >> 16) & 0xF) as u8,
                ((w >> 24) & 0xF) as u8,
                ((w >> 4) & 0xF) as u8,
                ((w >> 12) & 0xF) as u8,
                ((w >> 20) & 0xF) as u8,
                ((w >> 28) & 0xF) as u8,
            ];
            for (k, &nib) in nibs.iter().enumerate() {
                let h = u8_to_f16_bits(nib).to_le_bytes();
                out4[j * 16 + k * 2] = h[0];
                out4[j * 16 + k * 2 + 1] = h[1];
            }
        }
        gpu.rt.write_vram_bytes(
            VRAM_SCRATCH_BASE + scratch::RCO_TABLES_FP16 + 0x8800 + chunk * 4096,
            &out4,
        )?;
    }
    Ok(())
}

pub fn finalize_rco_weights(gpu: &mut GpuExec<'_>, hdr: &RcoHeader) -> Result<(), CcsError> {
    expand_rco_tables_fp16(gpu, hdr)?;
    let q2_off = LM_Q2_OFF.load(Ordering::Relaxed);
    if q2_off != 0 && hdr.lm_head_qtype == rco_qtype::IQ4_XS {
        let h = HIDDEN_SIZE as u32;
        gpu.push_op(
            kslot::RCO_LM_IQ4XS_TO_Q2,
            [ceil_div(hdr.vocab_size, 128), 1, 1],
            &[
                wt_va(q2_off),
                wt_va(hdr.lm_head_off),
                pack_u32x2(hdr.vocab_size, h),
            ],
        )?;
    }
    if has_dflash2_rco(hdr) {
        repack_dflash2_tile16(gpu, &hdr.dflash2)?;
    }
    gpu.flush()?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn push_rco_lm_rescore_at(
    gpu: &mut GpuExec<'_>,
    hdr: &RcoHeader,
    out_vals_va: u64,
    out_ids_va: u64,
    cand_vals_va: u64,
    cand_ids_va: u64,
    x_f16_va: u64,
    lm_grid: u32,
    m: u32,
    mode: u32,
    inv_temp: f32,
    sampling: SamplingConfig,
    tok_counts_va: u64,
    rng_seed: u64,
    base_pos: u32,
    no_barrier: bool,
) -> Result<(), CcsError> {
    push_rco_lm_rescore_ex(
        gpu,
        hdr,
        out_vals_va,
        out_ids_va,
        cand_vals_va,
        cand_ids_va,
        x_f16_va,
        lm_grid,
        m,
        mode,
        inv_temp,
        sampling,
        tok_counts_va,
        rng_seed,
        base_pos,
        0u64,
        no_barrier,
    )
}

#[allow(clippy::too_many_arguments)]
fn push_rco_lm_rescore_ex(
    gpu: &mut GpuExec<'_>,
    hdr: &RcoHeader,
    out_vals_va: u64,
    out_ids_va: u64,
    cand_vals_va: u64,
    cand_ids_va: u64,
    x_f16_va: u64,
    lm_grid: u32,
    m: u32,
    mode: u32,
    inv_temp: f32,
    sampling: SamplingConfig,
    tok_counts_va: u64,
    rng_seed: u64,
    base_pos: u32,
    tree_depth_va: u64,
    no_barrier: bool,
) -> Result<(), CcsError> {
    let h = HIDDEN_SIZE as u32;
    let eff_mode = mode | if tree_depth_va != 0 { 1u32 << 31 } else { 0u32 };
    let desc = [
        out_vals_va,
        out_ids_va,
        cand_vals_va,
        cand_ids_va,
        x_f16_va,
        wt_va(hdr.lm_head_off),
        pack_u32x2(lm_grid, eff_mode),
        pack_u32x2(h, hdr.output_multiplier.to_bits()),
        pack_u32x2(hdr.final_logit_softcapping.to_bits(), inv_temp.to_bits()),
        pack_u32x2(sampling.top_k, sampling.top_p.to_bits()),
        pack_u32x2(sampling.min_p.to_bits(), sampling.presence_penalty.to_bits()),
        sampling.frequency_penalty.to_bits() as u64,
        tok_counts_va,
        rng_seed,
        base_pos as u64,
        tree_depth_va,
    ];
    let slice = if tree_depth_va != 0 { &desc[..16] } else { &desc[..15] };
    if no_barrier {
        gpu.push_op_nobarrier(kslot::RCO_LM_RESCORE_IQ4XS, [m, 1, 1], slice)
    } else {
        gpu.push_op(kslot::RCO_LM_RESCORE_IQ4XS, [m, 1, 1], slice)
    }
}

fn push_rco_linear_ex(
    gpu: &mut GpuExec<'_>,
    out_va: u64,
    x_f16_va: u64,
    mat: RcoMatrixDesc,
    tables_va: u64,
    m: u32,
    n: u32,
    k: u32,
    split_k: u32,
    out_col_off: u32,
    out_row_stride: u32,
    no_barrier: bool,
) -> Result<(), CcsError> {
    let qt = mat.qtype as usize;
    if m <= 2 {
        let grid_x = ceil_div(n, 128);
        let desc = [
            out_va,
            x_f16_va,
            wt_va(mat.off),
            tables_va,
            pack_u32x2(n, k),
            pack_u32x2(grid_x, split_k),
            pack_u32x2(m, out_col_off),
            out_row_stride as u64,
        ];
        if no_barrier {
            gpu.push_op_nobarrier(kslot::RCO_MATVEC_BASE + qt, [grid_x, m, split_k], &desc)
        } else {
            gpu.push_op(kslot::RCO_MATVEC_BASE + qt, [grid_x, m, split_k], &desc)
        }
    } else if m <= 16 {
        let desc = [
            out_va,
            x_f16_va,
            wt_va(mat.off),
            tables_va,
            pack_u32x2(m, n),
            pack_u32x2(k, split_k),
            pack_u32x2(out_col_off, out_row_stride),
        ];
        if no_barrier {
            gpu.push_op_nobarrier(kslot::RCO_M16_BASE + qt, [ceil_div(n, 128), 1, split_k], &desc)
        } else {
            gpu.push_op(kslot::RCO_M16_BASE + qt, [ceil_div(n, 128), 1, split_k], &desc)
        }
    } else {
        let desc = [
            out_va,
            x_f16_va,
            wt_va(mat.off),
            tables_va,
            pack_u32x2(m, n),
            pack_u32x2(k, split_k),
            pack_u32x2(out_col_off, out_row_stride),
        ];
        if no_barrier {
            gpu.push_op_nobarrier(kslot::RCO_M64_BASE + qt, [ceil_div(m, 64), ceil_div(n, 128), split_k], &desc)
        } else {
            gpu.push_op(kslot::RCO_M64_BASE + qt, [ceil_div(m, 64), ceil_div(n, 128), split_k], &desc)
        }
    }
}

fn push_rco_linear(
    gpu: &mut GpuExec<'_>,
    out_va: u64,
    x_f16_va: u64,
    mat: RcoMatrixDesc,
    tables_va: u64,
    m: u32,
    n: u32,
    k: u32,
    split_k: u32,
    out_col_off: u32,
    out_row_stride: u32,
) -> Result<(), CcsError> {
    push_rco_linear_ex(gpu, out_va, x_f16_va, mat, tables_va, m, n, k, split_k, out_col_off, out_row_stride, false)
}

/// Per-qtype `w_down` Split-K selector for `CHGL3RCO` (`K = 19,968 = 78` super-blocks).
/// Live B70 combined `dn+pn` A/B (#18):
/// - `B <= 2`: `sk=13` across all formats (`676` WGs, `78/13 = 6` sb/split, L2-hot `338 KiB`).
/// - `M = 3..=16`: `sk=13` STRICTLY on proven ESIMD winners (`IQ2_S` `-14 us`, `Q2_0` `-5 us`,
///   `Q2_K` `-2 us`), while all other formats (`IQ3_S`, `IQ3_XXS`, `Q3_K`, `IQ4_XS`, `Q4_K`, etc.) stay at `sk=6`.
/// - `M > 16` prefill: `sk=3`.
#[inline]
const fn rco_down_sk(b: u32, qtype: u32) -> u32 {
    if b <= 2 {
        13
    } else if b <= 16 {
        match qtype {
            rco_qtype::IQ2_S | rco_qtype::Q2_0 | rco_qtype::Q2_K => 13,
            _ => 6,
        }
    } else {
        3
    }
}

enum RcoTokInput<'a> {
    Host(&'a [u32]),
    Vram { va: u64, len: usize },
}

#[allow(clippy::too_many_arguments)]
fn push_rco_target_body(
    gpu: &mut GpuExec<'_>,
    hdr: &RcoHeader,
    tok_input: RcoTokInput<'_>,
    base_pos: u32,
    max_seq_len: u32,
    need_final_norm: bool,
    capture_taps: bool,
    final_f16: bool,
    tree_mode: bool,
) -> Result<(), CcsError> {
    let (tok_va, b) = match tok_input {
        RcoTokInput::Host(tok_ids) => {
            let mut tok_bytes = [0u8; MAX_PREFILL_BATCH * 4];
            for (i, &t) in tok_ids.iter().enumerate() {
                tok_bytes[i * 4..i * 4 + 4].copy_from_slice(&t.to_le_bytes());
            }
            gpu.rt
                .write_vram_bytes(VRAM_SCRATCH_BASE + scratch::TOK_IDS, &tok_bytes[..tok_ids.len() * 4])?;
            (scr_va(scratch::TOK_IDS), tok_ids.len() as u32)
        }
        RcoTokInput::Vram { va, len } => (va, len as u32),
    };

    let h = HIDDEN_SIZE as u32;
    let inter = INTERMEDIATE_SIZE as u32;
    let q_dim = Q_DIM as u32;
    let kv_dim = KV_DIM as u32;
    let qkvg_dim = QKVG_DIM as u32;
    let gu_dim = GATE_UP_DIM as u32;
    let n_layers = hdr.num_layers as usize;
    let tables_va = scr_va(scratch::RCO_TABLES_FP16);

    // 1. BF16 embedding lookup + scaleless RMSNorm -> RES[B, H]
    gpu.push_op(
        kslot::RCO_EMBED_BF16,
        [b, 1, 1],
        &[
            scr_va(scratch::RES),
            tok_va,
            wt_va(hdr.embed_off),
            pack_u32x2(1, h),
            hdr.vocab_size as u64,
        ],
    )?;

    // Layer-0 pre-attn RMSNorm directly into FP16 `X_F16`!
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

    // Split-K counts tuned for `8`-SG/WG (`128N/WG`) across matvec, M16, and M64:
    // - QKVG (10 MiB): sk=8 for B<=16 (combined `qkvg+qk` 85 us beats sk=13 87 us with 2.78 MiB/L less L2 pressure!), sk=1 prefill
    // - WO (SPLIT_DELTA 11 MiB): sk=8 for B<=16 (16/8=2 exact sb/split -> 33 us B=1 / 40 us M=16), sk=2 prefill
    // - FFN Gate+Up (GATE_UP 20 MiB): sk=4 for B<=2, sk=2 for B<=16 (624 WGs, 26/2=13 exact sb/split), sk=1 prefill
    // - FFN Down (SPLIT_DELTA 11 MiB): per-qtype via `rco_down_sk(b, l.w_down.qtype)` (sk=13 for IQ2_S/Q2_0/Q2_K, sk=6 else)
    let qkvg_sk = if b <= 16 { 8u32 } else { 1u32 };
    let wo_sk = if b <= 16 { 8u32 } else { 2u32 };
    let ffn_gu_sk = if b <= 2 { 4u32 } else if b <= 16 { 2u32 } else { 1u32 };
    let xe_cores = gpu.rt.xe_cores();

    for li in 0..n_layers {
        let l = &hdr.layers[li];
        let is_swa = if l.layer_kind == LAYER_KIND_SWA { 1u32 } else { 0u32 };
        let kv_va = if is_swa != 0 {
            swa_layer_va(l.kv_layer_idx)
        } else {
            global_layer_va(l.kv_layer_idx, max_seq_len)
        };

        // Q, K, V, Gate execute concurrently (independent disjoint columns of QKVG, single barrier after Gate).
        push_rco_linear_ex(gpu, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_q, tables_va, b, q_dim, h, qkvg_sk, 0, qkvg_dim, true)?;
        push_rco_linear_ex(gpu, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_k, tables_va, b, kv_dim, h, qkvg_sk, q_dim, qkvg_dim, true)?;
        push_rco_linear_ex(gpu, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_v, tables_va, b, kv_dim, h, qkvg_sk, q_dim + kv_dim, qkvg_dim, true)?;
        push_rco_linear_ex(gpu, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_gate, tables_va, b, q_dim, h, qkvg_sk, q_dim + 2 * kv_dim, qkvg_dim, false)?;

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

        let use_xmx_attn = b >= 3 || q8_global;
        if b == 1 {
            let eff_len = if is_swa != 0 {
                (base_pos + 1).min(SWA_WINDOW as u32)
            } else {
                base_pos + 1
            };
            let n_splits = select_gqa_splitk_splits(eff_len, 4, xe_cores).min(32);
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
        } else if use_xmx_attn {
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

        // O projection -> SPLIT_DELTA
        push_rco_linear(gpu, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::X_F16), l.w_o, tables_va, b, h, q_dim, wo_sk, 0, h)?;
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

        // FFN Gate + Up execute concurrently (disjoint halves of GATE_UP, single barrier before SwiGLU).
        push_rco_linear_ex(gpu, scr_va(scratch::GATE_UP), scr_va(scratch::X_F16), l.w_ffn_gate, tables_va, b, inter, h, ffn_gu_sk, 0, gu_dim, true)?;
        push_rco_linear_ex(gpu, scr_va(scratch::GATE_UP), scr_va(scratch::X_F16), l.w_ffn_up, tables_va, b, inter, h, ffn_gu_sk, inter, gu_dim, false)?;
        gpu.push_op(
            kslot::SWIGLU,
            [ceil_div(inter, 256), b, 1],
            &[
                scr_va(scratch::FFN_ACT),
                scr_va(scratch::GATE_UP),
                pack_u32x2(inter, 1u32 | (if ffn_gu_sk > 1 { ffn_gu_sk << 16 } else { 0 })),
                (b * gu_dim) as u64,
            ],
        )?;

        // FFN Down -> SPLIT_DELTA (per-qtype `split_k`: sk=13 for zero-SLM ESIMD, sk=6 for OpenCL SLM)
        let down_sk = rco_down_sk(b, l.w_down.qtype);
        push_rco_linear(gpu, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::FFN_ACT), l.w_down, tables_va, b, h, inter, down_sk, 0, h)?;

        let (write_pre, pre_dst_va, next_norm_off) = if li + 1 < n_layers {
            (2u32, scr_va(scratch::X_F16), hdr.layers[li + 1].in_norm)
        } else if need_final_norm {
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
                scr_va(scratch::SPLIT_DELTA),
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
                    // `w_q/k/v/gate` (reads X_F16, writes QKVG) — zero hazard, eliminates 5 barriers!
                    if li + 1 < n_layers {
                        gpu.push_op_nobarrier(kslot::DF_TAP_COPY, [b, 1, 1], &desc)?;
                    } else {
                        gpu.push_op(kslot::DF_TAP_COPY, [b, 1, 1], &desc)?;
                    }
                }
            }
        }

        // Flush after each global-attention layer (every 4 layers) during long-context prefill
        // so individual CCS0 submissions stay bounded (~130-250 ms even at 85K-128K context)
        // instead of packing 48 layers into one multi-second batch buffer.
        if b > 16 && base_pos >= 8192 && is_swa == 0 && li + 1 < n_layers {
            gpu.flush()?;
        }
    }

    Ok(())
}

pub fn forward_chunk_rco(
    gpu: &mut GpuExec<'_>,
    hdr: &RcoHeader,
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
    if b == 0 || tok_ids.len() > MAX_PREFILL_BATCH || base_pos.saturating_add(b) > max_seq_len {
        return Err(CcsError::InvalidVramRange);
    }
    let do_taps = commit_df && has_dflash2_rco(hdr);

    push_rco_target_body(
        gpu,
        hdr,
        RcoTokInput::Host(tok_ids),
        base_pos,
        max_seq_len,
        sample_last,
        do_taps,
        false,
        false,
    )?;

    if do_taps {
        df_commit_taps_dfh(gpu, &hdr.dflash2, b, base_pos)?;
    }

    if !sample_last {
        gpu.flush()?;
        return Ok(None);
    }

    let h = HIDDEN_SIZE as u32;
    let last_row_va = scr_va(scratch::NORM_OUT) + ((b - 1) as u64) * (h as u64) * 2;
    let lm_grid = ceil_div(hdr.vocab_size, 512);
    let use_stage2_sampler = inv_temp > 0.0 || sampling.has_penalties();
    let q2_va = lm_q2_va();
    if q2_va != 0 && hdr.lm_head_qtype == rco_qtype::IQ4_XS {
        gpu.push_op(
            kslot::RCO_LM_Q2_SCREEN_B1,
            [lm_grid, 1, 1],
            &[
                scr_va(scratch::DF_LM_PART_VALS),
                scr_va(scratch::DF_LM_PART_IDS),
                last_row_va,
                q2_va,
                pack_u32x2(hdr.vocab_size, h),
                lm_grid as u64,
            ],
        )?;
        let counts_va = if sampling.has_penalties() {
            crate::engine::active_token_counts_va()
        } else {
            0u64
        };
        push_rco_lm_rescore_at(
            gpu,
            hdr,
            scr_va(scratch::OUT_LOGIT),
            scr_va(scratch::OUT_TOK),
            scr_va(scratch::DF_LM_PART_VALS),
            scr_va(scratch::DF_LM_PART_IDS),
            last_row_va,
            lm_grid,
            1,
            if use_stage2_sampler { 2 } else { 0 },
            inv_temp,
            sampling,
            counts_va,
            rng_seed,
            base_pos + b - 1,
            false,
        )?;
    } else if use_stage2_sampler {
        gpu.push_op(
            kslot::RCO_LM_HEAD_M16_PART,
            [lm_grid, 1, 1],
            &[
                scr_va(scratch::DF_LM_PART_VALS),
                scr_va(scratch::DF_LM_PART_IDS),
                last_row_va,
                wt_va(hdr.lm_head_off),
                wt_va(hdr.tables_off),
                pack_u32x2(hdr.vocab_size, h),
                pack_u32x2(lm_grid, hdr.output_multiplier.to_bits()),
                pack_u32x2(hdr.final_logit_softcapping.to_bits(), 0u32),
                pack_u32x2(1u32, 1u32), // M=1, mode 1 = RAW top-16/WG
                0u64,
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
            kslot::RCO_LM_HEAD_PART,
            [lm_grid, 1, 1],
            &[
                scr_va(scratch::LM_PART_VALS),
                scr_va(scratch::LM_PART_IDS),
                last_row_va,
                wt_va(hdr.lm_head_off),
                wt_va(hdr.tables_off),
                pack_u32x2(hdr.vocab_size, h),
                pack_u32x2(lm_grid, hdr.output_multiplier.to_bits()),
                pack_u32x2(hdr.final_logit_softcapping.to_bits(), 0u32),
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

pub fn speculative_step_rco(
    gpu: &mut GpuExec<'_>,
    hdr: &RcoHeader,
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
    if b_ver < 2 || max_emit <= 1 || !has_dflash2_rco(hdr) {
        let tok = forward_chunk_rco(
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

    let dfh = &hdr.dflash2;
    let h = HIDDEN_SIZE as u32;
    let b_df = DF_BLOCK_SIZE as u32;
    let n_drafts = DF_NUM_DRAFTS as u32;

    // 1. Embed [anchor, mask, ...] using exact BF16 token_embd (apply_norm = 0!) + 5L DFlash-2 body
    let mut init_bytes = [0u8; DF_BLOCK_SIZE * 4];
    init_bytes[0..4].copy_from_slice(&anchor_tok.to_le_bytes());
    let mask_b = dfh.mask_token_id.to_le_bytes();
    for i in 1..DF_BLOCK_SIZE {
        init_bytes[i * 4..i * 4 + 4].copy_from_slice(&mask_b);
    }
    gpu.rt
        .write_vram_bytes(VRAM_SCRATCH_BASE + scratch::TOK_IDS, &init_bytes)?;
    gpu.push_op(
        kslot::RCO_EMBED_BF16,
        [b_df, 1, 1],
        &[
            scr_va(scratch::DF_X),
            scr_va(scratch::TOK_IDS),
            wt_va(hdr.embed_off),
            pack_u32x2(0, h), // apply_norm = 0 (RAW embeddings!)
            hdr.vocab_size as u64,
        ],
    )?;
    push_df_draft_b16_body(gpu, dfh, seq_pos, ctx_len)?;

    let lm_grid = ceil_div(hdr.vocab_size, 512);
    let q2_va = lm_q2_va();
    let use_tree = b_ver >= 3 && use_tree_draft();
    if q2_va != 0 && hdr.lm_head_qtype == rco_qtype::IQ4_XS {
        gpu.push_op(
            kslot::RCO_LM_Q2_SCREEN_M16,
            [lm_grid, 1, 1],
            &[
                scr_va(scratch::DF_LM_PART_VALS),
                scr_va(scratch::DF_LM_PART_IDS),
                scr_va(scratch::X_F16),
                q2_va,
                pack_u32x2(hdr.vocab_size, h),
                pack_u32x2(lm_grid, n_drafts),
            ],
        )?;
        // `RCO_LM_RESCORE_IQ4XS` (15 WGs) writes `DF_CAND_*`; overlaps directly with `DF_HIDDEN_PROJ`
        // (128 WGs, reads `X_F16`, writes `DF_SEL_H`) on idle Xe-cores — zero hazard, -1 barrier!
        push_rco_lm_rescore_at(
            gpu,
            hdr,
            scr_va(scratch::DF_CAND_VALS),
            scr_va(scratch::DF_CAND_IDS),
            scr_va(scratch::DF_LM_PART_VALS),
            scr_va(scratch::DF_LM_PART_IDS),
            scr_va(scratch::X_F16),
            lm_grid,
            n_drafts,
            1, // mode 1 = RAW top-16 for CandidateSelector
            0.0,
            SamplingConfig::GREEDY,
            0,
            0,
            0,
            true,
        )?;
        if use_tree {
            push_df_tree_from_cands(
                gpu,
                dfh,
                anchor_tok,
                n_drafts,
                b_ver as u32,
                scr_va(scratch::X_F16),
                crate::engine::DF_ZE_OUT_MULT,
                inv_temp,
                sampling,
                rng_seed,
                seq_pos,
            )?;
        } else {
            push_df_selector_from_cands_at(
                gpu,
                dfh,
                anchor_tok,
                n_drafts,
                scr_va(scratch::X_F16),
                scr_va(scratch::DF_DRAFT_IDS),
                crate::engine::DF_ZE_OUT_MULT,
                0.0,
                inv_temp,
                sampling,
                rng_seed,
                seq_pos,
            )?;
        }
    } else {
        gpu.push_op(
            kslot::RCO_LM_HEAD_M16_PART,
            [lm_grid, 1, 1],
            &[
                scr_va(scratch::DF_LM_PART_VALS),
                scr_va(scratch::DF_LM_PART_IDS),
                scr_va(scratch::X_F16),
                wt_va(hdr.lm_head_off),
                wt_va(hdr.tables_off),
                pack_u32x2(hdr.vocab_size, h),
                pack_u32x2(lm_grid, hdr.output_multiplier.to_bits()),
                pack_u32x2(hdr.final_logit_softcapping.to_bits(), inv_temp.to_bits()),
                pack_u32x2(n_drafts, 1), // mode 1 = RAW top-16
                rng_seed,
            ],
        )?;
        if use_tree {
            push_df_tree_tail(
                gpu,
                dfh,
                anchor_tok,
                b_ver as u32,
                crate::engine::DF_ZE_OUT_MULT,
                inv_temp,
                sampling,
                rng_seed,
                seq_pos,
                lm_grid,
            )?;
        } else {
            push_df_selector_tail(
                gpu,
                dfh,
                anchor_tok,
                crate::engine::DF_ZE_OUT_MULT,
                0.0,
                inv_temp,
                sampling,
                rng_seed,
                seq_pos,
                lm_grid,
            )?;
        }
    }

    // 2. Verify all b_ver (16) tokens in target GSQ-RCO model
    push_rco_target_body(
        gpu,
        hdr,
        RcoTokInput::Vram {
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

    // 3. Batched LM head (Basalt Q2 screen + exact IQ4_XS top-128 rescore, or direct IQ4_XS fallback)
    let use_stage2_sampler = inv_temp > 0.0 || sampling.has_penalties();
    let tree_depth_va = if use_tree { scr_va(scratch::DF_TREE_DEPTH) } else { 0u64 };
    if q2_va != 0 && hdr.lm_head_qtype == rco_qtype::IQ4_XS {
        gpu.push_op(
            kslot::RCO_LM_Q2_SCREEN_M16,
            [lm_grid, 1, 1],
            &[
                scr_va(scratch::DF_LM_PART_VALS),
                scr_va(scratch::DF_LM_PART_IDS),
                scr_va(scratch::X_F16),
                q2_va,
                pack_u32x2(hdr.vocab_size, h),
                pack_u32x2(lm_grid, b_ver as u32),
            ],
        )?;
        let counts_va = if sampling.has_penalties() {
            crate::engine::active_token_counts_va()
        } else {
            0u64
        };
        push_rco_lm_rescore_ex(
            gpu,
            hdr,
            0u64,
            scr_va(scratch::DF_VERIFY_TOKS),
            scr_va(scratch::DF_LM_PART_VALS),
            scr_va(scratch::DF_LM_PART_IDS),
            scr_va(scratch::X_F16),
            lm_grid,
            b_ver as u32,
            if use_stage2_sampler { 2 } else { 0 },
            inv_temp,
            sampling,
            counts_va,
            rng_seed,
            seq_pos,
            if use_stage2_sampler { tree_depth_va } else { 0u64 },
            false,
        )?;
    } else if use_stage2_sampler {
        gpu.push_op(
            kslot::RCO_LM_HEAD_M16_PART,
            [lm_grid, 1, 1],
            &[
                scr_va(scratch::DF_LM_PART_VALS),
                scr_va(scratch::DF_LM_PART_IDS),
                scr_va(scratch::X_F16),
                wt_va(hdr.lm_head_off),
                wt_va(hdr.tables_off),
                pack_u32x2(hdr.vocab_size, h),
                pack_u32x2(lm_grid, hdr.output_multiplier.to_bits()),
                pack_u32x2(hdr.final_logit_softcapping.to_bits(), 0u32),
                pack_u32x2(b_ver as u32, 1u32), // mode 1 = RAW top-16/WG
                0u64,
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
            tree_depth_va,
        )?;
    } else {
        gpu.push_op(
            kslot::RCO_LM_HEAD_M16_PART,
            [lm_grid, 1, 1],
            &[
                scr_va(scratch::DF_LM_PART_VALS),
                scr_va(scratch::DF_LM_PART_IDS),
                scr_va(scratch::X_F16),
                wt_va(hdr.lm_head_off),
                wt_va(hdr.tables_off),
                pack_u32x2(hdr.vocab_size, h),
                pack_u32x2(lm_grid, hdr.output_multiplier.to_bits()),
                pack_u32x2(hdr.final_logit_softcapping.to_bits(), 0u32),
                pack_u32x2(b_ver as u32, 0u32),
                0u64,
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
    if need_compact {
        push_tree_kv_compact(gpu, &acc_nodes, acc, seq_pos, max_seq_len, !is_eos)?;
    }
    if !is_eos {
        df_commit_taps_dfh(gpu, dfh, acc as u32, seq_pos)?;
    }
    Ok((acc, emitted))
}

/// Multi-slot continuous-batching decode / speculative-verify step for `CHGL3RCO` (`1..=4` users, `total_b <= 16`).
pub fn decode_batch_rco(
    gpu: &mut GpuExec<'_>,
    hdr: &RcoHeader,
    plans: &[BatchUserPlan],
    max_seq_len: u32,
) -> Result<[BatchSlotResp; MAX_KV_SLOTS], CcsError> {
    let h = HIDDEN_SIZE as u32;
    let inter = INTERMEDIATE_SIZE as u32;
    let q_dim = Q_DIM as u32;
    let kv_dim = KV_DIM as u32;
    let qkvg_dim = QKVG_DIM as u32;
    let gu_dim = GATE_UP_DIM as u32;
    let tables_va = scr_va(scratch::RCO_TABLES_FP16);
    let lm_grid = ceil_div(hdr.vocab_size, 512);
    let n_layers = hdr.num_layers as usize;
    let has_df = has_dflash2_rco(hdr);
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
    //    followed by ONE shared LM head and per-user ZE+PASTree tree (or chain) walks!
    let use_tree = has_df && use_tree_draft();
    if total_drafts > 0 {
        let b_df = DF_BLOCK_SIZE as u32;
        gpu.push_op(
            kslot::RCO_EMBED_BF16,
            [b_df, 1, 1],
            &[
                scr_va(scratch::DF_X),
                scr_va(scratch::TOK_IDS),
                wt_va(hdr.embed_off),
                pack_u32x2(0, h), // apply_norm = 0 (RAW embeddings!)
                hdr.vocab_size as u64,
            ],
        )?;
        push_df_draft_batch_body(gpu, dfh, plans, &df_blk_offs, &draft_offs)?;

        let q2_va = lm_q2_va();
        if q2_va != 0 && hdr.lm_head_qtype == rco_qtype::IQ4_XS {
            gpu.push_op(
                kslot::RCO_LM_Q2_SCREEN_M16,
                [lm_grid, 1, 1],
                &[
                    scr_va(scratch::DF_LM_PART_VALS),
                    scr_va(scratch::DF_LM_PART_IDS),
                    scr_va(scratch::NORM_OUT),
                    q2_va,
                    pack_u32x2(hdr.vocab_size, h),
                    pack_u32x2(lm_grid, total_drafts),
                ],
            )?;
            for (ui, p) in plans.iter().enumerate() {
                if p.len <= 1 {
                    continue;
                }
                let n_d = p.len - 1;
                let cand_off = (draft_offs[ui] as u64) * (lm_grid as u64) * 4 * 4;
                let x_va = scr_va(scratch::NORM_OUT) + (draft_offs[ui] as u64) * (h as u64) * 2;
                let dst_va = scr_va(scratch::DF_DRAFT_IDS) + (p.row_off as u64) * 4;
                push_rco_lm_rescore_at(
                    gpu,
                    hdr,
                    scr_va(scratch::DF_CAND_VALS),
                    scr_va(scratch::DF_CAND_IDS),
                    scr_va(scratch::DF_LM_PART_VALS) + cand_off,
                    scr_va(scratch::DF_LM_PART_IDS) + cand_off,
                    x_va,
                    lm_grid,
                    n_d,
                    1,
                    0.0,
                    SamplingConfig::GREEDY,
                    0,
                    0,
                    0,
                    true,
                )?;
                if use_tree && p.len >= 3 {
                    push_df_tree_from_cands_at(
                        gpu,
                        dfh,
                        p.anchor_tok,
                        n_d,
                        p.len,
                        x_va,
                        dst_va,
                        ui,
                        crate::engine::DF_ZE_OUT_MULT,
                        p.inv_temp,
                        p.sampling,
                        p.rng_seed,
                        p.seq_pos,
                    )?;
                } else {
                    push_df_selector_from_cands_at(
                        gpu,
                        dfh,
                        p.anchor_tok,
                        n_d,
                        x_va,
                        dst_va,
                        crate::engine::DF_ZE_OUT_MULT,
                        0.0,
                        p.inv_temp,
                        p.sampling,
                        p.rng_seed,
                        p.seq_pos,
                    )?;
                }
            }
        } else {
            gpu.push_op(
                kslot::RCO_LM_HEAD_M16_PART,
                [lm_grid, 1, 1],
                &[
                    scr_va(scratch::DF_LM_PART_VALS),
                    scr_va(scratch::DF_LM_PART_IDS),
                    scr_va(scratch::NORM_OUT),
                    wt_va(hdr.lm_head_off),
                    wt_va(hdr.tables_off),
                    pack_u32x2(hdr.vocab_size, h),
                    pack_u32x2(lm_grid, hdr.output_multiplier.to_bits()),
                    pack_u32x2(hdr.final_logit_softcapping.to_bits(), 0u32),
                    pack_u32x2(total_drafts, 1u32), // mode 1 = RAW top-16
                    0u64,
                ],
            )?;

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
                        crate::engine::DF_ZE_OUT_MULT,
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
                        crate::engine::DF_ZE_OUT_MULT,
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
    }

    // 3. Phase B: ONE shared 52-layer GSQ-RCO target forward pass over all `total_b` (`<= 16`) packed tokens!
    gpu.push_op(
        kslot::RCO_EMBED_BF16,
        [total_b, 1, 1],
        &[
            scr_va(scratch::RES),
            scr_va(scratch::DF_DRAFT_IDS),
            wt_va(hdr.embed_off),
            pack_u32x2(1, h),
            hdr.vocab_size as u64,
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

    let qkvg_sk = 8u32;
    let wo_sk = 8u32;
    let ffn_gu_sk = if total_b <= 2 { 4u32 } else { 2u32 };
    let xe_cores = gpu.rt.xe_cores();

    for li in 0..n_layers {
        let l = &hdr.layers[li];
        let is_swa = if l.layer_kind == LAYER_KIND_SWA { 1u32 } else { 0u32 };

        push_rco_linear_ex(gpu, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_q, tables_va, total_b, q_dim, h, qkvg_sk, 0, qkvg_dim, true)?;
        push_rco_linear_ex(gpu, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_k, tables_va, total_b, kv_dim, h, qkvg_sk, q_dim, qkvg_dim, true)?;
        push_rco_linear_ex(gpu, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_v, tables_va, total_b, kv_dim, h, qkvg_sk, q_dim + kv_dim, qkvg_dim, true)?;
        push_rco_linear_ex(gpu, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_gate, tables_va, total_b, q_dim, h, qkvg_sk, q_dim + 2 * kv_dim, qkvg_dim, false)?;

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

        push_rco_linear(gpu, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::X_F16), l.w_o, tables_va, total_b, h, q_dim, wo_sk, 0, h)?;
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

        push_rco_linear_ex(gpu, scr_va(scratch::GATE_UP), scr_va(scratch::X_F16), l.w_ffn_gate, tables_va, total_b, inter, h, ffn_gu_sk, 0, gu_dim, true)?;
        push_rco_linear_ex(gpu, scr_va(scratch::GATE_UP), scr_va(scratch::X_F16), l.w_ffn_up, tables_va, total_b, inter, h, ffn_gu_sk, inter, gu_dim, false)?;
        gpu.push_op(
            kslot::SWIGLU,
            [ceil_div(inter, 256), total_b, 1],
            &[
                scr_va(scratch::FFN_ACT),
                scr_va(scratch::GATE_UP),
                pack_u32x2(inter, 1u32 | (ffn_gu_sk << 16)),
                (total_b * gu_dim) as u64,
            ],
        )?;

        let down_sk = rco_down_sk(total_b, l.w_down.qtype);
        push_rco_linear(gpu, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::FFN_ACT), l.w_down, tables_va, total_b, h, inter, down_sk, 0, h)?;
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

    // 4. ONE shared Stage-1 LM head (Basalt Q2 screener + exact IQ4_XS rescore, or IQ4_XS fallback) + per-user sampler!
    let q2_va = lm_q2_va();
    if q2_va != 0 && hdr.lm_head_qtype == rco_qtype::IQ4_XS {
        gpu.push_op(
            kslot::RCO_LM_Q2_SCREEN_M16,
            [lm_grid, 1, 1],
            &[
                scr_va(scratch::DF_LM_PART_VALS),
                scr_va(scratch::DF_LM_PART_IDS),
                scr_va(scratch::X_F16),
                q2_va,
                pack_u32x2(hdr.vocab_size, h),
                pack_u32x2(lm_grid, total_b),
            ],
        )?;
        for (ui, p) in plans.iter().enumerate() {
            let cand_off = (p.row_off as u64) * (lm_grid as u64) * 4 * 4;
            let x_va = scr_va(scratch::X_F16) + (p.row_off as u64) * (h as u64) * 2;
            let out_va = scr_va(scratch::DF_VERIFY_TOKS) + (p.row_off as u64) * 4;
            let counts_va = if p.sampling.has_penalties() {
                token_counts_va_for(p.slot_idx)
            } else {
                0u64
            };
            let rescore_mode = if p.inv_temp > 0.0 || p.sampling.has_penalties() { 2u32 } else { 0u32 };
            let tree_depth_va = if use_tree && p.len >= 3 && rescore_mode == 2 {
                scr_va(scratch::DF_TREE_DEPTH) + (ui as u64) * 64
            } else {
                0u64
            };
            push_rco_lm_rescore_ex(
                gpu,
                hdr,
                0u64,
                out_va,
                scr_va(scratch::DF_LM_PART_VALS) + cand_off,
                scr_va(scratch::DF_LM_PART_IDS) + cand_off,
                x_va,
                lm_grid,
                p.len,
                rescore_mode,
                p.inv_temp,
                p.sampling,
                counts_va,
                p.rng_seed,
                p.seq_pos,
                tree_depth_va,
                ui + 1 < plans.len(),
            )?;
        }
    } else {
        gpu.push_op(
            kslot::RCO_LM_HEAD_M16_PART,
            [lm_grid, 1, 1],
            &[
                scr_va(scratch::DF_LM_PART_VALS),
                scr_va(scratch::DF_LM_PART_IDS),
                scr_va(scratch::X_F16),
                wt_va(hdr.lm_head_off),
                wt_va(hdr.tables_off),
                pack_u32x2(hdr.vocab_size, h),
                pack_u32x2(lm_grid, hdr.output_multiplier.to_bits()),
                pack_u32x2(hdr.final_logit_softcapping.to_bits(), 0u32),
                pack_u32x2(total_b, 1u32), // mode 1 = RAW top-16/WG
                0u64,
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

pub fn bench_breakdown_rco(
    gpu: &mut GpuExec<'_>,
    hdr: &RcoHeader,
    prefill_m: u32,
) -> Result<(), CcsError> {
    use chaos::{kprintln, time};

    let l = &hdr.layers[0];
    let h = HIDDEN_SIZE as u32;
    let inter = INTERMEDIATE_SIZE as u32;
    let q_dim = Q_DIM as u32;
    let gu_dim = GATE_UP_DIM as u32;
    let tables_va = scr_va(scratch::RCO_TABLES_FP16);
    let pm = prefill_m.clamp(4, MAX_PREFILL_BATCH as u32);
    let lm_grid = ceil_div(hdr.vocab_size, 512);

    const ITERS: u32 = 8;
    let mat_bytes = |mat: RcoMatrixDesc, n: u32, k: u32| -> u64 {
        (n as u64) * ((k / 256) as u64) * rco_qtype::bytes_per_256(mat.qtype)
    };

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
        let tflops_x10 = if avg_us > 0 { flops_per_call / (avg_us * 100_000) } else { 0 };
        kprintln!(
            "[bench] {:<24} avg={:5}us  bw={:3}.{} GB/s  perf={:2}.{} TFLOPS",
            name,
            avg_us,
            gbps_x10 / 10,
            gbps_x10 % 10,
            tflops_x10 / 10,
            tflops_x10 % 10
        );
        Ok(())
    }

    kprintln!("[bench] === CHGL3RCO (GSQ-RCO) Layer-0 & LM Head Breakdown (M={}) ===", pm);
    kprintln!(
        "[bench] L0 qtypes: q={} o={} gate={} up={} down={} lm={}",
        rco_qtype::name(l.w_q.qtype),
        rco_qtype::name(l.w_o.qtype),
        rco_qtype::name(l.w_ffn_gate.qtype),
        rco_qtype::name(l.w_ffn_up.qtype),
        rco_qtype::name(l.w_down.qtype),
        rco_qtype::name(hdr.lm_head_qtype),
    );

    measure(gpu, "rco_dec_q    (sk4)", mat_bytes(l.w_q, q_dim, h), 2 * (q_dim as u64) * (h as u64), |g| {
        push_rco_linear(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_q, tables_va, 1, q_dim, h, 4, 0, QKVG_DIM as u32)
    })?;
    measure(gpu, "rco_dec_wo   (sk4)", mat_bytes(l.w_o, h, q_dim), 2 * (h as u64) * (q_dim as u64), |g| {
        push_rco_linear(g, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::X_F16), l.w_o, tables_va, 1, h, q_dim, 4, 0, h)
    })?;
    measure(gpu, "rco_dec_fgate(sk1)", mat_bytes(l.w_ffn_gate, inter, h), 2 * (inter as u64) * (h as u64), |g| {
        push_rco_linear(g, scr_va(scratch::GATE_UP), scr_va(scratch::X_F16), l.w_ffn_gate, tables_va, 1, inter, h, 1, 0, gu_dim)
    })?;
    measure(gpu, "rco_dec_fup  (sk1)", mat_bytes(l.w_ffn_up, inter, h), 2 * (inter as u64) * (h as u64), |g| {
        push_rco_linear(g, scr_va(scratch::GATE_UP), scr_va(scratch::X_F16), l.w_ffn_up, tables_va, 1, inter, h, 1, inter, gu_dim)
    })?;
    measure(gpu, "rco_dec_down (sk6)", mat_bytes(l.w_down, h, inter), 2 * (h as u64) * (inter as u64), |g| {
        push_rco_linear(g, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::FFN_ACT), l.w_down, tables_va, 1, h, inter, 6, 0, h)
    })?;
    // Also benchmark first IQ3_S and IQ3_XXS FFN down matrices across the 52 layers.
    if let Some(m_iq3s) = hdr.layers.iter().map(|ly| ly.w_down).find(|m| m.qtype == rco_qtype::IQ3_S) {
        measure(gpu, "rco_dec_down (IQ3_S)  ", mat_bytes(m_iq3s, h, inter), 2 * (h as u64) * (inter as u64), |g| {
            push_rco_linear(g, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::FFN_ACT), m_iq3s, tables_va, 1, h, inter, 6, 0, h)
        })?;
        measure(gpu, "rco_m16_down (IQ3_S)  ", mat_bytes(m_iq3s, h, inter), 32 * (h as u64) * (inter as u64), |g| {
            push_rco_linear(g, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::FFN_ACT), m_iq3s, tables_va, 16, h, inter, 6, 0, h)
        })?;
    }
    if let Some(m_iq3x) = hdr.layers.iter().map(|ly| ly.w_down).find(|m| m.qtype == rco_qtype::IQ3_XXS) {
        measure(gpu, "rco_dec_down (IQ3_XXS)", mat_bytes(m_iq3x, h, inter), 2 * (h as u64) * (inter as u64), |g| {
            push_rco_linear(g, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::FFN_ACT), m_iq3x, tables_va, 1, h, inter, 6, 0, h)
        })?;
        measure(gpu, "rco_m16_down (IQ3_XXS)", mat_bytes(m_iq3x, h, inter), 32 * (h as u64) * (inter as u64), |g| {
            push_rco_linear(g, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::FFN_ACT), m_iq3x, tables_va, 16, h, inter, 6, 0, h)
        })?;
    }
    let lm_bytes = (hdr.vocab_size as u64) * ((h / 256) as u64) * rco_qtype::bytes_per_256(hdr.lm_head_qtype);
    measure(gpu, "rco_dec_lm   (IQ4_XS)", lm_bytes, 2 * (hdr.vocab_size as u64) * (h as u64), |g| {
        g.push_op(
            kslot::RCO_LM_HEAD_PART,
            [lm_grid, 1, 1],
            &[
                scr_va(scratch::LM_PART_VALS),
                scr_va(scratch::LM_PART_IDS),
                scr_va(scratch::X_F16),
                wt_va(hdr.lm_head_off),
                tables_va,
                pack_u32x2(hdr.vocab_size, h),
                pack_u32x2(lm_grid, hdr.output_multiplier.to_bits()),
                pack_u32x2(hdr.final_logit_softcapping.to_bits(), 0),
                0u64,
            ],
        )
    })?;
    let q2_va = lm_q2_va();
    if q2_va != 0 {
        let q2_bytes = ((hdr.vocab_size as u64) / 16) * ((h as u64) / 256) * 1280;
        measure(gpu, "rco_q2_b1_scr (only)", q2_bytes, 2 * (hdr.vocab_size as u64) * (h as u64), |g| {
            g.push_op(
                kslot::RCO_LM_Q2_SCREEN_B1,
                [lm_grid, 1, 1],
                &[
                    scr_va(scratch::DF_LM_PART_VALS),
                    scr_va(scratch::DF_LM_PART_IDS),
                    scr_va(scratch::X_F16),
                    q2_va,
                    pack_u32x2(hdr.vocab_size, h),
                    lm_grid as u64,
                ],
            )
        })?;
        measure(gpu, "rco_q2_b1_lm (2-stage)", q2_bytes, 2 * (hdr.vocab_size as u64) * (h as u64), |g| {
            g.push_op(
                kslot::RCO_LM_Q2_SCREEN_B1,
                [lm_grid, 1, 1],
                &[
                    scr_va(scratch::DF_LM_PART_VALS),
                    scr_va(scratch::DF_LM_PART_IDS),
                    scr_va(scratch::X_F16),
                    q2_va,
                    pack_u32x2(hdr.vocab_size, h),
                    lm_grid as u64,
                ],
            )?;
            push_rco_lm_rescore_at(
                g,
                hdr,
                scr_va(scratch::OUT_LOGIT),
                scr_va(scratch::OUT_TOK),
                scr_va(scratch::DF_LM_PART_VALS),
                scr_va(scratch::DF_LM_PART_IDS),
                scr_va(scratch::X_F16),
                lm_grid,
                1,
                0,
                0.0,
                SamplingConfig::GREEDY,
                0,
                0,
                0,
                false,
            )
        })?;
        measure(gpu, "rco_q2_m16_scr(only)", q2_bytes, 32 * (hdr.vocab_size as u64) * (h as u64), |g| {
            g.push_op(
                kslot::RCO_LM_Q2_SCREEN_M16,
                [lm_grid, 1, 1],
                &[
                    scr_va(scratch::DF_LM_PART_VALS),
                    scr_va(scratch::DF_LM_PART_IDS),
                    scr_va(scratch::X_F16),
                    q2_va,
                    pack_u32x2(hdr.vocab_size, h),
                    pack_u32x2(lm_grid, 16),
                ],
            )
        })?;
        measure(gpu, "rco_q2_m16_lm(2-stage)", q2_bytes, 32 * (hdr.vocab_size as u64) * (h as u64), |g| {
            g.push_op(
                kslot::RCO_LM_Q2_SCREEN_M16,
                [lm_grid, 1, 1],
                &[
                    scr_va(scratch::DF_LM_PART_VALS),
                    scr_va(scratch::DF_LM_PART_IDS),
                    scr_va(scratch::X_F16),
                    q2_va,
                    pack_u32x2(hdr.vocab_size, h),
                    pack_u32x2(lm_grid, 16),
                ],
            )?;
            push_rco_lm_rescore_at(
                g,
                hdr,
                0u64,
                scr_va(scratch::DF_VERIFY_TOKS),
                scr_va(scratch::DF_LM_PART_VALS),
                scr_va(scratch::DF_LM_PART_IDS),
                scr_va(scratch::X_F16),
                lm_grid,
                16,
                0,
                0.0,
                SamplingConfig::GREEDY,
                0,
                0,
                0,
                false,
            )
        })?;
    }
    measure(gpu, "rco_m16_fgate(sk1)", mat_bytes(l.w_ffn_gate, inter, h), 32 * (inter as u64) * (h as u64), |g| {
        push_rco_linear(g, scr_va(scratch::GATE_UP), scr_va(scratch::X_F16), l.w_ffn_gate, tables_va, 16, inter, h, 1, 0, gu_dim)
    })?;
    measure(gpu, "rco_m16_fup  (sk1)", mat_bytes(l.w_ffn_up, inter, h), 32 * (inter as u64) * (h as u64), |g| {
        push_rco_linear(g, scr_va(scratch::GATE_UP), scr_va(scratch::X_F16), l.w_ffn_up, tables_va, 16, inter, h, 1, inter, gu_dim)
    })?;
    measure(gpu, "rco_m16_down (sk6)", mat_bytes(l.w_down, h, inter), 32 * (h as u64) * (inter as u64), |g| {
        push_rco_linear(g, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::FFN_ACT), l.w_down, tables_va, 16, h, inter, 6, 0, h)
    })?;
    measure(gpu, "rco_m64_fgate(pm)", mat_bytes(l.w_ffn_gate, inter, h), 2 * (pm as u64) * (inter as u64) * (h as u64), |g| {
        push_rco_linear(g, scr_va(scratch::GATE_UP), scr_va(scratch::X_F16), l.w_ffn_gate, tables_va, pm, inter, h, 1, 0, gu_dim)
    })?;
    measure(gpu, "rco_m64_fup  (pm)", mat_bytes(l.w_ffn_up, inter, h), 2 * (pm as u64) * (inter as u64) * (h as u64), |g| {
        push_rco_linear(g, scr_va(scratch::GATE_UP), scr_va(scratch::X_F16), l.w_ffn_up, tables_va, pm, inter, h, 1, inter, gu_dim)
    })?;
    measure(gpu, "rco_m64_down (pm,sk3)", mat_bytes(l.w_down, h, inter), 2 * (pm as u64) * (h as u64) * (inter as u64), |g| {
        push_rco_linear(g, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::FFN_ACT), l.w_down, tables_va, pm, h, inter, 3, 0, h)
    })?;
    measure(gpu, "rco_m16_lm_m0(IQ4_XS)", lm_bytes, 32 * (hdr.vocab_size as u64) * (h as u64), |g| {
        g.push_op(
            kslot::RCO_LM_HEAD_M16_PART,
            [lm_grid, 1, 1],
            &[
                scr_va(scratch::DF_LM_PART_VALS),
                scr_va(scratch::DF_LM_PART_IDS),
                scr_va(scratch::X_F16),
                wt_va(hdr.lm_head_off),
                tables_va,
                pack_u32x2(hdr.vocab_size, h),
                pack_u32x2(lm_grid, hdr.output_multiplier.to_bits()),
                pack_u32x2(hdr.final_logit_softcapping.to_bits(), 0),
                pack_u32x2(16, 0),
                0u64,
            ],
        )
    })?;
    measure(gpu, "rco_m16_lm_m1(IQ4_XS)", lm_bytes, 30 * (hdr.vocab_size as u64) * (h as u64), |g| {
        g.push_op(
            kslot::RCO_LM_HEAD_M16_PART,
            [lm_grid, 1, 1],
            &[
                scr_va(scratch::DF_LM_PART_VALS),
                scr_va(scratch::DF_LM_PART_IDS),
                scr_va(scratch::X_F16),
                wt_va(hdr.lm_head_off),
                tables_va,
                pack_u32x2(hdr.vocab_size, h),
                pack_u32x2(lm_grid, hdr.output_multiplier.to_bits()),
                pack_u32x2(hdr.final_logit_softcapping.to_bits(), 0),
                pack_u32x2(15, 1),
                0u64,
            ],
        )
    })?;
    let ffn_gu_bytes = mat_bytes(l.w_ffn_gate, inter, h) + mat_bytes(l.w_ffn_up, inter, h);
    measure(gpu, "rco_dec_gu+sw (sk1)", ffn_gu_bytes, 4 * (inter as u64) * (h as u64), |g| {
        push_rco_linear_ex(g, scr_va(scratch::GATE_UP), scr_va(scratch::X_F16), l.w_ffn_gate, tables_va, 1, inter, h, 1, 0, gu_dim, true)?;
        push_rco_linear_ex(g, scr_va(scratch::GATE_UP), scr_va(scratch::X_F16), l.w_ffn_up, tables_va, 1, inter, h, 1, inter, gu_dim, false)?;
        g.push_op(kslot::SWIGLU, [ceil_div(inter, 256), 1, 1], &[scr_va(scratch::FFN_ACT), scr_va(scratch::GATE_UP), pack_u32x2(inter, 1u32), gu_dim as u64])
    })?;
    measure(gpu, "rco_dec_gu+sw (sk2)", ffn_gu_bytes, 4 * (inter as u64) * (h as u64), |g| {
        push_rco_linear_ex(g, scr_va(scratch::GATE_UP), scr_va(scratch::X_F16), l.w_ffn_gate, tables_va, 1, inter, h, 2, 0, gu_dim, true)?;
        push_rco_linear_ex(g, scr_va(scratch::GATE_UP), scr_va(scratch::X_F16), l.w_ffn_up, tables_va, 1, inter, h, 2, inter, gu_dim, false)?;
        g.push_op(kslot::SWIGLU, [ceil_div(inter, 256), 1, 1], &[scr_va(scratch::FFN_ACT), scr_va(scratch::GATE_UP), pack_u32x2(inter, 1u32 | (2u32 << 16)), gu_dim as u64])
    })?;
    measure(gpu, "rco_dec_gu+sw (sk4)", ffn_gu_bytes, 4 * (inter as u64) * (h as u64), |g| {
        push_rco_linear_ex(g, scr_va(scratch::GATE_UP), scr_va(scratch::X_F16), l.w_ffn_gate, tables_va, 1, inter, h, 4, 0, gu_dim, true)?;
        push_rco_linear_ex(g, scr_va(scratch::GATE_UP), scr_va(scratch::X_F16), l.w_ffn_up, tables_va, 1, inter, h, 4, inter, gu_dim, false)?;
        g.push_op(kslot::SWIGLU, [ceil_div(inter, 256), 1, 1], &[scr_va(scratch::FFN_ACT), scr_va(scratch::GATE_UP), pack_u32x2(inter, 1u32 | (4u32 << 16)), gu_dim as u64])
    })?;
    if let Some(m_iq3s) = hdr.layers.iter().map(|ly| ly.w_down).find(|m| m.qtype == rco_qtype::IQ3_S) {
        measure(gpu, "rco_dec_dn(IQ3_S sk13)", mat_bytes(m_iq3s, h, inter), 2 * (h as u64) * (inter as u64), |g| {
            push_rco_linear(g, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::FFN_ACT), m_iq3s, tables_va, 1, h, inter, 13, 0, h)
        })?;
    }
    measure(gpu, "rco_m16_gu+sw (sk1)", ffn_gu_bytes, 64 * (inter as u64) * (h as u64), |g| {
        push_rco_linear_ex(g, scr_va(scratch::GATE_UP), scr_va(scratch::X_F16), l.w_ffn_gate, tables_va, 16, inter, h, 1, 0, gu_dim, true)?;
        push_rco_linear_ex(g, scr_va(scratch::GATE_UP), scr_va(scratch::X_F16), l.w_ffn_up, tables_va, 16, inter, h, 1, inter, gu_dim, false)?;
        g.push_op(kslot::SWIGLU, [ceil_div(inter, 256), 16, 1], &[scr_va(scratch::FFN_ACT), scr_va(scratch::GATE_UP), pack_u32x2(inter, 1u32), (16 * gu_dim) as u64])
    })?;
    measure(gpu, "rco_m16_gu+sw (sk2)", ffn_gu_bytes, 64 * (inter as u64) * (h as u64), |g| {
        push_rco_linear_ex(g, scr_va(scratch::GATE_UP), scr_va(scratch::X_F16), l.w_ffn_gate, tables_va, 16, inter, h, 2, 0, gu_dim, true)?;
        push_rco_linear_ex(g, scr_va(scratch::GATE_UP), scr_va(scratch::X_F16), l.w_ffn_up, tables_va, 16, inter, h, 2, inter, gu_dim, false)?;
        g.push_op(kslot::SWIGLU, [ceil_div(inter, 256), 16, 1], &[scr_va(scratch::FFN_ACT), scr_va(scratch::GATE_UP), pack_u32x2(inter, 1u32 | (2u32 << 16)), (16 * gu_dim) as u64])
    })?;
    if let Some(m_iq3s) = hdr.layers.iter().map(|ly| ly.w_down).find(|m| m.qtype == rco_qtype::IQ3_S) {
        measure(gpu, "rco_m16_dn(IQ3_S sk13)", mat_bytes(m_iq3s, h, inter), 32 * (h as u64) * (inter as u64), |g| {
            push_rco_linear(g, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::FFN_ACT), m_iq3s, tables_va, 16, h, inter, 13, 0, h)
        })?;
    }
    let kv_dim = KV_DIM as u32;
    let qkvg_dim = QKVG_DIM as u32;
    let qkvg_bytes = mat_bytes(l.w_q, q_dim, h)
        + mat_bytes(l.w_k, kv_dim, h)
        + mat_bytes(l.w_v, kv_dim, h)
        + mat_bytes(l.w_gate, q_dim, h);
    measure(gpu, "rco_dec_k_q8 (sk4)", mat_bytes(l.w_k, kv_dim, h), 2 * (kv_dim as u64) * (h as u64), |g| {
        push_rco_linear(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_k, tables_va, 1, kv_dim, h, 4, q_dim, qkvg_dim)
    })?;
    measure(gpu, "rco_dec_k_q8 (sk13)", mat_bytes(l.w_k, kv_dim, h), 2 * (kv_dim as u64) * (h as u64), |g| {
        push_rco_linear(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_k, tables_va, 1, kv_dim, h, 13, q_dim, qkvg_dim)
    })?;
    measure(gpu, "rco_dec_qkvg (sk4)", qkvg_bytes, 2 * (qkvg_dim as u64) * (h as u64), |g| {
        push_rco_linear_ex(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_q, tables_va, 1, q_dim, h, 4, 0, qkvg_dim, true)?;
        push_rco_linear_ex(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_k, tables_va, 1, kv_dim, h, 4, q_dim, qkvg_dim, true)?;
        push_rco_linear_ex(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_v, tables_va, 1, kv_dim, h, 4, q_dim + kv_dim, qkvg_dim, true)?;
        push_rco_linear_ex(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_gate, tables_va, 1, q_dim, h, 4, q_dim + 2 * kv_dim, qkvg_dim, false)
    })?;
    measure(gpu, "rco_dec_qkvg (sk8)", qkvg_bytes, 2 * (qkvg_dim as u64) * (h as u64), |g| {
        push_rco_linear_ex(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_q, tables_va, 1, q_dim, h, 8, 0, qkvg_dim, true)?;
        push_rco_linear_ex(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_k, tables_va, 1, kv_dim, h, 8, q_dim, qkvg_dim, true)?;
        push_rco_linear_ex(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_v, tables_va, 1, kv_dim, h, 8, q_dim + kv_dim, qkvg_dim, true)?;
        push_rco_linear_ex(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_gate, tables_va, 1, q_dim, h, 8, q_dim + 2 * kv_dim, qkvg_dim, false)
    })?;
    measure(gpu, "rco_m16_k_q8 (sk4)", mat_bytes(l.w_k, kv_dim, h), 32 * (kv_dim as u64) * (h as u64), |g| {
        push_rco_linear(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_k, tables_va, 16, kv_dim, h, 4, q_dim, qkvg_dim)
    })?;
    measure(gpu, "rco_m16_qkvg (sk4)", qkvg_bytes, 32 * (qkvg_dim as u64) * (h as u64), |g| {
        push_rco_linear_ex(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_q, tables_va, 16, q_dim, h, 4, 0, qkvg_dim, true)?;
        push_rco_linear_ex(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_k, tables_va, 16, kv_dim, h, 4, q_dim, qkvg_dim, true)?;
        push_rco_linear_ex(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_v, tables_va, 16, kv_dim, h, 4, q_dim + kv_dim, qkvg_dim, true)?;
        push_rco_linear_ex(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_gate, tables_va, 16, q_dim, h, 4, q_dim + 2 * kv_dim, qkvg_dim, false)
    })?;
    measure(gpu, "rco_m16_qkvg (sk8)", qkvg_bytes, 32 * (qkvg_dim as u64) * (h as u64), |g| {
        push_rco_linear_ex(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_q, tables_va, 16, q_dim, h, 8, 0, qkvg_dim, true)?;
        push_rco_linear_ex(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_k, tables_va, 16, kv_dim, h, 8, q_dim, qkvg_dim, true)?;
        push_rco_linear_ex(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_v, tables_va, 16, kv_dim, h, 8, q_dim + kv_dim, qkvg_dim, true)?;
        push_rco_linear_ex(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_gate, tables_va, 16, q_dim, h, 8, q_dim + 2 * kv_dim, qkvg_dim, false)
    })?;
    measure(gpu, "rco_dec_qkvg (sk13)", qkvg_bytes, 2 * (qkvg_dim as u64) * (h as u64), |g| {
        push_rco_linear_ex(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_q, tables_va, 1, q_dim, h, 13, 0, qkvg_dim, true)?;
        push_rco_linear_ex(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_k, tables_va, 1, kv_dim, h, 13, q_dim, qkvg_dim, true)?;
        push_rco_linear_ex(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_v, tables_va, 1, kv_dim, h, 13, q_dim + kv_dim, qkvg_dim, true)?;
        push_rco_linear_ex(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_gate, tables_va, 1, q_dim, h, 13, q_dim + 2 * kv_dim, qkvg_dim, false)
    })?;
    measure(gpu, "rco_m16_qkvg (sk13)", qkvg_bytes, 32 * (qkvg_dim as u64) * (h as u64), |g| {
        push_rco_linear_ex(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_q, tables_va, 16, q_dim, h, 13, 0, qkvg_dim, true)?;
        push_rco_linear_ex(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_k, tables_va, 16, kv_dim, h, 13, q_dim, qkvg_dim, true)?;
        push_rco_linear_ex(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_v, tables_va, 16, kv_dim, h, 13, q_dim + kv_dim, qkvg_dim, true)?;
        push_rco_linear_ex(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_gate, tables_va, 16, q_dim, h, 13, q_dim + 2 * kv_dim, qkvg_dim, false)
    })?;
    let swa0_va = swa_layer_va(0);
    for &sk in &[8u32, 13u32] {
        let lbl = if sk == 8 { "rco_m16_qkvg+qk(sk8)" } else { "rco_m16_qkvg+qk(sk13)" };
        measure(gpu, lbl, qkvg_bytes, 32 * (qkvg_dim as u64) * (h as u64), |g| {
            push_rco_linear_ex(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_q, tables_va, 16, q_dim, h, sk, 0, qkvg_dim, true)?;
            push_rco_linear_ex(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_k, tables_va, 16, kv_dim, h, sk, q_dim, qkvg_dim, true)?;
            push_rco_linear_ex(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_v, tables_va, 16, kv_dim, h, sk, q_dim + kv_dim, qkvg_dim, true)?;
            push_rco_linear_ex(g, scr_va(scratch::QKVG), scr_va(scratch::X_F16), l.w_gate, tables_va, 16, q_dim, h, sk, q_dim + 2 * kv_dim, qkvg_dim, false)?;
            g.push_op(
                kslot::QK_NORM_ROPE_KV,
                [34, 16, 1],
                &[
                    scr_va(scratch::Q_ROT),
                    swa0_va,
                    scr_va(scratch::QKVG),
                    pack_u32x2(64, 1),
                    pack_u32x2(SWA_WINDOW as u32, ROPE_INV_STEP_500K.to_bits()),
                    pack_u32x2(RMS_NORM_EPS.to_bits(), sk),
                    (16 * qkvg_dim) as u64,
                ],
            )
        })?;
    }
    if let Some(m_iq3s) = hdr.layers.iter().map(|ly| ly.w_down).find(|m| m.qtype == rco_qtype::IQ3_S) {
        for &sk in &[6u32, 13u32] {
            let lbl = if sk == 6 { "rco_m16_dn+pn(IQ3S s6)" } else { "rco_m16_dn+pn(IQ3S s13)" };
            measure(gpu, lbl, mat_bytes(m_iq3s, h, inter), 32 * (h as u64) * (inter as u64), |g| {
                push_rco_linear(g, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::FFN_ACT), m_iq3s, tables_va, 16, h, inter, sk, 0, h)?;
                g.push_op(kslot::POST_ADD_PRE_NORM, [16, 1, 1], &[scr_va(scratch::RES), scr_va(scratch::X_F16), scr_va(scratch::SPLIT_DELTA), wt_va(l.post_ffn_norm), wt_va(l.in_norm), pack_u32x2(h, 2), pack_u32x2(POST_NORM_EPS.to_bits(), RMS_NORM_EPS.to_bits()), pack_u32x2(sk, 16 * h)])
            })?;
        }
    }
    if let Some(m_iq3x) = hdr.layers.iter().map(|ly| ly.w_down).find(|m| m.qtype == rco_qtype::IQ3_XXS) {
        for &sk in &[6u32, 13u32] {
            let lbl = if sk == 6 { "rco_m16_dn+pn(IQ3X s6)" } else { "rco_m16_dn+pn(IQ3X s13)" };
            measure(gpu, lbl, mat_bytes(m_iq3x, h, inter), 32 * (h as u64) * (inter as u64), |g| {
                push_rco_linear(g, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::FFN_ACT), m_iq3x, tables_va, 16, h, inter, sk, 0, h)?;
                g.push_op(kslot::POST_ADD_PRE_NORM, [16, 1, 1], &[scr_va(scratch::RES), scr_va(scratch::X_F16), scr_va(scratch::SPLIT_DELTA), wt_va(l.post_ffn_norm), wt_va(l.in_norm), pack_u32x2(h, 2), pack_u32x2(POST_NORM_EPS.to_bits(), RMS_NORM_EPS.to_bits()), pack_u32x2(sk, 16 * h)])
            })?;
        }
    }
    if let Some(m_q2s) = hdr.layers.iter().map(|ly| ly.w_down).find(|m| m.qtype == rco_qtype::IQ2_S) {
        for &sk in &[6u32, 13u32] {
            let lbl = if sk == 6 { "rco_m16_dn+pn(IQ2S s6)" } else { "rco_m16_dn+pn(IQ2S s13)" };
            measure(gpu, lbl, mat_bytes(m_q2s, h, inter), 32 * (h as u64) * (inter as u64), |g| {
                push_rco_linear(g, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::FFN_ACT), m_q2s, tables_va, 16, h, inter, sk, 0, h)?;
                g.push_op(kslot::POST_ADD_PRE_NORM, [16, 1, 1], &[scr_va(scratch::RES), scr_va(scratch::X_F16), scr_va(scratch::SPLIT_DELTA), wt_va(l.post_ffn_norm), wt_va(l.in_norm), pack_u32x2(h, 2), pack_u32x2(POST_NORM_EPS.to_bits(), RMS_NORM_EPS.to_bits()), pack_u32x2(sk, 16 * h)])
            })?;
        }
    }
    if let Some(m_q2k) = hdr.layers.iter().map(|ly| ly.w_down).find(|m| m.qtype == rco_qtype::Q2_K) {
        for &sk in &[6u32, 13u32] {
            let lbl = if sk == 6 { "rco_m16_dn+pn(Q2K  s6)" } else { "rco_m16_dn+pn(Q2K  s13)" };
            measure(gpu, lbl, mat_bytes(m_q2k, h, inter), 32 * (h as u64) * (inter as u64), |g| {
                push_rco_linear(g, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::FFN_ACT), m_q2k, tables_va, 16, h, inter, sk, 0, h)?;
                g.push_op(kslot::POST_ADD_PRE_NORM, [16, 1, 1], &[scr_va(scratch::RES), scr_va(scratch::X_F16), scr_va(scratch::SPLIT_DELTA), wt_va(l.post_ffn_norm), wt_va(l.in_norm), pack_u32x2(h, 2), pack_u32x2(POST_NORM_EPS.to_bits(), RMS_NORM_EPS.to_bits()), pack_u32x2(sk, 16 * h)])
            })?;
        }
    }
    if let Some(m_q20) = hdr.layers.iter().map(|ly| ly.w_down).find(|m| m.qtype == rco_qtype::Q2_0) {
        for &sk in &[6u32, 13u32] {
            let lbl = if sk == 6 { "rco_m16_dn+pn(Q20  s6)" } else { "rco_m16_dn+pn(Q20  s13)" };
            measure(gpu, lbl, mat_bytes(m_q20, h, inter), 32 * (h as u64) * (inter as u64), |g| {
                push_rco_linear(g, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::FFN_ACT), m_q20, tables_va, 16, h, inter, sk, 0, h)?;
                g.push_op(kslot::POST_ADD_PRE_NORM, [16, 1, 1], &[scr_va(scratch::RES), scr_va(scratch::X_F16), scr_va(scratch::SPLIT_DELTA), wt_va(l.post_ffn_norm), wt_va(l.in_norm), pack_u32x2(h, 2), pack_u32x2(POST_NORM_EPS.to_bits(), RMS_NORM_EPS.to_bits()), pack_u32x2(sk, 16 * h)])
            })?;
        }
    }
    measure(gpu, "rco_dec_wo   (sk8)", mat_bytes(l.w_o, h, q_dim), 2 * (h as u64) * (q_dim as u64), |g| {
        push_rco_linear(g, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::X_F16), l.w_o, tables_va, 1, h, q_dim, 8, 0, h)
    })?;
    measure(gpu, "rco_m16_wo   (sk8)", mat_bytes(l.w_o, h, q_dim), 32 * (h as u64) * (q_dim as u64), |g| {
        push_rco_linear(g, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::X_F16), l.w_o, tables_va, 16, h, q_dim, 8, 0, h)
    })?;
    measure(gpu, "rco_m16_wo   (sk4)", mat_bytes(l.w_o, h, q_dim), 32 * (h as u64) * (q_dim as u64), |g| {
        push_rco_linear(g, scr_va(scratch::SPLIT_DELTA), scr_va(scratch::X_F16), l.w_o, tables_va, 16, h, q_dim, 4, 0, h)
    })?;
    measure(gpu, "rco_m16_swiglu(sk2)", 2 * 16 * (gu_dim as u64) * 4, 1, |g| {
        g.push_op(kslot::SWIGLU, [ceil_div(inter, 256), 16, 1], &[scr_va(scratch::FFN_ACT), scr_va(scratch::GATE_UP), pack_u32x2(inter, 1u32 | (2u32 << 16)), (16 * gu_dim) as u64])
    })?;
    measure(gpu, "rco_m16_post_norm", 6 * 16 * (h as u64) * 4, 1, |g| {
        g.push_op(kslot::POST_ADD_PRE_NORM, [16, 1, 1], &[scr_va(scratch::RES), scr_va(scratch::X_F16), scr_va(scratch::SPLIT_DELTA), wt_va(l.post_attn_norm), wt_va(l.pre_ffn_norm), pack_u32x2(h, 2), pack_u32x2(POST_NORM_EPS.to_bits(), RMS_NORM_EPS.to_bits()), pack_u32x2(6, 16 * h)])
    })?;
    {
        let q8 = use_kv_q8();
        let g_seq = if q8 { glimmer_proto::DEFAULT_MAX_SEQ_LEN_Q8 } else { glimmer_proto::DEFAULT_MAX_SEQ_LEN };
        let g_kv = global_layer_va(0, g_seq);
        let row_b = if q8 { glimmer_proto::KV_ROW_BYTES_Q8 as u64 } else { glimmer_proto::KV_ROW_BYTES as u64 };
        let ctx = 65_536u32;
        let win_or_seq = if q8 { g_seq } else { SWA_WINDOW as u32 };
        let sp_b1 = select_gqa_splitk_splits(ctx, 4, gpu.rt.xe_cores()).min(32);
        let part_slot = if q8 { kslot::GQA_SPLITK_PART_Q8 } else { kslot::GQA_SPLITK_PART };
        let m16_slot = if q8 { kslot::GQA_M16_XMX_Q8 } else { kslot::GQA_M16_XMX };
        let tag_b1 = if q8 { "gqa_64k_b1_q8dp4a" } else { "gqa_64k_b1_bf16  " };
        let tag_m16 = if q8 { "gqa_64k_m16_q8   " } else { "gqa_64k_m16_bf16 " };
        measure(gpu, tag_b1, (ctx as u64) * row_b, 2 * (ctx as u64) * 32 * 128 * 2, |g| {
            g.push_op(
                part_slot,
                [sp_b1 * 4, 1, 1],
                &[
                    scr_va(scratch::GQA_PART),
                    scr_va(scratch::Q_ROT),
                    g_kv,
                    pack_u32x2(ctx - 1, 0),
                    pack_u32x2(win_or_seq, sp_b1),
                    QK_ATTN_SCALE_LOG2E.to_bits() as u64,
                ],
            )?;
            g.push_op(
                kslot::GQA_REDUCE_GATE,
                [4, 1, 1],
                &[
                    scr_va(scratch::X_F16),
                    scr_va(scratch::GQA_PART),
                    scr_va(scratch::QKVG),
                    (sp_b1 | (1u32 << 31)) as u64,
                ],
            )
        })?;
        measure(gpu, tag_m16, (ctx as u64) * row_b, 32 * (ctx as u64) * 32 * 128 * 2, |g| {
            g.push_op(
                m16_slot,
                [32, 1, 8],
                &[
                    scr_va(scratch::GATE_UP),
                    scr_va(scratch::Q_ROT),
                    g_kv,
                    scr_va(scratch::QKVG),
                    pack_u32x2(ctx - 16, 2),
                    pack_u32x2(win_or_seq, QK_ATTN_SCALE_LOG2E.to_bits()),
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
    }
    if has_dflash2_rco(hdr) {
        let dfh = &hdr.dflash2;
        bench_df2_layer0_ops(gpu, dfh)?;
        measure(gpu, "df2_5L_draft_body", 550_000_000, 1, |g| {
            push_df_draft_b16_body(g, dfh, 64, 64)
        })?;
        measure(gpu, "df2_selector_tail", 1_000_000, 1, |g| {
            push_df_selector_tail(
                g,
                dfh,
                100,
                hdr.output_multiplier,
                hdr.final_logit_softcapping,
                0.0,
                SamplingConfig::GREEDY,
                0,
                64,
                lm_grid,
            )
        })?;
        measure(gpu, "df2_commit_taps_8", 100_000_000, 1, |g| {
            df_commit_taps_dfh(g, dfh, 8, 64)
        })?;
        measure(gpu, "df2_commit_taps_1", 100_000_000, 1, |g| {
            df_commit_taps_dfh(g, dfh, 1, 64)
        })?;
    }
    Ok(())
}

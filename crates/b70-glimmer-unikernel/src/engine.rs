//! 52-layer Meta Muse Glimmer 1.5 30B NVFP4 (`CHGL4NV4` v1) forward pass on Xe2 `CcsRuntime`.
//!
//! Works identically on Intel Arc Pro B60 (24 GiB, `BMG-G21`, with or without ReBAR) and
//! Intel Arc Pro B70 (32 GiB, `BMG-G31`):
//! - Prefill (`B = 1..128` chunks): XMX DPAS `gl_nvfp4_gemm_prefill` + `gl_gqa_prefill`
//! - Decode (`B = 1`): `128-GRF` coalesced `gl_nvfp4_matvec` + core-saturating Split-K GQA
//!   (`gl_gqa_splitk_part` + `gl_gqa_reduce_gate`) + exact full-vocab NVFP4 LM head

use chaos::bmg::ccs::CcsError;
use glimmer_proto::{
    GATE_UP_DIM, GPU_VA_KV_BASE, GPU_VA_SCRATCH_BASE, GPU_VA_WEIGHTS_BASE, GlimmerHeader,
    HIDDEN_SIZE, INTERMEDIATE_SIZE, KV_ROW_BYTES, LAYER_KIND_SWA, LM_HEAD_GRID, MAX_PREFILL_BATCH,
    POST_NORM_EPS, Q_DIM, QK_ATTN_SCALE_LOG2E, QKVG_DIM, RMS_NORM_EPS, ROPE_INV_STEP_500K,
    SWA_KV_BYTES, SWA_WINDOW, VRAM_SCRATCH_BASE, kslot, scratch,
};
use inference::select_gqa_splitk_splits;

use crate::gpu_exec::{GpuExec, ceil_div, pack_u32x2};

#[inline]
const fn scr_va(off: u64) -> u64 {
    GPU_VA_SCRATCH_BASE + off
}

#[inline]
const fn wt_va(off: u64) -> u64 {
    GPU_VA_WEIGHTS_BASE + off
}

#[inline]
const fn swa_layer_va(swa_idx: u32) -> u64 {
    GPU_VA_KV_BASE + (swa_idx as u64) * ((SWA_WINDOW * KV_ROW_BYTES) as u64)
}

#[inline]
const fn global_layer_va(global_idx: u32, max_seq_len: u32) -> u64 {
    GPU_VA_KV_BASE
        + SWA_KV_BYTES
        + (global_idx as u64) * ((max_seq_len as u64) * (KV_ROW_BYTES as u64))
}

fn push_linear(
    gpu: &mut GpuExec<'_>,
    out_va: u64,
    x_va: u64,
    w_data_off: u64,
    w_scale_off: u64,
    w_s2: f32,
    m: u32,
    n: u32,
    k: u32,
) -> Result<(), CcsError> {
    if m <= 2 {
        let desc = [
            out_va,
            x_va,
            wt_va(w_data_off),
            wt_va(w_scale_off),
            pack_u32x2(n, k),
            w_s2.to_bits() as u64,
        ];
        gpu.push_op(kslot::NVFP4_MATVEC, [ceil_div(n, 8), m, 1], &desc)
    } else {
        let desc = [
            out_va,
            x_va,
            wt_va(w_data_off),
            wt_va(w_scale_off),
            pack_u32x2(m, n),
            pack_u32x2(k, w_s2.to_bits()),
        ];
        gpu.push_op(
            kslot::NVFP4_GEMM_PREFILL,
            [ceil_div(n, 64), ceil_div(m, 32), 1],
            &desc,
        )
    }
}

/// Run `tok_ids` (length `1..=MAX_PREFILL_BATCH`) starting at sequence position `base_pos`.
/// When `sample_last` is true, runs `final_norm` + full-vocab NVFP4 `lm_head` on row `B - 1`
/// and returns `Some(next_token_id)`.
pub fn forward_chunk(
    gpu: &mut GpuExec<'_>,
    hdr: &GlimmerHeader,
    tok_ids: &[u32],
    base_pos: u32,
    max_seq_len: u32,
    sample_last: bool,
    inv_temp: f32,
    rng_seed: u64,
) -> Result<Option<u32>, CcsError> {
    let b = tok_ids.len() as u32;
    if b == 0 || tok_ids.len() > MAX_PREFILL_BATCH {
        return Err(CcsError::InvalidVramRange);
    }
    if base_pos.saturating_add(b) > max_seq_len {
        return Err(CcsError::InvalidVramRange);
    }

    // 1. Upload input token IDs into scratch VRAM (`TOK_IDS`).
    let mut tok_bytes = [0u8; MAX_PREFILL_BATCH * 4];
    for (i, &t) in tok_ids.iter().enumerate() {
        tok_bytes[i * 4..i * 4 + 4].copy_from_slice(&t.to_le_bytes());
    }
    gpu.rt
        .write_vram_bytes(VRAM_SCRATCH_BASE + scratch::TOK_IDS, &tok_bytes[..tok_ids.len() * 4])?;

    let n_layers = hdr.num_layers as usize;
    let h = HIDDEN_SIZE as u32;
    let inter = INTERMEDIATE_SIZE as u32;
    let q_dim = Q_DIM as u32;
    let qkvg_dim = QKVG_DIM as u32;
    let gu_dim = GATE_UP_DIM as u32;
    let xe_cores = gpu.rt.xe_cores();

    // 2. Embed lookup + scaleless RMSNorm -> `RES`, then layer-0 `in_norm` -> `NORM_OUT`.
    gpu.push_op(
        kslot::EMBED_LOOKUP,
        [b, 1, 1],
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
        [b, 1, 1],
        &[
            scr_va(scratch::NORM_OUT),
            scr_va(scratch::RES),
            wt_va(hdr.layers[0].in_norm),
            pack_u32x2(h, RMS_NORM_EPS.to_bits()),
        ],
    )?;

    // 3. 52 dense hybrid SWA-2048 / Global-NoPE transformer layers.
    for li in 0..n_layers {
        let l = &hdr.layers[li];
        let is_swa = if l.layer_kind == LAYER_KIND_SWA { 1u32 } else { 0u32 };
        let kv_va = if is_swa != 0 {
            swa_layer_va(l.kv_layer_idx)
        } else {
            global_layer_va(l.kv_layer_idx, max_seq_len)
        };

        // 3a. Fused QKVG projection [B, 6656] -> [B, 8704]
        push_linear(
            gpu,
            scr_va(scratch::QKVG),
            scr_va(scratch::NORM_OUT),
            l.w_qkvg_data,
            l.w_qkvg_scale,
            l.w_qkvg_s2,
            b,
            qkvg_dim,
            h,
        )?;

        // 3b. QK scaleless RMSNorm + NeoX RoPE (SWA only) + BF16 KV cache write
        gpu.push_op(
            kslot::QK_NORM_ROPE_KV,
            [34, b, 1],
            &[
                scr_va(scratch::Q_ROT),
                kv_va,
                scr_va(scratch::QKVG),
                pack_u32x2(base_pos, is_swa),
                pack_u32x2(SWA_WINDOW as u32, ROPE_INV_STEP_500K.to_bits()),
                RMS_NORM_EPS.to_bits() as u64,
            ],
        )?;

        // 3c. Attention + fused sigmoid(gate) multiply -> `ATTN_OUT [B, 4096]`
        if b == 1 {
            let eff_len = if is_swa != 0 {
                (base_pos + 1).min(SWA_WINDOW as u32)
            } else {
                base_pos + 1
            };
            let n_splits = select_gqa_splitk_splits(eff_len, 32, xe_cores);
            gpu.push_op(
                kslot::GQA_SPLITK_PART,
                [n_splits * 4, 1, 1],
                &[
                    scr_va(scratch::GQA_PART),
                    scr_va(scratch::Q_ROT),
                    kv_va,
                    pack_u32x2(base_pos, is_swa),
                    pack_u32x2(SWA_WINDOW as u32, n_splits),
                    QK_ATTN_SCALE_LOG2E.to_bits() as u64,
                ],
            )?;
            gpu.push_op(
                kslot::GQA_REDUCE_GATE,
                [32, 1, 1],
                &[
                    scr_va(scratch::ATTN_OUT),
                    scr_va(scratch::GQA_PART),
                    scr_va(scratch::QKVG),
                    n_splits as u64,
                ],
            )?;
        } else {
            gpu.push_op(
                kslot::GQA_PREFILL,
                [4, b, 1],
                &[
                    scr_va(scratch::ATTN_OUT),
                    scr_va(scratch::Q_ROT),
                    kv_va,
                    scr_va(scratch::QKVG),
                    pack_u32x2(base_pos, is_swa),
                    pack_u32x2(SWA_WINDOW as u32, QK_ATTN_SCALE_LOG2E.to_bits()),
                ],
            )?;
        }

        // 3d. Output projection `w_o` [B, 4096] -> [B, 6656]
        push_linear(
            gpu,
            scr_va(scratch::DELTA),
            scr_va(scratch::ATTN_OUT),
            l.w_o_data,
            l.w_o_scale,
            l.w_o_s2,
            b,
            h,
            q_dim,
        )?;

        // 3e. Post-attn norm (1e-8) + residual add + pre-FFN norm (1e-5) -> `NORM_OUT`
        gpu.push_op(
            kslot::POST_ADD_PRE_NORM,
            [b, 1, 1],
            &[
                scr_va(scratch::RES),
                scr_va(scratch::NORM_OUT),
                scr_va(scratch::DELTA),
                wt_va(l.post_attn_norm),
                wt_va(l.pre_ffn_norm),
                pack_u32x2(h, 1),
                pack_u32x2(POST_NORM_EPS.to_bits(), RMS_NORM_EPS.to_bits()),
            ],
        )?;

        // 3f. Fused MLP `w_gu` [B, 6656] -> [B, 39936], SwiGLU -> [B, 19968], `w_down` -> [B, 6656]
        push_linear(
            gpu,
            scr_va(scratch::GATE_UP),
            scr_va(scratch::NORM_OUT),
            l.w_gu_data,
            l.w_gu_scale,
            l.w_gu_s2,
            b,
            gu_dim,
            h,
        )?;
        gpu.push_op(
            kslot::SWIGLU,
            [ceil_div(inter, 256), b, 1],
            &[
                scr_va(scratch::FFN_ACT),
                scr_va(scratch::GATE_UP),
                inter as u64,
            ],
        )?;
        push_linear(
            gpu,
            scr_va(scratch::DELTA),
            scr_va(scratch::FFN_ACT),
            l.w_down_data,
            l.w_down_scale,
            l.w_down_s2,
            b,
            h,
            inter,
        )?;

        // 3g. Post-FFN norm (1e-8) + residual add + next layer's `in_norm` (or `final_norm` on last layer)
        let (write_pre, next_norm_off) = if li + 1 < n_layers {
            (1u32, hdr.layers[li + 1].in_norm)
        } else if sample_last {
            (1u32, hdr.final_norm_off)
        } else {
            (0u32, hdr.final_norm_off)
        };
        gpu.push_op(
            kslot::POST_ADD_PRE_NORM,
            [b, 1, 1],
            &[
                scr_va(scratch::RES),
                scr_va(scratch::NORM_OUT),
                scr_va(scratch::DELTA),
                wt_va(l.post_ffn_norm),
                wt_va(next_norm_off),
                pack_u32x2(h, write_pre),
                pack_u32x2(POST_NORM_EPS.to_bits(), RMS_NORM_EPS.to_bits()),
            ],
        )?;
    }

    if !sample_last {
        gpu.flush()?;
        return Ok(None);
    }

    // 4. Full-vocab NVFP4 LM head + softcap(20.0) + optional Gumbel-Max on last row `b - 1`.
    let last_row_va = scr_va(scratch::NORM_OUT) + ((b - 1) as u64) * (h as u64) * 4;
    gpu.push_op(
        kslot::LM_HEAD_PART,
        [LM_HEAD_GRID, 1, 1],
        &[
            scr_va(scratch::LM_PART_VALS),
            scr_va(scratch::LM_PART_IDS),
            last_row_va,
            wt_va(hdr.lm_head_data_off),
            wt_va(hdr.lm_head_scale_off),
            pack_u32x2(hdr.vocab_size, h),
            pack_u32x2(LM_HEAD_GRID, hdr.lm_head_s2.to_bits()),
            pack_u32x2(hdr.output_multiplier.to_bits(), hdr.final_logit_softcapping.to_bits()),
            inv_temp.to_bits() as u64,
            rng_seed,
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
            LM_HEAD_GRID as u64,
        ],
    )?;
    gpu.flush()?;

    let mut out_bytes = [0u8; 8];
    gpu.rt
        .read_vram_bytes(VRAM_SCRATCH_BASE + scratch::OUT_TOK, &mut out_bytes)?;
    let tok = u32::from_le_bytes([out_bytes[0], out_bytes[1], out_bytes[2], out_bytes[3]]);
    Ok(Some(tok))
}

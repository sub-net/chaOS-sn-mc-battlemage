//! `Flux2Transformer2DModel` (FLUX.2-klein-base-4B, 5 double + 20 single blocks, optional `extract_4b` LoRA)
//! and FlowMatch Euler CFG denoising loop.

use chaos::bmg::ccs::CcsError;
use flux2_proto::{Flux2Header, TXT_SEQ_LEN, tid};

use crate::gpu_ops::{GpuExec, act, act_va, act_vram};

const D_DIM: u32 = 3072;
const D_BYTES: u64 = (D_DIM as u64) * 2;
const FFN_DIM: u32 = 9216;
const S_TXT: u32 = TXT_SEQ_LEN as u32; // 512

/// Run one forward pass of `Flux2Transformer2DModel`:
/// - `txt_embeds_va`: `[512, 7680]` BF16 (`POS_EMBEDS` or `NEG_EMBEDS`)
/// - `lat_in_va`: `[s_img, 128]` BF16 (`[noise_latents(s_noise), ref0, ref1...]`)
/// - `t_proj_va`: `[1, 256]` BF16 precomputed sinusoidal timestep embedding
/// - Writes `[s_noise, 128]` BF16 velocity prediction to `out_pred_va`.
#[allow(clippy::too_many_arguments)]
pub fn dit_forward(
    gpu: &mut GpuExec<'_>,
    hdr: &Flux2Header,
    txt_embeds_va: u64,
    lat_in_va: u64,
    t_proj_va: u64,
    s_noise: u32,
    s_img: u32,
    use_lora: bool,
    out_pred_va: u64,
) -> Result<(), CcsError> {
    let s_tot = S_TXT + s_img;

    // 1. Timestep MLP & shared modulations (M = 1)
    let t_h1 = act_va(act::T_H1);
    let t_emb = act_va(act::T_EMB);
    let t_emb_silu = act_va(act::T_EMB_SILU);
    let mod_dbl_img = act_va(act::MOD_DBL_IMG);
    let mod_dbl_txt = act_va(act::MOD_DBL_TXT);
    let mod_sgl = act_va(act::MOD_SGL);
    let mod_out = act_va(act::MOD_OUT);

    gpu.gemm(t_proj_va, hdr.va(tid::DIT_TIME_W1), t_h1, 1, D_DIM, 256, 0, 256, D_DIM, D_DIM, 0, 0)?;
    gpu.silu(t_h1, t_h1, D_DIM)?;
    gpu.gemm(t_h1, hdr.va(tid::DIT_TIME_W2), t_emb, 1, D_DIM, D_DIM, 0, D_DIM, D_DIM, D_DIM, 0, 0)?;
    gpu.silu(t_emb_silu, t_emb, D_DIM)?;

    gpu.gemm(t_emb_silu, hdr.va(tid::DIT_DOUBLE_MOD_IMG), mod_dbl_img, 1, 6 * D_DIM, D_DIM, 0, D_DIM, 6 * D_DIM, 6 * D_DIM, 0, 0)?;
    gpu.gemm(t_emb_silu, hdr.va(tid::DIT_DOUBLE_MOD_TXT), mod_dbl_txt, 1, 6 * D_DIM, D_DIM, 0, D_DIM, 6 * D_DIM, 6 * D_DIM, 0, 0)?;
    gpu.gemm(t_emb_silu, hdr.va(tid::DIT_SINGLE_MOD), mod_sgl, 1, 3 * D_DIM, D_DIM, 0, D_DIM, 3 * D_DIM, 3 * D_DIM, 0, 0)?;
    gpu.gemm(t_emb_silu, hdr.va(tid::DIT_NORM_OUT), mod_out, 1, 2 * D_DIM, D_DIM, 0, D_DIM, 2 * D_DIM, 2 * D_DIM, 0, 0)?;

    // 2. Input embedders into unified D_H = [txt(0..S_TXT), img(S_TXT..S_TOT)]
    let d_h = act_va(act::D_H);
    let d_h_txt = d_h;
    let d_h_img = d_h + (S_TXT as u64) * D_BYTES;
    let d_norm = act_va(act::D_H_NORM);
    let d_norm_txt = d_norm;
    let d_norm_img = d_norm + (S_TXT as u64) * D_BYTES;
    let d_qkv = act_va(act::D_QKV_MLP);
    let d_cat = act_va(act::D_CAT);
    let d_tmp = act_va(act::D_TMP);
    let cos_va = act_va(act::ROPE_COS);
    let sin_va = act_va(act::ROPE_SIN);

    gpu.gemm(txt_embeds_va, hdr.va(tid::DIT_CTX_EMBED), d_h_txt, S_TXT, D_DIM, 7680, 0, 7680, D_DIM, D_DIM, 0, 0)?;
    gpu.gemm(lat_in_va, hdr.va(tid::DIT_X_EMBED), d_h_img, s_img, D_DIM, 128, 0, 128, D_DIM, D_DIM, 0, 0)?;
    gpu.flush()?;

    // Modulation sub-pointers
    let img_shift_msa = mod_dbl_img + 0 * D_BYTES;
    let img_scale_msa = mod_dbl_img + 1 * D_BYTES;
    let img_gate_msa = mod_dbl_img + 2 * D_BYTES;
    let img_shift_mlp = mod_dbl_img + 3 * D_BYTES;
    let img_scale_mlp = mod_dbl_img + 4 * D_BYTES;
    let img_gate_mlp = mod_dbl_img + 5 * D_BYTES;

    let txt_shift_msa = mod_dbl_txt + 0 * D_BYTES;
    let txt_scale_msa = mod_dbl_txt + 1 * D_BYTES;
    let txt_gate_msa = mod_dbl_txt + 2 * D_BYTES;
    let txt_shift_mlp = mod_dbl_txt + 3 * D_BYTES;
    let txt_scale_mlp = mod_dbl_txt + 4 * D_BYTES;
    let txt_gate_mlp = mod_dbl_txt + 5 * D_BYTES;

    // 3. 5 Double-Stream Blocks (`transformer_blocks.0..4`)
    for b in 0..5usize {
        let lo = |tgt: usize| -> Option<(u64, u64)> {
            if use_lora {
                Some((hdr.va(tid::lora_dbl_a(b, tgt)), hdr.va(tid::lora_dbl_b(b, tgt))))
            } else {
                None
            }
        };

        // Modulate txt and img
        gpu.adaln_mod(d_h_txt, txt_shift_msa, txt_scale_msa, d_norm_txt, S_TXT, D_DIM, 1e-6)?;
        gpu.adaln_mod(d_h_img, img_shift_msa, img_scale_msa, d_norm_img, s_img, D_DIM, 1e-6)?;

        // Fused QKV straight into unified [S_TOT, 9216] buffer (txt rows 0..S_TXT, img rows S_TXT..S_TOT)
        let qkv_txt = d_qkv;
        let qkv_img = d_qkv + (S_TXT as u64) * 9216 * 2;
        gpu.gemm_maybe_lora(d_norm_txt, hdr.va(tid::dit_dbl_txt_qkv(b)), qkv_txt, S_TXT, 9216, D_DIM, lo(4))?;
        gpu.gemm_maybe_lora(d_norm_img, hdr.va(tid::dit_dbl_img_qkv(b)), qkv_img, s_img, 9216, D_DIM, lo(0))?;

        // Per-head QK RMSNorm (txt uses added norms, img uses img norms)
        gpu.rmsnorm(qkv_txt, hdr.va(tid::dit_dbl_txt_nq(b)), qkv_txt, S_TXT, 24, 128, 9216, 9216, 0, 0, false, 1e-6)?;
        gpu.rmsnorm(qkv_txt, hdr.va(tid::dit_dbl_txt_nk(b)), qkv_txt, S_TXT, 24, 128, 9216, 9216, 3072, 3072, false, 1e-6)?;
        gpu.rmsnorm(qkv_img, hdr.va(tid::dit_dbl_img_nq(b)), qkv_img, s_img, 24, 128, 9216, 9216, 0, 0, false, 1e-6)?;
        gpu.rmsnorm(qkv_img, hdr.va(tid::dit_dbl_img_nk(b)), qkv_img, s_img, 24, 128, 9216, 9216, 3072, 3072, false, 1e-6)?;

        // Unified 4D RoPE across [txt, img]
        gpu.rope_4d(d_qkv, d_qkv, cos_va, sin_va, s_tot, 24, 9216, 9216, 0, 3072)?;

        // Joint bidirectional FlashAttention -> writes [S_TOT, 3072] into d_norm (reused as attn_out)
        gpu.flash_attn(
            d_qkv, d_qkv, d_qkv, d_norm,
            s_tot, s_tot, 24, 24,
            9216, 9216, 9216, D_DIM,
            0, 3072, 6144, 0,
            false,
        )?;

        // Output projections + gated residuals
        let d_tmp_txt = d_tmp;
        let d_tmp_img = d_tmp + (S_TXT as u64) * D_BYTES;
        gpu.gemm_maybe_lora(d_norm_txt, hdr.va(tid::dit_dbl_txt_out(b)), d_tmp_txt, S_TXT, D_DIM, D_DIM, lo(5))?;
        gpu.gemm_maybe_lora(d_norm_img, hdr.va(tid::dit_dbl_img_out(b)), d_tmp_img, s_img, D_DIM, D_DIM, lo(1))?;
        gpu.gated_resid(d_h_txt, d_tmp_txt, txt_gate_msa, S_TXT, D_DIM)?;
        gpu.gated_resid(d_h_img, d_tmp_img, img_gate_msa, s_img, D_DIM)?;

        // MLP (txt & img)
        gpu.adaln_mod(d_h_txt, txt_shift_mlp, txt_scale_mlp, d_norm_txt, S_TXT, D_DIM, 1e-6)?;
        gpu.adaln_mod(d_h_img, img_shift_mlp, img_scale_mlp, d_norm_img, s_img, D_DIM, 1e-6)?;

        // Reuse d_qkv for [S, 18432] linear_in, d_cat for [S, 9216] swiglu_out
        gpu.gemm_maybe_lora(d_norm_txt, hdr.va(tid::dit_dbl_txt_ff_in(b)), d_qkv, S_TXT, 2 * FFN_DIM, D_DIM, lo(6))?;
        gpu.swiglu(d_qkv, d_cat, S_TXT, FFN_DIM, 2 * FFN_DIM, 0, FFN_DIM, 0)?;
        gpu.gemm_maybe_lora(d_cat, hdr.va(tid::dit_dbl_txt_ff_out(b)), d_tmp_txt, S_TXT, D_DIM, FFN_DIM, lo(7))?;
        gpu.gated_resid(d_h_txt, d_tmp_txt, txt_gate_mlp, S_TXT, D_DIM)?;

        gpu.gemm_maybe_lora(d_norm_img, hdr.va(tid::dit_dbl_img_ff_in(b)), d_qkv, s_img, 2 * FFN_DIM, D_DIM, lo(2))?;
        gpu.swiglu(d_qkv, d_cat, s_img, FFN_DIM, 2 * FFN_DIM, 0, FFN_DIM, 0)?;
        gpu.gemm_maybe_lora(d_cat, hdr.va(tid::dit_dbl_img_ff_out(b)), d_tmp_img, s_img, D_DIM, FFN_DIM, lo(3))?;
        gpu.gated_resid(d_h_img, d_tmp_img, img_gate_mlp, s_img, D_DIM)?;
        gpu.flush()?;
    }

    // 4. 20 Single-Stream Blocks (`single_transformer_blocks.0..19`) over unified d_h = [txt, img]
    let sgl_shift = mod_sgl + 0 * D_BYTES;
    let sgl_scale = mod_sgl + 1 * D_BYTES;
    let sgl_gate = mod_sgl + 2 * D_BYTES;

    for b in 0..20usize {
        let lo = |tgt: usize| -> Option<(u64, u64)> {
            if use_lora {
                Some((hdr.va(tid::lora_sgl_a(b, tgt)), hdr.va(tid::lora_sgl_b(b, tgt))))
            } else {
                None
            }
        };

        gpu.adaln_mod(d_h, sgl_shift, sgl_scale, d_norm, s_tot, D_DIM, 1e-6)?;
        // to_qkv_mlp_proj: [S_TOT, 3072] -> [S_TOT, 27648] ([Q(3072), K(3072), V(3072), mlp_in(18432)])
        gpu.gemm_maybe_lora(d_norm, hdr.va(tid::dit_sgl_qkv_mlp(b)), d_qkv, s_tot, 27648, D_DIM, lo(0))?;
        // Per-head QK RMSNorm in-place inside [S_TOT, 27648]
        gpu.rmsnorm(d_qkv, hdr.va(tid::dit_sgl_nq(b)), d_qkv, s_tot, 24, 128, 27648, 27648, 0, 0, false, 1e-6)?;
        gpu.rmsnorm(d_qkv, hdr.va(tid::dit_sgl_nk(b)), d_qkv, s_tot, 24, 128, 27648, 27648, 3072, 3072, false, 1e-6)?;
        // 4D RoPE in-place inside [S_TOT, 27648]
        gpu.rope_4d(d_qkv, d_qkv, cos_va, sin_va, s_tot, 24, 27648, 27648, 0, 3072)?;
        // FlashAttention writes directly into d_cat[:, 0..3072] (stride 12288)
        gpu.flash_attn(
            d_qkv, d_qkv, d_qkv, d_cat,
            s_tot, s_tot, 24, 24,
            27648, 27648, 27648, 12288,
            0, 3072, 6144, 0,
            false,
        )?;
        // SwiGLU reads d_qkv[:, 9216..27648] and writes directly into d_cat[:, 3072..12288] (stride 12288)
        gpu.swiglu(d_qkv, d_cat, s_tot, FFN_DIM, 27648, 9216, 12288, 3072)?;
        // to_out: [S_TOT, 12288] -> [S_TOT, 3072] + gated residual
        gpu.gemm_maybe_lora(d_cat, hdr.va(tid::dit_sgl_out(b)), d_tmp, s_tot, D_DIM, 12288, lo(1))?;
        gpu.gated_resid(d_h, d_tmp, sgl_gate, s_tot, D_DIM)?;
        gpu.flush()?;
    }

    // 5. Output head on noise image tokens ONLY (`d_h[S_TXT .. S_TXT + s_noise]`)
    // CRITICAL: AdaLayerNormContinuous (`norm_out`) splits as (scale, shift) — OPPOSITE of Flux2Modulation!
    let out_scale = mod_out + 0 * D_BYTES;
    let out_shift = mod_out + 1 * D_BYTES;
    gpu.adaln_mod(d_h_img, out_shift, out_scale, d_norm_img, s_noise, D_DIM, 1e-6)?;
    gpu.gemm(d_norm_img, hdr.va(tid::DIT_PROJ_OUT), out_pred_va, s_noise, 128, D_DIM, 0, D_DIM, 128, 128, 0, 0)?;
    gpu.flush()?;
    Ok(())
}

/// Run the full FlowMatch Euler CFG denoising loop on the B70:
/// - Initial noise F32 is already in `act::LATENTS_F32` (`[s_noise, 128]`).
/// - Ref latents BF16 are already in `act::REF_LATENTS` (`ref_lens[0..num_refs]`).
/// - `sigmas` has length `steps + 1`, `t_projs` has `steps * 256` BF16 values (`steps * 512` bytes).
#[allow(clippy::too_many_arguments)]
pub fn denoise_loop(
    gpu: &mut GpuExec<'_>,
    hdr: &Flux2Header,
    s_noise: u32,
    ref_lens: &[u32],
    sigmas: &[f32],
    t_projs_bf16: &[u8],
    cfg_scale: f32,
    do_cfg: bool,
    use_lora: bool,
) -> Result<(), CcsError> {
    let steps = sigmas.len().saturating_sub(1);
    let mut s_img = s_noise;
    for &rl in ref_lens {
        s_img += rl;
    }

    let lat_f32_va = act_va(act::LATENTS_F32);
    let lat_bf16_va = act_va(act::LATENTS_BF16);
    let d_lat_in_va = act_va(act::D_LAT_IN);
    let pos_pred_va = act_va(act::POS_PRED);
    let neg_pred_va = act_va(act::NEG_PRED);
    let pos_emb_va = act_va(act::POS_EMBEDS);
    let neg_emb_va = act_va(act::NEG_EMBEDS);
    let t_proj_va = act_va(act::T_PROJ);

    // Cast initial F32 noise -> BF16
    gpu.cast_f32_to_bf16(lat_bf16_va, lat_f32_va, s_noise * 128)?;

    // Stage reference image latents into d_lat_in[s_noise .. s_img] (static across all steps!)
    let mut ref_row = s_noise;
    for (i, &rl) in ref_lens.iter().enumerate() {
        let src_va = act_va(act::REF_LATENTS + (i as u64) * act::REF_SLOT_STRIDE);
        let dst_va = d_lat_in_va + (ref_row as u64) * 128 * 2;
        gpu.copy_strided_bf16(dst_va, src_va, rl, 128, 128, 0, 128, 0)?;
        ref_row += rl;
    }
    gpu.flush()?;

    for step in 0..steps {
        let dt = sigmas[step + 1] - sigmas[step];
        // Upload step's precomputed 256-dim BF16 sinusoidal timestep embedding (512 bytes)
        let tp_off = step * 512;
        gpu.rt.write_vram_bytes(act_vram(act::T_PROJ), &t_projs_bf16[tp_off..tp_off + 512])?;

        // Copy current noise latents BF16 into d_lat_in[0..s_noise]
        gpu.copy_strided_bf16(d_lat_in_va, lat_bf16_va, s_noise, 128, 128, 0, 128, 0)?;
        gpu.flush()?;

        // Conditional pass
        dit_forward(
            gpu,
            hdr,
            pos_emb_va,
            d_lat_in_va,
            t_proj_va,
            s_noise,
            s_img,
            use_lora,
            pos_pred_va,
        )?;

        if do_cfg {
            // Unconditional pass (negative prompt)
            dit_forward(
                gpu,
                hdr,
                neg_emb_va,
                d_lat_in_va,
                t_proj_va,
                s_noise,
                s_img,
                use_lora,
                neg_pred_va,
            )?;
            // Euler CFG update: lat_f32 += dt * (neg + cfg * (pos - neg))
            gpu.euler_cfg(lat_f32_va, pos_pred_va, neg_pred_va, lat_bf16_va, s_noise * 128, dt, cfg_scale)?;
        } else {
            // No CFG: vel = pos (set neg = pos, cfg = 1.0)
            gpu.euler_cfg(lat_f32_va, pos_pred_va, pos_pred_va, lat_bf16_va, s_noise * 128, dt, 1.0)?;
        }
        gpu.flush()?;
    }

    Ok(())
}

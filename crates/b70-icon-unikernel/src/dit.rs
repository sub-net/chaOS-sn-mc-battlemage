//! `Flux2Transformer2DModel` (FLUX.2-klein-base-4B, 5 double + 20 single blocks) with:
//!   1. Native Xe2 `INT8 W8A8` XMX DPAS GEMM (`367 TOPS` peak) with split-activation `sgl_out`
//!      outlier protection (`arxiv:2606.12280`, `arxiv:2606.14598`) and pre-merged `extract_4b` INT8 weights
//!   2. `CFG-Zero*` (`arxiv:2503.18886`) + Limited-Interval CFG (`arxiv:2404.07724`) + `APG` (`arxiv:2410.02416`)
//!   3. `HiCache` scaled-Hermite step forecasting (`arxiv:2508.16984`) + `RA-CFGCache` drift gate (`arxiv:2609.36433`)
//!   4. `ConceptAttention` (`arxiv:2502.04320`) output-space part saliency extraction

use chaos::bmg::ccs::CcsError;
use flux2_proto::{Flux2Header, GPU_VA_MERGED_BASE, MAX_CONCEPT_TOKENS, TXT_SEQ_LEN, tid};

use crate::gpu_ops::{GpuExec, act, act_va, act_vram};

const D_DIM: u32 = 3072;
const D_BYTES: u64 = (D_DIM as u64) * 2;
const FFN_DIM: u32 = 9216;
const S_TXT: u32 = TXT_SEQ_LEN as u32; // 512

/// Quantized INT8 weight matrix (`W_i8[K, N]`) paired with per-column F32 scales (`W_sc[N]`).
#[derive(Clone, Copy, Default)]
pub struct QWeight {
    pub w_i8: u64,
    pub w_sc: u64,
}

/// All quantized DiT weight matrices for one weight set (`base` or pre-merged `extract_4b`).
/// `sgl_out [12288, 3072]` is split into `sgl_out_attn [3072, 3072]` and `sgl_out_mlp [9216, 3072]`
/// so attention and SwiGLU activations receive independent per-token dynamic INT8 scales.
#[derive(Clone, Copy)]
pub struct Int8Set {
    pub dbl: [[QWeight; 8]; 5],
    pub sgl_in: [QWeight; 20],
    pub sgl_out_attn: [QWeight; 20],
    pub sgl_out_mlp: [QWeight; 20],
}

impl Int8Set {
    const fn zeroed() -> Self {
        let z = QWeight { w_i8: 0, w_sc: 0 };
        Self {
            dbl: [[z; 8]; 5],
            sgl_in: [z; 20],
            sgl_out_attn: [z; 20],
            sgl_out_mlp: [z; 20],
        }
    }
}

/// GPU VAs of both `base` (`3,514 MiB`) and pre-merged `extract_4b` (`3,514 MiB`) INT8 W8A8 weight sets
/// resident inside `GPU_VA_MERGED_BASE` (`7,680 MiB` arena, zero extra VRAM over BF16 pre-merge).
#[derive(Clone, Copy)]
pub struct Int8WeightsTable {
    pub base: Int8Set,
    pub extract: Int8Set,
    pub total_bytes: u64,
}

#[inline]
fn align256(v: u64) -> u64 {
    (v + 255) & !255
}

fn alloc_qweight(cursor: &mut u64, k: u32, n: u32) -> QWeight {
    let w_i8 = GPU_VA_MERGED_BASE + *cursor;
    *cursor = align256(*cursor + (k as u64) * (n as u64));
    let w_sc = GPU_VA_MERGED_BASE + *cursor;
    *cursor = align256(*cursor + (n as u64) * 4);
    QWeight { w_i8, w_sc }
}

/// Quantize all 80 base DiT matrices and all 80 pre-merged `extract_4b` (`W_base + A @ B`) matrices
/// into `GPU_VA_MERGED_BASE` once at `ModelFinalize`. Uses `act::D_QKV_MLP` (`768 MiB` scratch) to
/// materialize each merged BF16 matrix one at a time before per-column INT8 quantization.
pub fn prepare_int8_weights(
    gpu: &mut GpuExec<'_>,
    hdr: &Flux2Header,
) -> Result<Int8WeightsTable, CcsError> {
    let mut tbl = Int8WeightsTable {
        base: Int8Set::zeroed(),
        extract: Int8Set::zeroed(),
        total_bytes: 0,
    };
    let mut cursor: u64 = 0;
    let scratch_bf16 = act_va(act::D_QKV_MLP);

    for b in 0..5usize {
        let specs: [(usize, u32, u32); 8] = [
            (tid::dit_dbl_img_qkv(b), D_DIM, 9216),
            (tid::dit_dbl_img_out(b), D_DIM, D_DIM),
            (tid::dit_dbl_img_ff_in(b), D_DIM, 2 * FFN_DIM),
            (tid::dit_dbl_img_ff_out(b), FFN_DIM, D_DIM),
            (tid::dit_dbl_txt_qkv(b), D_DIM, 9216),
            (tid::dit_dbl_txt_out(b), D_DIM, D_DIM),
            (tid::dit_dbl_txt_ff_in(b), D_DIM, 2 * FFN_DIM),
            (tid::dit_dbl_txt_ff_out(b), FFN_DIM, D_DIM),
        ];
        for (tgt, &(base_slot, k, n)) in specs.iter().enumerate() {
            let base_va = hdr.va(base_slot);
            let qb = alloc_qweight(&mut cursor, k, n);
            gpu.quant_weight_i8(base_va, qb.w_i8, qb.w_sc, k, n)?;
            tbl.base.dbl[b][tgt] = qb;

            let la_va = hdr.va(tid::lora_dbl_a(b, tgt));
            let lb_va = hdr.va(tid::lora_dbl_b(b, tgt));
            gpu.copy_strided_bf16(scratch_bf16, base_va, k, n, n, 0, n, 0)?;
            gpu.gemm(la_va, lb_va, scratch_bf16, k, n, 32, 2, 32, n, n, 0, 0)?;
            let qe = alloc_qweight(&mut cursor, k, n);
            gpu.quant_weight_i8(scratch_bf16, qe.w_i8, qe.w_sc, k, n)?;
            gpu.flush()?;
            tbl.extract.dbl[b][tgt] = qe;
        }
    }

    for b in 0..20usize {
        // 1. sgl_in [3072, 27648]
        {
            let base_va = hdr.va(tid::dit_sgl_qkv_mlp(b));
            let k = D_DIM;
            let n = 27648u32;
            let qb = alloc_qweight(&mut cursor, k, n);
            gpu.quant_weight_i8(base_va, qb.w_i8, qb.w_sc, k, n)?;
            tbl.base.sgl_in[b] = qb;

            let la_va = hdr.va(tid::lora_sgl_a(b, 0));
            let lb_va = hdr.va(tid::lora_sgl_b(b, 0));
            gpu.copy_strided_bf16(scratch_bf16, base_va, k, n, n, 0, n, 0)?;
            gpu.gemm(la_va, lb_va, scratch_bf16, k, n, 32, 2, 32, n, n, 0, 0)?;
            let qe = alloc_qweight(&mut cursor, k, n);
            gpu.quant_weight_i8(scratch_bf16, qe.w_i8, qe.w_sc, k, n)?;
            gpu.flush()?;
            tbl.extract.sgl_in[b] = qe;
        }

        // 2. sgl_out [12288, 3072] split into attn [0..3072, 3072] + mlp [3072..12288, 3072]
        {
            let base_va = hdr.va(tid::dit_sgl_out(b));
            let mlp_off_bytes = (D_DIM as u64) * (D_DIM as u64) * 2;
            let qb_attn = alloc_qweight(&mut cursor, D_DIM, D_DIM);
            let qb_mlp = alloc_qweight(&mut cursor, FFN_DIM, D_DIM);
            gpu.quant_weight_i8(base_va, qb_attn.w_i8, qb_attn.w_sc, D_DIM, D_DIM)?;
            gpu.quant_weight_i8(base_va + mlp_off_bytes, qb_mlp.w_i8, qb_mlp.w_sc, FFN_DIM, D_DIM)?;
            tbl.base.sgl_out_attn[b] = qb_attn;
            tbl.base.sgl_out_mlp[b] = qb_mlp;

            let la_va = hdr.va(tid::lora_sgl_a(b, 1));
            let lb_va = hdr.va(tid::lora_sgl_b(b, 1));
            gpu.copy_strided_bf16(scratch_bf16, base_va, 12288, D_DIM, D_DIM, 0, D_DIM, 0)?;
            gpu.gemm(la_va, lb_va, scratch_bf16, 12288, D_DIM, 32, 2, 32, D_DIM, D_DIM, 0, 0)?;
            let qe_attn = alloc_qweight(&mut cursor, D_DIM, D_DIM);
            let qe_mlp = alloc_qweight(&mut cursor, FFN_DIM, D_DIM);
            gpu.quant_weight_i8(scratch_bf16, qe_attn.w_i8, qe_attn.w_sc, D_DIM, D_DIM)?;
            gpu.quant_weight_i8(scratch_bf16 + mlp_off_bytes, qe_mlp.w_i8, qe_mlp.w_sc, FFN_DIM, D_DIM)?;
            gpu.flush()?;
            tbl.extract.sgl_out_attn[b] = qe_attn;
            tbl.extract.sgl_out_mlp[b] = qe_mlp;
        }
    }

    tbl.total_bytes = cursor;
    Ok(tbl)
}

#[derive(Clone, Copy)]
pub struct DenoiseConfig {
    pub cfg_scale: f32,
    pub do_cfg: bool,
    pub use_lora: bool,
    pub use_int8: bool,
    pub cfg_zero_star: bool,
    pub use_apg: bool,
    pub apg_eta: f32,
    pub limited_cfg: bool,
    pub use_hicache: bool,
    pub cache_interval: u32,
    pub concept_len: u32,
}

#[derive(Clone, Copy)]
struct ConceptRun {
    c_len: u32,
    clear_on_first: bool,
    weight: f32,
    /// Stop after this many single-stream blocks (`20` for full pass, `12` for standalone probe).
    single_blocks: usize,
    skip_out_head: bool,
}

#[inline]
fn select_i8_set<'a>(
    i8_tbl: Option<&'a Int8WeightsTable>,
    use_int8: bool,
    use_lora: bool,
) -> Option<&'a Int8Set> {
    if !use_int8 {
        return None;
    }
    i8_tbl.map(|t| if use_lora { &t.extract } else { &t.base })
}

/// Contiguous linear layer dispatch: native 256x256 INT8 W8A8 XMX DPAS when enabled & aligned,
/// else exact BF16 (with runtime LoRA fallback when `use_lora && !use_int8`).
#[allow(clippy::too_many_arguments)]
fn linear_proj(
    gpu: &mut GpuExec<'_>,
    a_bf16: u64,
    w_bf16: u64,
    w_i8: Option<QWeight>,
    c_bf16: u64,
    m: u32,
    n: u32,
    k: u32,
    lora_ab: Option<(u64, u64)>,
) -> Result<(), CcsError> {
    if let Some(qw) = w_i8 {
        if m >= 256 && (m & 255) == 0 && n >= 256 && (n & 255) == 0 && k >= 64 && (k & 63) == 0 {
            let act_i8 = act_va(act::D_ACT_I8);
            let act_sc = act_va(act::D_ACT_SC);
            gpu.quant_act_i8(a_bf16, act_i8, act_sc, m, k, k, 0)?;
            return gpu.gemm_w8a8_256(act_i8, qw.w_i8, c_bf16, act_sc, qw.w_sc, m, n, k);
        }
    }
    gpu.gemm_maybe_lora(a_bf16, w_bf16, c_bf16, m, n, k, lora_ab)
}

/// Single-stream `sgl_out` projection (`[rows, 12288] -> [rows, 3072]`):
/// in INT8 mode, splits `d_cat = [attn(0..3072), mlp(3072..12288)]` into two separately-scaled
/// W8A8 GEMMs (`d_tmp` + `d_norm`) to prevent SwiGLU outliers from crushing attention precision.
#[allow(clippy::too_many_arguments)]
fn sgl_out_proj(
    gpu: &mut GpuExec<'_>,
    d_cat: u64,
    w_bf16: u64,
    qw_pair: Option<(QWeight, QWeight)>,
    d_tmp: u64,
    d_norm_scratch: u64,
    rows: u32,
    lora_ab: Option<(u64, u64)>,
) -> Result<(), CcsError> {
    if let Some((qw_attn, qw_mlp)) = qw_pair {
        if rows >= 256 && (rows & 255) == 0 {
            let act_i8 = act_va(act::D_ACT_I8);
            let act_sc = act_va(act::D_ACT_SC);
            gpu.quant_act_i8(d_cat, act_i8, act_sc, rows, D_DIM, 12288, 0)?;
            gpu.gemm_w8a8_256(act_i8, qw_attn.w_i8, d_tmp, act_sc, qw_attn.w_sc, rows, D_DIM, D_DIM)?;
            gpu.quant_act_i8(d_cat, act_i8, act_sc, rows, FFN_DIM, 12288, D_DIM)?;
            gpu.gemm_w8a8_256(act_i8, qw_mlp.w_i8, d_norm_scratch, act_sc, qw_mlp.w_sc, rows, D_DIM, FFN_DIM)?;
            return gpu.resid_add(d_tmp, d_norm_scratch, rows * D_DIM);
        }
    }
    gpu.gemm_maybe_lora(d_cat, w_bf16, d_tmp, rows, D_DIM, 12288, lora_ab)
}

/// Run one forward pass of `Flux2Transformer2DModel`, optionally with parallel one-way
/// `ConceptAttention` (`arxiv:2502.04320`) that does not alter image/prompt tokens.
#[allow(clippy::too_many_arguments)]
fn dit_forward(
    gpu: &mut GpuExec<'_>,
    hdr: &Flux2Header,
    i8_tbl: Option<&Int8WeightsTable>,
    txt_embeds_va: u64,
    lat_in_va: u64,
    t_proj_va: u64,
    s_noise: u32,
    s_img: u32,
    use_lora: bool,
    use_int8: bool,
    out_pred_va: u64,
    concept: Option<ConceptRun>,
) -> Result<(), CcsError> {
    let s_tot = S_TXT + s_img;
    let i8_set = select_i8_set(i8_tbl, use_int8, use_lora);
    let fallback_lora = use_lora;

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

    let c_h = act_va(act::C_H);
    let c_norm = act_va(act::C_NORM);
    let c_tmp = act_va(act::C_TMP);
    let c_mlp = act_va(act::C_MLP);
    let c_cat = act_va(act::C_CAT);
    let c_qkv = act_va(act::C_QKV);
    let scores_va = act_va(act::CONCEPT_SCORES);

    gpu.gemm(txt_embeds_va, hdr.va(tid::DIT_CTX_EMBED), d_h_txt, S_TXT, D_DIM, 7680, 0, 7680, D_DIM, D_DIM, 0, 0)?;
    gpu.gemm(lat_in_va, hdr.va(tid::DIT_X_EMBED), d_h_img, s_img, D_DIM, 128, 0, 128, D_DIM, D_DIM, 0, 0)?;
    if let Some(c) = concept {
        gpu.gemm(
            act_va(act::CONCEPT_EMBEDS),
            hdr.va(tid::DIT_CTX_EMBED),
            c_h,
            c.c_len,
            D_DIM,
            7680,
            0,
            7680,
            D_DIM,
            D_DIM,
            0,
            0,
        )?;
    }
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

    let mut concept_first_write = concept.map(|c| c.clear_on_first).unwrap_or(false);

    // 3. 5 Double-Stream Blocks (`transformer_blocks.0..4`)
    for b in 0..5usize {
        let lo = |tgt: usize| -> Option<(u64, u64)> {
            if fallback_lora {
                Some((hdr.va(tid::lora_dbl_a(b, tgt)), hdr.va(tid::lora_dbl_b(b, tgt))))
            } else {
                None
            }
        };

        let w_img_qkv = hdr.va(tid::dit_dbl_img_qkv(b));
        let w_img_out = hdr.va(tid::dit_dbl_img_out(b));
        let w_img_fi = hdr.va(tid::dit_dbl_img_ff_in(b));
        let w_img_fo = hdr.va(tid::dit_dbl_img_ff_out(b));
        let w_txt_qkv = hdr.va(tid::dit_dbl_txt_qkv(b));
        let w_txt_out = hdr.va(tid::dit_dbl_txt_out(b));
        let w_txt_fi = hdr.va(tid::dit_dbl_txt_ff_in(b));
        let w_txt_fo = hdr.va(tid::dit_dbl_txt_ff_out(b));
        let qi = |tgt: usize| i8_set.map(|s| s.dbl[b][tgt]);

        gpu.adaln_mod(d_h_txt, txt_shift_msa, txt_scale_msa, d_norm_txt, S_TXT, D_DIM, 1e-6)?;
        gpu.adaln_mod(d_h_img, img_shift_msa, img_scale_msa, d_norm_img, s_img, D_DIM, 1e-6)?;

        let qkv_txt = d_qkv;
        let qkv_img = d_qkv + (S_TXT as u64) * 9216 * 2;
        linear_proj(gpu, d_norm_txt, w_txt_qkv, qi(4), qkv_txt, S_TXT, 9216, D_DIM, lo(4))?;
        linear_proj(gpu, d_norm_img, w_img_qkv, qi(0), qkv_img, s_img, 9216, D_DIM, lo(0))?;

        gpu.rmsnorm(qkv_txt, hdr.va(tid::dit_dbl_txt_nq(b)), qkv_txt, S_TXT, 24, 128, 9216, 9216, 0, 0, false, 1e-6)?;
        gpu.rmsnorm(qkv_txt, hdr.va(tid::dit_dbl_txt_nk(b)), qkv_txt, S_TXT, 24, 128, 9216, 9216, 3072, 3072, false, 1e-6)?;
        gpu.rmsnorm(qkv_img, hdr.va(tid::dit_dbl_img_nq(b)), qkv_img, s_img, 24, 128, 9216, 9216, 0, 0, false, 1e-6)?;
        gpu.rmsnorm(qkv_img, hdr.va(tid::dit_dbl_img_nk(b)), qkv_img, s_img, 24, 128, 9216, 9216, 3072, 3072, false, 1e-6)?;

        gpu.rope_4d(d_qkv, d_qkv, cos_va, sin_va, s_tot, 24, 9216, 9216, 0, 3072)?;

        gpu.flash_attn(
            d_qkv, d_qkv, d_qkv, d_norm,
            s_tot, s_tot, 24, 24,
            9216, 9216, 9216, D_DIM,
            0, 3072, 6144, 0,
            false,
        )?;

        // Parallel one-way ConceptAttention while d_qkv holds QK-normed/RoPE'd img_qkv & d_norm_img holds o_x
        if let Some(c) = concept {
            gpu.adaln_mod(c_h, txt_shift_msa, txt_scale_msa, c_norm, c.c_len, D_DIM, 1e-6)?;
            gpu.gemm(c_norm, w_txt_qkv, c_qkv, c.c_len, 9216, D_DIM, 0, D_DIM, 9216, 9216, 0, 0)?;
            gpu.rmsnorm(c_qkv, hdr.va(tid::dit_dbl_txt_nq(b)), c_qkv, c.c_len, 24, 128, 9216, 9216, 0, 0, false, 1e-6)?;
            gpu.rmsnorm(c_qkv, hdr.va(tid::dit_dbl_txt_nk(b)), c_qkv, c.c_len, 24, 128, 9216, 9216, 3072, 3072, false, 1e-6)?;
            gpu.rope_4d(c_qkv, c_qkv, cos_va, sin_va, c.c_len, 24, 9216, 9216, 0, 3072)?;
            // Append noise image K/V right after concept K/V for one-way cross-attention
            let c_qkv_img = c_qkv + (c.c_len as u64) * 9216 * 2;
            gpu.copy_strided_bf16(c_qkv_img, qkv_img, s_noise, 9216, 9216, 0, 9216, 0)?;
            gpu.flash_attn(
                c_qkv, c_qkv, c_qkv, c_norm,
                c.c_len, c.c_len + s_noise, 24, 24,
                9216, 9216, 9216, D_DIM,
                0, 3072, 6144, 0,
                false,
            )?;
            // Accumulate output-space saliency on double blocks 1..4 (skip noisy block 0)
            if b >= 1 {
                gpu.concept_saliency(
                    scores_va,
                    d_norm_img,
                    c_norm,
                    s_noise,
                    c.c_len,
                    D_DIM,
                    D_DIM,
                    D_DIM,
                    concept_first_write,
                    c.weight,
                )?;
                concept_first_write = false;
            }
            gpu.gemm(c_norm, w_txt_out, c_tmp, c.c_len, D_DIM, D_DIM, 0, D_DIM, D_DIM, D_DIM, 0, 0)?;
            gpu.gated_resid(c_h, c_tmp, txt_gate_msa, c.c_len, D_DIM)?;
            gpu.adaln_mod(c_h, txt_shift_mlp, txt_scale_mlp, c_norm, c.c_len, D_DIM, 1e-6)?;
            gpu.gemm(c_norm, w_txt_fi, c_mlp, c.c_len, 2 * FFN_DIM, D_DIM, 0, D_DIM, 2 * FFN_DIM, 2 * FFN_DIM, 0, 0)?;
            gpu.swiglu(c_mlp, c_cat, c.c_len, FFN_DIM, 2 * FFN_DIM, 0, FFN_DIM, 0)?;
            gpu.gemm(c_cat, w_txt_fo, c_tmp, c.c_len, D_DIM, FFN_DIM, 0, FFN_DIM, D_DIM, D_DIM, 0, 0)?;
            gpu.gated_resid(c_h, c_tmp, txt_gate_mlp, c.c_len, D_DIM)?;
            gpu.flush()?;
        }

        let d_tmp_txt = d_tmp;
        let d_tmp_img = d_tmp + (S_TXT as u64) * D_BYTES;
        linear_proj(gpu, d_norm_txt, w_txt_out, qi(5), d_tmp_txt, S_TXT, D_DIM, D_DIM, lo(5))?;
        linear_proj(gpu, d_norm_img, w_img_out, qi(1), d_tmp_img, s_img, D_DIM, D_DIM, lo(1))?;
        gpu.gated_resid(d_h_txt, d_tmp_txt, txt_gate_msa, S_TXT, D_DIM)?;
        gpu.gated_resid(d_h_img, d_tmp_img, img_gate_msa, s_img, D_DIM)?;

        gpu.adaln_mod(d_h_txt, txt_shift_mlp, txt_scale_mlp, d_norm_txt, S_TXT, D_DIM, 1e-6)?;
        gpu.adaln_mod(d_h_img, img_shift_mlp, img_scale_mlp, d_norm_img, s_img, D_DIM, 1e-6)?;

        linear_proj(gpu, d_norm_txt, w_txt_fi, qi(6), d_qkv, S_TXT, 2 * FFN_DIM, D_DIM, lo(6))?;
        gpu.swiglu(d_qkv, d_cat, S_TXT, FFN_DIM, 2 * FFN_DIM, 0, FFN_DIM, 0)?;
        linear_proj(gpu, d_cat, w_txt_fo, qi(7), d_tmp_txt, S_TXT, D_DIM, FFN_DIM, lo(7))?;
        gpu.gated_resid(d_h_txt, d_tmp_txt, txt_gate_mlp, S_TXT, D_DIM)?;

        linear_proj(gpu, d_norm_img, w_img_fi, qi(2), d_qkv, s_img, 2 * FFN_DIM, D_DIM, lo(2))?;
        gpu.swiglu(d_qkv, d_cat, s_img, FFN_DIM, 2 * FFN_DIM, 0, FFN_DIM, 0)?;
        linear_proj(gpu, d_cat, w_img_fo, qi(3), d_tmp_img, s_img, D_DIM, FFN_DIM, lo(3))?;
        gpu.gated_resid(d_h_img, d_tmp_img, img_gate_mlp, s_img, D_DIM)?;
    }

    // 4. Single-Stream Blocks (`single_transformer_blocks.0..single_blocks`)
    let sgl_shift = mod_sgl + 0 * D_BYTES;
    let sgl_scale = mod_sgl + 1 * D_BYTES;
    let sgl_gate = mod_sgl + 2 * D_BYTES;
    let n_single = concept.map(|c| c.single_blocks).unwrap_or(20).min(20);

    for b in 0..n_single {
        let lo = |tgt: usize| -> Option<(u64, u64)> {
            if fallback_lora {
                Some((hdr.va(tid::lora_sgl_a(b, tgt)), hdr.va(tid::lora_sgl_b(b, tgt))))
            } else {
                None
            }
        };

        let w_sgl_in = hdr.va(tid::dit_sgl_qkv_mlp(b));
        let w_sgl_out = hdr.va(tid::dit_sgl_out(b));
        let qi_in = i8_set.map(|s| s.sgl_in[b]);
        let qi_out = i8_set.map(|s| (s.sgl_out_attn[b], s.sgl_out_mlp[b]));

        gpu.adaln_mod(d_h, sgl_shift, sgl_scale, d_norm, s_tot, D_DIM, 1e-6)?;
        linear_proj(gpu, d_norm, w_sgl_in, qi_in, d_qkv, s_tot, 27648, D_DIM, lo(0))?;
        gpu.rmsnorm(d_qkv, hdr.va(tid::dit_sgl_nq(b)), d_qkv, s_tot, 24, 128, 27648, 27648, 0, 0, false, 1e-6)?;
        gpu.rmsnorm(d_qkv, hdr.va(tid::dit_sgl_nk(b)), d_qkv, s_tot, 24, 128, 27648, 27648, 3072, 3072, false, 1e-6)?;
        gpu.rope_4d(d_qkv, d_qkv, cos_va, sin_va, s_tot, 24, 27648, 27648, 0, 3072)?;
        gpu.flash_attn(
            d_qkv, d_qkv, d_qkv, d_cat,
            s_tot, s_tot, 24, 24,
            27648, 27648, 27648, 12288,
            0, 3072, 6144, 0,
            false,
        )?;

        // Parallel ConceptAttention in early/mid single-stream blocks (`b < 12`)
        if let Some(c) = concept {
            if b < 12 {
                gpu.adaln_mod(c_h, sgl_shift, sgl_scale, c_norm, c.c_len, D_DIM, 1e-6)?;
                gpu.gemm(c_norm, w_sgl_in, c_mlp, c.c_len, 27648, D_DIM, 0, D_DIM, 27648, 27648, 0, 0)?;
                gpu.rmsnorm(c_mlp, hdr.va(tid::dit_sgl_nq(b)), c_mlp, c.c_len, 24, 128, 27648, 27648, 0, 0, false, 1e-6)?;
                gpu.rmsnorm(c_mlp, hdr.va(tid::dit_sgl_nk(b)), c_mlp, c.c_len, 24, 128, 27648, 27648, 3072, 3072, false, 1e-6)?;
                gpu.rope_4d(c_mlp, c_mlp, cos_va, sin_va, c.c_len, 24, 27648, 27648, 0, 3072)?;

                // Pack [c_qkv, img_qkv] with stride 9216 for one-way cross-attention
                gpu.copy_strided_bf16(c_qkv, c_mlp, c.c_len, 9216, 27648, 0, 9216, 0)?;
                let img_src = d_qkv + (S_TXT as u64) * 27648 * 2;
                let img_dst = c_qkv + (c.c_len as u64) * 9216 * 2;
                gpu.copy_strided_bf16(img_dst, img_src, s_noise, 9216, 27648, 0, 9216, 0)?;

                gpu.flash_attn(
                    c_qkv, c_qkv, c_qkv, c_cat,
                    c.c_len, c.c_len + s_noise, 24, 24,
                    9216, 9216, 9216, 12288,
                    0, 3072, 6144, 0,
                    false,
                )?;
                let ox_img = d_cat + (S_TXT as u64) * 12288 * 2;
                gpu.concept_saliency(
                    scores_va,
                    ox_img,
                    c_cat,
                    s_noise,
                    c.c_len,
                    D_DIM,
                    12288,
                    12288,
                    concept_first_write,
                    c.weight,
                )?;
                concept_first_write = false;

                if b + 1 < 12 {
                    gpu.swiglu(c_mlp, c_cat, c.c_len, FFN_DIM, 27648, 9216, 12288, 3072)?;
                    gpu.gemm(c_cat, w_sgl_out, c_tmp, c.c_len, D_DIM, 12288, 0, 12288, D_DIM, D_DIM, 0, 0)?;
                    gpu.gated_resid(c_h, c_tmp, sgl_gate, c.c_len, D_DIM)?;
                }
                gpu.flush()?;
            }
        }

        if concept.map(|c| c.skip_out_head).unwrap_or(false) && b + 1 == n_single {
            gpu.flush()?;
            return Ok(());
        }

        gpu.swiglu(d_qkv, d_cat, s_tot, FFN_DIM, 27648, 9216, 12288, 3072)?;
        sgl_out_proj(gpu, d_cat, w_sgl_out, qi_out, d_tmp, d_norm, s_tot, lo(1))?;
        gpu.gated_resid(d_h, d_tmp, sgl_gate, s_tot, D_DIM)?;
    }

    if concept.map(|c| c.skip_out_head).unwrap_or(false) {
        gpu.flush()?;
        return Ok(());
    }

    // 5. Output head on noise image tokens ONLY (`d_h[S_TXT .. S_TXT + s_noise]`)
    let out_scale = mod_out + 0 * D_BYTES;
    let out_shift = mod_out + 1 * D_BYTES;
    gpu.adaln_mod(d_h_img, out_shift, out_scale, d_norm_img, s_noise, D_DIM, 1e-6)?;
    gpu.gemm(d_norm_img, hdr.va(tid::DIT_PROJ_OUT), out_pred_va, s_noise, 128, D_DIM, 0, D_DIM, 128, 128, 0, 0)?;
    gpu.flush()?;
    Ok(())
}

/// Batched `B = 2` CFG forward pass: runs BOTH conditional (`pos_emb_va`) and unconditional
/// (`neg_emb_va`) branches in a single pass across all 25 DiT blocks, doubling GEMM `M`
/// (`2560 -> 5120`, `3584 -> 7168`) so every weight matrix is read from GDDR6 once per step.
/// Requires `2 * (S_TXT + s_img) <= 12_800` (always true at `512x512` up to `refs = 3`).
#[allow(clippy::too_many_arguments)]
fn dit_forward_batched(
    gpu: &mut GpuExec<'_>,
    hdr: &Flux2Header,
    i8_tbl: Option<&Int8WeightsTable>,
    pos_emb_va: u64,
    neg_emb_va: u64,
    lat_in_va: u64,
    t_proj_va: u64,
    s_noise: u32,
    s_img: u32,
    use_lora: bool,
    use_int8: bool,
    pos_pred_va: u64,
    neg_pred_va: u64,
) -> Result<(), CcsError> {
    let s_tot = S_TXT + s_img;
    let b2_txt = 2 * S_TXT; // 1024
    let b2_img = 2 * s_img;
    let b2_tot = 2 * s_tot;
    let i8_set = select_i8_set(i8_tbl, use_int8, use_lora);
    let fallback_lora = use_lora;

    // 1. Timestep MLP & shared modulations (M = 1, identical for both pos & neg)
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

    // 2. Input embedders into double-stream layout:
    //    d_h_txt = [pos_txt(512), neg_txt(512)]            (b2_txt x 3072)
    //    d_h_img = [pos_img(s_img), neg_img(s_img)]        (b2_img x 3072)
    let d_h = act_va(act::D_H);
    let d_h_txt = d_h;
    let d_h_img = d_h + (b2_txt as u64) * D_BYTES;
    let d_norm = act_va(act::D_H_NORM);
    let d_norm_txt = d_norm;
    let d_norm_img = d_norm + (b2_txt as u64) * D_BYTES;
    let d_qkv = act_va(act::D_QKV_MLP);
    let d_cat = act_va(act::D_CAT);
    let d_tmp = act_va(act::D_TMP);
    let d_tmp_txt = d_tmp;
    let d_tmp_img = d_tmp + (b2_txt as u64) * D_BYTES;
    let cos_va = act_va(act::ROPE_COS);
    let sin_va = act_va(act::ROPE_SIN);

    let d_h_txt_b1 = d_h_txt + (S_TXT as u64) * D_BYTES;
    let d_h_img_b1 = d_h_img + (s_img as u64) * D_BYTES;

    gpu.gemm(pos_emb_va, hdr.va(tid::DIT_CTX_EMBED), d_h_txt, S_TXT, D_DIM, 7680, 0, 7680, D_DIM, D_DIM, 0, 0)?;
    gpu.gemm(neg_emb_va, hdr.va(tid::DIT_CTX_EMBED), d_h_txt_b1, S_TXT, D_DIM, 7680, 0, 7680, D_DIM, D_DIM, 0, 0)?;
    gpu.gemm(lat_in_va, hdr.va(tid::DIT_X_EMBED), d_h_img, s_img, D_DIM, 128, 0, 128, D_DIM, D_DIM, 0, 0)?;
    gpu.copy_strided_bf16(d_h_img_b1, d_h_img, s_img, D_DIM, D_DIM, 0, D_DIM, 0)?;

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

    // 3. 5 Double-Stream Blocks (ALL 8 GEMMs run batched at 2x M!)
    let qkv_row_bytes: u64 = 9216 * 2;
    let cat_qkv_txt = d_cat;
    let cat_qkv_img = d_cat + (b2_txt as u64) * qkv_row_bytes;
    let b0_qkv = d_qkv;
    let b1_qkv = d_qkv + (s_tot as u64) * qkv_row_bytes;
    let b0_attn = d_cat;
    let b1_attn = d_cat + (s_tot as u64) * D_BYTES;

    for b in 0..5usize {
        let lo = |tgt: usize| -> Option<(u64, u64)> {
            if fallback_lora {
                Some((hdr.va(tid::lora_dbl_a(b, tgt)), hdr.va(tid::lora_dbl_b(b, tgt))))
            } else {
                None
            }
        };

        let w_img_qkv = hdr.va(tid::dit_dbl_img_qkv(b));
        let w_img_out = hdr.va(tid::dit_dbl_img_out(b));
        let w_img_fi = hdr.va(tid::dit_dbl_img_ff_in(b));
        let w_img_fo = hdr.va(tid::dit_dbl_img_ff_out(b));
        let w_txt_qkv = hdr.va(tid::dit_dbl_txt_qkv(b));
        let w_txt_out = hdr.va(tid::dit_dbl_txt_out(b));
        let w_txt_fi = hdr.va(tid::dit_dbl_txt_ff_in(b));
        let w_txt_fo = hdr.va(tid::dit_dbl_txt_ff_out(b));
        let qi = |tgt: usize| i8_set.map(|s| s.dbl[b][tgt]);

        gpu.adaln_mod(d_h_txt, txt_shift_msa, txt_scale_msa, d_norm_txt, b2_txt, D_DIM, 1e-6)?;
        gpu.adaln_mod(d_h_img, img_shift_msa, img_scale_msa, d_norm_img, b2_img, D_DIM, 1e-6)?;

        linear_proj(gpu, d_norm_txt, w_txt_qkv, qi(4), cat_qkv_txt, b2_txt, 9216, D_DIM, lo(4))?;
        linear_proj(gpu, d_norm_img, w_img_qkv, qi(0), cat_qkv_img, b2_img, 9216, D_DIM, lo(0))?;

        gpu.rmsnorm(cat_qkv_txt, hdr.va(tid::dit_dbl_txt_nq(b)), cat_qkv_txt, b2_txt, 24, 128, 9216, 9216, 0, 0, false, 1e-6)?;
        gpu.rmsnorm(cat_qkv_txt, hdr.va(tid::dit_dbl_txt_nk(b)), cat_qkv_txt, b2_txt, 24, 128, 9216, 9216, 3072, 3072, false, 1e-6)?;
        gpu.rmsnorm(cat_qkv_img, hdr.va(tid::dit_dbl_img_nq(b)), cat_qkv_img, b2_img, 24, 128, 9216, 9216, 0, 0, false, 1e-6)?;
        gpu.rmsnorm(cat_qkv_img, hdr.va(tid::dit_dbl_img_nk(b)), cat_qkv_img, b2_img, 24, 128, 9216, 9216, 3072, 3072, false, 1e-6)?;

        // Interleave into per-batch contiguous [b0_txt, b0_img] and [b1_txt, b1_img]
        gpu.copy_strided_bf16(b0_qkv, cat_qkv_txt, S_TXT, 9216, 9216, 0, 9216, 0)?;
        gpu.copy_strided_bf16(b0_qkv + (S_TXT as u64) * qkv_row_bytes, cat_qkv_img, s_img, 9216, 9216, 0, 9216, 0)?;
        gpu.copy_strided_bf16(b1_qkv, cat_qkv_txt + (S_TXT as u64) * qkv_row_bytes, S_TXT, 9216, 9216, 0, 9216, 0)?;
        gpu.copy_strided_bf16(b1_qkv + (S_TXT as u64) * qkv_row_bytes, cat_qkv_img + (s_img as u64) * qkv_row_bytes, s_img, 9216, 9216, 0, 9216, 0)?;

        gpu.rope_4d(b0_qkv, b0_qkv, cos_va, sin_va, s_tot, 24, 9216, 9216, 0, 3072)?;
        gpu.rope_4d(b1_qkv, b1_qkv, cos_va, sin_va, s_tot, 24, 9216, 9216, 0, 3072)?;

        gpu.flash_attn(b0_qkv, b0_qkv, b0_qkv, b0_attn, s_tot, s_tot, 24, 24, 9216, 9216, 9216, D_DIM, 0, 3072, 6144, 0, false)?;
        gpu.flash_attn(b1_qkv, b1_qkv, b1_qkv, b1_attn, s_tot, s_tot, 24, 24, 9216, 9216, 9216, D_DIM, 0, 3072, 6144, 0, false)?;

        // De-interleave attention outputs back into batched [pos_txt, neg_txt] and [pos_img, neg_img]
        gpu.copy_strided_bf16(d_norm_txt, b0_attn, S_TXT, D_DIM, D_DIM, 0, D_DIM, 0)?;
        gpu.copy_strided_bf16(d_norm_txt + (S_TXT as u64) * D_BYTES, b1_attn, S_TXT, D_DIM, D_DIM, 0, D_DIM, 0)?;
        gpu.copy_strided_bf16(d_norm_img, b0_attn + (S_TXT as u64) * D_BYTES, s_img, D_DIM, D_DIM, 0, D_DIM, 0)?;
        gpu.copy_strided_bf16(d_norm_img + (s_img as u64) * D_BYTES, b1_attn + (S_TXT as u64) * D_BYTES, s_img, D_DIM, D_DIM, 0, D_DIM, 0)?;

        linear_proj(gpu, d_norm_txt, w_txt_out, qi(5), d_tmp_txt, b2_txt, D_DIM, D_DIM, lo(5))?;
        linear_proj(gpu, d_norm_img, w_img_out, qi(1), d_tmp_img, b2_img, D_DIM, D_DIM, lo(1))?;
        gpu.gated_resid(d_h_txt, d_tmp_txt, txt_gate_msa, b2_txt, D_DIM)?;
        gpu.gated_resid(d_h_img, d_tmp_img, img_gate_msa, b2_img, D_DIM)?;

        gpu.adaln_mod(d_h_txt, txt_shift_mlp, txt_scale_mlp, d_norm_txt, b2_txt, D_DIM, 1e-6)?;
        gpu.adaln_mod(d_h_img, img_shift_mlp, img_scale_mlp, d_norm_img, b2_img, D_DIM, 1e-6)?;

        linear_proj(gpu, d_norm_txt, w_txt_fi, qi(6), d_qkv, b2_txt, 2 * FFN_DIM, D_DIM, lo(6))?;
        gpu.swiglu(d_qkv, d_cat, b2_txt, FFN_DIM, 2 * FFN_DIM, 0, FFN_DIM, 0)?;
        linear_proj(gpu, d_cat, w_txt_fo, qi(7), d_tmp_txt, b2_txt, D_DIM, FFN_DIM, lo(7))?;
        gpu.gated_resid(d_h_txt, d_tmp_txt, txt_gate_mlp, b2_txt, D_DIM)?;

        linear_proj(gpu, d_norm_img, w_img_fi, qi(2), d_qkv, b2_img, 2 * FFN_DIM, D_DIM, lo(2))?;
        gpu.swiglu(d_qkv, d_cat, b2_img, FFN_DIM, 2 * FFN_DIM, 0, FFN_DIM, 0)?;
        linear_proj(gpu, d_cat, w_img_fo, qi(3), d_tmp_img, b2_img, D_DIM, FFN_DIM, lo(3))?;
        gpu.gated_resid(d_h_img, d_tmp_img, img_gate_mlp, b2_img, D_DIM)?;
    }

    // Repack double-stream layout -> single-stream contiguous batch layout:
    //   d_h = [b0_txt(512), b0_img(s_img), b1_txt(512), b1_img(s_img)]  (b2_tot x 3072)
    let b0_h_off: u64 = 0;
    let b1_h_off: u64 = (s_tot as u64) * D_BYTES;
    gpu.copy_strided_bf16(d_tmp + b0_h_off, d_h_txt, S_TXT, D_DIM, D_DIM, 0, D_DIM, 0)?;
    gpu.copy_strided_bf16(d_tmp + b0_h_off + (S_TXT as u64) * D_BYTES, d_h_img, s_img, D_DIM, D_DIM, 0, D_DIM, 0)?;
    gpu.copy_strided_bf16(d_tmp + b1_h_off, d_h_txt_b1, S_TXT, D_DIM, D_DIM, 0, D_DIM, 0)?;
    gpu.copy_strided_bf16(d_tmp + b1_h_off + (S_TXT as u64) * D_BYTES, d_h_img_b1, s_img, D_DIM, D_DIM, 0, D_DIM, 0)?;
    gpu.copy_strided_bf16(d_h, d_tmp, b2_tot, D_DIM, D_DIM, 0, D_DIM, 0)?;

    // 4. 20 Single-Stream Blocks — 100% zero-copy batched B = 2!
    static mut PROFILED_MASK: u8 = 0;
    let prof_bit: u8 = if i8_set.is_some() { 2 } else { 1 };
    let do_prof = unsafe {
        if (PROFILED_MASK & prof_bit) == 0 {
            PROFILED_MASK |= prof_bit;
            true
        } else {
            false
        }
    };
    let sgl_shift = mod_sgl + 0 * D_BYTES;
    let sgl_scale = mod_sgl + 1 * D_BYTES;
    let sgl_gate = mod_sgl + 2 * D_BYTES;
    let sgl_qkv_b1 = d_qkv + (s_tot as u64) * 27648 * 2;
    let sgl_cat_b1 = d_cat + (s_tot as u64) * 12288 * 2;

    for b in 0..20usize {
        let lo = |tgt: usize| -> Option<(u64, u64)> {
            if fallback_lora {
                Some((hdr.va(tid::lora_sgl_a(b, tgt)), hdr.va(tid::lora_sgl_b(b, tgt))))
            } else {
                None
            }
        };

        let w_sgl_in = hdr.va(tid::dit_sgl_qkv_mlp(b));
        let w_sgl_out = hdr.va(tid::dit_sgl_out(b));
        let qi_in = i8_set.map(|s| s.sgl_in[b]);
        let qi_out = i8_set.map(|s| (s.sgl_out_attn[b], s.sgl_out_mlp[b]));

        if do_prof && b == 0 {
            gpu.flush()?;
            let t0 = chaos::time::now_us();
            gpu.adaln_mod(d_h, sgl_shift, sgl_scale, d_norm, b2_tot, D_DIM, 1e-6)?;
            gpu.flush()?;
            let t1 = chaos::time::now_us();
            linear_proj(gpu, d_norm, w_sgl_in, qi_in, d_qkv, b2_tot, 27648, D_DIM, lo(0))?;
            gpu.flush()?;
            let t2 = chaos::time::now_us();
            gpu.rmsnorm(d_qkv, hdr.va(tid::dit_sgl_nq(b)), d_qkv, b2_tot, 24, 128, 27648, 27648, 0, 0, false, 1e-6)?;
            gpu.rmsnorm(d_qkv, hdr.va(tid::dit_sgl_nk(b)), d_qkv, b2_tot, 24, 128, 27648, 27648, 3072, 3072, false, 1e-6)?;
            gpu.rope_4d(d_qkv, d_qkv, cos_va, sin_va, s_tot, 24, 27648, 27648, 0, 3072)?;
            gpu.rope_4d(sgl_qkv_b1, sgl_qkv_b1, cos_va, sin_va, s_tot, 24, 27648, 27648, 0, 3072)?;
            gpu.flush()?;
            let t3 = chaos::time::now_us();
            gpu.flash_attn(d_qkv, d_qkv, d_qkv, d_cat, s_tot, s_tot, 24, 24, 27648, 27648, 27648, 12288, 0, 3072, 6144, 0, false)?;
            gpu.flash_attn(sgl_qkv_b1, sgl_qkv_b1, sgl_qkv_b1, sgl_cat_b1, s_tot, s_tot, 24, 24, 27648, 27648, 27648, 12288, 0, 3072, 6144, 0, false)?;
            gpu.flush()?;
            let t4 = chaos::time::now_us();
            gpu.swiglu(d_qkv, d_cat, b2_tot, FFN_DIM, 27648, 9216, 12288, 3072)?;
            gpu.flush()?;
            let t5 = chaos::time::now_us();
            sgl_out_proj(gpu, d_cat, w_sgl_out, qi_out, d_tmp, d_norm, b2_tot, lo(1))?;
            gpu.gated_resid(d_h, d_tmp, sgl_gate, b2_tot, D_DIM)?;
            gpu.flush()?;
            let t6 = chaos::time::now_us();
            chaos::kprintln!(
                "[prof] sgl0 b2_tot={} i8={}: adaln={}us gemm_in={}us norm_rope={}us attn2={}us swiglu={}us gemm_out={}us",
                b2_tot, i8_set.is_some(), t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5
            );
            continue;
        }

        gpu.adaln_mod(d_h, sgl_shift, sgl_scale, d_norm, b2_tot, D_DIM, 1e-6)?;
        linear_proj(gpu, d_norm, w_sgl_in, qi_in, d_qkv, b2_tot, 27648, D_DIM, lo(0))?;
        gpu.rmsnorm(d_qkv, hdr.va(tid::dit_sgl_nq(b)), d_qkv, b2_tot, 24, 128, 27648, 27648, 0, 0, false, 1e-6)?;
        gpu.rmsnorm(d_qkv, hdr.va(tid::dit_sgl_nk(b)), d_qkv, b2_tot, 24, 128, 27648, 27648, 3072, 3072, false, 1e-6)?;
        gpu.rope_4d(d_qkv, d_qkv, cos_va, sin_va, s_tot, 24, 27648, 27648, 0, 3072)?;
        gpu.rope_4d(sgl_qkv_b1, sgl_qkv_b1, cos_va, sin_va, s_tot, 24, 27648, 27648, 0, 3072)?;
        gpu.flash_attn(d_qkv, d_qkv, d_qkv, d_cat, s_tot, s_tot, 24, 24, 27648, 27648, 27648, 12288, 0, 3072, 6144, 0, false)?;
        gpu.flash_attn(sgl_qkv_b1, sgl_qkv_b1, sgl_qkv_b1, sgl_cat_b1, s_tot, s_tot, 24, 24, 27648, 27648, 27648, 12288, 0, 3072, 6144, 0, false)?;
        gpu.swiglu(d_qkv, d_cat, b2_tot, FFN_DIM, 27648, 9216, 12288, 3072)?;
        sgl_out_proj(gpu, d_cat, w_sgl_out, qi_out, d_tmp, d_norm, b2_tot, lo(1))?;
        gpu.gated_resid(d_h, d_tmp, sgl_gate, b2_tot, D_DIM)?;
    }

    // 5. Output head on noise image tokens of BOTH batch 0 (pos) and batch 1 (neg)
    let out_scale = mod_out + 0 * D_BYTES;
    let out_shift = mod_out + 1 * D_BYTES;
    let b0_noise = d_h + (S_TXT as u64) * D_BYTES;
    let b1_noise = d_h + ((s_tot + S_TXT) as u64) * D_BYTES;
    gpu.adaln_mod(b0_noise, out_shift, out_scale, d_norm, s_noise, D_DIM, 1e-6)?;
    gpu.gemm(d_norm, hdr.va(tid::DIT_PROJ_OUT), pos_pred_va, s_noise, 128, D_DIM, 0, D_DIM, 128, 128, 0, 0)?;
    gpu.adaln_mod(b1_noise, out_shift, out_scale, d_norm, s_noise, D_DIM, 1e-6)?;
    gpu.gemm(d_norm, hdr.va(tid::DIT_PROJ_OUT), neg_pred_va, s_noise, 128, D_DIM, 0, D_DIM, 128, 128, 0, 0)?;
    gpu.flush()?;
    Ok(())
}

/// 3-anchor `HiCache` (`arxiv:2508.16984`) history ring for one DiT branch (cond or uncond).
struct BranchHist {
    slots: [u64; 3],
    sigmas: [f32; 3],
    len: usize,
    last_rel_drift: f32,
}

impl BranchHist {
    fn new(slots: [u64; 3]) -> Self {
        Self {
            slots,
            sigmas: [0.0; 3],
            len: 0,
            last_rel_drift: 1.0,
        }
    }

    /// Record a freshly computed DiT velocity prediction and update `RA-CFGCache` relative drift.
    fn push(
        &mut self,
        gpu: &mut GpuExec<'_>,
        pred_va: u64,
        s_noise: u32,
        sigma: f32,
    ) -> Result<(), CcsError> {
        // Rotate oldest slot to front so we overwrite slot 2 -> becomes new slot 0
        let newest = self.slots[2];
        self.slots[2] = self.slots[1];
        self.slots[1] = self.slots[0];
        self.slots[0] = newest;
        self.sigmas[2] = self.sigmas[1];
        self.sigmas[1] = self.sigmas[0];
        self.sigmas[0] = sigma;

        gpu.copy_strided_bf16(newest, pred_va, s_noise, 128, 128, 0, 128, 0)?;
        if self.len < 3 {
            self.len += 1;
        }
        if self.len >= 2 {
            let stats_va = act_va(act::CFG_STATS);
            gpu.vec_dot_stats(stats_va, self.slots[0], self.slots[1], s_noise * 128)?;
            gpu.flush()?;
            let mut raw = [0u8; 16];
            gpu.rt.read_vram_bytes(act_vram(act::CFG_STATS), &mut raw)?;
            let dot_00 = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
            let dot_dd = f32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
            self.last_rel_drift = (dot_dd / (dot_00 + 1e-6)).max(0.0);
            // Store sqrt-approx via Newton step (no_std f32 has no sqrt)
            self.last_rel_drift = approx_sqrt(self.last_rel_drift);
        } else {
            gpu.flush()?;
        }
        Ok(())
    }

    /// Forecast velocity at `sigma_target` via `HiCache` 2nd-order scaled-Hermite extrapolation.
    fn forecast(
        &self,
        gpu: &mut GpuExec<'_>,
        dst_va: u64,
        s_noise: u32,
        sigma_target: f32,
    ) -> Result<(), CcsError> {
        let t0 = self.sigmas[0];
        let t1 = self.sigmas[1];
        let dt = sigma_target - t0;
        let h01 = t0 - t1;
        let (w0, w1, w2) = if h01.abs() < 1e-5 {
            (1.0f32, 0.0f32, 0.0f32)
        } else if self.len >= 3 && (t1 - self.sigmas[2]).abs() > 1e-5 {
            let h12 = t1 - self.sigmas[2];
            let h02 = 0.5 * (h01 + h12);
            // Scaled-Hermite contraction factor sigma_h = 0.7 -> sigma_h^2 = 0.49 (arxiv:2508.16984)
            let c1 = dt;
            let c2 = 0.5 * 0.49 * dt * dt;
            let a = c1 / h01;
            let b = c2 / h02;
            (1.0 + a + b / h01, -a - b * (1.0 / h01 + 1.0 / h12), b / h12)
        } else {
            let a = dt / h01;
            (1.0 + a, -a, 0.0)
        };
        let f2_va = if w2 == 0.0 { self.slots[0] } else { self.slots[2] };
        gpu.hicache_forecast(
            dst_va,
            self.slots[0],
            self.slots[1],
            f2_va,
            s_noise * 128,
            w0,
            w1,
            w2,
        )
    }
}

#[inline]
fn approx_sqrt(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let mut y = f32::from_bits((x.to_bits() >> 1) + 0x1fc0_0000);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y
}

/// Run the full FlowMatch denoising loop with Upgrades 1–4.
/// Returns `(full_dit_calls, cached_dit_calls, concept_accum_steps)`.
#[allow(clippy::too_many_arguments)]
pub fn denoise_loop(
    gpu: &mut GpuExec<'_>,
    hdr: &Flux2Header,
    i8_tbl: Option<&Int8WeightsTable>,
    s_noise: u32,
    ref_lens: &[u32],
    sigmas: &[f32],
    t_projs_bf16: &[u8],
    cfg: DenoiseConfig,
) -> Result<(u32, u32, u32), CcsError> {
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
    let stats_va = act_va(act::CFG_STATS);

    let mut pos_hist = BranchHist::new([
        act_va(act::POS_HIST_0),
        act_va(act::POS_HIST_1),
        act_va(act::POS_HIST_2),
    ]);
    let mut neg_hist = BranchHist::new([
        act_va(act::NEG_HIST_0),
        act_va(act::NEG_HIST_1),
        act_va(act::NEG_HIST_2),
    ]);

    gpu.cast_f32_to_bf16(lat_bf16_va, lat_f32_va, s_noise * 128)?;

    // Stage reference image latents into d_lat_in[s_noise .. s_img] (static across all steps)
    let mut ref_row = s_noise;
    for (i, &rl) in ref_lens.iter().enumerate() {
        let src_va = act_va(act::REF_LATENTS + (i as u64) * act::REF_SLOT_STRIDE);
        let dst_va = d_lat_in_va + (ref_row as u64) * 128 * 2;
        gpu.copy_strided_bf16(dst_va, src_va, rl, 128, 128, 0, 128, 0)?;
        ref_row += rl;
    }
    gpu.flush()?;

    let mut full_calls = 0u32;
    let mut cached_calls = 0u32;
    let mut concept_steps = 0u32;
    let mut steps_since_full = 0u32;
    let c_len = (cfg.concept_len as usize).min(MAX_CONCEPT_TOKENS) as u32;

    for step in 0..steps {
        let sigma = sigmas[step];
        let dt = sigmas[step + 1] - sigma;

        // CFG-Zero* (arxiv:2503.18886): zero-init first step on full generation (steps >= 8, !use_lora)
        if cfg.cfg_zero_star && !cfg.use_lora && steps >= 8 && step == 0 {
            continue;
        }

        let tp_off = step * 512;
        gpu.rt.write_vram_bytes(act_vram(act::T_PROJ), &t_projs_bf16[tp_off..tp_off + 512])?;
        gpu.copy_strided_bf16(d_lat_in_va, lat_bf16_va, s_noise, 128, 128, 0, 128, 0)?;
        gpu.flush()?;

        // Limited-Interval CFG (arxiv:2404.07724, tail-only): keep negative-prompt CFG active
        // during all early silhouette-forming steps (sigma >= 0.20) and skip uncond in the low-noise tail.
        let run_uncond = cfg.do_cfg && (!cfg.limited_cfg || sigma >= 0.20);

        // HiCache + RA-CFGCache (arxiv:2508.16984, arxiv:2609.36433) forecast decision
        let warmup_done = step >= 4;
        let not_tail = step + 2 < steps;
        let can_forecast_pos = pos_hist.len >= 2;
        let can_forecast_neg = !run_uncond || neg_hist.len >= 2;
        let guided_risk = if run_uncond {
            pos_hist.last_rel_drift
                + (cfg.cfg_scale - 1.0).max(0.0) * 0.35 * (pos_hist.last_rel_drift + neg_hist.last_rel_drift)
        } else {
            pos_hist.last_rel_drift
        };
        let use_forecast = cfg.use_hicache
            && cfg.cache_interval >= 2
            && !cfg.use_lora
            && steps >= 10
            && warmup_done
            && not_tail
            && can_forecast_pos
            && can_forecast_neg
            && (steps_since_full + 1 < cfg.cache_interval)
            && (guided_risk < 0.35);

        if use_forecast {
            pos_hist.forecast(gpu, pos_pred_va, s_noise, sigma)?;
            cached_calls += 1;
            if run_uncond {
                neg_hist.forecast(gpu, neg_pred_va, s_noise, sigma)?;
                cached_calls += 1;
            }
            steps_since_full += 1;
            gpu.flush()?;
        } else {
            // Run ConceptAttention on mid-to-late full steps (sigma in [0.15, 0.65], arxiv:2606.15590)
            let concept_run = if c_len > 0 && !cfg.use_lora && sigma >= 0.15 && sigma <= 0.65 {
                let first = concept_steps == 0;
                concept_steps += 1;
                Some(ConceptRun {
                    c_len,
                    clear_on_first: first,
                    weight: 1.0,
                    single_blocks: 20,
                    skip_out_head: false,
                })
            } else {
                None
            };

            if run_uncond && concept_run.is_none() && (2 * (S_TXT + s_img)) <= 12_800 {
                dit_forward_batched(
                    gpu,
                    hdr,
                    i8_tbl,
                    pos_emb_va,
                    neg_emb_va,
                    d_lat_in_va,
                    t_proj_va,
                    s_noise,
                    s_img,
                    cfg.use_lora,
                    cfg.use_int8,
                    pos_pred_va,
                    neg_pred_va,
                )?;
                full_calls += 2;
                if cfg.use_hicache && !cfg.use_lora {
                    pos_hist.push(gpu, pos_pred_va, s_noise, sigma)?;
                    neg_hist.push(gpu, neg_pred_va, s_noise, sigma)?;
                }
            } else {
                dit_forward(
                    gpu,
                    hdr,
                    i8_tbl,
                    pos_emb_va,
                    d_lat_in_va,
                    t_proj_va,
                    s_noise,
                    s_img,
                    cfg.use_lora,
                    cfg.use_int8,
                    pos_pred_va,
                    concept_run,
                )?;
                full_calls += 1;
                if cfg.use_hicache && !cfg.use_lora {
                    pos_hist.push(gpu, pos_pred_va, s_noise, sigma)?;
                }

                if run_uncond {
                    dit_forward(
                        gpu,
                        hdr,
                        i8_tbl,
                        neg_emb_va,
                        d_lat_in_va,
                        t_proj_va,
                        s_noise,
                        s_img,
                        cfg.use_lora,
                        cfg.use_int8,
                        neg_pred_va,
                        None,
                    )?;
                    full_calls += 1;
                    if cfg.use_hicache && !cfg.use_lora {
                        neg_hist.push(gpu, neg_pred_va, s_noise, sigma)?;
                    }
                }
            }
            steps_since_full = 0;
        }

        if run_uncond {
            if (cfg.cfg_zero_star || cfg.use_apg) && !cfg.use_lora {
                let cfg_flags =
                    (if cfg.cfg_zero_star { 1u32 } else { 0u32 }) | (if cfg.use_apg { 2u32 } else { 0u32 });
                gpu.vec_dot_stats(stats_va, pos_pred_va, neg_pred_va, s_noise * 128)?;
                gpu.euler_cfg_v2(
                    lat_f32_va,
                    pos_pred_va,
                    neg_pred_va,
                    lat_bf16_va,
                    stats_va,
                    s_noise * 128,
                    dt,
                    cfg.cfg_scale,
                    cfg.apg_eta,
                    cfg_flags,
                )?;
            } else {
                gpu.euler_cfg(
                    lat_f32_va,
                    pos_pred_va,
                    neg_pred_va,
                    lat_bf16_va,
                    s_noise * 128,
                    dt,
                    cfg.cfg_scale,
                )?;
            }
        } else {
            gpu.euler_cfg(
                lat_f32_va,
                pos_pred_va,
                pos_pred_va,
                lat_bf16_va,
                s_noise * 128,
                dt,
                1.0,
            )?;
        }
        gpu.flush()?;
    }

    Ok((full_calls, cached_calls, concept_steps))
}

/// Fast standalone `ConceptAttention` (`arxiv:2502.04320`) probe on clean latent `REF_LATENTS[0]`:
/// blends `x_t = (1 - sigma) * x_0 + sigma * eps` for each probe timestep and accumulates
/// output-space saliency across double-stream blocks `1..4` and single-stream blocks `0..11`.
#[allow(clippy::too_many_arguments)]
pub fn concept_probe(
    gpu: &mut GpuExec<'_>,
    hdr: &Flux2Header,
    s_noise: u32,
    sigmas: &[f32],
    t_projs_bf16: &[u8],
    concept_len: u32,
) -> Result<(), CcsError> {
    let c_len = (concept_len as usize).min(MAX_CONCEPT_TOKENS) as u32;
    let ref0_va = act_va(act::REF_LATENTS);
    let eps_f32_va = act_va(act::LATENTS_F32);
    let eps_bf16_va = act_va(act::LATENTS_BF16);
    let d_lat_in_va = act_va(act::D_LAT_IN);
    let pos_emb_va = act_va(act::POS_EMBEDS);
    let pos_pred_va = act_va(act::POS_PRED);
    let t_proj_va = act_va(act::T_PROJ);

    gpu.cast_f32_to_bf16(eps_bf16_va, eps_f32_va, s_noise * 128)?;
    gpu.flush()?;

    let n_probes = sigmas.len();
    let w = 1.0f32 / (n_probes.max(1) as f32);

    for (p, &sigma) in sigmas.iter().enumerate() {
        let tp_off = p * 512;
        gpu.rt.write_vram_bytes(act_vram(act::T_PROJ), &t_projs_bf16[tp_off..tp_off + 512])?;
        // x_t = (1 - sigma) * x_0 + sigma * eps
        gpu.hicache_forecast(
            d_lat_in_va,
            ref0_va,
            eps_bf16_va,
            ref0_va,
            s_noise * 128,
            1.0 - sigma,
            sigma,
            0.0,
        )?;
        gpu.flush()?;

        dit_forward(
            gpu,
            hdr,
            None,
            pos_emb_va,
            d_lat_in_va,
            t_proj_va,
            s_noise,
            s_noise,
            false,
            false,
            pos_pred_va,
            Some(ConceptRun {
                c_len,
                clear_on_first: p == 0,
                weight: w,
                single_blocks: 12,
                skip_out_head: true,
            }),
        )?;
    }
    Ok(())
}

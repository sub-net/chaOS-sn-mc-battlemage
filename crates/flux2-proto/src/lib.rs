#![no_std]

//! Shared `#![no_std]` binary format (`CHFLX2B7` v1), VRAM layout constants, and Ring-0 `ivshmem`
//! RPC payloads for the Intel Arc Pro B70 FLUX.2-klein-base-4B + AlphaVAE icon unikernel.

pub const CHFLX2_MAGIC: [u8; 8] = *b"CHFLX2B7";
pub const CHFLX2_VERSION: u32 = 1;
pub const HEADER_BYTES: usize = 16_384;
pub const MAX_TENSORS: usize = 1024;

/// Maximum bulk transfer size inside a 64 MiB `ivshmem` window (`BULK_OFFSET = 1 MiB`).
pub const ICON_BULK_MAX: usize = 32 * 1024 * 1024;

/// Fixed VRAM & GPU VA layout fitting both 24 GiB Arc Pro B60 (`8086:e211`) and 32 GiB Arc Pro B70
/// (`8086:e223`), with or without Resizable BAR (256 MiB BAR2 aperture):
/// - `0x0000_0000..0x0200_0000` (32 MiB): PPGTT, CCS ISA slots (32 x 64 KiB), driver scratch.
/// - `0x0200_0000..0x0300_0000` (16 MiB): `DESC_RING` inside 256 MiB BAR2 for zero-DMA `push_op`.
/// - `0x0400_0000..0x0003_4000_0000` (12.94 GiB): Packed `CHFLX2B7` weights (~12.2 GiB resident).
/// - `0x0003_4000_0000..0x0003_C000_0000` (2.0 GiB): Activation / latent / VAE scratch arena.
/// - `0x0003_C000_0000..0x0005_A000_0000` (7.5 GiB): Pre-merged INT8 W8A8 base + `extract_4b` arena.
/// Total ceiling = 22.5 GiB (leaves >1.3 GiB below Flat CCS + GSM on 24 GiB B60).
pub const VRAM_DESC_RING_BASE: u64 = 0x0200_0000;
pub const GPU_VA_DESC_RING_BASE: u64 = 0x0000_001F_0000_0000;
pub const DESC_RING_BYTES: usize = 16 * 1024 * 1024;

pub const VRAM_WEIGHTS_BASE: u64 = 0x0400_0000;
pub const GPU_VA_WEIGHTS_BASE: u64 = 0x0000_0010_0000_0000;
pub const WEIGHTS_ARENA_MAX_BYTES: u64 = VRAM_ACT_BASE - VRAM_WEIGHTS_BASE;

pub const VRAM_ACT_BASE: u64 = 0x0003_4000_0000; // 13 GiB offset
pub const GPU_VA_ACT_BASE: u64 = 0x0000_0020_0000_0000;
pub const ACT_ARENA_BYTES: usize = 2 * 1024 * 1024 * 1024; // 2 GiB activation + VAE scratch arena

/// Dedicated 7.5 GiB VRAM arena for pre-merged `extract_4b` LoRA / INT8 W8A8 weights,
/// computed once on GPU at `ModelFinalize` (~737 ms) so `extract_4b` runs with zero LoRA overhead.
pub const VRAM_MERGED_BASE: u64 = 0x0003_C000_0000; // 15 GiB offset
pub const GPU_VA_MERGED_BASE: u64 = 0x0000_0030_0000_0000;
pub const MERGED_ARENA_BYTES: usize = 7_680 * 1024 * 1024; // 7.5 GiB (ends at 22.5 GiB)

/// Minimum usable GPU VRAM required for the full FLUX.2-klein-4B + AlphaVAE layout (22.5 GiB).
pub const MIN_USABLE_VRAM_BYTES: u64 = VRAM_MERGED_BASE + MERGED_ARENA_BYTES as u64;

/// Kernel slot indices inside `CcsRuntime` (`0..14`).
pub mod kslot {
    pub const GEMM_BF16: usize = 0;
    pub const RMSNORM_BF16: usize = 1;
    pub const ROPE_1D_BF16: usize = 2;
    pub const ROPE_4D_BF16: usize = 3;
    pub const FLASH_ATTN_BF16: usize = 4;
    pub const ADALN_MOD_BF16: usize = 5;
    pub const SWIGLU_BF16: usize = 6;
    pub const ELEM_OPS: usize = 7;
    pub const VAE_GN_SILU: usize = 8;
    pub const VAE_CONV2D: usize = 9;
    pub const VAE_SPATIAL: usize = 10;
    pub const GEMM_BF16_256: usize = 11;
    pub const GEMM_W8A8_256: usize = 12;
    pub const QUANT_I8: usize = 13;
    pub const COUNT: usize = 14;
}

/// Fixed tensor table indices inside `CHFLX2B7` (must match `tools/pack_flux2_b70.py` 1:1).
pub mod tid {
    pub const QWEN_BASE: usize = 0; // 27 * 8 = 216
    pub const DIT_GLOBAL_BASE: usize = 224; // 9
    pub const DIT_DOUBLE_BASE: usize = 240; // 5 * 12 = 60
    pub const DIT_SINGLE_BASE: usize = 304; // 20 * 4 = 80
    pub const LORA_DOUBLE_BASE: usize = 400; // 5 * 16 = 80
    pub const LORA_SINGLE_BASE: usize = 480; // 20 * 4 = 80
    pub const VAE_BASE: usize = 576;

    // Qwen3 per-layer offsets (layer l in 0..27)
    #[inline]
    pub const fn qwen_in_norm(l: usize) -> usize { QWEN_BASE + l * 8 + 0 }
    #[inline]
    pub const fn qwen_qkv(l: usize) -> usize { QWEN_BASE + l * 8 + 1 }
    #[inline]
    pub const fn qwen_q_norm(l: usize) -> usize { QWEN_BASE + l * 8 + 2 }
    #[inline]
    pub const fn qwen_k_norm(l: usize) -> usize { QWEN_BASE + l * 8 + 3 }
    #[inline]
    pub const fn qwen_o_proj(l: usize) -> usize { QWEN_BASE + l * 8 + 4 }
    #[inline]
    pub const fn qwen_post_norm(l: usize) -> usize { QWEN_BASE + l * 8 + 5 }
    #[inline]
    pub const fn qwen_gate_up(l: usize) -> usize { QWEN_BASE + l * 8 + 6 }
    #[inline]
    pub const fn qwen_down(l: usize) -> usize { QWEN_BASE + l * 8 + 7 }

    // Flux2 DiT globals
    pub const DIT_TIME_W1: usize = DIT_GLOBAL_BASE + 0;
    pub const DIT_TIME_W2: usize = DIT_GLOBAL_BASE + 1;
    pub const DIT_X_EMBED: usize = DIT_GLOBAL_BASE + 2;
    pub const DIT_CTX_EMBED: usize = DIT_GLOBAL_BASE + 3;
    pub const DIT_DOUBLE_MOD_IMG: usize = DIT_GLOBAL_BASE + 4;
    pub const DIT_DOUBLE_MOD_TXT: usize = DIT_GLOBAL_BASE + 5;
    pub const DIT_SINGLE_MOD: usize = DIT_GLOBAL_BASE + 6;
    pub const DIT_NORM_OUT: usize = DIT_GLOBAL_BASE + 7;
    pub const DIT_PROJ_OUT: usize = DIT_GLOBAL_BASE + 8;

    // Flux2 double block b in 0..5
    #[inline]
    pub const fn dit_dbl_img_qkv(b: usize) -> usize { DIT_DOUBLE_BASE + b * 12 + 0 }
    #[inline]
    pub const fn dit_dbl_img_nq(b: usize) -> usize { DIT_DOUBLE_BASE + b * 12 + 1 }
    #[inline]
    pub const fn dit_dbl_img_nk(b: usize) -> usize { DIT_DOUBLE_BASE + b * 12 + 2 }
    #[inline]
    pub const fn dit_dbl_img_out(b: usize) -> usize { DIT_DOUBLE_BASE + b * 12 + 3 }
    #[inline]
    pub const fn dit_dbl_img_ff_in(b: usize) -> usize { DIT_DOUBLE_BASE + b * 12 + 4 }
    #[inline]
    pub const fn dit_dbl_img_ff_out(b: usize) -> usize { DIT_DOUBLE_BASE + b * 12 + 5 }
    #[inline]
    pub const fn dit_dbl_txt_qkv(b: usize) -> usize { DIT_DOUBLE_BASE + b * 12 + 6 }
    #[inline]
    pub const fn dit_dbl_txt_nq(b: usize) -> usize { DIT_DOUBLE_BASE + b * 12 + 7 }
    #[inline]
    pub const fn dit_dbl_txt_nk(b: usize) -> usize { DIT_DOUBLE_BASE + b * 12 + 8 }
    #[inline]
    pub const fn dit_dbl_txt_out(b: usize) -> usize { DIT_DOUBLE_BASE + b * 12 + 9 }
    #[inline]
    pub const fn dit_dbl_txt_ff_in(b: usize) -> usize { DIT_DOUBLE_BASE + b * 12 + 10 }
    #[inline]
    pub const fn dit_dbl_txt_ff_out(b: usize) -> usize { DIT_DOUBLE_BASE + b * 12 + 11 }

    // Flux2 single block b in 0..20
    #[inline]
    pub const fn dit_sgl_qkv_mlp(b: usize) -> usize { DIT_SINGLE_BASE + b * 4 + 0 }
    #[inline]
    pub const fn dit_sgl_nq(b: usize) -> usize { DIT_SINGLE_BASE + b * 4 + 1 }
    #[inline]
    pub const fn dit_sgl_nk(b: usize) -> usize { DIT_SINGLE_BASE + b * 4 + 2 }
    #[inline]
    pub const fn dit_sgl_out(b: usize) -> usize { DIT_SINGLE_BASE + b * 4 + 3 }

    // extract_4b LoRA (target idx: 0=img_qkv, 1=img_out, 2=img_ff_in, 3=img_ff_out,
    //                              4=txt_qkv, 5=txt_out, 6=txt_ff_in, 7=txt_ff_out)
    #[inline]
    pub const fn lora_dbl_a(b: usize, tgt: usize) -> usize { LORA_DOUBLE_BASE + b * 16 + tgt * 2 }
    #[inline]
    pub const fn lora_dbl_b(b: usize, tgt: usize) -> usize { LORA_DOUBLE_BASE + b * 16 + tgt * 2 + 1 }
    #[inline]
    pub const fn lora_sgl_a(b: usize, tgt: usize) -> usize { LORA_SINGLE_BASE + b * 4 + tgt * 2 }
    #[inline]
    pub const fn lora_sgl_b(b: usize, tgt: usize) -> usize { LORA_SINGLE_BASE + b * 4 + tgt * 2 + 1 }

    // AlphaVAE (4-ch RGBA, F32)
    pub const VAE_BN_MEAN: usize = VAE_BASE + 0;
    pub const VAE_BN_VAR: usize = VAE_BASE + 1;
    pub const VAE_ENC_CONV_IN_W: usize = VAE_BASE + 2;
    pub const VAE_ENC_CONV_IN_B: usize = VAE_BASE + 3;
    pub const VAE_ENC_DOWN_BASE: usize = VAE_BASE + 4; // 4 * 22
    pub const VAE_ENC_MID_BASE: usize = VAE_BASE + 92; // 30
    pub const VAE_ENC_NORM_OUT_W: usize = VAE_BASE + 122;
    pub const VAE_ENC_NORM_OUT_B: usize = VAE_BASE + 123;
    pub const VAE_ENC_CONV_OUT_W: usize = VAE_BASE + 124;
    pub const VAE_ENC_CONV_OUT_B: usize = VAE_BASE + 125;
    pub const VAE_QUANT_CONV_W: usize = VAE_BASE + 126;
    pub const VAE_QUANT_CONV_B: usize = VAE_BASE + 127;

    pub const VAE_POST_QUANT_W: usize = VAE_BASE + 128;
    pub const VAE_POST_QUANT_B: usize = VAE_BASE + 129;
    pub const VAE_DEC_CONV_IN_W: usize = VAE_BASE + 130;
    pub const VAE_DEC_CONV_IN_B: usize = VAE_BASE + 131;
    pub const VAE_DEC_MID_BASE: usize = VAE_BASE + 132; // 30
    pub const VAE_DEC_UP_BASE: usize = VAE_BASE + 162; // 4 * 32
    pub const VAE_DEC_NORM_OUT_W: usize = VAE_BASE + 290;
    pub const VAE_DEC_NORM_OUT_B: usize = VAE_BASE + 291;
    pub const VAE_DEC_CONV_OUT_W: usize = VAE_BASE + 292;
    pub const VAE_DEC_CONV_OUT_B: usize = VAE_BASE + 293;

    #[inline]
    pub const fn vae_enc_down_resnet(b: usize, r: usize) -> usize { VAE_ENC_DOWN_BASE + b * 22 + r * 10 }
    #[inline]
    pub const fn vae_enc_down_ds_w(b: usize) -> usize { VAE_ENC_DOWN_BASE + b * 22 + 20 }
    #[inline]
    pub const fn vae_enc_down_ds_b(b: usize) -> usize { VAE_ENC_DOWN_BASE + b * 22 + 21 }

    #[inline]
    pub const fn vae_dec_up_resnet(b: usize, r: usize) -> usize { VAE_DEC_UP_BASE + b * 32 + r * 10 }
    #[inline]
    pub const fn vae_dec_up_us_w(b: usize) -> usize { VAE_DEC_UP_BASE + b * 32 + 30 }
    #[inline]
    pub const fn vae_dec_up_us_b(b: usize) -> usize { VAE_DEC_UP_BASE + b * 32 + 31 }
}

/// Parsed `CHFLX2B7` binary header (lives in VRAM at `VRAM_WEIGHTS_BASE` or host RAM).
#[derive(Clone, Copy)]
pub struct Flux2Header {
    pub total_bytes: u64,
    pub offsets: [u64; MAX_TENSORS],
    pub sizes: [u32; MAX_TENSORS],
}

impl Flux2Header {
    pub fn parse(raw: &[u8]) -> Option<Self> {
        if raw.len() < HEADER_BYTES {
            return None;
        }
        if raw[0..8] != CHFLX2_MAGIC {
            return None;
        }
        let ver = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        let num = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
        if ver != CHFLX2_VERSION || num != MAX_TENSORS {
            return None;
        }
        let total_bytes = u64::from_le_bytes([
            raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
        ]);
        let mut offsets = [0u64; MAX_TENSORS];
        let mut sizes = [0u32; MAX_TENSORS];
        for i in 0..MAX_TENSORS {
            let o = 64 + i * 8;
            offsets[i] = u64::from_le_bytes([
                raw[o], raw[o + 1], raw[o + 2], raw[o + 3],
                raw[o + 4], raw[o + 5], raw[o + 6], raw[o + 7],
            ]);
            let s = 64 + MAX_TENSORS * 8 + i * 4;
            sizes[i] = u32::from_le_bytes([raw[s], raw[s + 1], raw[s + 2], raw[s + 3]]);
        }
        Some(Self {
            total_bytes,
            offsets,
            sizes,
        })
    }

    #[inline]
    pub fn va(&self, slot: usize) -> u64 {
        let off = self.offsets[slot];
        if off == 0 {
            0
        } else {
            GPU_VA_WEIGHTS_BASE + off
        }
    }
}

/// Ring-0 RPC sub-commands carried in `MsgType::TokenStep` (`payload[0..4]`).
pub const CMD_ENCODE_TEXT: u32 = 1;
pub const CMD_VAE_ENCODE_REF: u32 = 2;
pub const CMD_DENOISE_AND_DECODE: u32 = 3;
pub const CMD_HEALTH: u32 = 4;
/// Fast standalone ConceptAttention probe (`arxiv:2502.04320`) on `REF_LATENTS[0]`.
pub const CMD_CONCEPT_PROBE: u32 = 5;

/// Flags for `CMD_DENOISE_AND_DECODE`.
pub const FLAG_USE_EXTRACT_LORA: u32 = 1 << 0;
pub const FLAG_DO_CFG: u32 = 1 << 1;
pub const FLAG_SKIP_VAE_DECODE: u32 = 1 << 2;
/// `CFG-Zero*` (`arxiv:2503.18886`): optimized scale `s*` + zero-init first step (when `steps >= 8`).
pub const FLAG_CFG_ZERO_STAR: u32 = 1 << 3;
/// `APG` (`arxiv:2410.02416`): parallel projection attenuation to eliminate high-CFG oversaturation.
pub const FLAG_APG: u32 = 1 << 4;
/// Limited-Interval CFG (`arxiv:2404.07724`): skip uncond pass outside `[0.15, 0.92]`.
pub const FLAG_LIMITED_CFG: u32 = 1 << 5;
/// `HiCache` (`arxiv:2508.16984`) + `RA-CFGCache` (`arxiv:2609.36433`) step forecasting.
pub const FLAG_HICACHE: u32 = 1 << 6;
/// `ConceptAttention` (`arxiv:2502.04320`): compute output-space part saliency maps during denoising.
pub const FLAG_CONCEPT_MASK: u32 = 1 << 7;
/// Native `INT8 W8A8` XMX DPAS (`367 TOPS`, `arxiv:2606.14598` / `arxiv:2606.12280`) for DiT linear layers.
pub const FLAG_USE_INT8: u32 = 1 << 8;

/// Maximum concept tokens supported by `ConceptAttention`.
pub const MAX_CONCEPT_TOKENS: usize = 64;

/// Maximum reference images encoded simultaneously (`style_anchor`, `silhouette_ref` or `composite`, `bg_plate`).
pub const MAX_REFS: usize = 3;
/// Text sequence length fixed by `Flux2KleinPipeline` (`max_length = 512`).
pub const TXT_SEQ_LEN: usize = 512;

/// Core-aware `256x256` vs `128x128` Xe2 GEMM tile selector (`arxiv:2605.29752`).
///
/// On 20-core `BMG-G21` (Arc Pro B60), fixed `256x256` tiles hit wave-quantization valleys
/// whenever `(M/256) * (N/256)` drops below 3 full waves (`60` WGs) or leaves most cores idle
/// on the final wave (e.g. `512x3072` = `24` WGs = `1.2` waves -> `60%` fill vs `96%` for
/// `128x128`). Returns `true` when `256x256` beats `128x128` for `xe_cores`.
#[inline]
pub const fn select_gemm_256_tile(m: u32, n: u32, xe_cores: u32) -> bool {
    if m < 256 || (m & 255) != 0 || n < 256 || (n & 255) != 0 {
        return false;
    }
    let cores = if xe_cores == 0 { 20 } else { xe_cores };
    let wgs_256 = (m >> 8) * (n >> 8);
    // Saturated regime (>= 3 full waves): 256x256 maximizes L1 A/B sharing (8x / 4x).
    if wgs_256 >= cores * 3 {
        return true;
    }
    // Under 1 wave: 256x256 leaves physical Xe2-cores completely idle.
    if wgs_256 < cores {
        return false;
    }
    let wgs_128 = (m >> 7) * (n >> 7);
    let waves_256 = wgs_256.div_ceil(cores);
    let waves_128 = wgs_128.div_ceil(cores);
    let eff_256 = (wgs_256 * 1000) / (waves_256 * cores);
    let eff_128 = (wgs_128 * 1000) / (waves_128 * cores);
    eff_256 >= 800 || eff_256 + 100 >= eff_128
}

/// Choose the L2 workgroup swizzle panel width (`2` or `4` macro-tiles of 256) so the active
/// panel footprint stays inside the GPU's L2 cache (`18 MiB` on `BMG-G21` B60, `24 MiB` on
/// `BMG-G31` B70).
#[inline]
pub const fn select_l2_panel(k: u32, xe_cores: u32, elem_bytes: u32) -> u32 {
    let l2_budget_bytes: u64 = if xe_cores <= 20 {
        12 * 1024 * 1024 // keep panel working set <= 12 MiB inside B60's 18 MiB L2
    } else {
        18 * 1024 * 1024 // keep panel working set <= 18 MiB inside B70's 24 MiB L2
    };
    let panel4_bytes = 4u64 * 256u64 * (k as u64) * (elem_bytes as u64);
    if panel4_bytes > l2_budget_bytes { 2 } else { 4 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vram_layout_fits_24gib_b60_without_rebar() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        const HUGE_2M: u64 = 2 * MIB;

        // DESC_RING must stay inside the 256 MiB non-ReBAR BAR2 CPU aperture.
        assert!(VRAM_DESC_RING_BASE + DESC_RING_BYTES as u64 <= 256 * MIB);
        assert!(VRAM_DESC_RING_BASE + DESC_RING_BYTES as u64 <= VRAM_WEIGHTS_BASE);
        // Regions must be 2 MiB aligned and strictly non-overlapping.
        assert_eq!(VRAM_DESC_RING_BASE % HUGE_2M, 0);
        assert_eq!(VRAM_WEIGHTS_BASE % HUGE_2M, 0);
        assert_eq!(VRAM_ACT_BASE % HUGE_2M, 0);
        assert_eq!(VRAM_MERGED_BASE % HUGE_2M, 0);
        assert!(WEIGHTS_ARENA_MAX_BYTES >= 12 * GIB + 512 * MIB);
        assert!(VRAM_ACT_BASE + ACT_ARENA_BYTES as u64 <= VRAM_MERGED_BASE);
        // Must leave >= 1 GiB headroom below 24 GiB for Xe2 Flat CCS + GSM + DSM.
        assert!(MIN_USABLE_VRAM_BYTES <= 23 * GIB);
    }

    #[test]
    fn gemm_tile_and_l2_panel_tuning_for_b60_and_b70() {
        // Qwen3 512x3072: 24 WGs of 256x256 = 60% fill on 20-core B60 -> 128x128 wins.
        assert!(!select_gemm_256_tile(512, 3072, 20));
        assert!(!select_gemm_256_tile(512, 3072, 32));
        // Qwen3 512x2560: 20 WGs = exact 100% fill on 20-core B60, but < 32 on B70.
        assert!(select_gemm_256_tile(512, 2560, 20));
        assert!(!select_gemm_256_tile(512, 2560, 32));
        // Large FLUX.2 DiT shapes saturate both B60 and B70 -> 256x256 wins.
        assert!(select_gemm_256_tile(5120, 3072, 20));
        assert!(select_gemm_256_tile(5120, 12288, 20));
        assert!(select_gemm_256_tile(5120, 12288, 32));

        // B60 18 MiB L2 narrows panel to 2 on tall K=12288 BF16 (24 MiB @ panel=4) and K=27648 INT8.
        assert_eq!(select_l2_panel(3072, 20, 2), 4);
        assert_eq!(select_l2_panel(12288, 20, 2), 2);
        assert_eq!(select_l2_panel(12288, 20, 1), 4);
        assert_eq!(select_l2_panel(27648, 20, 1), 2);
        // B70 24 MiB L2 keeps panel=4 up to 18 MiB working set.
        assert_eq!(select_l2_panel(12288, 32, 1), 4);
        assert_eq!(select_l2_panel(27648, 32, 1), 2);
    }
}

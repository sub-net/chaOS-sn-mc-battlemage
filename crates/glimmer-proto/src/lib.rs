#![no_std]

//! `#![no_std]` Meta Muse Glimmer 1.5 30B NVFP4 (`CHGL4NV4` v1) binary model header,
//! unified 24 GiB B60 / 32 GiB B70 VRAM layout (works with or without ReBAR), and
//! `ivshmem-plain` RPC protocol shared between `b70-glimmer-unikernel` and `b70-glimmer-proxy`.
//!
//! Binary-compatible with the `CHGL4NV4` v1 `.chaosbin` packed by `tools/pack_glimmer_nvfp4.py`
//! (shared across `chaOS-sn-mc-blackwell`, `chaOS-sn-mc-ampere`, and `chaOS-sn-mc-battlemage`).

use core::mem::size_of;

pub const MODEL_MAGIC: [u8; 8] = *b"CHGL4NV4";
pub const MODEL_VERSION: u32 = 1;
pub const FLAG_HAS_DFLASH2: u32 = 1 << 0;

pub const HIDDEN_SIZE: usize = 6656;
pub const INTERMEDIATE_SIZE: usize = 19_968;
pub const VOCAB_SIZE: usize = 202_048;
pub const NUM_LAYERS: usize = 52;
pub const NUM_SWA_LAYERS: usize = 39;
pub const NUM_GLOBAL_LAYERS: usize = 13;
pub const Q_HEADS: usize = 32;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 128;
pub const Q_DIM: usize = Q_HEADS * HEAD_DIM; // 4,096
pub const KV_DIM: usize = KV_HEADS * HEAD_DIM; // 256
pub const QKVG_DIM: usize = Q_DIM + KV_DIM + KV_DIM + Q_DIM; // 8,704
pub const GATE_UP_DIM: usize = 2 * INTERMEDIATE_SIZE; // 39,936
pub const SWA_WINDOW: usize = 2048;

pub const DF_NUM_LAYERS: usize = 5;
pub const DF_NUM_TAPS: usize = 5;

pub const LAYER_KIND_SWA: u32 = 0;
pub const LAYER_KIND_GLOBAL: u32 = 1;

pub const ROPE_THETA: f32 = 500_000.0;
/// `ln(500_000.0) / 128.0` for NeoX half-split RoPE inv_freq (`exp(-2 * half * ROPE_INV_STEP)`).
pub const ROPE_INV_STEP_500K: f32 = 0.102_519_28;
pub const RMS_NORM_EPS: f32 = 1e-5;
pub const POST_NORM_EPS: f32 = 1e-8;
/// `3.87 / sqrt(128.0)` (`qk_scale_factor * head_dim**-0.5`).
pub const QK_ATTN_SCALE: f32 = 0.342_062_9;
/// `QK_ATTN_SCALE * log2(e)` for base-2 online softmax (`native_exp2`).
pub const QK_ATTN_SCALE_LOG2E: f32 = 0.493_492_45;
/// `1 / sqrt(6656 / 256) = 1 / sqrt(26)`.
pub const OUTPUT_MULTIPLIER: f32 = 0.196_116_14;
pub const LOGIT_SOFTCAP: f32 = 20.0;

pub const BOS_TOKEN_ID: u32 = 200_000;
pub const EOS_TOKEN_ID: u32 = 200_001;
pub const EOM_TOKEN_ID: u32 = 200_007;
pub const EOT_TOKEN_ID: u32 = 200_008;
pub const PAD_TOKEN_ID: u32 = 200_018;

/// Maximum tokens processed in one prefill micro-batch (`scratch` sized for `128`).
pub const MAX_PREFILL_BATCH: usize = 128;
/// Default lossless BF16 KV context length on 24 GiB B60 (`1.625 GiB` Global + `78 MiB` SWA).
pub const DEFAULT_MAX_SEQ_LEN: u32 = 131_072;
/// Per-token lossless BF16 KV row bytes (`K[256] + V[256]` BF16 = `1,024 B`).
pub const KV_ROW_BYTES: usize = 2 * KV_DIM * 2;
/// Total SWA-2048 BF16 KV bytes across all 39 SWA layers (`78.0 MiB`, rounded up to `80 MiB`).
pub const SWA_KV_BYTES: u64 = 80 * 1024 * 1024;
/// Stage-1 LM head grid size (`512` WGs x `8` SGs = `4,096` subgroups covering 202,048 vocab rows).
pub const LM_HEAD_GRID: u32 = 512;

// ---------------------------------------------------------------------------
// Unified 24 GiB B60 / 32 GiB B70 VRAM & PPGTT VA layout (all 2 MiB aligned)
// ---------------------------------------------------------------------------

/// `16 MiB` descriptor ring inside the `256 MiB` non-ReBAR BAR2 CPU window.
pub const VRAM_DESC_RING_BASE: u64 = 0x0200_0000;
pub const DESC_RING_BYTES: usize = 16 * 1024 * 1024;
pub const GPU_VA_DESC_RING_BASE: u64 = 0x0000_0006_0000_0000;

/// Up to `16.5 GiB` weights arena starting at `64 MiB` (`16.34 GiB` CHGL4NV4 v1 fits cleanly).
pub const VRAM_WEIGHTS_BASE: u64 = 0x0400_0000;
pub const WEIGHTS_ARENA_MAX_BYTES: u64 = 16 * 1024 * 1024 * 1024 + 512 * 1024 * 1024;
pub const GPU_VA_WEIGHTS_BASE: u64 = 0x0000_0008_0000_0000;

/// `64 MiB` activation scratch arena starting at `17.0 GiB` (holds `B <= 128` prefill buffers).
pub const VRAM_SCRATCH_BASE: u64 = 0x0000_0004_4000_0000;
pub const SCRATCH_ARENA_BYTES: usize = 64 * 1024 * 1024;
pub const GPU_VA_SCRATCH_BASE: u64 = 0x0000_000E_0000_0000;

/// Lossless BF16 KV arena starting at `17.0625 GiB` (`80 MiB` SWA + up to `1.625 GiB` Global = `128K` ctx).
pub const VRAM_KV_BASE: u64 = 0x0000_0004_4400_0000;
pub const GPU_VA_KV_BASE: u64 = 0x0000_0010_0000_0000;

/// Minimum usable VRAM required (`19.5 GiB` — leaves `~4.4 GiB` headroom on a 24 GiB Arc Pro B60!).
pub const MIN_USABLE_VRAM_BYTES: u64 = 19 * 1024 * 1024 * 1024 + 512 * 1024 * 1024;

/// Maximum `ivshmem` bulk payload per transfer (`64 MiB` ivshmem minus `1 MiB` IPC header/rings).
pub const GLIMMER_BULK_MAX: usize = 60 * 1024 * 1024;

/// `CcsRuntime` kernel ISA slots (`0..12`, fits inside `MAX_KERNEL_SLOTS = 32`).
pub mod kslot {
    pub const EMBED_LOOKUP: usize = 0;
    pub const RMS_NORM: usize = 1;
    pub const POST_ADD_PRE_NORM: usize = 2;
    pub const NVFP4_MATVEC: usize = 3;
    pub const NVFP4_GEMM_PREFILL: usize = 4;
    pub const SWIGLU: usize = 5;
    pub const QK_NORM_ROPE_KV: usize = 6;
    pub const GQA_SPLITK_PART: usize = 7;
    pub const GQA_REDUCE_GATE: usize = 8;
    pub const GQA_PREFILL: usize = 9;
    pub const LM_HEAD_PART: usize = 10;
    pub const LM_HEAD_REDUCE: usize = 11;
    pub const COUNT: usize = 12;
}

/// Scratch arena sub-offsets (relative to `VRAM_SCRATCH_BASE` / `GPU_VA_SCRATCH_BASE`, 64 MiB total).
pub mod scratch {
    /// Input token IDs `[128]` u32 (`512 B`).
    pub const TOK_IDS: u64 = 0x0000_0000;
    /// Output sampled token ID `[1]` u32 + logit `[1]` f32 (`64 B`).
    pub const OUT_TOK: u64 = 0x0000_1000;
    pub const OUT_LOGIT: u64 = 0x0000_1004;
    /// Stage-1 LM head partials: `vals[512]` f32 + `ids[512]` u32 (`4 KiB`).
    pub const LM_PART_VALS: u64 = 0x0000_2000;
    pub const LM_PART_IDS: u64 = 0x0000_4000;
    /// Split-K GQA decode partial buffer: `[32 splits, 32 heads, 130]` f32 (`~532 KiB`).
    pub const GQA_PART: u64 = 0x0001_0000;
    /// Residual stream `[128, 6656]` f32 (`3.25 MiB` -> `4 MiB` slot).
    pub const RES: u64 = 0x0010_0000;
    /// Pre-normed hidden state `[128, 6656]` f32 (`4 MiB` slot).
    pub const NORM_OUT: u64 = 0x0050_0000;
    /// Attention/MLP delta `[128, 6656]` f32 (`4 MiB` slot).
    pub const DELTA: u64 = 0x0090_0000;
    /// Fused `[Q(4096), K(256), V(256), Gate(4096)]` `[128, 8704]` f32 (`4.25 MiB` -> `6 MiB` slot).
    pub const QKVG: u64 = 0x00D0_0000;
    /// Rotated Q `[128, 4096]` f32 (`2 MiB`).
    pub const Q_ROT: u64 = 0x0130_0000;
    /// Gated attention output `[128, 4096]` f32 (`2 MiB`).
    pub const ATTN_OUT: u64 = 0x0150_0000;
    /// Fused `[gate(19968), up(19968)]` `[128, 39936]` f32 (`19.5 MiB` -> `20 MiB` slot).
    pub const GATE_UP: u64 = 0x0170_0000;
    /// SwiGLU activation `[128, 19968]` f32 (`9.75 MiB` -> `10 MiB` slot; ends at `0x0350_0000` = `53 MiB`).
    pub const FFN_ACT: u64 = 0x02B0_0000;
}

/// `MsgType::TokenStep` sub-commands in `payload[0..4]`.
pub const CMD_HEALTH: u32 = 0;
/// Reset sequence position to `0` (`payload[4..8]` unused).
pub const CMD_RESET: u32 = 1;
/// Prefill `count` token IDs stored as `u32` LE in `ivshmem` bulk buffer.
/// `payload[4..8] = count`, `payload[8..12] = sample_last (0 or 1)`,
/// `payload[12..16] = inv_temp.to_bits()`, `payload[16..24] = rng_seed`.
/// Reply `ModelAck`: `payload[0..4] = sampled_tok`, `payload[4..8] = new_pos`, `payload[8..12] = dt_us`.
pub const CMD_PREFILL: u32 = 2;
/// Decode one token ID (`payload[4..8] = tok_id`, `payload[8..12] = inv_temp.to_bits()`,
/// `payload[12..20] = rng_seed`).
/// Reply `ModelAck`: `payload[0..4] = next_tok`, `payload[4..8] = new_pos`, `payload[8..12] = dt_us`.
pub const CMD_DECODE_STEP: u32 = 3;

// ---------------------------------------------------------------------------
// Exact `CHGL4NV4` v1 binary header (`7,288` bytes at file offset `0`)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GlimmerLayerOffsets {
    pub layer_kind: u32,
    pub kv_layer_idx: u32,
    pub w_qkvg_s2: f32,
    pub w_o_s2: f32,
    pub w_gu_s2: f32,
    pub w_down_s2: f32,
    pub in_norm: u64,
    pub post_attn_norm: u64,
    pub pre_ffn_norm: u64,
    pub post_ffn_norm: u64,
    pub w_qkvg_data: u64,
    pub w_qkvg_scale: u64,
    pub w_o_data: u64,
    pub w_o_scale: u64,
    pub w_gu_data: u64,
    pub w_gu_scale: u64,
    pub w_down_data: u64,
    pub w_down_scale: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GlimmerDfLayerOffsets {
    pub w_qkv_s2: f32,
    pub w_o_s2: f32,
    pub w_gu_s2: f32,
    pub w_down_s2: f32,
    pub in_norm: u64,
    pub post_attn_norm: u64,
    pub q_norm: u64,
    pub k_norm: u64,
    pub attn_conv_base: u64,
    pub attn_conv_proj: u64,
    pub mlp_conv_base: u64,
    pub mlp_conv_proj: u64,
    pub w_qkv_data: u64,
    pub w_qkv_scale: u64,
    pub w_o_data: u64,
    pub w_o_scale: u64,
    pub w_gu_data: u64,
    pub w_gu_scale: u64,
    pub w_down_data: u64,
    pub w_down_scale: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GlimmerDFlash2Offsets {
    pub present: u32,
    pub block_size: u32,
    pub mask_token_id: u32,
    pub selector_rank: u32,
    pub selector_top_k: u32,
    pub target_layers: [u32; DF_NUM_TAPS],
    pub fc_s2: f32,
    pub _pad: u32,
    pub fc_data: u64,
    pub fc_scale: u64,
    pub hidden_norm: u64,
    pub final_norm: u64,
    pub sel_hidden_proj: u64,
    pub sel_pred_codebook: u64,
    pub sel_succ_codebook: u64,
    pub layers: [GlimmerDfLayerOffsets; DF_NUM_LAYERS],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GlimmerHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub vocab_size: u32,
    pub num_layers: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub sliding_window: u32,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub eom_token_id: u32,
    pub eot_token_id: u32,
    pub rope_theta: f32,
    pub qk_scale_factor: f32,
    pub output_multiplier: f32,
    pub final_logit_softcapping: f32,
    pub rms_norm_eps: f32,
    pub post_norm_eps: f32,
    pub embed_s2: f32,
    pub lm_head_s2: f32,
    pub vram_file_off: u64,
    pub vram_total_bytes: u64,
    pub embed_file_off: u64,
    pub embed_total_bytes: u64,
    pub embed_data_off: u64,
    pub embed_scale_off: u64,
    pub final_norm_off: u64,
    pub lm_head_data_off: u64,
    pub lm_head_scale_off: u64,
    pub _reserved: [u64; 7],
    pub dflash2: GlimmerDFlash2Offsets,
    pub layers: [GlimmerLayerOffsets; NUM_LAYERS],
}

impl GlimmerHeader {
    pub const SIZE: usize = size_of::<Self>();

    pub fn from_bytes(bytes: &[u8]) -> Option<&Self> {
        if bytes.len() < Self::SIZE {
            return None;
        }
        if bytes[0..8] != MODEL_MAGIC {
            return None;
        }
        let ver = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
        if ver != MODEL_VERSION {
            return None;
        }
        // SAFETY: `GlimmerHeader` is `#[repr(C)]` POD, validated magic/version/len above.
        let hdr = unsafe { &*(bytes.as_ptr() as *const Self) };
        if hdr.num_layers == 0
            || hdr.num_layers as usize > NUM_LAYERS
            || hdr.hidden_size as usize != HIDDEN_SIZE
            || hdr.intermediate_size as usize != INTERMEDIATE_SIZE
            || hdr.vocab_size as usize != VOCAB_SIZE
        {
            return None;
        }
        Some(hdr)
    }
}

/// Compute Global-NoPE BF16 KV arena bytes for `max_seq_len` (2 MiB aligned).
#[inline]
pub const fn global_kv_bytes(max_seq_len: u32) -> u64 {
    let raw = (NUM_GLOBAL_LAYERS as u64) * (max_seq_len as u64) * (KV_ROW_BYTES as u64);
    raw.div_ceil(2 * 1024 * 1024) * (2 * 1024 * 1024)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chgl4nv4_header_size_and_24gib_b60_vram_layout() {
        assert_eq!(size_of::<GlimmerLayerOffsets>(), 120);
        assert_eq!(size_of::<GlimmerDfLayerOffsets>(), 144);
        assert_eq!(size_of::<GlimmerDFlash2Offsets>(), 824);
        assert_eq!(GlimmerHeader::SIZE, 7288);

        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        const HUGE_2M: u64 = 2 * MIB;

        // DESC_RING must stay inside the 256 MiB non-ReBAR BAR2 CPU aperture.
        assert!(VRAM_DESC_RING_BASE + DESC_RING_BYTES as u64 <= 256 * MIB);
        assert!(VRAM_DESC_RING_BASE + DESC_RING_BYTES as u64 <= VRAM_WEIGHTS_BASE);
        assert_eq!(VRAM_DESC_RING_BASE % HUGE_2M, 0);
        assert_eq!(VRAM_WEIGHTS_BASE % HUGE_2M, 0);
        assert_eq!(VRAM_SCRATCH_BASE % HUGE_2M, 0);
        assert_eq!(VRAM_KV_BASE % HUGE_2M, 0);
        assert!(VRAM_WEIGHTS_BASE + WEIGHTS_ARENA_MAX_BYTES <= VRAM_SCRATCH_BASE);
        assert!(VRAM_SCRATCH_BASE + SCRATCH_ARENA_BYTES as u64 <= VRAM_KV_BASE);

        // Full 128K lossless BF16 KV + 16.34 GiB CHGL4NV4 fits well below 24 GiB B60 usable VRAM!
        let kv_end = VRAM_KV_BASE + SWA_KV_BYTES + global_kv_bytes(DEFAULT_MAX_SEQ_LEN);
        assert!(kv_end <= 20 * GIB);
        assert!(MIN_USABLE_VRAM_BYTES <= 23 * GIB);
    }
}

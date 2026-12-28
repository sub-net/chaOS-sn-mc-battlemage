#![no_std]

//! `#![no_std]` Meta Muse Glimmer 1.5 30B NVFP4 (`CHGL4NV4` v1) binary model header,
//! unified 24 GiB B60 / 32 GiB B70 VRAM layout (works with or without ReBAR), and
//! `ivshmem-plain` RPC protocol shared between `b70-glimmer-unikernel` and `b70-glimmer-proxy`.
//!
//! Binary-compatible with the `CHGL4NV4` v1 `.chaosbin` packed by `tools/pack_glimmer_nvfp4.py`
//! (shared across `chaOS-sn-mc-blackwell`, `chaOS-sn-mc-ampere`, and `chaOS-sn-mc-battlemage`).

use core::mem::size_of;

pub const MODEL_MAGIC: [u8; 8] = *b"CHGL4NV4";
pub const MODEL_MAGIC_RCO: [u8; 8] = *b"CHGL3RCO";
pub const MODEL_VERSION: u32 = 1;
pub const FLAG_HAS_DFLASH2: u32 = 1 << 0;

/// Compact mixed-precision GGML quant type IDs used inside `CHGL3RCO` (`0..13`).
pub mod rco_qtype {
    pub const Q8_0: u32 = 0;
    pub const Q4_K: u32 = 1;
    pub const IQ4_XS: u32 = 2;
    pub const IQ3_S: u32 = 3;
    pub const Q3_K: u32 = 4;
    pub const IQ3_XXS: u32 = 5;
    pub const Q2_K: u32 = 6;
    pub const IQ2_S: u32 = 7;
    pub const IQ2_XS: u32 = 8;
    pub const Q2_0: u32 = 9;
    pub const IQ2_XXS: u32 = 10;
    pub const IQ1_M: u32 = 11;
    pub const IQ1_S: u32 = 12;
    pub const COUNT: usize = 13;

    /// Exact bytes per 256 weights in `Tile16x256` SOA layout (zero padding).
    pub const fn bytes_per_256(qt: u32) -> u64 {
        match qt {
            Q8_0 => 272,
            Q4_K => 144,
            IQ4_XS => 136,
            IQ3_S | Q3_K => 110,
            IQ3_XXS => 98,
            Q2_K => 84,
            IQ2_S => 82,
            IQ2_XS => 74,
            Q2_0 => 72,
            IQ2_XXS => 66,
            IQ1_M => 56,
            IQ1_S => 50,
            _ => 0,
        }
    }

    pub const fn name(qt: u32) -> &'static str {
        match qt {
            Q8_0 => "Q8_0",
            Q4_K => "Q4_K",
            IQ4_XS => "IQ4_XS",
            IQ3_S => "IQ3_S",
            Q3_K => "Q3_K",
            IQ3_XXS => "IQ3_XXS",
            Q2_K => "Q2_K",
            IQ2_S => "IQ2_S",
            IQ2_XS => "IQ2_XS",
            Q2_0 => "Q2_0",
            IQ2_XXS => "IQ2_XXS",
            IQ1_M => "IQ1_M",
            IQ1_S => "IQ1_S",
            _ => "UNKNOWN",
        }
    }
}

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
/// Physical ring slots per SWA layer (`4096` = `2 * SWA_WINDOW`), eliminating ring-wrap aliasing
/// during `B <= 128` prefill/speculative verify AND providing a 2,048-token rollback window for KV prefix caching.
pub const SWA_RING_SLOTS: usize = 4096;

pub const DF_NUM_LAYERS: usize = 5;
pub const DF_NUM_TAPS: usize = 5;
pub const DF_BLOCK_SIZE: usize = 16;
pub const DF_NUM_DRAFTS: usize = DF_BLOCK_SIZE - 1;
pub const DF_Q_HEADS: usize = 32;
pub const DF_KV_HEADS: usize = 8;
pub const DF_Q_DIM: usize = DF_Q_HEADS * HEAD_DIM; // 4,096
pub const DF_KV_DIM: usize = DF_KV_HEADS * HEAD_DIM; // 1,024
pub const DF_QKV_DIM: usize = DF_Q_DIM + 2 * DF_KV_DIM; // 6,144
pub const DF_CONV_GROUPS: usize = HIDDEN_SIZE / 16; // 416
pub const DF_CONV_PROJ_DIM: usize = DF_CONV_GROUPS * 4; // 1,664
/// Physical DFlash-2 ring slots (`4096` = `2 * SWA_WINDOW`) for alias-free prefix caching.
pub const DF_KV_RING_SLOTS: usize = 4096;
/// Lossless BF16 DFlash-2 KV ring bytes across 5 layers x 4096 rows x (K[1024]+V[1024]) BF16 (`80 MiB`).
pub const DF_KV_RING_LAYER_BYTES: u64 = (DF_KV_RING_SLOTS * 2 * DF_KV_DIM * 2) as u64; // 16 MiB
pub const DF_KV_RING_BYTES: u64 = (DF_NUM_LAYERS as u64) * DF_KV_RING_LAYER_BYTES; // 80 MiB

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
/// Maximum independent lossless BF16 KV cache slots (`4 x 128K` on 32 GiB B70, `3 x 128K` on 24 GiB B60).
pub const MAX_KV_SLOTS: usize = 4;
/// Default lossless BF16 KV context length per slot (`1.86 GiB` per 128K slot).
pub const DEFAULT_MAX_SEQ_LEN: u32 = 131_072;
/// Default Q8_0 Global KV context length per slot when `bmg_kv_q8=1` (`1.91 GiB` per 256K slot -> `4 x 256K = 1M` on B70!).
pub const DEFAULT_MAX_SEQ_LEN_Q8: u32 = 262_144;
/// Per-token lossless BF16 KV row bytes (`K[256] + V[256]` BF16 = `1,024 B`).
pub const KV_ROW_BYTES: usize = 2 * KV_DIM * 2;
/// Per-token Q8_0 Global KV row bytes (`K[256] + V[256]` i8 = `512 B` + `4` f32 scales = `16 B` = `528 B`, 48.4% less DRAM).
pub const KV_ROW_BYTES_Q8: usize = 2 * KV_DIM + 4 * 4;
/// Total SWA-2048 BF16 KV bytes across all 39 SWA layers x 4096 ring slots (`156.0 MiB`, rounded up to `160 MiB`).
pub const SWA_KV_BYTES: u64 = 160 * 1024 * 1024;
/// Stage-1 LM head grid size (`256` WGs x `16` SGs x `4` rows = `16,384` rows/iter over 202,048 vocab).
pub const LM_HEAD_GRID: u32 = 256;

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
/// Dual-VA PPGTT alias of `VRAM_WEIGHTS_BASE` mapped with `PAT_IDX_VRAM_UC` (`l3_cached = false`)
/// so 1-use `M <= 16` decode/verify, DFlash-2, and LM-head weight sweeps bypass B70/B60 L2 cache
/// instead of evicting hot KV cache, activations, and FP16 codebook LUTs.
pub const GPU_VA_WEIGHTS_UC_BASE: u64 = 0x0000_0018_0000_0000;

/// `128 MiB` activation & DFlash-2 scratch arena starting at `17.0 GiB`.
pub const VRAM_SCRATCH_BASE: u64 = 0x0000_0004_4000_0000;
pub const SCRATCH_ARENA_BYTES: usize = 128 * 1024 * 1024;
pub const GPU_VA_SCRATCH_BASE: u64 = 0x0000_000E_0000_0000;

/// Lossless BF16 KV arena starting at `17.125 GiB` (`80 MiB` SWA + `40 MiB` DFlash-2 ring + Global `128K` ctx).
pub const VRAM_KV_BASE: u64 = 0x0000_0004_4800_0000;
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
    pub const NVFP4_GATE_UP_SWIGLU: usize = 12;
    pub const NVFP4_GEMM_PREFILL_256: usize = 13;
    pub const NVFP4_GEMM_M16: usize = 14;
    pub const DF_TAP_COPY: usize = 15;
    pub const DF_CONV2_PROJ_PRE: usize = 16;
    pub const DF_CONV2_APPLY: usize = 17;
    pub const DF_CONV2_POST_ADD_NORM: usize = 18;
    pub const DF_QK_ROPE_RING: usize = 19;
    pub const DF_WINDOW_GQA: usize = 20;
    pub const LM_HEAD_M16_PART: usize = 21;
    pub const LM_HEAD_M16_REDUCE: usize = 22;
    pub const DF_HIDDEN_PROJ: usize = 23;
    pub const DF_PAIR_SCORES: usize = 24;
    pub const DF_SELECT_WALK: usize = 25;
    pub const F32_TO_F16: usize = 26;
    pub const NVFP4_M16_GATE_UP_SWIGLU: usize = 27;
    pub const REPACK_NVFP4_TILE16: usize = 28;
    pub const NVFP4_GEMM_M16_256: usize = 29;
    pub const GQA_M16_XMX: usize = 30;
    pub const NVFP4_PREFILL_GATE_UP_SWIGLU: usize = 31;
    pub const NVFP4_COUNT: usize = 32;
    // `CHGL3RCO` (GSQ-RCO mixed-precision GGML) kernel slots (`32..74`, fits inside `MAX_KERNEL_SLOTS = 96`).
    pub const RCO_EMBED_BF16: usize = 32;
    pub const RCO_MATVEC_BASE: usize = 33; // 13 slots: 33..46
    pub const RCO_M16_BASE: usize = 46;    // 13 slots: 46..59
    pub const RCO_LM_HEAD_PART: usize = 59;
    pub const RCO_LM_HEAD_M16_PART: usize = 60;
    pub const RCO_M64_BASE: usize = 61;    // 13 slots: 61..74 (256-GRF M=64 prefill)
    pub const RCO_LM_IQ4XS_TO_Q2: usize = 74;
    pub const RCO_LM_Q2_SCREEN_B1: usize = 75;
    pub const RCO_LM_Q2_SCREEN_M16: usize = 76;
    pub const RCO_LM_RESCORE_IQ4XS: usize = 77;
    /// Optional 256-GRF `Q_TILE=128, K_TILE=32` pipelined native BF16 XMX GQA prefill + Split-K.
    pub const GQA_M128_XMX: usize = 78;
    /// Optional Q8_0 Global-NoPE KV cache + hardware `dp4a` attention kernels (`bmg_kv_q8=1`).
    pub const QK_NORM_ROPE_KV_Q8: usize = 79;
    pub const GQA_SPLITK_PART_Q8: usize = 80;
    pub const GQA_M16_XMX_Q8: usize = 81;
    pub const GQA_M128_XMX_Q8: usize = 82;
    /// Verify-16 ZE + PASTree draft tree builder (`gl_df_tree_build.cl`) and 1-dispatch KV/tap compactor (`gl_tree_kv_compact.cl`).
    pub const DF_TREE_BUILD: usize = 83;
    pub const TREE_KV_COMPACT: usize = 84;
    pub const COUNT: usize = 85;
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
    /// Fused `[Q(4096), K(256), V(256), Gate(4096)]` `[sk<=13, 16, 8704]` (`6.91 MiB`) or `[128, 8704]` (`4.25 MiB`) -> `10 MiB` slot (`0x0090_0000..0x0130_0000`).
    pub const QKVG: u64 = 0x0090_0000;
    /// Rotated Q `[128, 4096]` f32 (`2 MiB`).
    pub const Q_ROT: u64 = 0x0130_0000;
    /// Gated attention output `[128, 4096]` f32 (`2 MiB`).
    pub const ATTN_OUT: u64 = 0x0150_0000;
    /// Fused `[gate(19968), up(19968)]` `[128, 39936]` f32 (`19.5 MiB` -> `20 MiB` slot).
    pub const GATE_UP: u64 = 0x0170_0000;
    /// SwiGLU activation `[128, 19968]` f32 (`9.75 MiB` -> `10 MiB` slot; ends at `0x0350_0000` = `53 MiB`).
    pub const FFN_ACT: u64 = 0x02B0_0000;
    /// Split-K delta partial buffer `[3, 128, 6656]` f32 (`9.75 MiB`; `0x0350_0000 .. 0x03EC_0000` < `64 MiB`).
    pub const SPLIT_DELTA: u64 = 0x0350_0000;

    // DFlash-2 scratch buffers (`64 MiB .. 128 MiB` inside 128 MiB scratch arena).
    /// Target residual taps `[128, 5 * 6656]` f32 (`16.25 MiB` -> `18 MiB` slot).
    pub const DF_TAPS: u64 = 0x0400_0000;
    /// Split-K `fc` partial output `[5, 16, 6656]` f32 (`2.03 MiB`) or prefill `[128, 6656]` (`3.25 MiB`).
    pub const DF_CTX_SPLIT: u64 = 0x0520_0000;
    /// Hidden-normed DFlash-2 context `[128, 6656]` f32 (`3.25 MiB` -> `4 MiB` slot).
    pub const DF_CTX: u64 = 0x0560_0000;
    /// Draft block residual `[16, 6656]` f32 (`416 KiB` -> `1 MiB` slot).
    pub const DF_X: u64 = 0x05A0_0000;
    /// Draft block normed `[16, 6656]` f32 (`1 MiB` slot).
    pub const DF_XN: u64 = 0x05B0_0000;
    /// Conv2 Split-K partials `[2, 16, 1664]` f32 (`1 MiB` slot).
    pub const DF_CONV_PART: u64 = 0x05C0_0000;
    /// Conv2 reduced coeffs `[16, 1664]` f32 (`1 MiB` slot).
    pub const DF_CONV_COEFF: u64 = 0x05D0_0000;
    /// Conv2 side-0 output `[16, 6656]` f32 (`1 MiB` slot).
    pub const DF_CONV_OUT: u64 = 0x05E0_0000;
    /// DFlash-2 QKV projection (`[128, 2048]` commit or `[16, 6144]` draft; `4 MiB` slot).
    pub const DF_QKV: u64 = 0x05F0_0000;
    /// DFlash-2 rotated Q `[16, 4096]` f32 (`1 MiB` slot).
    pub const DF_Q_ROT: u64 = 0x0630_0000;
    /// DFlash-2 block K `[16, 1024]` f32 (`1 MiB` slot).
    pub const DF_K_BLK: u64 = 0x0640_0000;
    /// DFlash-2 block V `[16, 1024]` f32 (`1 MiB` slot).
    pub const DF_V_BLK: u64 = 0x0650_0000;
    /// DFlash-2 attention output `[16, 4096]` f32 (`1 MiB` slot).
    pub const DF_ATTN_OUT: u64 = 0x0660_0000;
    /// DFlash-2 MLP gate_up `[16, 39936]` f32 (`2.44 MiB` -> `4 MiB` slot).
    pub const DF_GATE_UP: u64 = 0x0670_0000;
    /// DFlash-2 MLP SwiGLU act `[16, 19968]` f32 (`1.22 MiB` -> `2 MiB` slot).
    pub const DF_FFN_ACT: u64 = 0x06B0_0000;
    /// Batched LM head partials: vals `[16, 256, 16]` f32 (`1 MiB`) + ids (`1 MiB`).
    pub const DF_LM_PART_VALS: u64 = 0x06D0_0000;
    pub const DF_LM_PART_IDS: u64 = 0x06E0_0000;
    /// CandidateSelector top-16 vals/ids `[15, 16]`, sel_h `[15, 256]`, pair scores `[15, 16, 16]`.
    pub const DF_CAND_VALS: u64 = 0x06F0_0000;
    pub const DF_CAND_IDS: u64 = 0x06F1_0000;
    pub const DF_SEL_H: u64 = 0x06F2_0000;
    pub const DF_PAIR_SCORES: u64 = 0x06F3_0000;
    /// Draft token IDs `[16]` u32 (`draft_ids[0] = anchor`, `draft_ids[1..16] = 15 drafts`).
    pub const DF_DRAFT_IDS: u64 = 0x06F4_0000;
    /// Target verified token IDs `[16]` u32.
    pub const DF_VERIFY_TOKS: u64 = 0x06F5_0000;
    /// Pre-expanded FP16 GGML codebook LUTs (`66 KiB`, `0x06F6_0000 .. 0x06F7_0800`) for zero-SLM L1 reads.
    pub const RCO_TABLES_FP16: u64 = 0x06F6_0000;
    /// Verify-16 ZE + PASTree draft tree metadata (`u32[16]` each, `0x06F8_0000 .. 0x06F8_0400`).
    pub const DF_TREE_PARENT: u64 = 0x06F8_0000;
    pub const DF_TREE_DEPTH: u64 = 0x06F8_0100;
    pub const DF_TREE_ANC_MASK: u64 = 0x06F8_0200;
    pub const DF_TREE_ACC_MAP: u64 = 0x06F8_0300;
    /// Packed FP16 activation staging (`[128, 33280]` max = `8.13 MiB`; `0x0700_0000 .. 0x07E0_0000` = `14 MiB`).
    pub const X_F16: u64 = 0x0700_0000;
    /// Per-slot generated token counts `u8[202048]` (`256 KiB` stride x `MAX_KV_SLOTS` = `1 MiB`, `0x07E0_0000 .. 0x07F0_0000`).
    pub const TOKEN_COUNTS: u64 = 0x07E0_0000;
    pub const TOKEN_COUNTS_STRIDE: u64 = 0x0004_0000;

    #[inline]
    pub const fn token_counts_off(slot: usize) -> u64 {
        TOKEN_COUNTS + (slot as u64) * TOKEN_COUNTS_STRIDE
    }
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
/// Run a single-layer + LM-head micro-benchmark (`payload[4..8] = prefill_m`, e.g. 120) and print
/// exact per-kernel microseconds + effective GB/s & TFLOPS to serial console.
pub const CMD_BENCH: u32 = 4;
/// DFlash-2 `B=16` speculative decode step (`payload[4..8] = anchor_tok`,
/// `payload[8..12] = inv_temp.to_bits()`, `payload[12..20] = rng_seed`,
/// `payload[20..24] = max_emit (1..=16)`).
/// Reply `ModelAck`: `payload[0..4] = accept_cnt (1..=16)`, `payload[4..8] = new_pos`,
/// `payload[8..12] = dt_us`; emitted token IDs (`u32[accept_cnt]`) written to `ivshmem` bulk buffer!
pub const CMD_DECODE_SPEC: u32 = 5;
/// Rewind sequence position to `new_pos` (`payload[4..8]`) for lossless KV prefix caching.
/// Unikernel verifies SWA-2048 + DFlash-2 4096-slot ring integrity; if safe, sets `seq_pos = new_pos`
/// and replies `ModelAck` with `payload[0..4] = 1`, `payload[4..8] = new_pos`. Otherwise falls back
/// to a full reset (`seq_pos = 0`) and replies `payload[0..4] = 0`, `payload[4..8] = 0`.
pub const CMD_TRUNCATE: u32 = 6;
/// Configure GPU Stage-2 sampling (`top_k`, `top_p`, `min_p`, `presence_penalty`, `frequency_penalty`)
/// and optionally zero `TOKEN_COUNTS` (`reset_counts = 1`) for a new generation.
pub const CMD_SET_SAMPLING: u32 = 7;
/// Switch active KV cache slot (`payload[4..8] = slot_id` in `0..num_kv_slots`) in O(1) with zero DMA.
/// Reply `ModelAck`: `payload[0..4] = active_slot`, `payload[4..8] = num_kv_slots`,
/// `payload[8..12] = seq_pos`, `payload[12..16] = max_seq_len`.
pub const CMD_SELECT_SLOT: u32 = 8;
/// Multi-slot continuous-batching decode / speculative-verify step (`payload[4..8] = n_users` in `1..=MAX_KV_SLOTS`).
/// Bulk input (`n_users * 64 B`): `[BatchSlotReq; n_users]`.
/// Reply `ModelAck`: `payload[0..4] = n_users`, `payload[4..8] = dt_us`;
/// Bulk output (`n_users * 72 B`): `[BatchSlotResp; n_users]`.
pub const CMD_DECODE_SPEC_BATCH: u32 = 9;

pub const BATCH_SLOT_REQ_BYTES: usize = 64;
pub const BATCH_SLOT_RESP_BYTES: usize = 72;
pub const BATCH_FLAG_USE_SPEC: u32 = 1 << 0;

/// Per-user input record for `CMD_DECODE_SPEC_BATCH` (`64` bytes LE).
#[derive(Debug, Clone, Copy, Default)]
pub struct BatchSlotReq {
    pub slot_idx: u32,
    pub anchor_tok: u32,
    pub max_emit: u32,
    pub inv_temp: f32,
    pub sampling: SamplingConfig,
    pub flags: u32,
    pub rng_seed: u64,
}

impl BatchSlotReq {
    pub fn to_bytes(&self, out: &mut [u8; BATCH_SLOT_REQ_BYTES]) {
        out.fill(0);
        out[0..4].copy_from_slice(&self.slot_idx.to_le_bytes());
        out[4..8].copy_from_slice(&self.anchor_tok.to_le_bytes());
        out[8..12].copy_from_slice(&self.max_emit.to_le_bytes());
        out[12..16].copy_from_slice(&self.inv_temp.to_bits().to_le_bytes());
        out[16..20].copy_from_slice(&self.sampling.top_k.to_le_bytes());
        out[20..24].copy_from_slice(&self.sampling.top_p.to_bits().to_le_bytes());
        out[24..28].copy_from_slice(&self.sampling.min_p.to_bits().to_le_bytes());
        out[28..32].copy_from_slice(&self.sampling.presence_penalty.to_bits().to_le_bytes());
        out[32..36].copy_from_slice(&self.sampling.frequency_penalty.to_bits().to_le_bytes());
        out[36..40].copy_from_slice(&self.flags.to_le_bytes());
        out[40..48].copy_from_slice(&self.rng_seed.to_le_bytes());
    }

    pub fn from_bytes(raw: &[u8]) -> Self {
        let u32_at = |o: usize| u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
        let u64_at = |o: usize| {
            u64::from_le_bytes([
                raw[o], raw[o + 1], raw[o + 2], raw[o + 3],
                raw[o + 4], raw[o + 5], raw[o + 6], raw[o + 7],
            ])
        };
        Self {
            slot_idx: u32_at(0),
            anchor_tok: u32_at(4),
            max_emit: u32_at(8),
            inv_temp: f32::from_bits(u32_at(12)),
            sampling: SamplingConfig {
                top_k: u32_at(16),
                top_p: f32::from_bits(u32_at(20)),
                min_p: f32::from_bits(u32_at(24)),
                presence_penalty: f32::from_bits(u32_at(28)),
                frequency_penalty: f32::from_bits(u32_at(32)),
            },
            flags: u32_at(36),
            rng_seed: u64_at(40),
        }
    }
}

/// Per-user output record for `CMD_DECODE_SPEC_BATCH` (`72` bytes LE).
#[derive(Debug, Clone, Copy, Default)]
pub struct BatchSlotResp {
    pub acc: u32,
    pub new_pos: u32,
    pub tokens: [u32; DF_BLOCK_SIZE],
}

impl BatchSlotResp {
    pub fn to_bytes(&self, out: &mut [u8; BATCH_SLOT_RESP_BYTES]) {
        out[0..4].copy_from_slice(&self.acc.to_le_bytes());
        out[4..8].copy_from_slice(&self.new_pos.to_le_bytes());
        for i in 0..DF_BLOCK_SIZE {
            out[8 + i * 4..12 + i * 4].copy_from_slice(&self.tokens[i].to_le_bytes());
        }
    }

    pub fn from_bytes(raw: &[u8]) -> Self {
        let u32_at = |o: usize| u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
        let mut tokens = [0u32; DF_BLOCK_SIZE];
        for i in 0..DF_BLOCK_SIZE {
            tokens[i] = u32_at(8 + i * 4);
        }
        Self {
            acc: u32_at(0),
            new_pos: u32_at(4),
            tokens,
        }
    }
}

/// GPU Stage-2 sampling configuration shared across `CHGL4NV4` and `CHGL3RCO`.
#[derive(Debug, Clone, Copy, Default)]
pub struct SamplingConfig {
    pub top_k: u32,
    pub top_p: f32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
}

impl SamplingConfig {
    pub const GREEDY: Self = Self {
        top_k: 64,
        top_p: 0.95,
        min_p: 0.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
    };

    #[inline]
    pub fn has_penalties(&self) -> bool {
        self.presence_penalty != 0.0 || self.frequency_penalty != 0.0
    }
}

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

/// Compute Global-NoPE Q8_0 KV arena bytes for `max_seq_len` (2 MiB aligned).
#[inline]
pub const fn global_kv_bytes_q8(max_seq_len: u32) -> u64 {
    let raw = (NUM_GLOBAL_LAYERS as u64) * (max_seq_len as u64) * (KV_ROW_BYTES_Q8 as u64);
    raw.div_ceil(2 * 1024 * 1024) * (2 * 1024 * 1024)
}

/// Total lossless BF16 KV bytes for one full slot (SWA-2048 4096-ring + DFlash-2 4096-ring + Global `max_seq_len`).
#[inline]
pub const fn kv_slot_bytes(max_seq_len: u32) -> u64 {
    SWA_KV_BYTES + DF_KV_RING_BYTES + global_kv_bytes(max_seq_len)
}

/// Total KV bytes for one slot with Q8_0 Global layers (SWA-2048 + DFlash-2 remain lossless BF16).
#[inline]
pub const fn kv_slot_bytes_q8(max_seq_len: u32) -> u64 {
    SWA_KV_BYTES + DF_KV_RING_BYTES + global_kv_bytes_q8(max_seq_len)
}

// ---------------------------------------------------------------------------
// Exact `CHGL3RCO` v1 binary header (`9,784` bytes at file offset `0`)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RcoMatrixDesc {
    pub off: u64,
    pub qtype: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RcoLayerOffsets {
    pub layer_kind: u32,
    pub kv_layer_idx: u32,
    pub in_norm: u64,
    pub post_attn_norm: u64,
    pub pre_ffn_norm: u64,
    pub post_ffn_norm: u64,
    pub w_q: RcoMatrixDesc,
    pub w_k: RcoMatrixDesc,
    pub w_v: RcoMatrixDesc,
    pub w_gate: RcoMatrixDesc,
    pub w_o: RcoMatrixDesc,
    pub w_ffn_gate: RcoMatrixDesc,
    pub w_ffn_up: RcoMatrixDesc,
    pub w_down: RcoMatrixDesc,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RcoHeader {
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
    pub lm_head_qtype: u32,
    pub _pad0: u32,
    pub vram_file_off: u64,
    pub vram_total_bytes: u64,
    pub embed_off: u64,
    pub final_norm_off: u64,
    pub lm_head_off: u64,
    pub tables_off: u64,
    pub _reserved: [u64; 10],
    pub dflash2: GlimmerDFlash2Offsets,
    pub layers: [RcoLayerOffsets; NUM_LAYERS],
}

impl RcoHeader {
    pub const SIZE: usize = size_of::<Self>();

    pub fn from_bytes(bytes: &[u8]) -> Option<&Self> {
        if bytes.len() < Self::SIZE {
            return None;
        }
        if bytes[0..8] != MODEL_MAGIC_RCO {
            return None;
        }
        let ver = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
        if ver != MODEL_VERSION {
            return None;
        }
        // SAFETY: `RcoHeader` is `#[repr(C)]` POD, validated magic/version/len above.
        let hdr = unsafe { &*(bytes.as_ptr() as *const Self) };
        if hdr.num_layers == 0
            || hdr.num_layers as usize > NUM_LAYERS
            || hdr.hidden_size as usize != HIDDEN_SIZE
            || hdr.intermediate_size as usize != INTERMEDIATE_SIZE
            || hdr.vocab_size as usize != VOCAB_SIZE
            || hdr.lm_head_qtype as usize >= rco_qtype::COUNT
        {
            return None;
        }
        Some(hdr)
    }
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
        assert_eq!(size_of::<RcoMatrixDesc>(), 16);
        assert_eq!(size_of::<RcoLayerOffsets>(), 168);
        assert_eq!(RcoHeader::SIZE, 9784);
        assert!(RcoHeader::SIZE <= 16384);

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

        // 3 full 128K lossless BF16 KV slots fit on 24 GiB B60 (24,464 MiB usable); 4 slots fit on 32 GiB B70.
        let one_slot = kv_slot_bytes(DEFAULT_MAX_SEQ_LEN);
        assert_eq!(one_slot, 1904 * MIB);
        assert!(VRAM_KV_BASE + 3 * one_slot <= 24_464 * MIB);
        assert!(VRAM_KV_BASE + (MAX_KV_SLOTS as u64) * one_slot <= 32_656 * MIB);

        // With `bmg_kv_q8=1` (528 B/row global KV): 3 x 256K (768K) fits 24 GiB B60; 4 x 256K (1M!) fits 32 GiB B70.
        let one_slot_q8 = kv_slot_bytes_q8(DEFAULT_MAX_SEQ_LEN_Q8);
        assert_eq!(one_slot_q8, 1956 * MIB);
        assert!(VRAM_KV_BASE + 3 * one_slot_q8 <= 24_464 * MIB);
        assert!(VRAM_KV_BASE + (MAX_KV_SLOTS as u64) * one_slot_q8 <= 32_656 * MIB);
        assert!(MIN_USABLE_VRAM_BYTES <= 23 * GIB);
        assert!(scratch::X_F16 + (MAX_PREFILL_BATCH as u64) * (5 * HIDDEN_SIZE as u64) * 2 <= scratch::TOKEN_COUNTS);
        assert!(scratch::token_counts_off(MAX_KV_SLOTS) <= SCRATCH_ARENA_BYTES as u64);
    }
}

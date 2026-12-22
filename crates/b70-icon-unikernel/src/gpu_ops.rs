//! Typed Xe2 (`bmg_g21` / `bmg_g31`) GPU kernel dispatch helpers and VRAM activation arena map.

use chaos::bmg::ccs::{CcsError, CcsRuntime, ChainStep, DispatchParams};
use chaos::time;
use flux2_proto::{
    DESC_RING_BYTES, GPU_VA_ACT_BASE, GPU_VA_DESC_RING_BASE, VRAM_ACT_BASE, VRAM_DESC_RING_BASE,
    kslot,
};

pub const MAX_POLLS: u32 = 500_000_000;

/// Offsets inside the 2 GiB VRAM activation arena (`VRAM_ACT_BASE` / `GPU_VA_ACT_BASE`).
/// Note: `DESC_RING` moved to `VRAM_DESC_RING_BASE` (`0x0200_0000`, inside 256 MiB BAR2).
pub mod act {
    // Persistent per-request buffers
    pub const POS_EMBEDS: u64 = 0x0100_0000; // 16 MiB ([512, 7680] BF16)
    pub const NEG_EMBEDS: u64 = 0x0200_0000; // 16 MiB ([512, 7680] BF16)
    pub const REF_LATENTS: u64 = 0x0300_0000; // 16 MiB (3 x 4 MiB slots)
    pub const REF_SLOT_STRIDE: u64 = 0x0040_0000; // 4 MiB per ref slot
    pub const LATENTS_F32: u64 = 0x0400_0000; // 8 MiB
    pub const LATENTS_BF16: u64 = 0x0480_0000; // 4 MiB
    pub const POS_PRED: u64 = 0x04C0_0000; // 4 MiB
    pub const NEG_PRED: u64 = 0x0500_0000; // 4 MiB
    pub const ROPE_COS: u64 = 0x0540_0000; // 16 MiB
    pub const ROPE_SIN: u64 = 0x0640_0000; // 16 MiB
    pub const TEMB_BUF: u64 = 0x0740_0000; // 1 MiB: t_proj / temb / modulations
    // Sub-offsets inside TEMB_BUF (256-byte aligned, BF16):
    pub const T_PROJ: u64 = TEMB_BUF + 0x0000; // [1, 256] BF16
    pub const T_H1: u64 = TEMB_BUF + 0x1000; // [1, 3072] BF16
    pub const T_EMB: u64 = TEMB_BUF + 0x3000; // [1, 3072] BF16
    pub const T_EMB_SILU: u64 = TEMB_BUF + 0x5000; // [1, 3072] BF16
    pub const MOD_DBL_IMG: u64 = TEMB_BUF + 0x8000; // [1, 18432] BF16 (6 * 3072 * 2 = 36 KiB)
    pub const MOD_DBL_TXT: u64 = TEMB_BUF + 0x1_8000; // [1, 18432] BF16
    pub const MOD_SGL: u64 = TEMB_BUF + 0x2_8000; // [1, 9216] BF16
    pub const MOD_OUT: u64 = TEMB_BUF + 0x3_0000; // [1, 6144] BF16

    // Guidance stats & HiCache 3-anchor velocity history (fits in 0x0750_0000..0x07B4_0000 < SCRATCH)
    pub const CFG_STATS: u64 = 0x0750_0000; // 4 floats (16 B)
    pub const POS_HIST_0: u64 = 0x0754_0000; // 1 MiB (up to 4096 x 128 BF16)
    pub const POS_HIST_1: u64 = 0x0764_0000; // 1 MiB
    pub const POS_HIST_2: u64 = 0x0774_0000; // 1 MiB
    pub const NEG_HIST_0: u64 = 0x0784_0000; // 1 MiB
    pub const NEG_HIST_1: u64 = 0x0794_0000; // 1 MiB
    pub const NEG_HIST_2: u64 = 0x07A4_0000; // 1 MiB

    // Shared scratch base (1.875 GiB, used sequentially by Qwen3 / DiT / AlphaVAE)
    pub const SCRATCH: u64 = 0x0800_0000;

    // Qwen3-4B scratch (S=512, H=2560, FFN=9728)
    pub const Q_X: u64 = SCRATCH + 0x0000_0000;
    pub const Q_NORM: u64 = SCRATCH + 0x0080_0000;
    pub const Q_QKV: u64 = SCRATCH + 0x0100_0000;
    pub const Q_ATTN: u64 = SCRATCH + 0x0200_0000;
    pub const Q_PROJ: u64 = SCRATCH + 0x0280_0000;
    pub const Q_MLP_GU: u64 = SCRATCH + 0x0300_0000;
    pub const Q_MLP_ACT: u64 = SCRATCH + 0x0500_0000;

    // Flux2 DiT scratch (S_tot <= 12800)
    pub const D_LAT_IN: u64 = SCRATCH + 0x0000_0000; // 8 MiB
    pub const D_H: u64 = SCRATCH + 0x0100_0000; // 128 MiB ([txt, img] unified!)
    pub const D_H_NORM: u64 = SCRATCH + 0x0900_0000; // 128 MiB
    pub const D_QKV_MLP: u64 = SCRATCH + 0x1100_0000; // 768 MiB ([S_tot, 27648] or [S_tot, 9216] or [S_tot, 18432])
    pub const D_CAT: u64 = SCRATCH + 0x4100_0000; // 384 MiB ([S_tot, 12288])
    pub const D_TMP: u64 = SCRATCH + 0x5900_0000; // 128 MiB ([S_tot, 3072])
    pub const D_LORA_TMP: u64 = SCRATCH + 0x6100_0000; // 8 MiB ([S_tot, 32])

    // Dynamic INT8 W8A8 activation scratch (only used during DiT, disjoint from AlphaVAE & ConceptAttention)
    pub const D_ACT_I8: u64 = 0x6A00_0000; // 128 MiB ([S_tot, 9216] INT8)
    pub const D_ACT_SC: u64 = 0x7200_0000; // 1 MiB (per-token F32 activation scales)

    // AlphaVAE scratch (F32 NCHW, up to 512x512 or 1024x1024)
    pub const V_A: u64 = SCRATCH + 0x0000_0000; // 512 MiB
    pub const V_B: u64 = SCRATCH + 0x2000_0000; // 512 MiB
    pub const V_C: u64 = SCRATCH + 0x4000_0000; // 512 MiB
    pub const V_D: u64 = SCRATCH + 0x6000_0000; // 256 MiB (mid-block Q/K/V/O: 4 x 64 MiB)
    pub const V_Q: u64 = V_D + 0x0000_0000;
    pub const V_K: u64 = V_D + 0x0400_0000;
    pub const V_V: u64 = V_D + 0x0800_0000;
    pub const V_O: u64 = V_D + 0x0C00_0000;

    // ConceptAttention persistent + scratch buffers (top 128 MiB of 2 GiB arena: 0x7800_0000..0x7E60_0000)
    pub const CONCEPT_EMBEDS: u64 = 0x7800_0000; // 16 MiB ([512, 7680] BF16 from Qwen3 slot 2)
    pub const C_H: u64 = 0x7900_0000; // 2 MiB ([64, 3072] BF16)
    pub const C_NORM: u64 = 0x7920_0000; // 2 MiB ([64, 3072] BF16)
    pub const C_TMP: u64 = 0x7940_0000; // 2 MiB ([64, 3072] BF16)
    pub const C_MLP: u64 = 0x7960_0000; // 8 MiB ([64, 27648] BF16)
    pub const C_CAT: u64 = 0x79E0_0000; // 4 MiB ([64, 12288] BF16)
    pub const C_QKV: u64 = 0x7A20_0000; // 64 MiB ([(64 + s_noise), 9216] BF16)
    pub const CONCEPT_SCORES: u64 = 0x7E20_0000; // 4 MiB ([s_noise, 64] F32)
}

#[inline]
pub const fn act_va(off: u64) -> u64 {
    GPU_VA_ACT_BASE + off
}

#[inline]
pub const fn act_vram(off: u64) -> u64 {
    VRAM_ACT_BASE + off
}

#[inline]
pub const fn ceil_div(a: u32, b: u32) -> u32 {
    (a + b - 1) / b
}

#[inline]
pub const fn pack_u32x2(lo: u32, hi: u32) -> u64 {
    (lo as u64) | ((hi as u64) << 32)
}

#[inline]
pub fn inline_ptr(va: u64) -> [u32; 8] {
    [va as u32, (va >> 32) as u32, 0, 0, 0, 0, 0, 0]
}

/// Command batch builder over the BAR2-visible VRAM descriptor ring (`VRAM_DESC_RING_BASE`).
/// Queues up to `MAX_CHAIN` walkers and flushes them in a single hardware CCS0 batch + fence.
pub const MAX_CHAIN: usize = 64;
const DESC_STRIDE: u64 = 128; // 16 x u64 per descriptor
const DESC_RING_MASK: u64 = (DESC_RING_BYTES as u64 / DESC_STRIDE) - 1;

pub struct GpuExec<'a> {
    pub rt: &'a mut CcsRuntime,
    desc_cursor: u64,
    steps: [ChainStep<'static>; MAX_CHAIN],
    step_count: usize,
}

impl<'a> GpuExec<'a> {
    pub fn new(rt: &'a mut CcsRuntime) -> Self {
        let empty = ChainStep {
            slot: 0,
            num_groups: [1, 1, 1],
            inline_data: [0; 8],
            indirect_data: &[],
            no_barrier: false,
        };
        Self {
            rt,
            desc_cursor: 0,
            steps: [empty; MAX_CHAIN],
            step_count: 0,
        }
    }

    pub fn flush(&mut self) -> Result<(), CcsError> {
        if self.step_count == 0 {
            return Ok(());
        }
        let n = self.step_count;
        self.step_count = 0;
        self.rt.dispatch_chain(&self.steps[..n], MAX_POLLS, time::now_us)?;
        Ok(())
    }

    /// Write an up-to-12-u64 descriptor into the VRAM descriptor ring and enqueue a walker.
    pub fn push_op(
        &mut self,
        slot: usize,
        num_groups: [u32; 3],
        desc: &[u64],
    ) -> Result<(), CcsError> {
        if self.step_count >= MAX_CHAIN {
            self.flush()?;
        }
        let idx = self.desc_cursor & DESC_RING_MASK;
        self.desc_cursor = self.desc_cursor.wrapping_add(1);
        let off = idx * DESC_STRIDE;

        let mut raw = [0u8; 128];
        for (i, &w) in desc.iter().take(16).enumerate() {
            raw[i * 8..i * 8 + 8].copy_from_slice(&w.to_le_bytes());
        }
        self.rt
            .write_vram_bytes(VRAM_DESC_RING_BASE + off, &raw[..desc.len() * 8])?;

        self.steps[self.step_count] = ChainStep {
            slot,
            num_groups,
            inline_data: inline_ptr(GPU_VA_DESC_RING_BASE + off),
            indirect_data: &[],
            no_barrier: false,
        };
        self.step_count += 1;
        Ok(())
    }

    /// Single synchronous dispatch (flushes any queued ops first).
    #[allow(dead_code)]
    pub fn dispatch_sync(
        &mut self,
        slot: usize,
        num_groups: [u32; 3],
        desc: &[u64],
    ) -> Result<(), CcsError> {
        self.flush()?;
        let idx = self.desc_cursor & DESC_RING_MASK;
        self.desc_cursor = self.desc_cursor.wrapping_add(1);
        let off = idx * DESC_STRIDE;
        let mut raw = [0u8; 128];
        for (i, &w) in desc.iter().take(16).enumerate() {
            raw[i * 8..i * 8 + 8].copy_from_slice(&w.to_le_bytes());
        }
        self.rt
            .write_vram_bytes(VRAM_DESC_RING_BASE + off, &raw[..desc.len() * 8])?;
        self.rt.dispatch(
            slot,
            &DispatchParams {
                num_groups,
                inline_data: inline_ptr(GPU_VA_DESC_RING_BASE + off),
                indirect_data: &[],
                max_polls: MAX_POLLS,
            },
            time::now_us,
        )?;
        Ok(())
    }

    /// BF16 XMX DPAS GEMM: `C[M, N] = A[M, K] @ B[K, N]` (with strides/offsets & flags).
    /// Automatically dispatches to the 256x256 swizzled + prefetched + 2D-block-write kernel
    /// whenever `M, N % 256 == 0`, `K % 32 == 0`, and tensors are contiguous BF16 without accumulate.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(
        &mut self,
        a_va: u64,
        b_va: u64,
        c_va: u64,
        m: u32,
        n: u32,
        k: u32,
        flags: u32,
        lda: u32,
        ldb: u32,
        ldc: u32,
        c_col_off: u32,
        a_col_off: u32,
    ) -> Result<(), CcsError> {
        let xe_cores = self.rt.xe_cores();
        let can_256 = flux2_proto::select_gemm_256_tile(m, n, xe_cores)
            && k >= 32
            && (k & 31) == 0
            && flags == 0
            && c_col_off == 0
            && a_col_off == 0
            && (lda == 0 || lda == k)
            && (ldb == 0 || ldb == n)
            && (ldc == 0 || ldc == n);
        if can_256 {
            let panel = flux2_proto::select_l2_panel(k, xe_cores, 2);
            let desc = [a_va, b_va, c_va, pack_u32x2(m, n), pack_u32x2(k, panel)];
            return self.push_op(kslot::GEMM_BF16_256, [n / 256, m / 256, 1], &desc);
        }
        let desc = [
            a_va,
            b_va,
            c_va,
            pack_u32x2(m, n),
            pack_u32x2(k, flags),
            pack_u32x2(lda, ldb),
            pack_u32x2(ldc, c_col_off),
            a_col_off as u64,
        ];
        self.push_op(
            kslot::GEMM_BF16,
            [ceil_div(n, 128), ceil_div(m, 128), 1],
            &desc,
        )
    }

    /// Dynamic per-token activation quantization: `X_bf16[M, K] -> X_i8[M, K] + A_sc[M] (F32)`.
    #[allow(clippy::too_many_arguments)]
    pub fn quant_act_i8(
        &mut self,
        src_bf16_va: u64,
        dst_i8_va: u64,
        scales_va: u64,
        m: u32,
        k: u32,
        src_stride: u32,
        src_col_off: u32,
    ) -> Result<(), CcsError> {
        let desc = [
            src_bf16_va,
            dst_i8_va,
            scales_va,
            pack_u32x2(0, m),
            pack_u32x2(k, src_stride),
            src_col_off as u64,
        ];
        self.push_op(kslot::QUANT_I8, [1, m, 1], &desc)
    }

    /// Per-column weight quantization (runs once at `ModelFinalize`): `W_bf16[K, N] -> W_i8[K, N] + W_sc[N]`.
    pub fn quant_weight_i8(
        &mut self,
        src_bf16_va: u64,
        dst_i8_va: u64,
        scales_va: u64,
        k: u32,
        n: u32,
    ) -> Result<(), CcsError> {
        let desc = [
            src_bf16_va,
            dst_i8_va,
            scales_va,
            pack_u32x2(1, k),
            pack_u32x2(n, n),
            0,
        ];
        self.push_op(kslot::QUANT_I8, [ceil_div(n, 128), 1, 1], &desc)
    }

    /// Native 256x256 Xe2 INT8 W8A8 XMX DPAS GEMM (`367 TOPS` peak) with fused BF16 dequant epilogue.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_w8a8_256(
        &mut self,
        a_i8_va: u64,
        b_i8_va: u64,
        c_bf16_va: u64,
        a_sc_va: u64,
        w_sc_va: u64,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), CcsError> {
        let panel = flux2_proto::select_l2_panel(k, self.rt.xe_cores(), 1);
        let desc = [
            a_i8_va,
            b_i8_va,
            c_bf16_va,
            a_sc_va,
            w_sc_va,
            pack_u32x2(m, n),
            pack_u32x2(k, panel),
        ];
        self.push_op(kslot::GEMM_W8A8_256, [n / 256, m / 256, 1], &desc)
    }

    /// Simple contiguous BF16 GEMM (`C = A @ B`), optionally applying rank-32 LoRA `(A_lo, B_lo)`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_maybe_lora(
        &mut self,
        a_va: u64,
        b_va: u64,
        c_va: u64,
        m: u32,
        n: u32,
        k: u32,
        lora_ab: Option<(u64, u64)>,
    ) -> Result<(), CcsError> {
        self.gemm(a_va, b_va, c_va, m, n, k, 0, k, n, n, 0, 0)?;
        if let Some((la_va, lb_va)) = lora_ab {
            let tmp_va = act_va(act::D_LORA_TMP);
            // tmp[M, 32] = A[M, K] @ lora_A[K, 32]
            self.gemm(a_va, la_va, tmp_va, m, 32, k, 0, k, 32, 32, 0, 0)?;
            // C[M, N] += tmp[M, 32] @ lora_B[32, N] (flags bit 1 = accumulate_add)
            self.gemm(tmp_va, lb_va, c_va, m, n, 32, 2, 32, n, n, 0, 0)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm(
        &mut self,
        x_va: u64,
        w_va: u64,
        out_va: u64,
        seq_len: u32,
        num_heads: u32,
        dim: u32,
        x_stride: u32,
        out_stride: u32,
        x_col_off: u32,
        out_col_off: u32,
        w_is_f32: bool,
        eps: f32,
    ) -> Result<(), CcsError> {
        let desc = [
            x_va,
            w_va,
            out_va,
            pack_u32x2(seq_len, num_heads),
            pack_u32x2(dim, x_stride),
            pack_u32x2(out_stride, x_col_off),
            pack_u32x2(out_col_off, if w_is_f32 { 1 } else { 0 }),
            eps.to_bits() as u64,
        ];
        self.push_op(kslot::RMSNORM_BF16, [num_heads, seq_len, 1], &desc)
    }

    pub fn rope_1d(
        &mut self,
        qkv_va: u64,
        seq_len: u32,
        qkv_stride: u32,
        hq: u32,
        hkv: u32,
        q_off: u32,
        k_off: u32,
        theta: f32,
    ) -> Result<(), CcsError> {
        let desc = [
            qkv_va,
            pack_u32x2(seq_len, qkv_stride),
            pack_u32x2(hq, hkv),
            pack_u32x2(q_off, k_off),
            theta.to_bits() as u64,
        ];
        self.push_op(kslot::ROPE_1D_BF16, [hq + hkv, seq_len, 1], &desc)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_4d(
        &mut self,
        q_va: u64,
        k_va: u64,
        cos_va: u64,
        sin_va: u64,
        seq_len: u32,
        num_heads: u32,
        q_stride: u32,
        k_stride: u32,
        q_col_off: u32,
        k_col_off: u32,
    ) -> Result<(), CcsError> {
        let desc = [
            q_va,
            k_va,
            cos_va,
            sin_va,
            pack_u32x2(seq_len, num_heads),
            pack_u32x2(q_stride, k_stride),
            pack_u32x2(q_col_off, k_col_off),
        ];
        self.push_op(kslot::ROPE_4D_BF16, [2 * num_heads, seq_len, 1], &desc)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn(
        &mut self,
        q_va: u64,
        k_va: u64,
        v_va: u64,
        o_va: u64,
        seq_len: u32,
        valid_kv_len: u32,
        hq: u32,
        hkv: u32,
        q_stride: u32,
        k_stride: u32,
        v_stride: u32,
        o_stride: u32,
        q_col_off: u32,
        k_col_off: u32,
        v_col_off: u32,
        o_col_off: u32,
        causal: bool,
    ) -> Result<(), CcsError> {
        let desc = [
            q_va,
            k_va,
            v_va,
            o_va,
            pack_u32x2(seq_len, valid_kv_len),
            pack_u32x2(hq, hkv),
            pack_u32x2(q_stride, k_stride),
            pack_u32x2(v_stride, o_stride),
            pack_u32x2(q_col_off, k_col_off),
            pack_u32x2(v_col_off, o_col_off),
            if causal { 1 } else { 0 },
        ];
        self.push_op(kslot::FLASH_ATTN_BF16, [ceil_div(seq_len, 128), hq, 1], &desc)
    }

    pub fn adaln_mod(
        &mut self,
        x_va: u64,
        shift_va: u64,
        scale_va: u64,
        out_va: u64,
        seq_len: u32,
        dim: u32,
        eps: f32,
    ) -> Result<(), CcsError> {
        let desc = [
            x_va,
            shift_va,
            scale_va,
            out_va,
            pack_u32x2(seq_len, dim),
            eps.to_bits() as u64,
        ];
        self.push_op(kslot::ADALN_MOD_BF16, [1, seq_len, 1], &desc)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn swiglu(
        &mut self,
        in_va: u64,
        out_va: u64,
        seq_len: u32,
        half_dim: u32,
        in_stride: u32,
        in_col_off: u32,
        out_stride: u32,
        out_col_off: u32,
    ) -> Result<(), CcsError> {
        let desc = [
            in_va,
            out_va,
            pack_u32x2(seq_len, half_dim),
            pack_u32x2(in_stride, in_col_off),
            pack_u32x2(out_stride, out_col_off),
        ];
        self.push_op(kslot::SWIGLU_BF16, [ceil_div(half_dim, 128), seq_len, 1], &desc)
    }

    pub fn gated_resid(
        &mut self,
        y_va: u64,
        x_va: u64,
        gate_va: u64,
        seq_len: u32,
        dim: u32,
    ) -> Result<(), CcsError> {
        let desc = [y_va, x_va, gate_va, 0, pack_u32x2(0, dim), seq_len as u64, 0, 0];
        self.push_op(kslot::ELEM_OPS, [ceil_div(dim, 128), seq_len, 1], &desc)
    }

    pub fn resid_add(&mut self, y_va: u64, x_va: u64, count: u32) -> Result<(), CcsError> {
        let desc = [y_va, x_va, 0, 0, pack_u32x2(1, count), 0, 0, 0];
        self.push_op(kslot::ELEM_OPS, [ceil_div(count, 128), 1, 1], &desc)
    }

    pub fn silu(&mut self, y_va: u64, x_va: u64, count: u32) -> Result<(), CcsError> {
        let desc = [y_va, x_va, 0, 0, pack_u32x2(2, count), 0, 0, 0];
        self.push_op(kslot::ELEM_OPS, [ceil_div(count, 128), 1, 1], &desc)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn euler_cfg(
        &mut self,
        lat_f32_va: u64,
        pos_va: u64,
        neg_va: u64,
        lat_bf16_va: u64,
        count: u32,
        dt: f32,
        cfg: f32,
    ) -> Result<(), CcsError> {
        let desc = [
            lat_f32_va,
            pos_va,
            neg_va,
            lat_bf16_va,
            pack_u32x2(3, count),
            0,
            0,
            pack_u32x2(dt.to_bits(), cfg.to_bits()),
        ];
        self.push_op(kslot::ELEM_OPS, [ceil_div(count, 128), 1, 1], &desc)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn copy_strided_bf16(
        &mut self,
        dst_va: u64,
        src_va: u64,
        seq_len: u32,
        dim: u32,
        src_stride: u32,
        src_col_off: u32,
        dst_stride: u32,
        dst_col_off: u32,
    ) -> Result<(), CcsError> {
        let desc = [
            dst_va,
            src_va,
            0,
            0,
            pack_u32x2(4, dim),
            pack_u32x2(seq_len, src_stride),
            pack_u32x2(dst_stride, src_col_off),
            dst_col_off as u64,
        ];
        self.push_op(kslot::ELEM_OPS, [ceil_div(dim, 128), seq_len, 1], &desc)
    }

    pub fn cast_f32_to_bf16(&mut self, dst_va: u64, src_va: u64, count: u32) -> Result<(), CcsError> {
        let desc = [dst_va, src_va, 0, 0, pack_u32x2(5, count), 0, 0, 0];
        self.push_op(kslot::ELEM_OPS, [ceil_div(count, 128), 1, 1], &desc)
    }

    /// Reduce dot products `stats[0..4] = [dot(a,a), dot(a,b), dot(b,b), dot(a-b,a-b)]` (1 WG).
    pub fn vec_dot_stats(
        &mut self,
        stats_va: u64,
        a_va: u64,
        b_va: u64,
        count: u32,
    ) -> Result<(), CcsError> {
        let desc = [stats_va, a_va, b_va, 0, pack_u32x2(7, count), 0, 0, 0];
        self.push_op(kslot::ELEM_OPS, [1, 1, 1], &desc)
    }

    /// Guided Euler V2 (`CFG-Zero*` optimized scale + `APG` orthogonal projection).
    #[allow(clippy::too_many_arguments)]
    pub fn euler_cfg_v2(
        &mut self,
        lat_f32_va: u64,
        pos_va: u64,
        neg_va: u64,
        lat_bf16_va: u64,
        stats_va: u64,
        count: u32,
        dt: f32,
        cfg: f32,
        apg_eta: f32,
        cfg_flags: u32,
    ) -> Result<(), CcsError> {
        let desc = [
            lat_f32_va,
            pos_va,
            neg_va,
            lat_bf16_va,
            pack_u32x2(8, count),
            0,
            0,
            pack_u32x2(dt.to_bits(), cfg.to_bits()),
            stats_va,
            pack_u32x2(apg_eta.to_bits(), cfg_flags),
        ];
        self.push_op(kslot::ELEM_OPS, [ceil_div(count, 128), 1, 1], &desc)
    }

    /// HiCache / TaylorSeer 3-anchor linear forecast: `dst = w0*f0 + w1*f1 + w2*f2`.
    #[allow(clippy::too_many_arguments)]
    pub fn hicache_forecast(
        &mut self,
        dst_va: u64,
        f0_va: u64,
        f1_va: u64,
        f2_va: u64,
        count: u32,
        w0: f32,
        w1: f32,
        w2: f32,
    ) -> Result<(), CcsError> {
        let desc = [
            dst_va,
            f0_va,
            f1_va,
            f2_va,
            pack_u32x2(9, count),
            0,
            0,
            pack_u32x2(w0.to_bits(), w1.to_bits()),
            w2.to_bits() as u64,
        ];
        self.push_op(kslot::ELEM_OPS, [ceil_div(count, 128), 1, 1], &desc)
    }

    /// ConceptAttention output-space dot-product accumulator (`scores[p, c] += weight * dot(o_x[p], o_c[c])`).
    #[allow(clippy::too_many_arguments)]
    pub fn concept_saliency(
        &mut self,
        scores_va: u64,
        ox_va: u64,
        oc_va: u64,
        s_noise: u32,
        n_concepts: u32,
        dim: u32,
        x_stride: u32,
        c_stride: u32,
        clear_first: bool,
        weight: f32,
    ) -> Result<(), CcsError> {
        let desc = [
            scores_va,
            ox_va,
            oc_va,
            0,
            pack_u32x2(10, dim),
            pack_u32x2(s_noise, x_stride),
            pack_u32x2(c_stride, 0),
            pack_u32x2(n_concepts, if clear_first { 1 } else { 0 }),
            weight.to_bits() as u64,
        ];
        self.push_op(kslot::ELEM_OPS, [s_noise, n_concepts, 1], &desc)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vae_gn_silu(
        &mut self,
        x_va: u64,
        gamma_va: u64,
        beta_va: u64,
        out_va: u64,
        c: u32,
        h: u32,
        w: u32,
        do_silu: bool,
    ) -> Result<(), CcsError> {
        let desc = [
            x_va,
            gamma_va,
            beta_va,
            out_va,
            pack_u32x2(c, h),
            pack_u32x2(w, 32),
            pack_u32x2(if do_silu { 1 } else { 0 }, 1e-6f32.to_bits()),
        ];
        self.push_op(kslot::VAE_GN_SILU, [32, 1, 1], &desc)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vae_conv2d(
        &mut self,
        x_va: u64,
        w_va: u64,
        b_va: u64,
        skip_va: u64,
        out_va: u64,
        c_in: u32,
        c_out: u32,
        h_in: u32,
        w_in: u32,
        h_out: u32,
        w_out: u32,
        ksize: u32,
        stride: u32,
    ) -> Result<(), CcsError> {
        let desc = [
            x_va,
            w_va,
            b_va,
            skip_va,
            out_va,
            pack_u32x2(c_in, c_out),
            pack_u32x2(h_in, w_in),
            pack_u32x2(h_out, w_out),
            pack_u32x2(ksize, stride),
        ];
        self.push_op(
            kslot::VAE_CONV2D,
            [ceil_div(w_out, 16), ceil_div(h_out, 8), ceil_div(c_out, 8)],
            &desc,
        )
    }

    pub fn vae_upsample2x(
        &mut self,
        in_va: u64,
        out_va: u64,
        c: u32,
        h_in: u32,
        w_in: u32,
    ) -> Result<(), CcsError> {
        let desc = [
            in_va,
            out_va,
            0,
            0,
            pack_u32x2(0, c),
            pack_u32x2(h_in, w_in),
            0,
        ];
        self.push_op(
            kslot::VAE_SPATIAL,
            [ceil_div(w_in * 2, 16), ceil_div(h_in * 2, 4), c],
            &desc,
        )
    }

    pub fn vae_mid_attn(
        &mut self,
        q_va: u64,
        k_va: u64,
        v_va: u64,
        o_va: u64,
        hw: u32,
    ) -> Result<(), CcsError> {
        let desc = [q_va, k_va, v_va, o_va, pack_u32x2(1, 512), pack_u32x2(0, hw), 0];
        self.push_op(kslot::VAE_SPATIAL, [ceil_div(hw, 4), 1, 1], &desc)
    }

    pub fn vae_patch_bn_encode(
        &mut self,
        in_va: u64,
        out_va: u64,
        bn_mean_va: u64,
        bn_var_va: u64,
        hp: u32,
        wp: u32,
    ) -> Result<(), CcsError> {
        let desc = [
            in_va,
            out_va,
            bn_mean_va,
            bn_var_va,
            pack_u32x2(2, hp),
            pack_u32x2(wp, 0),
            1e-4f32.to_bits() as u64,
        ];
        self.push_op(kslot::VAE_SPATIAL, [ceil_div(hp * wp, 64), 1, 1], &desc)
    }

    pub fn vae_unpatch_bn_decode(
        &mut self,
        in_va: u64,
        out_va: u64,
        bn_mean_va: u64,
        bn_var_va: u64,
        hp: u32,
        wp: u32,
    ) -> Result<(), CcsError> {
        let desc = [
            in_va,
            out_va,
            bn_mean_va,
            bn_var_va,
            pack_u32x2(3, hp),
            pack_u32x2(wp, 0),
            1e-4f32.to_bits() as u64,
        ];
        self.push_op(kslot::VAE_SPATIAL, [ceil_div(hp * wp, 64), 1, 1], &desc)
    }
}

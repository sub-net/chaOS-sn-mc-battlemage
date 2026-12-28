//! Command batch builder over the BAR2-visible VRAM descriptor ring (`VRAM_DESC_RING_BASE`).
//! Chains up to `MAX_CHAIN` Xe2 compute walkers into a single CCS0 submission + hardware fence.

use chaos::bmg::ccs::{CcsError, CcsRuntime, ChainStep};
use chaos::time;
use glimmer_proto::{DESC_RING_BYTES, GPU_VA_DESC_RING_BASE, VRAM_DESC_RING_BASE};

/// Maximum chained walkers per CCS0 batch (`31,744` dwords = `124 KiB`, leaving a full `4 KiB`
/// mapped zero-`MI_NOOP` guard page before the end of `128 KiB` `CCS_BATCH_BYTES` so Xe2's
/// Command Streamer prefetcher never reads past `0x20000` into unmapped PPGTT space!).
pub const MAX_CHAIN: usize = 720;
const MAX_BATCH_DWORDS: usize = 31_744; // 124 KiB (< 128 KiB CCS_BATCH_BYTES; 4 KiB CS prefetch guard)
const DESC_STRIDE: u64 = 128; // 16 x u64 per descriptor
const DESC_RING_MASK: u64 = (DESC_RING_BYTES as u64 / DESC_STRIDE) - 1;
/// CTB control-event spin cap (actual CCS0 fence wait uses `CcsRuntime`'s wall-clock timeout).
const MAX_POLLS: u32 = 500_000_000;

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

pub struct GpuExec<'a> {
    pub rt: &'a mut CcsRuntime,
    desc_cursor: u64,
    steps: [ChainStep<'static>; MAX_CHAIN],
    step_count: usize,
    est_dwords: usize,
    last_large_grf: Option<bool>,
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
            est_dwords: 0,
            last_large_grf: None,
        }
    }

    pub fn flush(&mut self) -> Result<(), CcsError> {
        if self.step_count == 0 {
            return Ok(());
        }
        let n = self.step_count;
        self.step_count = 0;
        self.est_dwords = 0;
        self.last_large_grf = None;
        self.rt
            .dispatch_chain(&self.steps[..n], MAX_POLLS, time::now_us)?;
        Ok(())
    }

    pub fn push_op(
        &mut self,
        slot: usize,
        num_groups: [u32; 3],
        desc: &[u64],
    ) -> Result<(), CcsError> {
        self.push_op_ex(slot, num_groups, desc, false)
    }

    pub fn push_op_nobarrier(
        &mut self,
        slot: usize,
        num_groups: [u32; 3],
        desc: &[u64],
    ) -> Result<(), CcsError> {
        self.push_op_ex(slot, num_groups, desc, true)
    }

    fn push_op_ex(
        &mut self,
        slot: usize,
        num_groups: [u32; 3],
        desc: &[u64],
        no_barrier: bool,
    ) -> Result<(), CcsError> {
        let is_large_grf = matches!(
            slot,
            glimmer_proto::kslot::NVFP4_GEMM_PREFILL
                | glimmer_proto::kslot::NVFP4_GEMM_PREFILL_256
                | glimmer_proto::kslot::NVFP4_PREFILL_GATE_UP_SWIGLU
                | glimmer_proto::kslot::RCO_LM_IQ4XS_TO_Q2
                | glimmer_proto::kslot::GQA_M128_XMX
                | glimmer_proto::kslot::GQA_M128_XMX_Q8
        ) || (glimmer_proto::kslot::RCO_M64_BASE
            ..glimmer_proto::kslot::RCO_M64_BASE + glimmer_proto::rco_qtype::COUNT)
            .contains(&slot);
        let pipe_change = self.last_large_grf != Some(is_large_grf);
        let op_dw = 40 + if no_barrier { 0 } else { 6 } + if pipe_change { 39 } else { 0 };
        let base_dw = if self.step_count == 0 { 48 } else { self.est_dwords };
        if self.step_count >= MAX_CHAIN || base_dw + op_dw > MAX_BATCH_DWORDS {
            self.flush()?;
        }
        let pipe_change = self.last_large_grf != Some(is_large_grf);
        let op_dw = 40 + if no_barrier { 0 } else { 6 } + if pipe_change { 39 } else { 0 };
        if self.step_count == 0 {
            self.est_dwords = 48;
        }
        self.est_dwords += op_dw;
        self.last_large_grf = Some(is_large_grf);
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
            no_barrier,
        };
        self.step_count += 1;
        Ok(())
    }
}

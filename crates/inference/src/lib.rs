#![no_std]

//! Bare-metal Xe2-HPG (Intel Arc Pro B70 / BMG-G31) LLM inference primitives (Milestone 4).
//!
//! Provides `#![no_std]` data layouts, inline-argument packers, INT8 VNNI weight packing,
//! and a Ring-0 2 MiB PPGTT unified paged KV pool allocator matching the zero-spill
//! `bmg_g31` kernels in `kernels/`:
//!   - `rmsnorm_rope.cl` (`128-GRF`, SIMD16 fused RMSNorm + half-split RoPE)
//!   - `w8a16_gemv.cl` (`128-GRF`, SIMD16 M-invariant `M=1..8` INT8 VNNI XMX DPAS decode)
//!   - `flash_attn_decode.cl` (`128-GRF`, SIMD16 GQA online-softmax decode with `exp2` skip)
//!   - `xmx_gemm.cl` (`256-GRF`, 32-SG `256x256` L2-swizzled FP16 XMX prefill GEMM)

/// Target workload profile for Arc Pro B70 (32 GiB VRAM, 32 Xe2-cores / 256 XMX engines).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkloadProfile {
    /// Dense / MoE LLM decode & prefill on 32 GiB GDDR6 VRAM.
    LlmInference,
    /// Off-tick macro field / spatial compute coprocessor (`0x88B5`).
    SpatialCompute,
}

/// 2 MiB PPGTT huge-page size used by the unified paged KV pool.
pub const KV_PAGE_BYTES: u64 = 2 * 1024 * 1024;
/// Maximum physical 2 MiB KV pages tracked in one fixed `#![no_std]` pool (up to 16 GiB).
pub const MAX_KV_POOL_PAGES: usize = 8192;
/// Maximum concurrent serving slots sharing the unified virtual KV address space.
pub const MAX_KV_SLOTS: usize = 32;

/// Pack inline `dims` word for `rmsnorm_rope.cl` (`H | (head_dim << 16)`).
#[inline]
pub const fn pack_rmsnorm_rope_dims(hidden_dim: u32, head_dim: u32) -> u32 {
    (hidden_dim & 0xFFFF) | ((head_dim & 0xFFFF) << 16)
}

/// Pack inline `dims` word for `w8a16_gemv.cl` (`M | ((N / 16) << 8) | ((K / 32) << 20)`).
#[inline]
pub const fn pack_w8a16_gemv_dims(m: u32, n: u32, k: u32) -> u32 {
    (m & 0xFF) | (((n / 16) & 0xFFF) << 8) | (((k / 32) & 0xFFF) << 20)
}

/// Pack inline `dims` word for `flash_attn_decode.cl` and `flash_attn_splitk_part.cl`
/// (`T | (Hq << 16) | (Hkv << 24)`).
#[inline]
pub const fn pack_flash_attn_dims(seq_len: u32, hq: u32, hkv: u32) -> u32 {
    (seq_len & 0xFFFF) | ((hq & 0xFF) << 16) | ((hkv & 0xFF) << 24)
}

/// Pack `split_cfg` word for `flash_attn_splitk_part.cl` (`n_splits | (head_groups << 16)`).
#[inline]
pub const fn pack_flash_attn_splitk_cfg(n_splits: u32, hq: u32) -> u32 {
    let head_groups = hq.div_ceil(8);
    (n_splits & 0xFFFF) | ((head_groups & 0xFFFF) << 16)
}

/// Pack `dims` word for `flash_attn_splitk_reduce.cl` (`Hq | (n_splits << 16)`).
#[inline]
pub const fn pack_flash_attn_splitk_reduce_dims(hq: u32, n_splits: u32) -> u32 {
    (hq & 0xFFFF) | ((n_splits & 0xFFFF) << 16)
}

/// Choose a deterministic split-K partition count depending ONLY on `(seq_len, hq, xe_cores)`
/// (preserves M-invariance across `M=1` decode and `M=2..8` verify while saturating all Xe2-cores
/// with `>= 64` keys/split).
#[inline]
pub const fn select_gqa_splitk_splits(seq_len: u32, hq: u32, xe_cores: u32) -> u32 {
    if seq_len < 128 || hq == 0 {
        return 1;
    }
    let cores = if xe_cores == 0 { 20 } else { xe_cores };
    let head_groups = hq.div_ceil(8);
    // Target ~3x Xe2-core count in total workgroups so every core runs >= 3 resident 8-SG WGs.
    let target_wgs = cores * 3;
    let mut splits = target_wgs.div_ceil(head_groups);
    let max_by_keys = seq_len / 64;
    if splits > max_by_keys {
        splits = max_by_keys;
    }
    if splits > 32 {
        splits = 32;
    }
    if splits < 1 {
        splits = 1;
    }
    splits
}

/// Total byte size of the FP32 `Part` scratch buffer for `flash_attn_splitk_part` / `reduce`
/// (`[n_splits, Hq, 128]` unnormalized `O_part` + `[n_splits, Hq, 2]` `(m_max, l_sum)`).
#[inline]
pub const fn flash_attn_splitk_part_bytes(n_splits: usize, hq: usize) -> usize {
    n_splits * hq * 130 * 4
}

/// Pack four signed INT8 weights `[w0, w1, w2, w3]` into one little-endian VNNI `u32` word
/// matching `w8a16_gemv.cl`'s `unpack_i8x16_to_f16_b`.
#[inline]
pub const fn pack_i8x4_vnni(w0: i8, w1: i8, w2: i8, w3: i8) -> u32 {
    (w0 as u8 as u32)
        | ((w1 as u8 as u32) << 8)
        | ((w2 as u8 as u32) << 16)
        | ((w3 as u8 as u32) << 24)
}

/// Total byte size of a `W_packed` buffer (`[N] f32` scales + `[N/16, K/32, 128] u32` VNNI weights).
#[inline]
pub const fn w8a16_packed_bytes(n: usize, k: usize) -> usize {
    n * 4 + (n / 16) * (k / 32) * 128 * 4
}

/// Total byte size of a fused `W_pair` (`W_gate` followed by `W_up`) buffer for `w8a16_gate_up.cl`.
#[inline]
pub const fn w8a16_gate_up_packed_bytes(n: usize, k: usize) -> usize {
    w8a16_packed_bytes(n, k) * 2
}

/// Pack eight signed 4-bit symmetric weights `w[0..8]` in `[-8, +7]` into one little-endian
/// `u32` word (`nibble_j = (w[j] + 8) & 0xF`) matching `w4a16_gemv.cl`'s `unpack_u4x16_to_f16_b`.
#[inline]
pub const fn pack_u4x8_vnni(w: [i8; 8]) -> u32 {
    let mut out = 0u32;
    let mut i = 0usize;
    while i < 8 {
        let q = (w[i] as i32 + 8) & 0xF;
        out |= (q as u32) << (i * 4);
        i += 1;
    }
    out
}

/// Total byte size of a `W_q4` buffer for `w4a16_gemv.cl`:
/// planar `[N/16, K/32, 16]` FP16 group-32 scales + `[N/16, K/32, 64]` `u32` VNNI nibbles.
#[inline]
pub const fn w4a16_packed_bytes(n: usize, k: usize) -> usize {
    let tiles = (n / 16) * (k / 32);
    tiles * 32 + tiles * 64 * 4
}

/// Element index inside the planar FP16 scale section `[N/16, K/32, 16]` for `w4a16_gemv.cl`.
#[inline]
pub const fn w4a16_scale_index(nb: usize, kb: usize, kb_tot: usize, lane: usize) -> usize {
    (nb * kb_tot + kb) * 16 + lane
}

/// Word index inside the VNNI nibble section `[N/16, K/32, 64]` for `w4a16_gemv.cl`
/// (`q in 0..4` covers `K = q*8..q*8+8`, `lane in 0..16`).
#[inline]
pub const fn w4a16_vnni_word_offset(
    nb: usize,
    kb: usize,
    kb_tot: usize,
    q: usize,
    lane: usize,
) -> usize {
    (nb * kb_tot + kb) * 64 + q * 16 + lane
}

/// Compute the word offset inside the VNNI section (after the `N` scale words) for
/// subgroup tile `(nb, kb)`, quad `q in 0..8`, and SIMD16 `lane in 0..16`.
#[inline]
pub const fn w8a16_vnni_word_offset(
    nb: usize,
    kb: usize,
    kb_tot: usize,
    q: usize,
    lane: usize,
) -> usize {
    (nb * kb_tot + kb) * 128 + q * 16 + lane
}

/// Error returned by the `#![no_std]` Ring-0 2 MiB Unified Paged KV Pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvPoolError {
    InvalidSlot,
    OutOfPhysicalPages,
    SlotVirtualOverflow,
}

/// Result of growing a serving slot by one 2 MiB KV page: caller maps `gpu_va -> vram_offset`
/// directly in the Ring-0 5-level Xe2 PPGTT without rebuilding recorded command buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvPageMapping {
    pub gpu_va: u64,
    pub vram_offset: u64,
}

/// `#![no_std]` 2 MiB PPGTT Unified Paged KV Pool allocator (inspired by `xe-serve` unified KV).
///
/// Each concurrent slot (`0..MAX_KV_SLOTS`) owns a fixed virtual window `[va_base + slot*slot_stride)`.
/// Physical 2 MiB VRAM pages are allocated lazily on demand and freed back to the shared pool
/// when a slot finishes or is evicted, preserving fixed GPU VAs for recorded CCS0 command lists.
pub struct PagedKvPool {
    va_base: u64,
    slot_va_stride: u64,
    vram_base: u64,
    total_pages: usize,
    free_bitmap: [u64; MAX_KV_POOL_PAGES / 64],
    slot_pages: [[u16; 256]; MAX_KV_SLOTS],
    slot_len: [u16; MAX_KV_SLOTS],
}

impl PagedKvPool {
    /// Create a new unified paged KV pool covering `total_pages` 2 MiB VRAM pages starting at
    /// `vram_base` (2 MiB aligned), mapped into fixed per-slot virtual arenas starting at `va_base`.
    pub fn new(va_base: u64, slot_va_stride: u64, vram_base: u64, total_pages: usize) -> Self {
        let capped = total_pages.min(MAX_KV_POOL_PAGES);
        let mut free_bitmap = [0u64; MAX_KV_POOL_PAGES / 64];
        for p in 0..capped {
            free_bitmap[p / 64] |= 1u64 << (p % 64);
        }
        Self {
            va_base,
            slot_va_stride,
            vram_base,
            total_pages: capped,
            free_bitmap,
            slot_pages: [[0u16; 256]; MAX_KV_SLOTS],
            slot_len: [0u16; MAX_KV_SLOTS],
        }
    }

    /// Number of free 2 MiB physical VRAM pages remaining in the shared pool.
    pub fn free_pages(&self) -> usize {
        self.free_bitmap.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// Total capacity of the shared pool in 2 MiB pages.
    pub const fn total_pages(&self) -> usize {
        self.total_pages
    }

    /// Fixed GPU virtual base address of `slot` (constant across allocations & evictions).
    #[inline]
    pub const fn slot_va_base(&self, slot: usize) -> u64 {
        self.va_base + (slot as u64) * self.slot_va_stride
    }

    /// Number of 2 MiB pages currently mapped for `slot`.
    #[inline]
    pub const fn slot_page_count(&self, slot: usize) -> usize {
        if slot < MAX_KV_SLOTS {
            self.slot_len[slot] as usize
        } else {
            0
        }
    }

    /// Allocate one physical 2 MiB VRAM page and bind it to the next virtual page of `slot`.
    pub fn alloc_page_for_slot(&mut self, slot: usize) -> Result<KvPageMapping, KvPoolError> {
        if slot >= MAX_KV_SLOTS {
            return Err(KvPoolError::InvalidSlot);
        }
        let cur = self.slot_len[slot] as usize;
        if cur >= 256 || ((cur as u64 + 1) * KV_PAGE_BYTES) > self.slot_va_stride {
            return Err(KvPoolError::SlotVirtualOverflow);
        }
        let mut chosen: Option<usize> = None;
        for (wi, word) in self.free_bitmap.iter_mut().enumerate() {
            if *word != 0 {
                let bit = word.trailing_zeros() as usize;
                *word &= !(1u64 << bit);
                chosen = Some(wi * 64 + bit);
                break;
            }
        }
        let phys_idx = chosen.ok_or(KvPoolError::OutOfPhysicalPages)?;
        self.slot_pages[slot][cur] = phys_idx as u16;
        self.slot_len[slot] = (cur + 1) as u16;
        Ok(KvPageMapping {
            gpu_va: self.slot_va_base(slot) + (cur as u64) * KV_PAGE_BYTES,
            vram_offset: self.vram_base + (phys_idx as u64) * KV_PAGE_BYTES,
        })
    }

    /// Release all physical 2 MiB pages held by `slot` back to the shared pool.
    pub fn release_slot(&mut self, slot: usize) -> Result<usize, KvPoolError> {
        if slot >= MAX_KV_SLOTS {
            return Err(KvPoolError::InvalidSlot);
        }
        let n = self.slot_len[slot] as usize;
        for i in 0..n {
            let phys_idx = self.slot_pages[slot][i] as usize;
            self.free_bitmap[phys_idx / 64] |= 1u64 << (phys_idx % 64);
            self.slot_pages[slot][i] = 0;
        }
        self.slot_len[slot] = 0;
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paged_kv_pool_allocates_shares_and_reclaims_2m_pages() {
        let mut pool = PagedKvPool::new(
            0x0000_0010_0000_0000,
            64 * KV_PAGE_BYTES,
            0x0000_0000_4000_0000,
            4,
        );
        assert_eq!(pool.free_pages(), 4);

        let m0 = pool.alloc_page_for_slot(0).unwrap();
        let m1 = pool.alloc_page_for_slot(0).unwrap();
        let m2 = pool.alloc_page_for_slot(1).unwrap();
        let m3 = pool.alloc_page_for_slot(2).unwrap();
        assert_eq!(pool.free_pages(), 0);
        assert_eq!(pool.alloc_page_for_slot(3), Err(KvPoolError::OutOfPhysicalPages));

        // Slot 0 keeps contiguous fixed virtual addresses across page allocations.
        assert_eq!(m0.gpu_va, 0x0000_0010_0000_0000);
        assert_eq!(m1.gpu_va, 0x0000_0010_0020_0000);
        assert_eq!(m2.gpu_va, 0x0000_0010_0800_0000);
        assert_eq!(m3.vram_offset, 0x0000_0000_4060_0000);

        // Releasing slot 0 returns its 2 physical pages immediately for slot 3.
        assert_eq!(pool.release_slot(0).unwrap(), 2);
        assert_eq!(pool.free_pages(), 2);
        let reused = pool.alloc_page_for_slot(3).unwrap();
        assert_eq!(reused.vram_offset, m0.vram_offset);
    }

    #[test]
    fn vnni_and_dims_packers_match_kernel_abi() {
        assert_eq!(pack_rmsnorm_rope_dims(4096, 128), (128 << 16) | 4096);
        assert_eq!(pack_w8a16_gemv_dims(8, 4096, 4096), 8 | (256 << 8) | (128 << 20));
        assert_eq!(pack_flash_attn_dims(2048, 32, 4), 2048 | (32 << 16) | (4 << 24));
        assert_eq!(pack_i8x4_vnni(1, -1, 127, -128), 0x807F_FF01);
        assert_eq!(w8a16_packed_bytes(4096, 4096), 4096 * 4 + 4096 * 4096);
        assert_eq!(w8a16_gate_up_packed_bytes(4096, 4096), (4096 * 4 + 4096 * 4096) * 2);
        assert_eq!(pack_u4x8_vnni([-8, -1, 0, 1, 7, -7, 3, -4]), 0x4B1F_9870);
        assert_eq!(w4a16_packed_bytes(4096, 4096), 256 * 128 * (32 + 256));
        assert_eq!(select_gqa_splitk_splits(2048, 32, 20), 15);
        assert_eq!(select_gqa_splitk_splits(2048, 32, 32), 24);
        assert_eq!(select_gqa_splitk_splits(64, 32, 20), 1);
        assert_eq!(pack_flash_attn_splitk_cfg(15, 32), 15 | (4 << 16));
        assert_eq!(pack_flash_attn_splitk_reduce_dims(32, 15), 32 | (15 << 16));
    }
}

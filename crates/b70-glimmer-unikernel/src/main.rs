#![no_std]
#![no_main]

//! `b70-glimmer-unikernel`: chaOS Ring-0 PVH unikernel serving **Meta Muse Glimmer 1.5 30B NVFP4**
//! (`CHGL4NV4` v1) on Intel Arc Pro B60 (24 GiB, `BMG-G21`, with or without ReBAR) and
//! Intel Arc Pro B70 (32 GiB, `BMG-G31`) over lock-free `ivshmem-plain` IPC.

mod engine;
mod gpu_exec;
mod rco_engine;

use chaos::bmg::ccs::{CcsError, CcsRuntime, KernelConfig, SimdWidth};
use chaos::bmg::ctb::GucCtb;
use chaos::bmg::firmware::UcCssView;
use chaos::bmg::ggtt::GgttAllocator;
use chaos::bmg::gpu::{self, ProbedGpu};
use chaos::bmg::guc;
use chaos::bmg::lrc::{EngineKind, Xe2Lrc};
use chaos::bmg::ppgtt::{Ppgtt, VRAM_PPGTT_BASE};
use chaos::ipc::{BULK_OFFSET, GspState, GuestState, Message, MsgType, ShmLayout};
use chaos::pci::MmioRegion;
use chaos::pci::pci::PciDevice;
use chaos::{BootContext, Module, kprintln, time};
use glimmer_proto::{
    BATCH_FLAG_USE_SPEC, BATCH_SLOT_REQ_BYTES, BATCH_SLOT_RESP_BYTES, BatchSlotReq,
    CMD_BENCH, CMD_DECODE_SPEC, CMD_DECODE_SPEC_BATCH, CMD_DECODE_STEP, CMD_HEALTH, CMD_PREFILL,
    CMD_RESET, CMD_SELECT_SLOT, CMD_SET_SAMPLING, CMD_TRUNCATE, DEFAULT_MAX_SEQ_LEN,
    DEFAULT_MAX_SEQ_LEN_Q8, DESC_RING_BYTES, DF_BLOCK_SIZE, DF_KV_RING_BYTES, GLIMMER_BULK_MAX,
    GPU_VA_DESC_RING_BASE, GPU_VA_KV_BASE, GPU_VA_SCRATCH_BASE, GPU_VA_WEIGHTS_BASE,
    GPU_VA_WEIGHTS_UC_BASE, GlimmerHeader, KV_ROW_BYTES_Q8, MAX_KV_SLOTS,
    MAX_PREFILL_BATCH, MIN_USABLE_VRAM_BYTES, RcoHeader, SCRATCH_ARENA_BYTES, SWA_KV_BYTES,
    SamplingConfig, VOCAB_SIZE, VRAM_DESC_RING_BASE, VRAM_KV_BASE, VRAM_SCRATCH_BASE,
    VRAM_WEIGHTS_BASE, WEIGHTS_ARENA_MAX_BYTES, kslot, kv_slot_bytes, kv_slot_bytes_q8, rco_qtype,
    scratch,
};

use crate::gpu_exec::GpuExec;

const HDR_BUF_MAX: usize = 16384;

static mut GEN_COUNTS: [[u8; VOCAB_SIZE]; MAX_KV_SLOTS] = [[0u8; VOCAB_SIZE]; MAX_KV_SLOTS];

#[derive(Clone, Copy)]
struct SlotState {
    seq_pos: u32,
    max_kv_written: u32,
    counts_initialized: bool,
}

impl SlotState {
    const EMPTY: Self = Self {
        seq_pos: 0,
        max_kv_written: 0,
        counts_initialized: false,
    };
}

fn clear_token_counts(gpu: &mut GpuExec<'_>, slot: usize) -> Result<(), CcsError> {
    let counts = unsafe { &mut (*(&raw mut GEN_COUNTS))[slot] };
    counts.fill(0);
    let zeros = [0u8; 4096];
    let base_vram = VRAM_SCRATCH_BASE + scratch::token_counts_off(slot);
    let mut off = 0usize;
    while off < VOCAB_SIZE {
        let len = (VOCAB_SIZE - off).min(zeros.len());
        gpu.rt.write_vram_bytes(base_vram + off as u64, &zeros[..len])?;
        off += len;
    }
    Ok(())
}

fn record_generated_token(gpu: &mut GpuExec<'_>, slot: usize, tok: u32, sampling: SamplingConfig) {
    if !sampling.has_penalties() {
        return;
    }
    let idx = tok as usize;
    if idx >= VOCAB_SIZE {
        return;
    }
    let counts = unsafe { &mut (*(&raw mut GEN_COUNTS))[slot] };
    counts[idx] = counts[idx].saturating_add(1);
    let base = idx & !3usize;
    let end = (base + 4).min(VOCAB_SIZE);
    let _ = gpu.rt.write_vram_bytes(
        VRAM_SCRATCH_BASE + scratch::token_counts_off(slot) + base as u64,
        &counts[base..end],
    );
}

#[repr(C, align(8))]
struct HeaderBuf([u8; HDR_BUF_MAX]);
static mut HDR_BUF: HeaderBuf = HeaderBuf([0u8; HDR_BUF_MAX]);

#[derive(Clone, Copy)]
enum LoadedModel {
    Nvfp4(&'static GlimmerHeader),
    Rco(&'static RcoHeader),
}

static mut MODEL_HDR: Option<LoadedModel> = None;

struct B70GlimmerModule;

fn find_tar_entry<'a>(archive: &'a [u8], wanted: &str) -> Option<&'a [u8]> {
    let mut off = 0usize;
    while off + 512 <= archive.len() {
        let hdr = &archive[off..off + 512];
        if hdr.iter().all(|&b| b == 0) {
            break;
        }
        let name_end = hdr[..100].iter().position(|&b| b == 0).unwrap_or(100);
        let raw_name = core::str::from_utf8(&hdr[..name_end]).ok()?;
        let base_name = raw_name.rsplit('/').next().unwrap_or(raw_name);

        let mut size = 0usize;
        for &b in &hdr[124..136] {
            if b == 0 || b == b' ' {
                continue;
            }
            if !(b'0'..=b'7').contains(&b) {
                return None;
            }
            size = size.checked_mul(8)?.checked_add((b - b'0') as usize)?;
        }

        let data_start = off + 512;
        let data_end = data_start.checked_add(size)?;
        if data_end > archive.len() {
            return None;
        }
        if base_name == wanted {
            return Some(&archive[data_start..data_end]);
        }
        let padded = size.div_ceil(512).checked_mul(512)?;
        off = data_start.checked_add(padded)?;
    }
    None
}

#[inline]
fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn rd_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off], b[off + 1], b[off + 2], b[off + 3], b[off + 4], b[off + 5], b[off + 6], b[off + 7],
    ])
}

#[inline]
fn wr_u32(b: &mut [u8], off: usize, v: u32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn wr_u64(b: &mut [u8], off: usize, v: u64) {
    b[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

fn parse_bar2_cap_mib(cmdline: &str) -> Option<u64> {
    for tok in cmdline.split_ascii_whitespace() {
        if let Some(val) = tok.strip_prefix("bmg_bar2_mib=") {
            let mut mib = 0u64;
            for b in val.bytes() {
                if !b.is_ascii_digit() {
                    return None;
                }
                mib = mib.checked_mul(10)?.checked_add((b - b'0') as u64)?;
            }
            if mib >= 64 {
                return Some(mib * 1024 * 1024);
            }
        }
    }
    None
}

fn parse_uc_weights(cmdline: &str) -> bool {
    for tok in cmdline.split_ascii_whitespace() {
        if let Some(val) = tok.strip_prefix("bmg_uc_weights=") {
            return val != "0" && val != "false";
        }
    }
    true
}

fn parse_kv_q8(cmdline: &str) -> bool {
    for tok in cmdline.split_ascii_whitespace() {
        if let Some(val) = tok.strip_prefix("bmg_kv_q8=") {
            return val == "1" || val == "true";
        }
    }
    false
}

fn load_all_kernels(rt: &mut CcsRuntime, initrd: &[u8]) -> Result<(), &'static str> {
    let specs: [(usize, &str, KernelConfig); kslot::NVFP4_COUNT] = [
        (
            kslot::EMBED_LOOKUP,
            "gl_embed_lookup.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 64,
                num_barriers_enc: 1,
                threads_per_tg: 16,
                max_threads: 2047,
                local_size: [256, 1, 1],
            },
        ),
        (
            kslot::RMS_NORM,
            "gl_rms_norm.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 64,
                num_barriers_enc: 1,
                threads_per_tg: 16,
                max_threads: 2047,
                local_size: [256, 1, 1],
            },
        ),
        (
            kslot::POST_ADD_PRE_NORM,
            "gl_post_add_pre_norm.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 128,
                num_barriers_enc: 1,
                threads_per_tg: 32,
                max_threads: 2047,
                local_size: [512, 1, 1],
            },
        ),
        (
            kslot::NVFP4_MATVEC,
            "gl_nvfp4_matvec.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 1536,
                num_barriers_enc: 1,
                threads_per_tg: 8,
                max_threads: 2047,
                local_size: [128, 1, 1],
            },
        ),
        (
            kslot::NVFP4_GEMM_PREFILL,
            "gl_nvfp4_gemm_prefill.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: true,
                systolic: true,
                l1_uncached: false,
                slm_bytes: 0,
                num_barriers_enc: 0,
                threads_per_tg: 16,
                max_threads: 2047,
                local_size: [256, 1, 1],
            },
        ),
        (
            kslot::SWIGLU,
            "gl_swiglu.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 0,
                num_barriers_enc: 0,
                threads_per_tg: 16,
                max_threads: 2047,
                local_size: [256, 1, 1],
            },
        ),
        (
            kslot::QK_NORM_ROPE_KV,
            "gl_qk_norm_rope_kv.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 544,
                num_barriers_enc: 1,
                threads_per_tg: 8,
                max_threads: 2047,
                local_size: [128, 1, 1],
            },
        ),
        (
            kslot::GQA_SPLITK_PART,
            "gl_gqa_splitk_part.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 0,
                num_barriers_enc: 0,
                threads_per_tg: 8,
                max_threads: 2047,
                local_size: [128, 1, 1],
            },
        ),
        (
            kslot::GQA_REDUCE_GATE,
            "gl_gqa_reduce_gate.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 0,
                num_barriers_enc: 0,
                threads_per_tg: 8,
                max_threads: 2047,
                local_size: [128, 1, 1],
            },
        ),
        (
            kslot::GQA_PREFILL,
            "gl_gqa_prefill.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 0,
                num_barriers_enc: 0,
                threads_per_tg: 8,
                max_threads: 2047,
                local_size: [128, 1, 1],
            },
        ),
        (
            kslot::LM_HEAD_PART,
            "gl_lm_head_part.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 1536,
                num_barriers_enc: 1,
                threads_per_tg: 16,
                max_threads: 2047,
                local_size: [256, 1, 1],
            },
        ),
        (
            kslot::LM_HEAD_REDUCE,
            "gl_lm_head_reduce.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 128,
                num_barriers_enc: 1,
                threads_per_tg: 1,
                max_threads: 2047,
                local_size: [16, 1, 1],
            },
        ),
        (
            kslot::NVFP4_GATE_UP_SWIGLU,
            "gl_nvfp4_gate_up_swiglu.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 1536,
                num_barriers_enc: 1,
                threads_per_tg: 8,
                max_threads: 2047,
                local_size: [128, 1, 1],
            },
        ),
        (
            kslot::NVFP4_GEMM_PREFILL_256,
            "gl_nvfp4_gemm_prefill_256.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: true,
                systolic: true,
                l1_uncached: false,
                slm_bytes: 1024,
                num_barriers_enc: 1,
                threads_per_tg: 16,
                max_threads: 2047,
                local_size: [256, 1, 1],
            },
        ),
        (
            kslot::NVFP4_GEMM_M16,
            "gl_nvfp4_gemm_m16.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: true,
                l1_uncached: false,
                slm_bytes: 1280,
                num_barriers_enc: 1,
                threads_per_tg: 8,
                max_threads: 2047,
                local_size: [128, 1, 1],
            },
        ),
        (
            kslot::DF_TAP_COPY,
            "gl_df_tap_copy.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 0,
                num_barriers_enc: 0,
                threads_per_tg: 16,
                max_threads: 2047,
                local_size: [256, 1, 1],
            },
        ),
        (
            kslot::DF_CONV2_PROJ_PRE,
            "gl_df_conv2_proj_pre.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: true,
                l1_uncached: false,
                slm_bytes: 0,
                num_barriers_enc: 0,
                threads_per_tg: 8,
                max_threads: 2047,
                local_size: [128, 1, 1],
            },
        ),
        (
            kslot::DF_CONV2_APPLY,
            "gl_df_conv2_apply.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 3328,
                num_barriers_enc: 1,
                threads_per_tg: 32,
                max_threads: 2047,
                local_size: [512, 1, 1],
            },
        ),
        (
            kslot::DF_CONV2_POST_ADD_NORM,
            "gl_df_conv2_post_add_norm.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 3456,
                num_barriers_enc: 1,
                threads_per_tg: 32,
                max_threads: 2047,
                local_size: [512, 1, 1],
            },
        ),
        (
            kslot::DF_QK_ROPE_RING,
            "gl_df_qk_rope_ring.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 544,
                num_barriers_enc: 1,
                threads_per_tg: 8,
                max_threads: 2047,
                local_size: [128, 1, 1],
            },
        ),
        (
            kslot::DF_WINDOW_GQA,
            "gl_df_window_gqa.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: true,
                l1_uncached: false,
                slm_bytes: 21248,
                num_barriers_enc: 1,
                threads_per_tg: 8,
                max_threads: 2047,
                local_size: [128, 1, 1],
            },
        ),
        (
            kslot::LM_HEAD_M16_PART,
            "gl_lm_head_m16_part.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: true,
                l1_uncached: false,
                slm_bytes: 4096,
                num_barriers_enc: 1,
                threads_per_tg: 16,
                max_threads: 2047,
                local_size: [256, 1, 1],
            },
        ),
        (
            kslot::LM_HEAD_M16_REDUCE,
            "gl_lm_head_m16_reduce.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 768,
                num_barriers_enc: 1,
                threads_per_tg: 1,
                max_threads: 2047,
                local_size: [16, 1, 1],
            },
        ),
        (
            kslot::DF_HIDDEN_PROJ,
            "gl_df_hidden_proj.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 480,
                num_barriers_enc: 1,
                threads_per_tg: 8,
                max_threads: 2047,
                local_size: [128, 1, 1],
            },
        ),
        (
            kslot::DF_PAIR_SCORES,
            "gl_df_pair_scores.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 1024,
                num_barriers_enc: 1,
                threads_per_tg: 16,
                max_threads: 2047,
                local_size: [256, 1, 1],
            },
        ),
        (
            kslot::DF_SELECT_WALK,
            "gl_df_select_walk.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 512,
                num_barriers_enc: 1,
                threads_per_tg: 1,
                max_threads: 2047,
                local_size: [16, 1, 1],
            },
        ),
        (
            kslot::F32_TO_F16,
            "gl_f32_to_f16.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 0,
                num_barriers_enc: 0,
                threads_per_tg: 16,
                max_threads: 2047,
                local_size: [256, 1, 1],
            },
        ),
        (
            kslot::NVFP4_M16_GATE_UP_SWIGLU,
            "gl_nvfp4_m16_gate_up_swiglu.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: true,
                l1_uncached: false,
                slm_bytes: 1280,
                num_barriers_enc: 1,
                threads_per_tg: 8,
                max_threads: 2047,
                local_size: [128, 1, 1],
            },
        ),
        (
            kslot::REPACK_NVFP4_TILE16,
            "gl_repack_nvfp4_tile16.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 1088,
                num_barriers_enc: 1,
                threads_per_tg: 16,
                max_threads: 2047,
                local_size: [256, 1, 1],
            },
        ),
        (
            kslot::NVFP4_GEMM_M16_256,
            "gl_nvfp4_gemm_m16_256.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: true,
                l1_uncached: false,
                slm_bytes: 1280,
                num_barriers_enc: 1,
                threads_per_tg: 8,
                max_threads: 2047,
                local_size: [128, 1, 1],
            },
        ),
        (
            kslot::GQA_M16_XMX,
            "gl_gqa_m16_xmx.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: true,
                l1_uncached: false,
                slm_bytes: 21248,
                num_barriers_enc: 1,
                threads_per_tg: 8,
                max_threads: 2047,
                local_size: [128, 1, 1],
            },
        ),
        (
            kslot::NVFP4_PREFILL_GATE_UP_SWIGLU,
            "gl_nvfp4_prefill_gate_up_swiglu.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: true,
                systolic: true,
                l1_uncached: false,
                slm_bytes: 1024,
                num_barriers_enc: 1,
                threads_per_tg: 16,
                max_threads: 2047,
                local_size: [256, 1, 1],
            },
        ),
    ];

    for (slot, name, cfg) in specs {
        let blob = find_tar_entry(initrd, name).ok_or(name)?;
        let isa = rt.load_kernel(slot, blob, cfg).map_err(|_| name)?;
        kprintln!("[kld]  slot {:02} {:<26} isa={:5}B OK", slot, name, isa);
    }

    // Optional `CHGL3RCO` (GSQ-RCO mixed-precision GGML) kernels (`slots 32..74`).
    // All 13 quant formats use zero SLM and zero barriers (L1-cached FP16 LUTs + register-shuffle IQ4_XS)
    // with `local = (256, 1, 1)` (`16` SGs/WG = `256N/WG` sharing L1 `x_f16` across 16 SGs on one Xe-Core).
    const MATVEC_NAMES: [&str; rco_qtype::COUNT] = [
        "gl_ggml_matvec_q0.bin",  "gl_ggml_matvec_q1.bin",  "gl_ggml_matvec_q2.bin",
        "gl_ggml_matvec_q3.bin",  "gl_ggml_matvec_q4.bin",  "gl_ggml_matvec_q5.bin",
        "gl_ggml_matvec_q6.bin",  "gl_ggml_matvec_q7.bin",  "gl_ggml_matvec_q8.bin",
        "gl_ggml_matvec_q9.bin",  "gl_ggml_matvec_q10.bin", "gl_ggml_matvec_q11.bin",
        "gl_ggml_matvec_q12.bin",
    ];
    const M16_NAMES: [&str; rco_qtype::COUNT] = [
        "gl_ggml_m16_q0.bin",  "gl_ggml_m16_q1.bin",  "gl_ggml_m16_q2.bin",
        "gl_ggml_m16_q3.bin",  "gl_ggml_m16_q4.bin",  "gl_ggml_m16_q5.bin",
        "gl_ggml_m16_q6.bin",  "gl_ggml_m16_q7.bin",  "gl_ggml_m16_q8.bin",
        "gl_ggml_m16_q9.bin",  "gl_ggml_m16_q10.bin", "gl_ggml_m16_q11.bin",
        "gl_ggml_m16_q12.bin",
    ];
    const M64_NAMES: [&str; rco_qtype::COUNT] = [
        "gl_ggml_m64_q0.bin",  "gl_ggml_m64_q1.bin",  "gl_ggml_m64_q2.bin",
        "gl_ggml_m64_q3.bin",  "gl_ggml_m64_q4.bin",  "gl_ggml_m64_q5.bin",
        "gl_ggml_m64_q6.bin",  "gl_ggml_m64_q7.bin",  "gl_ggml_m64_q8.bin",
        "gl_ggml_m64_q9.bin",  "gl_ggml_m64_q10.bin", "gl_ggml_m64_q11.bin",
        "gl_ggml_m64_q12.bin",
    ];
    if let Some(blob) = find_tar_entry(initrd, "gl_embed_bf16.bin") {
        let cfg = KernelConfig {
            simd: SimdWidth::Simd16,
            large_grf: false,
            systolic: false,
            l1_uncached: false,
            slm_bytes: 64,
            num_barriers_enc: 1,
            threads_per_tg: 16,
            max_threads: 2047,
            local_size: [256, 1, 1],
        };
        let isa = rt.load_kernel(kslot::RCO_EMBED_BF16, blob, cfg).map_err(|_| "gl_embed_bf16.bin")?;
        kprintln!("[kld]  slot {:02} {:<26} isa={:5}B OK", kslot::RCO_EMBED_BF16, "gl_embed_bf16.bin", isa);
        for qt in 0..rco_qtype::COUNT {
            let slm = match qt as u32 {
                rco_qtype::IQ4_XS => 32,
                rco_qtype::IQ3_XXS => 2048,
                rco_qtype::IQ3_S => 4096,
                _ => 0,
            };
            let nbar = if slm > 0 { 1 } else { 0 };
            let mv_name = MATVEC_NAMES[qt];
            let mv_blob = find_tar_entry(initrd, mv_name).ok_or(mv_name)?;
            let mv_cfg = KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: slm,
                num_barriers_enc: nbar,
                threads_per_tg: 8,
                max_threads: 2047,
                local_size: [128, 1, 1],
            };
            let _ = rt.load_kernel(kslot::RCO_MATVEC_BASE + qt, mv_blob, mv_cfg).map_err(|_| mv_name)?;
            let m16_name = M16_NAMES[qt];
            let m16_blob = find_tar_entry(initrd, m16_name).ok_or(m16_name)?;
            let m16_cfg = KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: false,
                systolic: true,
                l1_uncached: false,
                slm_bytes: slm,
                num_barriers_enc: nbar,
                threads_per_tg: 8,
                max_threads: 2047,
                local_size: [128, 1, 1],
            };
            let _ = rt.load_kernel(kslot::RCO_M16_BASE + qt, m16_blob, m16_cfg).map_err(|_| m16_name)?;
            let m64_name = M64_NAMES[qt];
            let m64_blob = find_tar_entry(initrd, m64_name).ok_or(m64_name)?;
            let m64_cfg = KernelConfig {
                simd: SimdWidth::Simd16,
                large_grf: true,
                systolic: true,
                l1_uncached: false,
                slm_bytes: slm,
                num_barriers_enc: nbar,
                threads_per_tg: 8,
                max_threads: 2047,
                local_size: [128, 1, 1],
            };
            let _ = rt.load_kernel(kslot::RCO_M64_BASE + qt, m64_blob, m64_cfg).map_err(|_| m64_name)?;
        }
        let lm1_blob = find_tar_entry(initrd, "gl_ggml_lm_head_iq4xs.bin").ok_or("gl_ggml_lm_head_iq4xs.bin")?;
        let lm1_cfg = KernelConfig {
            simd: SimdWidth::Simd16,
            large_grf: false,
            systolic: false,
            l1_uncached: false,
            slm_bytes: 160,
            num_barriers_enc: 1,
            threads_per_tg: 16,
            max_threads: 2047,
            local_size: [256, 1, 1],
        };
        let _ = rt.load_kernel(kslot::RCO_LM_HEAD_PART, lm1_blob, lm1_cfg).map_err(|_| "gl_ggml_lm_head_iq4xs.bin")?;
        let lm16_blob = find_tar_entry(initrd, "gl_ggml_lm_head_m16_iq4xs.bin").ok_or("gl_ggml_lm_head_m16_iq4xs.bin")?;
        let lm16_cfg = KernelConfig {
            simd: SimdWidth::Simd16,
            large_grf: false,
            systolic: true,
            l1_uncached: false,
            slm_bytes: 4128,
            num_barriers_enc: 1,
            threads_per_tg: 16,
            max_threads: 2047,
            local_size: [256, 1, 1],
        };
        let _ = rt.load_kernel(kslot::RCO_LM_HEAD_M16_PART, lm16_blob, lm16_cfg).map_err(|_| "gl_ggml_lm_head_m16_iq4xs.bin")?;
        let q2_pack_blob = find_tar_entry(initrd, "gl_rco_lm_iq4xs_to_q2.bin").ok_or("gl_rco_lm_iq4xs_to_q2.bin")?;
        let q2_pack_cfg = KernelConfig {
            simd: SimdWidth::Simd16,
            large_grf: true,
            systolic: false,
            l1_uncached: false,
            slm_bytes: 32,
            num_barriers_enc: 1,
            threads_per_tg: 8,
            max_threads: 2047,
            local_size: [128, 1, 1],
        };
        let _ = rt.load_kernel(kslot::RCO_LM_IQ4XS_TO_Q2, q2_pack_blob, q2_pack_cfg).map_err(|_| "gl_rco_lm_iq4xs_to_q2.bin")?;
        let q2_b1_blob = find_tar_entry(initrd, "gl_rco_lm_q2_screen_b1.bin").ok_or("gl_rco_lm_q2_screen_b1.bin")?;
        let q2_b1_cfg = KernelConfig {
            simd: SimdWidth::Simd16,
            large_grf: false,
            systolic: false,
            l1_uncached: false,
            slm_bytes: 512,
            num_barriers_enc: 1,
            threads_per_tg: 16,
            max_threads: 2047,
            local_size: [256, 1, 1],
        };
        let _ = rt.load_kernel(kslot::RCO_LM_Q2_SCREEN_B1, q2_b1_blob, q2_b1_cfg).map_err(|_| "gl_rco_lm_q2_screen_b1.bin")?;
        let q2_m16_blob = find_tar_entry(initrd, "gl_rco_lm_q2_screen_m16.bin").ok_or("gl_rco_lm_q2_screen_m16.bin")?;
        let q2_m16_cfg = KernelConfig {
            simd: SimdWidth::Simd16,
            large_grf: false,
            systolic: true,
            l1_uncached: false,
            slm_bytes: 4096,
            num_barriers_enc: 1,
            threads_per_tg: 16,
            max_threads: 2047,
            local_size: [256, 1, 1],
        };
        let _ = rt.load_kernel(kslot::RCO_LM_Q2_SCREEN_M16, q2_m16_blob, q2_m16_cfg).map_err(|_| "gl_rco_lm_q2_screen_m16.bin")?;
        let q2_res_blob = find_tar_entry(initrd, "gl_rco_lm_rescore_iq4xs.bin").ok_or("gl_rco_lm_rescore_iq4xs.bin")?;
        let q2_res_cfg = KernelConfig {
            simd: SimdWidth::Simd16,
            large_grf: false,
            systolic: false,
            l1_uncached: false,
            slm_bytes: 17696,
            num_barriers_enc: 1,
            threads_per_tg: 16,
            max_threads: 2047,
            local_size: [256, 1, 1],
        };
        let _ = rt.load_kernel(kslot::RCO_LM_RESCORE_IQ4XS, q2_res_blob, q2_res_cfg).map_err(|_| "gl_rco_lm_rescore_iq4xs.bin")?;
        kprintln!("[kld]  loaded 46 CHGL3RCO GSQ-RCO GGML + Q2-LM kernels (slots 32..77) OK");
    }
    if let Some(m128_blob) = find_tar_entry(initrd, "gl_gqa_m128_xmx.bin") {
        let m128_cfg = KernelConfig {
            simd: SimdWidth::Simd16,
            large_grf: true,
            systolic: true,
            l1_uncached: false,
            slm_bytes: 24832,
            num_barriers_enc: 1,
            threads_per_tg: 16,
            max_threads: 2047,
            local_size: [256, 1, 1],
        };
        let isa = rt.load_kernel(kslot::GQA_M128_XMX, m128_blob, m128_cfg).map_err(|_| "gl_gqa_m128_xmx.bin")?;
        engine::set_has_gqa_m128_xmx(true);
        kprintln!("[kld]  slot {:02} {:<26} isa={:5}B OK (Q=128 BF16 XMX prefill attn)", kslot::GQA_M128_XMX, "gl_gqa_m128_xmx.bin", isa);
    } else {
        engine::set_has_gqa_m128_xmx(false);
    }
    if let (Some(qk_b), Some(sp_b), Some(m16_b), Some(m128_b)) = (
        find_tar_entry(initrd, "gl_qk_norm_rope_kv_q8.bin"),
        find_tar_entry(initrd, "gl_gqa_splitk_part_q8.bin"),
        find_tar_entry(initrd, "gl_gqa_m16_xmx_q8.bin"),
        find_tar_entry(initrd, "gl_gqa_m128_xmx_q8.bin"),
    ) {
        let qk_cfg = KernelConfig {
            simd: SimdWidth::Simd16,
            large_grf: false,
            systolic: false,
            l1_uncached: false,
            slm_bytes: 64,
            num_barriers_enc: 1,
            threads_per_tg: 8,
            max_threads: 2047,
            local_size: [128, 1, 1],
        };
        let sp_cfg = KernelConfig {
            simd: SimdWidth::Simd16,
            large_grf: false,
            systolic: false,
            l1_uncached: false,
            slm_bytes: 0,
            num_barriers_enc: 0,
            threads_per_tg: 8,
            max_threads: 2047,
            local_size: [128, 1, 1],
        };
        let m16_cfg = KernelConfig {
            simd: SimdWidth::Simd16,
            large_grf: false,
            systolic: true,
            l1_uncached: false,
            slm_bytes: 21216,
            num_barriers_enc: 1,
            threads_per_tg: 8,
            max_threads: 2047,
            local_size: [128, 1, 1],
        };
        let m128_cfg = KernelConfig {
            simd: SimdWidth::Simd16,
            large_grf: true,
            systolic: true,
            l1_uncached: false,
            slm_bytes: 24832,
            num_barriers_enc: 1,
            threads_per_tg: 16,
            max_threads: 2047,
            local_size: [256, 1, 1],
        };
        let _ = rt.load_kernel(kslot::QK_NORM_ROPE_KV_Q8, qk_b, qk_cfg).map_err(|_| "gl_qk_norm_rope_kv_q8.bin")?;
        let _ = rt.load_kernel(kslot::GQA_SPLITK_PART_Q8, sp_b, sp_cfg).map_err(|_| "gl_gqa_splitk_part_q8.bin")?;
        let _ = rt.load_kernel(kslot::GQA_M16_XMX_Q8, m16_b, m16_cfg).map_err(|_| "gl_gqa_m16_xmx_q8.bin")?;
        let _ = rt.load_kernel(kslot::GQA_M128_XMX_Q8, m128_b, m128_cfg).map_err(|_| "gl_gqa_m128_xmx_q8.bin")?;
        engine::set_has_kv_q8_kernels(true);
        kprintln!("[kld]  loaded 4 Q8_0 Global KV + dp4a GQA kernels (slots 79..82) OK");
    } else {
        engine::set_has_kv_q8_kernels(false);
    }
    if let (Some(tb_b), Some(kc_b)) = (
        find_tar_entry(initrd, "gl_df_tree_build.bin"),
        find_tar_entry(initrd, "gl_tree_kv_compact.bin"),
    ) {
        let tb_cfg = KernelConfig {
            simd: SimdWidth::Simd16,
            large_grf: false,
            systolic: false,
            l1_uncached: false,
            slm_bytes: 2560,
            num_barriers_enc: 1,
            threads_per_tg: 1,
            max_threads: 2047,
            local_size: [16, 1, 1],
        };
        let kc_cfg = KernelConfig {
            simd: SimdWidth::Simd16,
            large_grf: false,
            systolic: false,
            l1_uncached: false,
            slm_bytes: 0,
            num_barriers_enc: 0,
            threads_per_tg: 16,
            max_threads: 2047,
            local_size: [256, 1, 1],
        };
        let _ = rt.load_kernel(kslot::DF_TREE_BUILD, tb_b, tb_cfg).map_err(|_| "gl_df_tree_build.bin")?;
        let _ = rt.load_kernel(kslot::TREE_KV_COMPACT, kc_b, kc_cfg).map_err(|_| "gl_tree_kv_compact.bin")?;
        engine::set_has_tree_kernels(true);
        kprintln!("[kld]  loaded Verify-16 ZE+PASTree draft tree + KV compact kernels (slots 83..84) OK");
    } else {
        engine::set_has_tree_kernels(false);
    }
    Ok(())
}

impl Module for B70GlimmerModule {
    const NAME: &'static str = "b70-glimmer-unikernel";
    const VERSION: &'static str = "0.35.0-muse-glimmer-xe2-pastree16";

    fn run(ctx: &mut BootContext) -> ! {
        kprintln!("=== chaOS b70-glimmer-unikernel (Muse Glimmer 1.5 30B NVFP4 on Xe2 B60/B70) ===");

        let initrd = match ctx.initrd {
            Some(buf) => buf,
            None => {
                kprintln!("[boot] FATAL: no -initrd tar archive with bmg_guc_70.bin + gl_*.bin");
                loop {
                    core::hint::spin_loop();
                }
            }
        };
        let guc_blob = match find_tar_entry(initrd, "bmg_guc_70.bin") {
            Some(b) => b,
            None => {
                kprintln!("[guc]  FATAL: bmg_guc_70.bin missing in initrd");
                loop {
                    core::hint::spin_loop();
                }
            }
        };

        let mut intel_dev: Option<PciDevice> = None;
        if let Some(ecam) = ctx.ecam {
            ecam.for_each_device(|dev| {
                if (dev.is_battlemage_gpu() || dev.is_intel_gpu()) && intel_dev.is_none() {
                    intel_dev = Some(dev);
                }
            });
        }
        let probed: ProbedGpu = match (ctx.ecam, intel_dev) {
            (Some(ecam), Some(dev)) => match unsafe { gpu::probe_intel_gpu(&ecam, dev) } {
                Ok(g) => g,
                Err(e) => {
                    kprintln!("[gpu]  FATAL probe error: {:?}", e);
                    loop {
                        core::hint::spin_loop();
                    }
                }
            },
            _ => {
                kprintln!("[gpu]  FATAL: no Intel Battlemage GPU found (B60 8086:e211 / B70 8086:e223)");
                loop {
                    core::hint::spin_loop();
                }
            }
        };

        let bar2 = match probed.bar2 {
            Some(b) if b.addr != 0 && b.size >= 64 * 1024 * 1024 => b,
            other => {
                kprintln!("[gpu]  FATAL: BAR2 missing or < 64 MiB: {:?}", other);
                loop {
                    core::hint::spin_loop();
                }
            }
        };
        let vram = probed.vram;
        let vram_bytes = vram.total_bytes;
        let cpu_bar2_size = match ctx.cmdline.and_then(parse_bar2_cap_mib) {
            Some(cap) if cap < vram.cpu_visible_bytes => {
                kprintln!("[vram] cmdline bmg_bar2_mib override: {} MiB", cap / (1024 * 1024));
                cap
            }
            _ => vram.cpu_visible_bytes,
        };
        kprintln!(
            "[gpu]  {} ({:04x}:{:04x}) GMD={:#x} vram={} MiB usable={} MiB bar2_cpu={} MiB rebar={}",
            gpu::card_name(probed.pci.device_id),
            probed.pci.vendor_id,
            probed.pci.device_id,
            probed.gmd.raw,
            vram.total_bytes / (1024 * 1024),
            vram.usable_bytes / (1024 * 1024),
            cpu_bar2_size / (1024 * 1024),
            cpu_bar2_size >= vram.usable_bytes
        );
        if vram.usable_bytes < MIN_USABLE_VRAM_BYTES {
            kprintln!(
                "[gpu]  FATAL: usable VRAM {} MiB < required {} MiB",
                vram.usable_bytes / (1024 * 1024),
                MIN_USABLE_VRAM_BYTES / (1024 * 1024)
            );
            loop {
                core::hint::spin_loop();
            }
        }

        let bar0 = unsafe { MmioRegion::new(probed.bar0.addr as usize, probed.bar0.size as usize) };
        let css = match UcCssView::parse(guc_blob) {
            Ok(c) => c,
            Err(e) => {
                kprintln!("[guc]  FATAL UcCssView::parse: {:?}", e);
                loop {
                    core::hint::spin_loop();
                }
            }
        };
        let mut sink = ctx.log_writer();
        let sess = match guc::boot_guc(
            &bar0,
            &mut ctx.dma,
            &css,
            probed.pci.device_id,
            vram_bytes,
            &mut sink,
            200_000,
        ) {
            Ok(r) => r,
            Err(e) => {
                kprintln!("[guc]  FATAL boot_guc: {:?}", e);
                loop {
                    core::hint::spin_loop();
                }
            }
        };
        let topo = sess.topology;
        let mut ggtt = match GgttAllocator::new(bar0.len()) {
            Ok(g) => g,
            Err(e) => {
                kprintln!("[bmg]  FATAL GgttAllocator::new: {:?}", e);
                loop {
                    core::hint::spin_loop();
                }
            }
        };

        let hwcfg_info = guc::fetch_hwconfig(&bar0, &mut ctx.dma, &mut ggtt, 500_000).ok();
        let hw_xe_cores = guc::compute_xe_core_count(hwcfg_info.as_ref(), probed.gmd);
        let hw_max_threads = guc::compute_max_hw_threads(hwcfg_info.as_ref(), probed.gmd);
        kprintln!("[guc]  READY status={:#010x} xe_cores={} max_threads={}", sess.status.raw_status, hw_xe_cores, hw_max_threads);

        let ctb = match GucCtb::init(&bar0, &mut ctx.dma, &mut ggtt, 500_000) {
            Ok(c) => c,
            Err(e) => {
                kprintln!("[ctb]  FATAL GucCtb::init: {:?}", e);
                loop {
                    core::hint::spin_loop();
                }
            }
        };

        let pre_f = guc::read_gt_freq_telemetry(&bar0);
        let target_mhz = if pre_f.rp0_mhz >= 1000 { pre_f.rp0_mhz } else { 2400 };
        guc::request_manual_gt_freq(&bar0, target_mhz);
        let post_f = guc::read_gt_freq_telemetry(&bar0);
        kprintln!("[gpu]  GT freq: {} -> {} MHz (RP0={})", pre_f.act_mhz, post_f.act_mhz, pre_f.rp0_mhz);

        let ppgtt = match unsafe { Ppgtt::new_in_vram(bar2.addr, cpu_bar2_size, VRAM_PPGTT_BASE) } {
            Ok(p) => p,
            Err(e) => {
                kprintln!("[mmu]  FATAL Ppgtt::new_in_vram: {:?}", e);
                loop {
                    core::hint::spin_loop();
                }
            }
        };
        let pdp4 = ppgtt.pdp4_descriptor();
        let bcs_lrc = Xe2Lrc::create(&bar0, &mut ctx.dma, &mut ggtt, EngineKind::Bcs0, 0, pdp4, 1)
            .expect("bcs0 lrc");
        let ccs_inst = topo.first_ccs_instance().unwrap_or(0);
        let ccs_lrc = Xe2Lrc::create(&bar0, &mut ctx.dma, &mut ggtt, EngineKind::Ccs(ccs_inst), 1, pdp4, 1)
            .expect("ccs lrc");
        guc::enable_hw_engines(&bar0, &topo, bcs_lrc.hwsp_ggtt(), Some(ccs_lrc.hwsp_ggtt()))
            .expect("enable_hw_engines");

        let mut rt = unsafe {
            CcsRuntime::new(
                bar0,
                bar2.addr,
                cpu_bar2_size,
                vram.usable_bytes,
                &mut ctx.dma,
                ctb,
                ppgtt,
                ccs_lrc,
                Some(bcs_lrc),
                500_000,
            )
        }
        .expect("CcsRuntime::new");
        rt.set_hw_geometry(hw_xe_cores, hw_max_threads);
        rt.set_clock_us(time::now_us);

        // Prove double-buffered BCS0 high-VRAM DMA at 17 GiB (above 256 MiB BAR2).
        match rt.selftest_bcs_high_vram_dma(VRAM_SCRATCH_BASE) {
            Ok(hash) => kprintln!(
                "[bmg]  bcs_high_vram_dma=OK off={:#x} fnv64={:#018x} rebar={} xe_cores={} max_threads={}",
                VRAM_SCRATCH_BASE,
                hash,
                rt.has_rebar(),
                rt.xe_cores(),
                rt.hw_max_threads()
            ),
            Err(e) => {
                kprintln!("[bmg]  FATAL bcs_high_vram_dma: {:?}", e);
                loop {
                    core::hint::spin_loop();
                }
            }
        }

        if let Err(name) = load_all_kernels(&mut rt, initrd) {
            kprintln!("[kld]  FATAL loading kernel {}", name);
            loop {
                core::hint::spin_loop();
            }
        }

        // Map DESC_RING (low BAR2), SCRATCH (64 MiB), and lossless BF16 KV arena (up to 128K ctx).
        rt.map_vram_region(GPU_VA_DESC_RING_BASE, VRAM_DESC_RING_BASE, DESC_RING_BYTES, true)
            .expect("map DESC_RING");
        rt.map_vram_region(GPU_VA_SCRATCH_BASE, VRAM_SCRATCH_BASE, SCRATCH_ARENA_BYTES, true)
            .expect("map SCRATCH");

        let cmdline = ctx.cmdline.unwrap_or("");
        let kv_q8 = parse_kv_q8(cmdline) && engine::has_kv_q8_kernels();
        engine::set_use_kv_q8(kv_q8);
        let target_seq = if kv_q8 { DEFAULT_MAX_SEQ_LEN_Q8 } else { DEFAULT_MAX_SEQ_LEN };
        let row_bytes = if kv_q8 { KV_ROW_BYTES_Q8 } else { glimmer_proto::KV_ROW_BYTES };
        let slot_fn = if kv_q8 { kv_slot_bytes_q8 } else { kv_slot_bytes };

        let kv_avail = vram.usable_bytes.saturating_sub(VRAM_KV_BASE);
        let full_slot_bytes = slot_fn(target_seq);
        let (num_kv_slots, max_seq_len) = if kv_avail >= full_slot_bytes {
            let n = ((kv_avail / full_slot_bytes) as usize).clamp(1, MAX_KV_SLOTS);
            (n, target_seq)
        } else {
            let g_avail = kv_avail.saturating_sub(SWA_KV_BYTES + DF_KV_RING_BYTES);
            let seq = target_seq.min(
                (g_avail / ((glimmer_proto::NUM_GLOBAL_LAYERS * row_bytes) as u64)) as u32,
            );
            (1usize, seq)
        };
        let slot_kv_bytes = slot_fn(max_seq_len);
        let kv_map_bytes = (slot_kv_bytes as usize) * num_kv_slots;
        rt.map_vram_region(GPU_VA_KV_BASE, VRAM_KV_BASE, kv_map_bytes, true)
            .expect("map KV");
        engine::set_active_kv_slot(0, slot_kv_bytes);
        let uc_weights = parse_uc_weights(cmdline);
        engine::set_use_uc_weights(uc_weights);
        engine::set_use_tree_draft(!cmdline.contains("bmg_no_tree=1"));
        kprintln!(
            "[mmu]  mapped DESC_RING=16MiB SCRATCH=128MiB KV={}MiB ({} slots x {}MiB, max_seq={} tok/slot, kv_q8={}, uc_weights={}, pt_pages={})",
            kv_map_bytes / (1024 * 1024),
            num_kv_slots,
            slot_kv_bytes / (1024 * 1024),
            max_seq_len,
            kv_q8,
            uc_weights,
            rt.pt_pages_used()
        );

        let shm: &'static ShmLayout = match ctx.ivshmem {
            Some(s) => s,
            None => {
                kprintln!("[ipc]  FATAL: no ivshmem-plain device attached");
                loop {
                    core::hint::spin_loop();
                }
            }
        };
        let shm_base = shm as *const ShmLayout as usize;
        let bulk_base = (shm_base + BULK_OFFSET) as *mut u8;

        let vram_total_mib = (vram.total_bytes / (1024 * 1024)) as u32;
        shm.init_guest();
        shm.record_gsp_state(GspState::Ready, vram_bytes);
        shm.record_gpu_info(
            probed.pci.vendor_id,
            probed.pci.device_id,
            probed.gmd.raw,
            probed.media_gmd.map_or(0, |m| m.raw),
            probed.bar0.addr,
            bar2.addr,
            cpu_bar2_size,
        );
        shm.set_guest_state(GuestState::Ready);
        kprintln!("[ipc]  ivshmem READY (vram={} MiB); entering Muse-Glimmer loop", vram_total_mib);

        let mut weights_mapped_bytes: u64 = 0;
        let mut slots = [SlotState::EMPTY; MAX_KV_SLOTS];
        let mut active_slot: usize = 0;
        let mut tokens_generated: u64 = 0;
        let mut last_step_us: u32 = 0;
        let mut sampling_cfg = SamplingConfig::GREEDY;
        let mut gpu = GpuExec::new(&mut rt);
        let mut idle_spins: u32 = 0;

        loop {
            let Some(msg) = shm.h2g.try_pop() else {
                if idle_spins < 2_000_000 {
                    idle_spins += 1;
                    core::hint::spin_loop();
                } else {
                    // Sleep in Ring-0 HLT via LAPIC one-shot timer (10 ms) for sub-1% idle host CPU.
                    let _ = chaos::idle_us(10_000);
                }
                continue;
            };
            idle_spins = 0;

            let hdr_ref: Option<LoadedModel> = unsafe { *(&raw const MODEL_HDR) };

            let resp = match msg.kind() {
                MsgType::Ping => Message::new(MsgType::Pong, msg.seq, &[]),
                MsgType::InfoRequest => {
                    let mut p = [0u8; 48];
                    let used_mib = ((weights_mapped_bytes + SCRATCH_ARENA_BYTES as u64 + kv_map_bytes as u64)
                        / (1024 * 1024)) as u32;
                    wr_u32(&mut p, 0, used_mib);
                    wr_u32(&mut p, 4, vram_total_mib);
                    wr_u32(&mut p, 8, if hdr_ref.is_some() { 1 } else { 0 });
                    wr_u32(&mut p, 12, max_seq_len);
                    wr_u32(&mut p, 16, slots[active_slot].seq_pos);
                    wr_u32(&mut p, 20, last_step_us);
                    wr_u64(&mut p, 24, tokens_generated);
                    wr_u32(&mut p, 32, num_kv_slots as u32);
                    wr_u32(&mut p, 36, active_slot as u32);
                    Message::new(MsgType::InfoResponse, msg.seq, &p)
                }
                MsgType::ModelInit => {
                    let total_bytes = rd_u64(&msg.payload, 0);
                    let aligned = (total_bytes as usize).div_ceil(2 * 1024 * 1024) * (2 * 1024 * 1024);
                    kprintln!(
                        "[mdl]  ModelInit {} MiB (aligned {} MiB)",
                        total_bytes / (1024 * 1024),
                        aligned / (1024 * 1024)
                    );
                    if (aligned as u64) > WEIGHTS_ARENA_MAX_BYTES {
                        Message::new(MsgType::ErrorResponse, msg.seq, &[1])
                    } else {
                        match gpu.rt.map_vram_region(GPU_VA_WEIGHTS_BASE, VRAM_WEIGHTS_BASE, aligned, true)
                            .and_then(|()| gpu.rt.map_vram_region(GPU_VA_WEIGHTS_UC_BASE, VRAM_WEIGHTS_BASE, aligned, false))
                        {
                            Ok(()) => {
                                weights_mapped_bytes = aligned as u64;
                                slots = [SlotState::EMPTY; MAX_KV_SLOTS];
                                active_slot = 0;
                                engine::set_active_kv_slot(0, slot_kv_bytes);
                                unsafe { *(&raw mut MODEL_HDR) = None };
                                Message::new(MsgType::ModelAck, msg.seq, &[])
                            }
                            Err(e) => {
                                kprintln!("[mdl]  map_vram_region failed: {:?}", e);
                                Message::new(MsgType::ErrorResponse, msg.seq, &[1])
                            }
                        }
                    }
                }
                MsgType::ModelChunk => {
                    let rel_off = rd_u64(&msg.payload, 0);
                    let chunk_len = rd_u32(&msg.payload, 8) as usize;
                    if chunk_len > GLIMMER_BULK_MAX || rel_off + (chunk_len as u64) > weights_mapped_bytes {
                        Message::new(MsgType::ErrorResponse, msg.seq, &[2])
                    } else {
                        let slice = unsafe { core::slice::from_raw_parts(bulk_base, chunk_len) };
                        match gpu.rt.write_vram_bytes(VRAM_WEIGHTS_BASE + rel_off, slice) {
                            Ok(()) => Message::new(MsgType::ModelAck, msg.seq, &[]),
                            Err(e) => {
                                kprintln!("[mdl]  write_vram_bytes err: {:?}", e);
                                Message::new(MsgType::ErrorResponse, msg.seq, &[3])
                            }
                        }
                    }
                }
                MsgType::ModelFinalize => {
                    // Host copies the CHGL4NV4 (7,288 B) or CHGL3RCO (9,784 B) header into `ivshmem` bulk buffer.
                    let hdr_buf = unsafe { &mut (*(&raw mut HDR_BUF)).0 };
                    let bulk_hdr = unsafe { core::slice::from_raw_parts(bulk_base, HDR_BUF_MAX) };
                    hdr_buf.copy_from_slice(bulk_hdr);
                    if let Some(h) = GlimmerHeader::from_bytes(hdr_buf) {
                        let t_rp = chaos::time::now_us();
                        if let Err(e) = engine::repack_all_weights_tile16(&mut gpu, h) {
                            kprintln!("[mdl]  ERROR: Tile16x32 GPU repack failed: {:?}", e);
                            Message::new(MsgType::ErrorResponse, msg.seq, &[5])
                        } else {
                            let rp_ms = chaos::time::now_us().saturating_sub(t_rp) / 1000;
                            unsafe { *(&raw mut MODEL_HDR) = Some(LoadedModel::Nvfp4(h)) };
                            slots = [SlotState::EMPTY; MAX_KV_SLOTS];
                            active_slot = 0;
                            engine::set_active_kv_slot(0, slot_kv_bytes);
                            kprintln!(
                                "[mdl]  CHGL4NV4 v{} READY: {}L H={} V={} weights={} MiB ({} KV slots x {}K, Tile16x32 repack={}ms)",
                                h.version,
                                h.num_layers,
                                h.hidden_size,
                                h.vocab_size,
                                h.vram_total_bytes / (1024 * 1024),
                                num_kv_slots,
                                max_seq_len / 1024,
                                rp_ms
                            );
                            let mut p = [0u8; 16];
                            let used_mib = ((weights_mapped_bytes + SCRATCH_ARENA_BYTES as u64 + kv_map_bytes as u64)
                                / (1024 * 1024)) as u32;
                            wr_u32(&mut p, 0, used_mib);
                            wr_u32(&mut p, 4, vram_total_mib);
                            wr_u32(&mut p, 8, max_seq_len);
                            wr_u32(&mut p, 12, num_kv_slots as u32);
                            Message::new(MsgType::ModelAck, msg.seq, &p)
                        }
                    } else if let Some(h) = RcoHeader::from_bytes(hdr_buf) {
                        let t_rp = chaos::time::now_us();
                        // Reserve 386 MiB inside the 16.5 GiB WEIGHTS arena for the on-GPU Basalt Q2 LM proxy!
                        let q2_raw = ((h.vocab_size as u64) / 16) * ((h.hidden_size as u64) / 256) * 1280;
                        let q2_aligned = q2_raw.div_ceil(2 * 1024 * 1024) * (2 * 1024 * 1024);
                        if weights_mapped_bytes + q2_aligned <= WEIGHTS_ARENA_MAX_BYTES {
                            let q2_off = weights_mapped_bytes;
                            let q2_va = GPU_VA_WEIGHTS_BASE + q2_off;
                            let q2_uc_va = GPU_VA_WEIGHTS_UC_BASE + q2_off;
                            let q2_vram = VRAM_WEIGHTS_BASE + q2_off;
                            if gpu.rt.map_vram_region(q2_va, q2_vram, q2_aligned as usize, true).is_ok()
                                && gpu.rt.map_vram_region(q2_uc_va, q2_vram, q2_aligned as usize, false).is_ok()
                            {
                                rco_engine::set_lm_q2_off(q2_off);
                                weights_mapped_bytes += q2_aligned;
                            } else {
                                rco_engine::set_lm_q2_off(0);
                            }
                        } else {
                            rco_engine::set_lm_q2_off(0);
                        }
                        if let Err(e) = rco_engine::finalize_rco_weights(&mut gpu, h) {
                            kprintln!("[mdl]  ERROR: CHGL3RCO DFlash-2 repack failed: {:?}", e);
                            Message::new(MsgType::ErrorResponse, msg.seq, &[5])
                        } else {
                            let rp_ms = chaos::time::now_us().saturating_sub(t_rp) / 1000;
                            unsafe { *(&raw mut MODEL_HDR) = Some(LoadedModel::Rco(h)) };
                            slots = [SlotState::EMPTY; MAX_KV_SLOTS];
                            active_slot = 0;
                            engine::set_active_kv_slot(0, slot_kv_bytes);
                            kprintln!(
                                "[mdl]  CHGL3RCO v{} READY: {}L H={} V={} weights={} MiB ({} KV slots x {}K, df2 repack={}ms)",
                                h.version,
                                h.num_layers,
                                h.hidden_size,
                                h.vocab_size,
                                h.vram_total_bytes / (1024 * 1024),
                                num_kv_slots,
                                max_seq_len / 1024,
                                rp_ms
                            );
                            let mut p = [0u8; 16];
                            let used_mib = ((weights_mapped_bytes + SCRATCH_ARENA_BYTES as u64 + kv_map_bytes as u64)
                                / (1024 * 1024)) as u32;
                            wr_u32(&mut p, 0, used_mib);
                            wr_u32(&mut p, 4, vram_total_mib);
                            wr_u32(&mut p, 8, max_seq_len);
                            wr_u32(&mut p, 12, num_kv_slots as u32);
                            Message::new(MsgType::ModelAck, msg.seq, &p)
                        }
                    } else {
                        kprintln!("[mdl]  ERROR: invalid CHGL4NV4 / CHGL3RCO header");
                        Message::new(MsgType::ErrorResponse, msg.seq, &[4])
                    }
                }
                MsgType::TokenStep => {
                    let cmd = rd_u32(&msg.payload, 0);
                    match (cmd, hdr_ref) {
                        (CMD_HEALTH, _) => {
                            let mut p = [0u8; 48];
                            let used_mib = ((weights_mapped_bytes + SCRATCH_ARENA_BYTES as u64 + kv_map_bytes as u64)
                                / (1024 * 1024)) as u32;
                            wr_u32(&mut p, 0, used_mib);
                            wr_u32(&mut p, 4, vram_total_mib);
                            wr_u32(&mut p, 8, if hdr_ref.is_some() { 1 } else { 0 });
                            wr_u32(&mut p, 12, max_seq_len);
                            wr_u32(&mut p, 16, slots[active_slot].seq_pos);
                            wr_u32(&mut p, 20, last_step_us);
                            wr_u64(&mut p, 24, tokens_generated);
                            wr_u32(&mut p, 32, num_kv_slots as u32);
                            wr_u32(&mut p, 36, active_slot as u32);
                            Message::new(MsgType::InfoResponse, msg.seq, &p)
                        }
                        (CMD_SELECT_SLOT, _) => {
                            // Flush any queued DFlash-2 tap commit into the outgoing slot before switching!
                            if let Err(e) = gpu.flush() {
                                kprintln!("[slt]  ERROR deferred flush before select_slot: {:?}", e);
                                Message::new(MsgType::ErrorResponse, msg.seq, &[22])
                            } else {
                                let slot_id = rd_u32(&msg.payload, 4) as usize;
                                if slot_id >= num_kv_slots {
                                    Message::new(MsgType::ErrorResponse, msg.seq, &[16])
                                } else {
                                    active_slot = slot_id;
                                    engine::set_active_kv_slot(active_slot, slot_kv_bytes);
                                    let mut p = [0u8; 16];
                                    wr_u32(&mut p, 0, active_slot as u32);
                                    wr_u32(&mut p, 4, num_kv_slots as u32);
                                    wr_u32(&mut p, 8, slots[active_slot].seq_pos);
                                    wr_u32(&mut p, 12, max_seq_len);
                                    Message::new(MsgType::ModelAck, msg.seq, &p)
                                }
                            }
                        }
                        (CMD_RESET, _) => {
                            if let Err(e) = gpu.flush() {
                                kprintln!("[rst]  ERROR deferred flush before reset: {:?}", e);
                                Message::new(MsgType::ErrorResponse, msg.seq, &[22])
                            } else {
                                let st = &mut slots[active_slot];
                                st.seq_pos = 0;
                                st.max_kv_written = 0;
                                if sampling_cfg.has_penalties() || st.counts_initialized {
                                    if let Err(e) = clear_token_counts(&mut gpu, active_slot) {
                                        kprintln!("[rst]  ERROR clearing counts slot={}: {:?}", active_slot, e);
                                        st.counts_initialized = false;
                                        Message::new(MsgType::ErrorResponse, msg.seq, &[19])
                                    } else {
                                        st.counts_initialized = true;
                                        Message::new(MsgType::ModelAck, msg.seq, &[])
                                    }
                                } else {
                                    Message::new(MsgType::ModelAck, msg.seq, &[])
                                }
                            }
                        }
                        (CMD_SET_SAMPLING, _) => {
                            if let Err(e) = gpu.flush() {
                                kprintln!("[smp]  ERROR deferred flush before set_sampling: {:?}", e);
                                Message::new(MsgType::ErrorResponse, msg.seq, &[22])
                            } else {
                                sampling_cfg = SamplingConfig {
                                    top_k: rd_u32(&msg.payload, 4),
                                    top_p: f32::from_bits(rd_u32(&msg.payload, 8)),
                                    min_p: f32::from_bits(rd_u32(&msg.payload, 12)),
                                    presence_penalty: f32::from_bits(rd_u32(&msg.payload, 16)),
                                    frequency_penalty: f32::from_bits(rd_u32(&msg.payload, 20)),
                                };
                                let reset_counts = rd_u32(&msg.payload, 24) != 0;
                                let st = &mut slots[active_slot];
                                if (reset_counts && sampling_cfg.has_penalties())
                                    || (sampling_cfg.has_penalties() && !st.counts_initialized)
                                {
                                    if let Err(e) = clear_token_counts(&mut gpu, active_slot) {
                                        kprintln!("[smp]  ERROR clearing counts slot={}: {:?}", active_slot, e);
                                        st.counts_initialized = false;
                                        Message::new(MsgType::ErrorResponse, msg.seq, &[20])
                                    } else {
                                        st.counts_initialized = true;
                                        Message::new(MsgType::ModelAck, msg.seq, &[])
                                    }
                                } else {
                                    Message::new(MsgType::ModelAck, msg.seq, &[])
                                }
                            }
                        }
                        (CMD_TRUNCATE, _) => {
                            if let Err(e) = gpu.flush() {
                                kprintln!("[trn]  ERROR deferred flush before truncate: {:?}", e);
                                Message::new(MsgType::ErrorResponse, msg.seq, &[22])
                            } else {
                                let new_pos = rd_u32(&msg.payload, 4);
                                let st = &mut slots[active_slot];
                                // Exact lossless 4096-slot ring safety check for SWA-2048 + DFlash-2:
                                // if `max_kv_written <= 4096` no slot ever wrapped; otherwise `[new_pos-2048 .. new_pos)`
                                // is untouched iff `max_kv_written - new_pos <= 2048`.
                                let safe = new_pos <= st.seq_pos
                                    && (st.max_kv_written <= 4096
                                        || st.max_kv_written.saturating_sub(new_pos) <= 2048);
                                let mut p = [0u8; 8];
                                if safe {
                                    st.seq_pos = new_pos;
                                    wr_u32(&mut p, 0, 1);
                                    wr_u32(&mut p, 4, st.seq_pos);
                                } else {
                                    st.seq_pos = 0;
                                    st.max_kv_written = 0;
                                    wr_u32(&mut p, 0, 0);
                                    wr_u32(&mut p, 4, 0);
                                }
                                Message::new(MsgType::ModelAck, msg.seq, &p)
                            }
                        }
                        (CMD_PREFILL, Some(hdr)) => {
                            let count = rd_u32(&msg.payload, 4) as usize;
                            let sample_last = rd_u32(&msg.payload, 8) != 0;
                            let inv_temp = f32::from_bits(rd_u32(&msg.payload, 12));
                            let rng_seed = rd_u64(&msg.payload, 16);
                            let start_pos = slots[active_slot].seq_pos;
                            if count == 0 || count * 4 > GLIMMER_BULK_MAX {
                                Message::new(MsgType::ErrorResponse, msg.seq, &[10])
                            } else if (start_pos as u64).saturating_add(count as u64) > max_seq_len as u64 {
                                kprintln!(
                                    "[pf]   ERROR slot={} pos={} + count={} exceeds max_seq_len={}",
                                    active_slot, start_pos, count, max_seq_len
                                );
                                Message::new(MsgType::ErrorResponse, msg.seq, &[21])
                            } else {
                                let t0 = time::now_us();
                                let raw = unsafe { core::slice::from_raw_parts(bulk_base, count * 4) };
                                let mut done = 0usize;
                                let mut sampled = 0u32;
                                let mut err_code = 0u8;
                                let mut chunk_buf = [0u32; MAX_PREFILL_BATCH];
                                while done < count {
                                    let rem = count - done;
                                    // `17..=32` tokens run 2x faster as `16 + tail` on the 33ms M=16 path
                                    // than launching a 125ms `M=128` 256-GRF prefill tile!
                                    let n = if rem > 16 && rem <= 32 {
                                        16
                                    } else {
                                        rem.min(MAX_PREFILL_BATCH)
                                    };
                                    for i in 0..n {
                                        let o = (done + i) * 4;
                                        chunk_buf[i] = rd_u32(raw, o);
                                    }
                                    let is_last = done + n == count;
                                    // DFlash-2 ring holds 4096 slots (2048 window + 2048 prefix-cache rollback);
                                    // skip redundant tap capture+commit on earlier chunks of >4K prefills.
                                    let commit_df = (done + n + 4096) > count;
                                    let cur_pos = slots[active_slot].seq_pos;
                                    let res = match hdr {
                                        LoadedModel::Nvfp4(h) => engine::forward_chunk(
                                            &mut gpu, h, &chunk_buf[..n], cur_pos, max_seq_len,
                                            sample_last && is_last, commit_df, inv_temp, sampling_cfg, rng_seed,
                                        ),
                                        LoadedModel::Rco(h) => rco_engine::forward_chunk_rco(
                                            &mut gpu, h, &chunk_buf[..n], cur_pos, max_seq_len,
                                            sample_last && is_last, commit_df, inv_temp, sampling_cfg, rng_seed,
                                        ),
                                    };
                                    match res {
                                        Ok(tok) => {
                                            let st = &mut slots[active_slot];
                                            st.seq_pos = st.seq_pos.saturating_add(n as u32);
                                            st.max_kv_written = st.max_kv_written.max(st.seq_pos);
                                            if let Some(t) = tok {
                                                sampled = t;
                                                tokens_generated += 1;
                                                record_generated_token(&mut gpu, active_slot, t, sampling_cfg);
                                            }
                                            done += n;
                                        }
                                        Err(e) => {
                                            kprintln!("[pf]   ERROR at slot={} pos={}: {:?}", active_slot, cur_pos, e);
                                            // Invalidate this slot's KV cursor so guest and proxy never
                                            // desync after a partial prefill failure.
                                            let st = &mut slots[active_slot];
                                            st.seq_pos = 0;
                                            st.max_kv_written = 0;
                                            err_code = 11;
                                            break;
                                        }
                                    }
                                }
                                let dt_us = time::now_us().saturating_sub(t0) as u32;
                                last_step_us = dt_us;
                                if err_code != 0 {
                                    Message::new(MsgType::ErrorResponse, msg.seq, &[err_code])
                                } else {
                                    kprintln!(
                                        "[pf]   slot={} {} tok -> pos={} next={} ({} ms)",
                                        active_slot,
                                        count,
                                        slots[active_slot].seq_pos,
                                        sampled,
                                        dt_us / 1000
                                    );
                                    let mut p = [0u8; 16];
                                    wr_u32(&mut p, 0, sampled);
                                    wr_u32(&mut p, 4, slots[active_slot].seq_pos);
                                    wr_u32(&mut p, 8, dt_us);
                                    Message::new(MsgType::ModelAck, msg.seq, &p)
                                }
                            }
                        }
                        (CMD_DECODE_STEP, Some(hdr)) => {
                            let tok_id = rd_u32(&msg.payload, 4);
                            let inv_temp = f32::from_bits(rd_u32(&msg.payload, 8));
                            let rng_seed = rd_u64(&msg.payload, 12);
                            let cur_pos = slots[active_slot].seq_pos;
                            if cur_pos >= max_seq_len {
                                Message::new(MsgType::ErrorResponse, msg.seq, &[21])
                            } else {
                                let t0 = time::now_us();
                                let res = match hdr {
                                    LoadedModel::Nvfp4(h) => engine::forward_chunk(
                                        &mut gpu, h, &[tok_id], cur_pos, max_seq_len, true, true, inv_temp, sampling_cfg, rng_seed,
                                    ),
                                    LoadedModel::Rco(h) => rco_engine::forward_chunk_rco(
                                        &mut gpu, h, &[tok_id], cur_pos, max_seq_len, true, true, inv_temp, sampling_cfg, rng_seed,
                                    ),
                                };
                                match res {
                                    Ok(Some(next_tok)) => {
                                        let st = &mut slots[active_slot];
                                        st.seq_pos = st.seq_pos.saturating_add(1);
                                        st.max_kv_written = st.max_kv_written.max(st.seq_pos);
                                        tokens_generated += 1;
                                        record_generated_token(&mut gpu, active_slot, next_tok, sampling_cfg);
                                        let dt_us = time::now_us().saturating_sub(t0) as u32;
                                        last_step_us = dt_us;
                                        let mut p = [0u8; 16];
                                        wr_u32(&mut p, 0, next_tok);
                                        wr_u32(&mut p, 4, st.seq_pos);
                                        wr_u32(&mut p, 8, dt_us);
                                        Message::new(MsgType::ModelAck, msg.seq, &p)
                                    }
                                    Ok(None) => Message::new(MsgType::ErrorResponse, msg.seq, &[12]),
                                    Err(e) => {
                                        kprintln!("[dec]  ERROR at slot={} pos={}: {:?}", active_slot, cur_pos, e);
                                        Message::new(MsgType::ErrorResponse, msg.seq, &[13])
                                    }
                                }
                            }
                        }
                        (CMD_DECODE_SPEC, Some(hdr)) => {
                            let anchor_tok = rd_u32(&msg.payload, 4);
                            let inv_temp = f32::from_bits(rd_u32(&msg.payload, 8));
                            let rng_seed = rd_u64(&msg.payload, 12);
                            let max_emit = (rd_u32(&msg.payload, 20) as usize).clamp(1, 16);
                            let cur_pos = slots[active_slot].seq_pos;
                            if cur_pos >= max_seq_len {
                                Message::new(MsgType::ErrorResponse, msg.seq, &[21])
                            } else {
                                let t0 = time::now_us();
                                let res = match hdr {
                                    LoadedModel::Nvfp4(h) => engine::speculative_step(
                                        &mut gpu, h, anchor_tok, cur_pos, cur_pos, max_seq_len, max_emit, inv_temp, sampling_cfg, rng_seed,
                                    ),
                                    LoadedModel::Rco(h) => rco_engine::speculative_step_rco(
                                        &mut gpu, h, anchor_tok, cur_pos, cur_pos, max_seq_len, max_emit, inv_temp, sampling_cfg, rng_seed,
                                    ),
                                };
                                match res {
                                    Ok((acc, emitted)) => {
                                        let b_ver = (glimmer_proto::DF_BLOCK_SIZE as u32)
                                            .min(max_seq_len.saturating_sub(cur_pos));
                                        let st = &mut slots[active_slot];
                                        st.max_kv_written = st.max_kv_written.max(cur_pos.saturating_add(b_ver));
                                        st.seq_pos = st.seq_pos.saturating_add(acc as u32);
                                        tokens_generated += acc as u64;
                                        for &et in &emitted[..acc] {
                                            record_generated_token(&mut gpu, active_slot, et, sampling_cfg);
                                        }
                                        let dt_us = time::now_us().saturating_sub(t0) as u32;
                                        last_step_us = dt_us;
                                        let bulk = unsafe {
                                            core::slice::from_raw_parts_mut(bulk_base, acc * 4)
                                        };
                                        for i in 0..acc {
                                            bulk[i * 4..i * 4 + 4]
                                                .copy_from_slice(&emitted[i].to_le_bytes());
                                        }
                                        let mut p = [0u8; 16];
                                        wr_u32(&mut p, 0, acc as u32);
                                        wr_u32(&mut p, 4, st.seq_pos);
                                        wr_u32(&mut p, 8, dt_us);
                                        Message::new(MsgType::ModelAck, msg.seq, &p)
                                    }
                                    Err(e) => {
                                        kprintln!("[spec] ERROR at slot={} pos={}: {:?}", active_slot, cur_pos, e);
                                        Message::new(MsgType::ErrorResponse, msg.seq, &[15])
                                    }
                                }
                            }
                        }
                        (CMD_DECODE_SPEC_BATCH, Some(hdr)) => {
                            let n_users = rd_u32(&msg.payload, 4) as usize;
                            if n_users == 0 || n_users > num_kv_slots || n_users > MAX_KV_SLOTS {
                                Message::new(MsgType::ErrorResponse, msg.seq, &[16])
                            } else {
                                let t0 = time::now_us();
                                let raw_in = unsafe {
                                    core::slice::from_raw_parts(bulk_base, n_users * BATCH_SLOT_REQ_BYTES)
                                };
                                let mut reqs = [BatchSlotReq::default(); MAX_KV_SLOTS];
                                let mut valid = true;
                                for i in 0..n_users {
                                    reqs[i] = BatchSlotReq::from_bytes(
                                        &raw_in[i * BATCH_SLOT_REQ_BYTES..(i + 1) * BATCH_SLOT_REQ_BYTES],
                                    );
                                    let sidx = reqs[i].slot_idx as usize;
                                    if sidx >= num_kv_slots {
                                        valid = false;
                                        break;
                                    }
                                    for j in 0..i {
                                        if reqs[j].slot_idx == reqs[i].slot_idx {
                                            valid = false;
                                            break;
                                        }
                                    }
                                }
                                if !valid {
                                    Message::new(MsgType::ErrorResponse, msg.seq, &[17])
                                } else {
                                    let has_df = match hdr {
                                        LoadedModel::Nvfp4(h) => engine::has_dflash2(h),
                                        LoadedModel::Rco(h) => rco_engine::has_dflash2_rco(h),
                                    };
                                    let slot_budget = (DF_BLOCK_SIZE / n_users).max(1);
                                    let mut plans = [engine::BatchUserPlan {
                                        slot_idx: 0,
                                        seq_pos: 0,
                                        anchor_tok: 0,
                                        row_off: 0,
                                        len: 1,
                                        max_emit: 1,
                                        want_df_taps: false,
                                        inv_temp: 0.0,
                                        sampling: SamplingConfig::GREEDY,
                                        rng_seed: 0,
                                    }; MAX_KV_SLOTS];
                                    let mut row_off = 0u32;
                                    let mut prep_err: u8 = 0;
                                    for i in 0..n_users {
                                        let r = reqs[i];
                                        let sidx = r.slot_idx as usize;
                                        let cur_pos = slots[sidx].seq_pos;
                                        let room = max_seq_len.saturating_sub(cur_pos) as usize;
                                        if room == 0 {
                                            prep_err = 21;
                                            break;
                                        }
                                        if r.sampling.has_penalties() && !slots[sidx].counts_initialized {
                                            if let Err(e) = gpu.flush() {
                                                kprintln!("[batch] ERROR deferred flush slot={}: {:?}", sidx, e);
                                                prep_err = 22;
                                                break;
                                            }
                                            if let Err(e) = clear_token_counts(&mut gpu, sidx) {
                                                kprintln!("[batch] ERROR clearing counts slot={}: {:?}", sidx, e);
                                                prep_err = 20;
                                                break;
                                            }
                                            slots[sidx].counts_initialized = true;
                                        }
                                        let use_spec = (r.flags & BATCH_FLAG_USE_SPEC) != 0 && has_df;
                                        let max_emit = (r.max_emit as usize).clamp(1, DF_BLOCK_SIZE);
                                        let len = if use_spec {
                                            slot_budget.min(max_emit).min(room).max(1) as u32
                                        } else {
                                            1u32
                                        };
                                        plans[i] = engine::BatchUserPlan {
                                            slot_idx: sidx,
                                            seq_pos: cur_pos,
                                            anchor_tok: r.anchor_tok,
                                            row_off,
                                            len,
                                            max_emit,
                                            want_df_taps: use_spec,
                                            inv_temp: r.inv_temp,
                                            sampling: r.sampling,
                                            rng_seed: r.rng_seed,
                                        };
                                        row_off += len;
                                    }

                                    if prep_err != 0 {
                                        Message::new(MsgType::ErrorResponse, msg.seq, &[prep_err])
                                    } else {
                                        let res = match hdr {
                                            LoadedModel::Nvfp4(h) => engine::decode_batch(
                                                &mut gpu,
                                                h,
                                                &plans[..n_users],
                                                max_seq_len,
                                            ),
                                            LoadedModel::Rco(h) => rco_engine::decode_batch_rco(
                                                &mut gpu,
                                                h,
                                                &plans[..n_users],
                                                max_seq_len,
                                            ),
                                        };
                                        match res {
                                            Ok(resps) => {
                                                let mut total_acc = 0u64;
                                                let raw_out = unsafe {
                                                    core::slice::from_raw_parts_mut(
                                                        bulk_base,
                                                        n_users * BATCH_SLOT_RESP_BYTES,
                                                    )
                                                };
                                                for i in 0..n_users {
                                                    let p = plans[i];
                                                    let resp = resps[i];
                                                    let st = &mut slots[p.slot_idx];
                                                    st.max_kv_written = st.max_kv_written.max(p.seq_pos.saturating_add(p.len));
                                                    st.seq_pos = resp.new_pos;
                                                    let acc = resp.acc as usize;
                                                    total_acc += acc as u64;
                                                    for &et in &resp.tokens[..acc] {
                                                        record_generated_token(&mut gpu, p.slot_idx, et, p.sampling);
                                                    }
                                                    let mut rec = [0u8; BATCH_SLOT_RESP_BYTES];
                                                    resp.to_bytes(&mut rec);
                                                    raw_out[i * BATCH_SLOT_RESP_BYTES..(i + 1) * BATCH_SLOT_RESP_BYTES]
                                                        .copy_from_slice(&rec);
                                                }
                                                tokens_generated += total_acc;
                                                let dt_us = time::now_us().saturating_sub(t0) as u32;
                                                last_step_us = dt_us;
                                                let mut pl = [0u8; 8];
                                                wr_u32(&mut pl, 0, n_users as u32);
                                                wr_u32(&mut pl, 4, dt_us);
                                                Message::new(MsgType::ModelAck, msg.seq, &pl)
                                            }
                                            Err(e) => {
                                                kprintln!("[batch] ERROR n={}: {:?}", n_users, e);
                                                Message::new(MsgType::ErrorResponse, msg.seq, &[18])
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        (CMD_BENCH, Some(hdr)) => {
                            let _ = gpu.flush();
                            let pm = rd_u32(&msg.payload, 4).clamp(4, MAX_PREFILL_BATCH as u32);
                            let res = match hdr {
                                LoadedModel::Nvfp4(h) => engine::bench_breakdown(&mut gpu, h, pm),
                                LoadedModel::Rco(h) => rco_engine::bench_breakdown_rco(&mut gpu, h, pm),
                            };
                            match res {
                                Ok(()) => Message::new(MsgType::ModelAck, msg.seq, &[]),
                                Err(e) => {
                                    kprintln!("[bench] ERROR: {:?}", e);
                                    Message::new(MsgType::ErrorResponse, msg.seq, &[14])
                                }
                            }
                        }
                        _ => Message::new(MsgType::ErrorResponse, msg.seq, &[99]),
                    }
                }
                MsgType::Shutdown => {
                    shm.set_guest_state(GuestState::Offline);
                    let reply = Message::new(MsgType::Pong, msg.seq, b"bye");
                    let _ = shm.g2h.try_push(reply);
                    chaos::halt();
                }
                _ => Message::new(MsgType::ErrorResponse, msg.seq, &[98]),
            };

            while shm.g2h.try_push(resp).is_err() {
                core::hint::spin_loop();
            }
        }
    }
}

chaos::entry!(B70GlimmerModule);

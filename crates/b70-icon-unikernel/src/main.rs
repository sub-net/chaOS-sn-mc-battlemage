#![no_std]
#![no_main]

//! `b70-icon-unikernel`: chaOS Ring-0 PVH unikernel serving FLUX.2-klein-base-4B + AlphaVAE
//! (4-channel native RGBA) on Intel Arc Pro B60 (24 GiB, `BMG-G21`, with or without ReBAR) and
//! Intel Arc Pro B70 (32 GiB, `BMG-G31`) over lock-free `ivshmem-plain` IPC.

mod dit;
mod gpu_ops;
mod qwen3;
mod vae;

use chaos::bmg::ccs::{CcsRuntime, KernelConfig, SimdWidth};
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
use flux2_proto::{
    ACT_ARENA_BYTES, CMD_CONCEPT_PROBE, CMD_DENOISE_AND_DECODE, CMD_ENCODE_TEXT, CMD_HEALTH,
    CMD_VAE_ENCODE_REF, DESC_RING_BYTES, FLAG_APG, FLAG_CFG_ZERO_STAR, FLAG_CONCEPT_MASK,
    FLAG_DO_CFG, FLAG_HICACHE, FLAG_LIMITED_CFG, FLAG_USE_EXTRACT_LORA, FLAG_USE_INT8, Flux2Header,
    GPU_VA_ACT_BASE, GPU_VA_DESC_RING_BASE, GPU_VA_MERGED_BASE, GPU_VA_WEIGHTS_BASE, HEADER_BYTES,
    ICON_BULK_MAX, MAX_CONCEPT_TOKENS, MAX_REFS, MERGED_ARENA_BYTES, MIN_USABLE_VRAM_BYTES,
    TXT_SEQ_LEN, VRAM_ACT_BASE, VRAM_DESC_RING_BASE, VRAM_MERGED_BASE, VRAM_WEIGHTS_BASE,
    WEIGHTS_ARENA_MAX_BYTES, kslot,
};

use crate::dit::{DenoiseConfig, Int8WeightsTable};
use crate::gpu_ops::{GpuExec, act, act_va, act_vram};

static mut HDR_BUF: [u8; HEADER_BYTES] = [0u8; HEADER_BYTES];
static mut MODEL_HDR: Option<Flux2Header> = None;
static mut INT8_TBL: Option<Int8WeightsTable> = None;

struct B70IconModule;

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

fn load_flux2_kernels(rt: &mut CcsRuntime, initrd: &[u8]) -> Result<(), &'static str> {
    let table: [(usize, &str, KernelConfig); kslot::COUNT] = [
        (
            kslot::GEMM_BF16,
            "flux2_gemm_bf16.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                local_size: [16, 4, 4],
                threads_per_tg: 16,
                max_threads: 2047,
                large_grf: true,
                systolic: true,
                l1_uncached: false,
                slm_bytes: 0,
                num_barriers_enc: 0,
            },
        ),
        (
            kslot::RMSNORM_BF16,
            "flux2_rmsnorm_bf16.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                local_size: [16, 4, 1],
                threads_per_tg: 4,
                max_threads: 2047,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 32,
                num_barriers_enc: 1,
            },
        ),
        (
            kslot::ROPE_1D_BF16,
            "flux2_rope_1d_bf16.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                local_size: [16, 4, 1],
                threads_per_tg: 4,
                max_threads: 2047,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 0,
                num_barriers_enc: 0,
            },
        ),
        (
            kslot::ROPE_4D_BF16,
            "flux2_rope_4d_bf16.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                local_size: [16, 4, 1],
                threads_per_tg: 4,
                max_threads: 2047,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 0,
                num_barriers_enc: 0,
            },
        ),
        (
            kslot::FLASH_ATTN_BF16,
            "flux2_flash_attn_bf16.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                local_size: [16, 16, 1],
                threads_per_tg: 16,
                max_threads: 2047,
                large_grf: true,
                systolic: true,
                l1_uncached: false,
                slm_bytes: 16640,
                num_barriers_enc: 1,
            },
        ),
        (
            kslot::ADALN_MOD_BF16,
            "flux2_adaln_mod_bf16.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                local_size: [16, 4, 1],
                threads_per_tg: 4,
                max_threads: 2047,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 32,
                num_barriers_enc: 1,
            },
        ),
        (
            kslot::SWIGLU_BF16,
            "flux2_swiglu_bf16.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                local_size: [16, 8, 1],
                threads_per_tg: 8,
                max_threads: 2047,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 0,
                num_barriers_enc: 0,
            },
        ),
        (
            kslot::ELEM_OPS,
            "flux2_elem_ops.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                local_size: [16, 8, 1],
                threads_per_tg: 8,
                max_threads: 2047,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 128,
                num_barriers_enc: 1,
            },
        ),
        (
            kslot::VAE_GN_SILU,
            "vae_gn_silu_f32.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                local_size: [16, 4, 1],
                threads_per_tg: 4,
                max_threads: 2047,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 32,
                num_barriers_enc: 1,
            },
        ),
        (
            kslot::VAE_CONV2D,
            "vae_conv2d_f32.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                local_size: [16, 8, 1],
                threads_per_tg: 8,
                max_threads: 2047,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 1024,
                num_barriers_enc: 1,
            },
        ),
        (
            kslot::VAE_SPATIAL,
            "vae_spatial_f32.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                local_size: [16, 4, 1],
                threads_per_tg: 4,
                max_threads: 2047,
                large_grf: true,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 8192,
                num_barriers_enc: 0,
            },
        ),
        (
            kslot::GEMM_BF16_256,
            "flux2_gemm_bf16_256.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                local_size: [16, 8, 4],
                threads_per_tg: 32,
                max_threads: 2047,
                large_grf: true,
                systolic: true,
                l1_uncached: false,
                slm_bytes: 0,
                num_barriers_enc: 0,
            },
        ),
        (
            kslot::GEMM_W8A8_256,
            "flux2_gemm_w8a8_256.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                local_size: [16, 8, 4],
                threads_per_tg: 32,
                max_threads: 2047,
                large_grf: true,
                systolic: true,
                l1_uncached: false,
                slm_bytes: 0,
                num_barriers_enc: 0,
            },
        ),
        (
            kslot::QUANT_I8,
            "flux2_quant_i8.bin",
            KernelConfig {
                simd: SimdWidth::Simd16,
                local_size: [16, 8, 1],
                threads_per_tg: 8,
                max_threads: 2047,
                large_grf: false,
                systolic: false,
                l1_uncached: false,
                slm_bytes: 32,
                num_barriers_enc: 1,
            },
        ),
    ];

    for (slot, name, cfg) in table {
        let blob = find_tar_entry(initrd, name).ok_or("missing kernel in initrd")?;
        let isa_bytes = rt
            .load_kernel(slot, blob, cfg)
            .map_err(|_| "load_kernel failed")?;
        kprintln!("[ccs]  loaded slot {:2} {:26} ({} B ISA)", slot, name, isa_bytes);
    }
    Ok(())
}

impl Module for B70IconModule {
    const NAME: &'static str = "b70-icon-unikernel";
    const VERSION: &'static str = "0.1.0-flux2-rgba";

    fn run(ctx: &mut BootContext) -> ! {
        kprintln!("[icon] chaOS Ring-0 B70 FLUX.2-klein-base-4B + AlphaVAE starting");

        let initrd = match ctx.initrd {
            Some(r) => r,
            None => {
                kprintln!("[icon] FATAL: no -initrd tar bundle");
                loop {
                    core::hint::spin_loop();
                }
            }
        };
        let guc_blob = match find_tar_entry(initrd, "bmg_guc_70.bin") {
            Some(b) => b,
            None => {
                kprintln!("[icon] FATAL: bmg_guc_70.bin not in initrd");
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
                Ok(g) => {
                    kprintln!(
                        "[gpu]  {:04x}:{:04x} ({}) BAR0={:#x} BAR2={:#x} ({} MiB) GMD={:#x}",
                        dev.vendor_id,
                        dev.device_id,
                        gpu::card_name(dev.device_id),
                        g.bar0.addr,
                        g.bar2.map_or(0, |b| b.addr),
                        g.bar2.map_or(0, |b| b.size / (1024 * 1024)),
                        g.gmd.raw
                    );
                    g
                }
                Err(e) => {
                    kprintln!("[gpu]  FATAL probe error: {:?}", e);
                    loop {
                        core::hint::spin_loop();
                    }
                }
            },
            _ => {
                kprintln!("[gpu]  FATAL: no Intel Arc GPU found on PCIe ECAM");
                loop {
                    core::hint::spin_loop();
                }
            }
        };

        let bar2 = match probed.bar2 {
            Some(b) if b.addr != 0 && b.size >= 64 * 1024 * 1024 => b,
            _ => {
                kprintln!("[gpu]  FATAL: BAR2 LMEMBAR missing or < 64 MiB");
                loop {
                    core::hint::spin_loop();
                }
            }
        };
        let vram = probed.vram;
        let vram_bytes = vram.total_bytes;
        let vram_total_mib = (vram.total_bytes / (1024 * 1024)) as u32;
        let mut cpu_bar2_size = vram.cpu_visible_bytes;
        if let Some(cmd) = ctx.cmdline {
            for tok in cmd.split_ascii_whitespace() {
                if let Some(val) = tok.strip_prefix("bmg_bar2_mib=") {
                    if let Ok(mib) = val.parse::<u64>() {
                        let cap = mib.saturating_mul(1024 * 1024);
                        if cap >= 64 * 1024 * 1024 && cap < cpu_bar2_size {
                            cpu_bar2_size = cap;
                            kprintln!(
                                "[gpu]  BAR2 CPU aperture capped to {} MiB (forced non-ReBAR test; hw BAR2={} MiB)",
                                mib,
                                bar2.size / (1024 * 1024)
                            );
                        }
                    }
                }
            }
        }
        kprintln!(
            "[vram] total={} MiB usable={} MiB bar2_cpu={} MiB gsm_base={:#x} rebar={}",
            vram.total_bytes / (1024 * 1024),
            vram.usable_bytes / (1024 * 1024),
            cpu_bar2_size / (1024 * 1024),
            vram.gsm_base,
            cpu_bar2_size >= vram.usable_bytes
        );
        if vram.usable_bytes < MIN_USABLE_VRAM_BYTES {
            kprintln!(
                "[vram] FATAL: usable VRAM {} MiB < required {} MiB",
                vram.usable_bytes / (1024 * 1024),
                MIN_USABLE_VRAM_BYTES / (1024 * 1024)
            );
            loop {
                core::hint::spin_loop();
            }
        }
        let bar0 = unsafe { MmioRegion::new(probed.bar0.addr as usize, probed.bar0.size as usize) };

        // Boot GuC, enable all 4 BMG compute slices -> CCS0, boost GT to fused RP0 (~2800 MHz)
        let css = match UcCssView::parse(guc_blob) {
            Ok(c) => c,
            Err(e) => {
                kprintln!("[guc]  FATAL UcCssView parse: {:?}", e);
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
        kprintln!("[guc]  READY status={:#010x}", sess.status.raw_status);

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

        let hwcfg_info = match guc::fetch_hwconfig(&bar0, &mut ctx.dma, &mut ggtt, 200_000) {
            Ok(hc) => {
                kprintln!(
                    "[guc]  H2G GET_HWCONFIG OK: dss={} eu/dss={} tpe={} ccs={} bcs={}",
                    hc.max_subslices,
                    hc.max_eu_per_dss,
                    hc.threads_per_eu,
                    hc.max_ccs,
                    hc.max_bcs
                );
                Some(hc)
            }
            Err(e) => {
                kprintln!("[guc]  H2G GET_HWCONFIG skipped: {:?}", e);
                None
            }
        };
        let hw_xe_cores = guc::compute_xe_core_count(hwcfg_info.as_ref(), probed.gmd);
        let hw_max_threads = guc::compute_max_hw_threads(hwcfg_info.as_ref(), probed.gmd);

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
        kprintln!(
            "[gpu]  GT freq: {} -> {} MHz (RP0={})",
            pre_f.act_mhz,
            post_f.act_mhz,
            pre_f.rp0_mhz
        );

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
        let bcs_lrc = match Xe2Lrc::create(&bar0, &mut ctx.dma, &mut ggtt, EngineKind::Bcs0, 0, pdp4, 1) {
            Ok(l) => l,
            Err(e) => {
                kprintln!("[lrc]  FATAL bcs0 Xe2Lrc::create: {:?}", e);
                loop {
                    core::hint::spin_loop();
                }
            }
        };
        let ccs_inst = topo.first_ccs_instance().unwrap_or(0);
        let ccs_lrc = match Xe2Lrc::create(&bar0, &mut ctx.dma, &mut ggtt, EngineKind::Ccs(ccs_inst), 1, pdp4, 1) {
            Ok(l) => l,
            Err(e) => {
                kprintln!("[lrc]  FATAL ccs Xe2Lrc::create: {:?}", e);
                loop {
                    core::hint::spin_loop();
                }
            }
        };
        if let Err(e) = guc::enable_hw_engines(&bar0, &topo, bcs_lrc.hwsp_ggtt(), Some(ccs_lrc.hwsp_ggtt())) {
            kprintln!("[gpu]  FATAL enable_hw_engines: {:?}", e);
            loop {
                core::hint::spin_loop();
            }
        }
        kprintln!("[gpu]  engines enabled: ccs_mask={:#x} bcs_mask={:#x}", topo.ccs_mask, topo.bcs_mask);

        let mut rt = match unsafe {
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
        } {
            Ok(r) => r,
            Err(e) => {
                kprintln!("[ccs]  FATAL CcsRuntime::new: {:?}", e);
                loop {
                    core::hint::spin_loop();
                }
            }
        };

        rt.set_hw_geometry(hw_xe_cores, hw_max_threads);
        match rt.selftest_bcs_high_vram_dma(VRAM_ACT_BASE) {
            Ok(hash) => {
                kprintln!(
                    "[bmg]  bcs_high_vram_dma=OK off={:#x} ({} MiB) fnv64={:#018x} max_threads={} rebar={}",
                    VRAM_ACT_BASE,
                    VRAM_ACT_BASE / (1024 * 1024),
                    hash,
                    rt.hw_max_threads(),
                    rt.has_rebar()
                );
            }
            Err(e) => {
                kprintln!("[bmg]  FATAL bcs_high_vram_dma at {:#x}: {:?}", VRAM_ACT_BASE, e);
                loop {
                    core::hint::spin_loop();
                }
            }
        }

        if let Err(msg) = load_flux2_kernels(&mut rt, initrd) {
            kprintln!("[ccs]  FATAL loading kernels: {}", msg);
            loop {
                core::hint::spin_loop();
            }
        }

        // Map 16 MiB BAR2-visible descriptor ring + 2 GiB activation + 7.5 GiB pre-merged LoRA arenas.
        if let Err(e) = rt.map_vram_region(GPU_VA_DESC_RING_BASE, VRAM_DESC_RING_BASE, DESC_RING_BYTES, true) {
            kprintln!("[mmu]  FATAL mapping descriptor ring: {:?}", e);
            loop {
                core::hint::spin_loop();
            }
        }
        if let Err(e) = rt.map_vram_region(GPU_VA_ACT_BASE, VRAM_ACT_BASE, ACT_ARENA_BYTES, true) {
            kprintln!("[mmu]  FATAL mapping activation arena: {:?}", e);
            loop {
                core::hint::spin_loop();
            }
        }
        if let Err(e) = rt.map_vram_region(GPU_VA_MERGED_BASE, VRAM_MERGED_BASE, MERGED_ARENA_BYTES, true) {
            kprintln!("[mmu]  FATAL mapping merged LoRA arena: {:?}", e);
            loop {
                core::hint::spin_loop();
            }
        }
        kprintln!(
            "[mmu]  mapped 16 MiB desc + 2 GiB act + 7.5 GiB merged-LoRA arenas (PT pages={}, bcs_dma={})",
            rt.pt_pages_used(),
            rt.has_bcs_dma()
        );

        let shm: &'static ShmLayout = match ctx.ivshmem {
            Some(s) => s,
            None => {
                kprintln!("[ipc]  FATAL: no ivshmem device attached");
                loop {
                    core::hint::spin_loop();
                }
            }
        };

        let shm_base = shm as *const ShmLayout as usize;
        let bulk_base = (shm_base + BULK_OFFSET) as *mut u8;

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
        kprintln!("[ipc]  ivshmem READY (vram={} MiB); entering service loop", vram_total_mib);

        let mut weights_mapped_bytes: u64 = 0;
        let mut merged_bytes: u64 = 0;
        let mut ref_lens: [u32; MAX_REFS] = [0; MAX_REFS];
        let mut jobs_served: u64 = 0;
        let mut last_infer_ms: u32 = 0;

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

            let model_hdr_ref: Option<&Flux2Header> = unsafe { (&raw const MODEL_HDR).as_ref().and_then(|o| o.as_ref()) };
            let i8_ref: Option<&Int8WeightsTable> = unsafe { (&raw const INT8_TBL).as_ref().and_then(|o| o.as_ref()) };

            let resp = match msg.kind() {
                MsgType::Ping => Message::new(MsgType::Pong, msg.seq, &[]),
                MsgType::InfoRequest => {
                    let mut p = [0u8; 48];
                    let vram_used_mib =
                        ((weights_mapped_bytes + merged_bytes + ACT_ARENA_BYTES as u64) / (1024 * 1024)) as u32;
                    wr_u32(&mut p, 0, vram_used_mib);
                    wr_u32(&mut p, 4, vram_total_mib);
                    wr_u32(&mut p, 8, if model_hdr_ref.is_some() { 1 } else { 0 });
                    wr_u32(&mut p, 12, last_infer_ms);
                    wr_u64(&mut p, 16, jobs_served);
                    Message::new(MsgType::InfoResponse, msg.seq, &p)
                }
                MsgType::ModelInit => {
                    let total_bytes = rd_u64(&msg.payload, 0);
                    let aligned = (total_bytes as usize).div_ceil(2 * 1024 * 1024) * (2 * 1024 * 1024);
                    kprintln!("[mdl]  ModelInit {} MiB (aligned {} MiB)", total_bytes / (1024 * 1024), aligned / (1024 * 1024));
                    if (aligned as u64) > WEIGHTS_ARENA_MAX_BYTES {
                        kprintln!(
                            "[mdl]  ERROR: model {} MiB exceeds weights arena {} MiB",
                            aligned / (1024 * 1024),
                            WEIGHTS_ARENA_MAX_BYTES / (1024 * 1024)
                        );
                        Message::new(MsgType::ErrorResponse, msg.seq, &[1])
                    } else {
                        match gpu.rt.map_vram_region(GPU_VA_WEIGHTS_BASE, VRAM_WEIGHTS_BASE, aligned, true) {
                            Ok(()) => {
                                weights_mapped_bytes = aligned as u64;
                                merged_bytes = 0;
                                unsafe {
                                    *(&raw mut MODEL_HDR) = None;
                                    *(&raw mut INT8_TBL) = None;
                                }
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
                    if chunk_len > ICON_BULK_MAX || rel_off + (chunk_len as u64) > weights_mapped_bytes {
                        Message::new(MsgType::ErrorResponse, msg.seq, &[2])
                    } else {
                        let slice = unsafe { core::slice::from_raw_parts(bulk_base, chunk_len) };
                        match gpu.rt.write_vram_bytes(VRAM_WEIGHTS_BASE + rel_off, slice) {
                            Ok(()) => Message::new(MsgType::ModelAck, msg.seq, &[]),
                            Err(_) => Message::new(MsgType::ErrorResponse, msg.seq, &[3]),
                        }
                    }
                }
                MsgType::ModelFinalize => {
                    let hdr_buf = unsafe { &mut *(&raw mut HDR_BUF) };
                    match gpu.rt.read_vram_bytes(VRAM_WEIGHTS_BASE, hdr_buf) {
                        Ok(()) => match Flux2Header::parse(hdr_buf) {
                            Some(h) => {
                                let t0 = time::now_us();
                                match dit::prepare_int8_weights(&mut gpu, &h) {
                                    Ok(tbl) => {
                                        let dt_ms = (time::now_us().saturating_sub(t0) / 1000) as u32;
                                        merged_bytes = tbl.total_bytes;
                                        kprintln!(
                                            "[mdl]  CHFLX2B7 finalized ({} MiB) + INT8 W8A8 base+extract quantized ({} MiB in {} ms)",
                                            h.total_bytes / (1024 * 1024),
                                            merged_bytes / (1024 * 1024),
                                            dt_ms
                                        );
                                        unsafe {
                                            *(&raw mut MODEL_HDR) = Some(h);
                                            *(&raw mut INT8_TBL) = Some(tbl);
                                        }
                                        let mut p = [0u8; 16];
                                        let used_mib = ((weights_mapped_bytes + merged_bytes + ACT_ARENA_BYTES as u64)
                                            / (1024 * 1024)) as u32;
                                        wr_u32(&mut p, 0, used_mib);
                                        wr_u32(&mut p, 4, vram_total_mib);
                                        Message::new(MsgType::ModelAck, msg.seq, &p)
                                    }
                                    Err(e) => {
                                        kprintln!("[mdl]  ERROR pre-merging extract_4b LoRA: {:?}", e);
                                        Message::new(MsgType::ErrorResponse, msg.seq, &[6])
                                    }
                                }
                            }
                            None => {
                                kprintln!("[mdl]  ERROR: invalid CHFLX2B7 header");
                                Message::new(MsgType::ErrorResponse, msg.seq, &[4])
                            }
                        },
                        Err(_) => Message::new(MsgType::ErrorResponse, msg.seq, &[5]),
                    }
                }
                MsgType::TokenStep => {
                    let cmd = rd_u32(&msg.payload, 0);
                    match (cmd, model_hdr_ref) {
                        (CMD_HEALTH, _) => {
                            let mut p = [0u8; 48];
                            let vram_used_mib =
                                ((weights_mapped_bytes + merged_bytes + ACT_ARENA_BYTES as u64) / (1024 * 1024)) as u32;
                            wr_u32(&mut p, 0, vram_used_mib);
                            wr_u32(&mut p, 4, vram_total_mib);
                            wr_u32(&mut p, 8, if model_hdr_ref.is_some() { 1 } else { 0 });
                            wr_u32(&mut p, 12, last_infer_ms);
                            wr_u64(&mut p, 16, jobs_served);
                            Message::new(MsgType::InfoResponse, msg.seq, &p)
                        }
                        (CMD_ENCODE_TEXT, Some(hdr)) => {
                            let slot = rd_u32(&msg.payload, 4);
                            let valid_len = rd_u32(&msg.payload, 8);
                            let emb_bytes = TXT_SEQ_LEN * 2560 * 2;
                            let src = unsafe { core::slice::from_raw_parts(bulk_base, emb_bytes) };
                            let t0 = time::now_us();
                            let out_va = match slot {
                                0 => act_va(act::POS_EMBEDS),
                                1 => act_va(act::NEG_EMBEDS),
                                _ => act_va(act::CONCEPT_EMBEDS),
                            };
                            let res = gpu
                                .rt
                                .write_vram_bytes(act_vram(act::Q_X), src)
                                .and_then(|_| qwen3::encode_text(&mut gpu, hdr, valid_len, out_va));
                            let dt_us = time::now_us().saturating_sub(t0) as u32;
                            match res {
                                Ok(()) => {
                                    kprintln!("[qwen3] slot={} len={} done in {} us", slot, valid_len, dt_us);
                                    let mut p = [0u8; 8];
                                    wr_u32(&mut p, 0, dt_us);
                                    Message::new(MsgType::ModelAck, msg.seq, &p)
                                }
                                Err(e) => {
                                    kprintln!("[qwen3] ERROR: {:?}", e);
                                    Message::new(MsgType::ErrorResponse, msg.seq, &[10])
                                }
                            }
                        }
                        (CMD_VAE_ENCODE_REF, Some(hdr)) => {
                            let ref_slot = rd_u32(&msg.payload, 4) as usize;
                            let width = rd_u32(&msg.payload, 8);
                            let height = rd_u32(&msg.payload, 12);
                            let bytes = (4 * width * height * 4) as usize;
                            if ref_slot >= MAX_REFS || bytes > ICON_BULK_MAX {
                                Message::new(MsgType::ErrorResponse, msg.seq, &[11])
                            } else {
                                let src = unsafe { core::slice::from_raw_parts(bulk_base, bytes) };
                                let t0 = time::now_us();
                                let out_va = act_va(act::REF_LATENTS + (ref_slot as u64) * act::REF_SLOT_STRIDE);
                                let res = gpu
                                    .rt
                                    .write_vram_bytes(act_vram(act::V_A), src)
                                    .and_then(|_| vae::vae_encode_rgba(&mut gpu, hdr, height, width, out_va));
                                let dt_us = time::now_us().saturating_sub(t0) as u32;
                                match res {
                                    Ok(()) => {
                                        ref_lens[ref_slot] = (height / 16) * (width / 16);
                                        kprintln!("[vae_enc] slot={} {}x{} ({} tok) done in {} us", ref_slot, width, height, ref_lens[ref_slot], dt_us);
                                        let mut p = [0u8; 8];
                                        wr_u32(&mut p, 0, dt_us);
                                        wr_u32(&mut p, 4, ref_lens[ref_slot]);
                                        Message::new(MsgType::ModelAck, msg.seq, &p)
                                    }
                                    Err(e) => {
                                        kprintln!("[vae_enc] ERROR: {:?}", e);
                                        Message::new(MsgType::ErrorResponse, msg.seq, &[12])
                                    }
                                }
                            }
                        }
                        (CMD_DENOISE_AND_DECODE, Some(hdr)) => {
                            let width = rd_u32(&msg.payload, 4);
                            let height = rd_u32(&msg.payload, 8);
                            let steps = rd_u32(&msg.payload, 12) as usize;
                            let num_refs = (rd_u32(&msg.payload, 16) as usize).min(MAX_REFS);
                            let cfg_scale = f32::from_bits(rd_u32(&msg.payload, 20));
                            let flags = rd_u32(&msg.payload, 24);
                            let apg_eta_raw = f32::from_bits(rd_u32(&msg.payload, 28));
                            let cache_interval = rd_u32(&msg.payload, 32);
                            let concept_len = if (flags & FLAG_CONCEPT_MASK) != 0 {
                                (rd_u32(&msg.payload, 36) as usize).min(MAX_CONCEPT_TOKENS) as u32
                            } else {
                                0
                            };
                            let use_lora = (flags & FLAG_USE_EXTRACT_LORA) != 0;
                            let do_cfg = (flags & FLAG_DO_CFG) != 0;

                            let dcfg = DenoiseConfig {
                                cfg_scale,
                                do_cfg,
                                use_lora,
                                use_int8: (flags & FLAG_USE_INT8) != 0,
                                cfg_zero_star: (flags & FLAG_CFG_ZERO_STAR) != 0,
                                use_apg: (flags & FLAG_APG) != 0,
                                apg_eta: if apg_eta_raw.is_finite() { apg_eta_raw } else { 0.5 },
                                limited_cfg: (flags & FLAG_LIMITED_CFG) != 0,
                                use_hicache: (flags & FLAG_HICACHE) != 0,
                                cache_interval: if cache_interval == 0 { 2 } else { cache_interval },
                                concept_len,
                            };

                            let s_noise = (height / 16) * (width / 16);
                            let mut s_img = s_noise;
                            for i in 0..num_refs {
                                s_img += ref_lens[i];
                            }
                            let s_tot = (TXT_SEQ_LEN as u32) + s_img;

                            let noise_bytes = (s_noise as usize) * 128 * 4;
                            let rope_bytes = (s_tot as usize) * 128 * 4;
                            let sig_bytes = (steps + 1) * 4;
                            let tp_bytes = steps * 512;
                            let total_in = noise_bytes + 2 * rope_bytes + sig_bytes + tp_bytes;

                            if steps == 0 || steps > 64 || total_in > ICON_BULK_MAX {
                                Message::new(MsgType::ErrorResponse, msg.seq, &[13])
                            } else {
                                let t0 = time::now_us();
                                let raw = unsafe { core::slice::from_raw_parts(bulk_base, total_in) };
                                let o_noise = 0;
                                let o_cos = o_noise + noise_bytes;
                                let o_sin = o_cos + rope_bytes;
                                let o_sig = o_sin + rope_bytes;
                                let o_tp = o_sig + sig_bytes;

                                let mut sigmas = [0.0f32; 65];
                                for i in 0..=steps {
                                    sigmas[i] = f32::from_bits(rd_u32(raw, o_sig + i * 4));
                                }

                                let mut stats_out = (0u32, 0u32, 0u32);
                                let res = gpu
                                    .rt
                                    .write_vram_bytes(act_vram(act::LATENTS_F32), &raw[o_noise..o_cos])
                                    .and_then(|_| gpu.rt.write_vram_bytes(act_vram(act::ROPE_COS), &raw[o_cos..o_sin]))
                                    .and_then(|_| gpu.rt.write_vram_bytes(act_vram(act::ROPE_SIN), &raw[o_sin..o_sig]))
                                    .and_then(|_| {
                                        let st = dit::denoise_loop(
                                            &mut gpu,
                                            hdr,
                                            i8_ref,
                                            s_noise,
                                            &ref_lens[..num_refs],
                                            &sigmas[..=steps],
                                            &raw[o_tp..o_tp + tp_bytes],
                                            dcfg,
                                        )?;
                                        stats_out = st;
                                        Ok(())
                                    })
                                    .and_then(|_| {
                                        vae::vae_decode_rgba(&mut gpu, hdr, act_va(act::LATENTS_F32), height, width)
                                    })
                                    .and_then(|out_act_off| {
                                        let out_bytes = (4 * width * height * 4) as usize;
                                        let dst = unsafe { core::slice::from_raw_parts_mut(bulk_base, out_bytes) };
                                        gpu.rt.read_vram_bytes(act_vram(out_act_off), dst)?;
                                        if concept_len > 0 && stats_out.2 > 0 {
                                            let c_bytes = (s_noise as usize) * (concept_len as usize) * 4;
                                            let cdst = unsafe {
                                                core::slice::from_raw_parts_mut(bulk_base.add(out_bytes), c_bytes)
                                            };
                                            gpu.rt.read_vram_bytes(act_vram(act::CONCEPT_SCORES), cdst)?;
                                        }
                                        Ok(())
                                    });

                                let dt_ms = (time::now_us().saturating_sub(t0) / 1000) as u32;
                                match res {
                                    Ok(()) => {
                                        jobs_served = jobs_served.saturating_add(1);
                                        last_infer_ms = dt_ms;
                                        kprintln!(
                                            "[icon] job #{} {}x{} steps={} refs={} lora={} i8={} dit={}/{} csteps={} done in {} ms",
                                            jobs_served, width, height, steps, num_refs, use_lora, dcfg.use_int8,
                                            stats_out.0, stats_out.1, stats_out.2, dt_ms
                                        );
                                        let mut p = [0u8; 24];
                                        wr_u32(&mut p, 0, dt_ms);
                                        wr_u32(&mut p, 4, width);
                                        wr_u32(&mut p, 8, height);
                                        wr_u32(&mut p, 12, stats_out.0);
                                        wr_u32(&mut p, 16, stats_out.1);
                                        wr_u32(&mut p, 20, stats_out.2);
                                        Message::new(MsgType::ModelAck, msg.seq, &p)
                                    }
                                    Err(e) => {
                                        kprintln!("[icon] DENOISE/DECODE ERROR: {:?}", e);
                                        Message::new(MsgType::ErrorResponse, msg.seq, &[14])
                                    }
                                }
                            }
                        }
                        (CMD_CONCEPT_PROBE, Some(hdr)) => {
                            let width = rd_u32(&msg.payload, 4);
                            let height = rd_u32(&msg.payload, 8);
                            let num_probes = (rd_u32(&msg.payload, 12) as usize).clamp(1, 8);
                            let concept_len = (rd_u32(&msg.payload, 16) as usize).clamp(1, MAX_CONCEPT_TOKENS) as u32;

                            let s_noise = (height / 16) * (width / 16);
                            let s_tot = (TXT_SEQ_LEN as u32) + s_noise;
                            let noise_bytes = (s_noise as usize) * 128 * 4;
                            let rope_bytes = (s_tot as usize) * 128 * 4;
                            let sig_bytes = num_probes * 4;
                            let tp_bytes = num_probes * 512;
                            let total_in = noise_bytes + 2 * rope_bytes + sig_bytes + tp_bytes;
                            let out_bytes = (s_noise as usize) * (concept_len as usize) * 4;

                            if total_in > ICON_BULK_MAX || out_bytes > ICON_BULK_MAX {
                                Message::new(MsgType::ErrorResponse, msg.seq, &[15])
                            } else {
                                let t0 = time::now_us();
                                let raw = unsafe { core::slice::from_raw_parts(bulk_base, total_in) };
                                let o_noise = 0;
                                let o_cos = o_noise + noise_bytes;
                                let o_sin = o_cos + rope_bytes;
                                let o_sig = o_sin + rope_bytes;
                                let o_tp = o_sig + sig_bytes;

                                let mut sigmas = [0.0f32; 8];
                                for i in 0..num_probes {
                                    sigmas[i] = f32::from_bits(rd_u32(raw, o_sig + i * 4));
                                }

                                let res = gpu
                                    .rt
                                    .write_vram_bytes(act_vram(act::LATENTS_F32), &raw[o_noise..o_cos])
                                    .and_then(|_| gpu.rt.write_vram_bytes(act_vram(act::ROPE_COS), &raw[o_cos..o_sin]))
                                    .and_then(|_| gpu.rt.write_vram_bytes(act_vram(act::ROPE_SIN), &raw[o_sin..o_sig]))
                                    .and_then(|_| {
                                        dit::concept_probe(
                                            &mut gpu,
                                            hdr,
                                            s_noise,
                                            &sigmas[..num_probes],
                                            &raw[o_tp..o_tp + tp_bytes],
                                            concept_len,
                                        )
                                    })
                                    .and_then(|_| {
                                        let dst = unsafe { core::slice::from_raw_parts_mut(bulk_base, out_bytes) };
                                        gpu.rt.read_vram_bytes(act_vram(act::CONCEPT_SCORES), dst)
                                    });

                                let dt_ms = (time::now_us().saturating_sub(t0) / 1000) as u32;
                                match res {
                                    Ok(()) => {
                                        jobs_served = jobs_served.saturating_add(1);
                                        last_infer_ms = dt_ms;
                                        kprintln!(
                                            "[concept] probe #{} {}x{} probes={} c_len={} done in {} ms",
                                            jobs_served, width, height, num_probes, concept_len, dt_ms
                                        );
                                        let mut p = [0u8; 16];
                                        wr_u32(&mut p, 0, dt_ms);
                                        wr_u32(&mut p, 4, s_noise);
                                        wr_u32(&mut p, 8, concept_len);
                                        Message::new(MsgType::ModelAck, msg.seq, &p)
                                    }
                                    Err(e) => {
                                        kprintln!("[concept] PROBE ERROR: {:?}", e);
                                        Message::new(MsgType::ErrorResponse, msg.seq, &[16])
                                    }
                                }
                            }
                        }
                        _ => Message::new(MsgType::ErrorResponse, msg.seq, &[99]),
                    }
                }
                MsgType::Shutdown => {
                    kprintln!("[ipc]  Shutdown requested");
                    let _ = shm.g2h.try_push(Message::new(MsgType::ModelAck, msg.seq, &[]));
                    shm.set_guest_state(GuestState::Offline);
                    loop {
                        core::hint::spin_loop();
                    }
                }
                _ => Message::new(MsgType::ErrorResponse, msg.seq, &[0xFF]),
            };

            while shm.g2h.try_push(resp).is_err() {
                core::hint::spin_loop();
            }
        }
    }
}

chaos::entry!(B70IconModule);

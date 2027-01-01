#![no_std]
#![no_main]

//! `chaOS-sn-mc-battlemage` module compiled on top of `chaOS`.
//!
//! `chaOS` supplies UEFI boot, COM1 serial, ACPI MCFG, Ring-0 IDT fault handling,
//! PCIe ECAM, physical DMA, ESP file staging, `ivshmem-plain` IPC, raw Layer-2
//! `0x88B5` fabric (`vmbr3120`, MTU 9000, MSI-X RX wakeup), and the clean-room
//! MITNC-1.1 `gpu-bmg` driver (`ipv6` is disabled at compile time for a zero-L3 attack surface).

mod b70_proto;
mod llm_bench;

use b70_proto::{
    ARENA_AI_IN_OFF, ARENA_AI_OUT_OFF, ARENA_ECO_IN_OFF, ARENA_ECO_OUT_OFF, AiAgentWork,
    B70_CLUSTER_ID, B70BatchState, B70Telemetry, EcoTileWork, HW_FLAG_BATCH_V2_OK,
    HW_FLAG_BLT_COPY_OK, HW_FLAG_CCS_AI_OK, HW_FLAG_CCS_ECO_OK, HW_FLAG_CCS_V2_GPU_OK,
    HW_FLAG_CCS_VECADD_OK, HW_FLAG_CCS_XMX_OK, HW_FLAG_COMBAT_NET_OK, HW_FLAG_CTB_OK,
    HW_FLAG_GPU_STORE_OK, HW_FLAG_LLM_DECODE_OK, HW_FLAG_RING_WRAP_OK, HW_FLAG_VOXEL_LOS_OK,
    MSG_AI_COMBAT_REQ, MSG_AI_COMBAT_RESP, MSG_AI_FLOW_REQ, MSG_AI_FLOW_RESP, MSG_AI_FLOW_V2_REQ,
    MSG_AI_FLOW_V2_RESP, MSG_B70_PING_REQ, MSG_B70_PING_RESP, MSG_ECO_STEP_REQ, MSG_ECO_STEP_RESP,
    MSG_ECO_STEP_V2_REQ, MSG_ECO_STEP_V2_RESP, MSG_VOXEL_LOS_REQ, MSG_VOXEL_LOS_RESP, SLOT_AI_FLOW,
    SLOT_COMBAT_NET, SLOT_ECO_STEP, SLOT_VOXEL_LOS, SLOT_XMX_GEMM, VRAM_SELFTEST_OFF, VoxelLosRay,
};
use chaos::bmg::ccs::{
    self, CcsRuntime, ChainStep, DispatchParams, GPU_VA_CCS_RT_ARENA_BASE, KernelConfig, SimdWidth,
};
use chaos::bmg::ctb::GucCtb;
use chaos::bmg::firmware::UcCssView;
use chaos::bmg::ggtt::GgttAllocator;
use chaos::bmg::gpu::{self, ProbedGpu};
use chaos::bmg::guc;
use chaos::bmg::lrc::{EngineKind, Xe2Lrc};
use chaos::bmg::ppgtt::{Ppgtt, VRAM_PPGTT_BASE};
use chaos::bmg::submit;
use chaos::ipc::{GspState, GuestState, Message, MsgType, ShmLayout};
use chaos::l2::L2Fabric;
use chaos::pci::MmioRegion;
use chaos::pci::pci::PciDevice;
use chaos::{BootContext, Module, kprintln};

#[cfg(feature = "uefi")]
const FW_GUC_ESP: &str = "\\EFI\\INTEL\\bmg_guc_70.bin";
const KERNEL_VECADD_ESP: &str = "\\EFI\\INTEL\\vecadd.bin";
const KERNEL_ECO_STEP_ESP: &str = "\\EFI\\INTEL\\eco_step.bin";
const KERNEL_AI_FLOW_ESP: &str = "\\EFI\\INTEL\\ai_flow.bin";
const KERNEL_XMX_GEMM_ESP: &str = "\\EFI\\INTEL\\xmx_gemm.bin";
const KERNEL_RMSNORM_ROPE_ESP: &str = "\\EFI\\INTEL\\rmsnorm_rope.bin";
const KERNEL_W8A16_GEMV_ESP: &str = "\\EFI\\INTEL\\w8a16_gemv.bin";
const KERNEL_W8A16_GATE_UP_ESP: &str = "\\EFI\\INTEL\\w8a16_gate_up.bin";
const KERNEL_W4A16_GEMV_ESP: &str = "\\EFI\\INTEL\\w4a16_gemv.bin";
const KERNEL_FLASH_ATTN_ESP: &str = "\\EFI\\INTEL\\flash_attn_decode.bin";
const KERNEL_FLASH_ATTN_SPLITK_PART_ESP: &str = "\\EFI\\INTEL\\flash_attn_splitk_part.bin";
const KERNEL_FLASH_ATTN_SPLITK_REDUCE_ESP: &str = "\\EFI\\INTEL\\flash_attn_splitk_reduce.bin";
const KERNEL_VOXEL_LOS_ESP: &str = "\\EFI\\INTEL\\voxel_los.bin";
const KERNEL_COMBAT_NET_ESP: &str = "\\EFI\\INTEL\\combat_net.bin";
/// Optional UEFI ESP override file containing an ASCII MiB cap (e.g. `256`) to force small-BAR mode.
#[cfg(feature = "uefi")]
const BAR2_CAP_ESP: &str = "\\EFI\\INTEL\\bar2_cap.txt";

/// Static BSS staging state for v2 multi-frame jumbo batches (single-threaded Ring-0 loop).
static mut BATCH_STATE: B70BatchState = B70BatchState::new();
/// Static BSS reply staging slots for up to 6 jumbo `0x88B5` replies per poll cycle.
static mut V2_REPLY_BUFS: [[u8; 8_448]; 6] = [[0u8; 8_448]; 6];
/// Static 64 KiB BSS staging buffer for VRAM uploads (works identically with or without ReBAR).
static mut XMX_IO_BUF: [u8; 65_536] = [0u8; 65_536];

/// BAR2 VRAM base and PPGTT GPU VA for the boot XMX DPAS FP16 GEMM benchmark (2 MiB aligned; 32 MiB for 2048^3).
const VRAM_XMX_GEMM_BASE: u64 = 0x0200_0000;
const GPU_VA_XMX_GEMM_BASE: u64 = 0x0000_0004_0200_0000;
/// High-VRAM offset (`260 MiB`, strictly above 256 MiB non-ReBAR BAR2) used to prove BCS0 GPU DMA.
const VRAM_BCS_DMA_SELFTEST_OFF: u64 = 0x1040_0000;

struct BattlemageModule;

/// Zero-copy POSIX `ustar` tar lookup for PVH `-initrd` multi-file firmware + kernel bundles
/// (`tar -cf b70-bundle.tar bmg_guc_70.bin vecadd.bin eco_step.bin ai_flow.bin xmx_gemm.bin`).
#[cfg(feature = "pvh")]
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

fn load_guc_firmware(ctx: &BootContext) -> Option<&'static [u8]> {
    #[cfg(feature = "uefi")]
    if let Some(raw) = ctx.staged_file(FW_GUC_ESP) {
        return Some(raw);
    }
    #[cfg(feature = "pvh")]
    if let Some(raw) = ctx.initrd {
        if let Some(entry) = find_tar_entry(raw, "bmg_guc_70.bin") {
            return Some(entry);
        }
        return Some(raw);
    }
    let _ = ctx;
    None
}

fn load_staged_kernel(ctx: &BootContext, esp_path: &str, tar_name: &str) -> Option<&'static [u8]> {
    #[cfg(feature = "uefi")]
    if let Some(raw) = ctx.staged_file(esp_path) {
        return Some(raw);
    }
    #[cfg(feature = "pvh")]
    if let Some(raw) = ctx.initrd {
        if let Some(entry) = find_tar_entry(raw, tar_name) {
            return Some(entry);
        }
    }
    let _ = (ctx, esp_path, tar_name);
    None
}

fn parse_bar2_cap_mib(ctx: &BootContext) -> Option<u64> {
    #[cfg(feature = "uefi")]
    if let Some(raw) = ctx.staged_file(BAR2_CAP_ESP) {
        if let Ok(s) = core::str::from_utf8(raw) {
            if let Ok(mib) = s.trim().parse::<u64>() {
                return Some(mib);
            }
        }
    }
    #[cfg(feature = "pvh")]
    if let Some(cmd) = ctx.cmdline {
        for tok in cmd.split_ascii_whitespace() {
            if let Some(val) = tok.strip_prefix("bmg_bar2_mib=") {
                if let Ok(mib) = val.parse::<u64>() {
                    return Some(mib);
                }
            }
        }
    }
    let _ = ctx;
    None
}

impl Module for BattlemageModule {
    const NAME: &'static str = "chaOS-sn-mc-battlemage";
    const VERSION: &'static str = "0.6.0-xe2-llm";
    #[cfg(feature = "uefi")]
    const STAGED_FILES: &'static [&'static str] = &[
        FW_GUC_ESP,
        KERNEL_VECADD_ESP,
        KERNEL_ECO_STEP_ESP,
        KERNEL_AI_FLOW_ESP,
        KERNEL_VOXEL_LOS_ESP,
        KERNEL_COMBAT_NET_ESP,
        KERNEL_XMX_GEMM_ESP,
        KERNEL_RMSNORM_ROPE_ESP,
        KERNEL_W8A16_GEMV_ESP,
        KERNEL_W8A16_GATE_UP_ESP,
        KERNEL_W4A16_GEMV_ESP,
        KERNEL_FLASH_ATTN_ESP,
        KERNEL_FLASH_ATTN_SPLITK_PART_ESP,
        KERNEL_FLASH_ATTN_SPLITK_REDUCE_ESP,
        BAR2_CAP_ESP,
    ];

    fn run(ctx: &mut BootContext) -> ! {
        let dma_mib = (ctx.dma.total_bytes() / (1024 * 1024)) as u32;
        if load_guc_firmware(ctx).is_none() {
            #[cfg(feature = "pvh")]
            kprintln!("[fw]   no Intel GuC firmware passed via -initrd (bmg_guc_70.bin)");
            #[cfg(all(feature = "uefi", not(feature = "pvh")))]
            kprintln!("[fw]   no Intel GuC firmware staged on ESP (\\EFI\\INTEL\\bmg_guc_70.bin)");
        }

        // Locate the first Intel Battlemage (Xe2-HPG) display controller on PCIe ECAM.
        let mut intel_dev: Option<PciDevice> = None;
        if let Some(ecam) = ctx.ecam {
            ecam.for_each_device(|dev| {
                if (dev.is_battlemage_gpu() || dev.is_intel_gpu()) && intel_dev.is_none() {
                    intel_dev = Some(dev);
                }
            });
        }

        let mut uc_state = GspState::Skipped;
        let mut gpu_vram_bytes = 0u64;
        let mut effective_bar2_size = 0u64;
        let mut guc_status = 0u32;
        let mut hwconfig_bytes = 0u32;
        let mut hw_exec_flags =
            HW_FLAG_BATCH_V2_OK | HW_FLAG_VOXEL_LOS_OK | HW_FLAG_COMBAT_NET_OK;
        let mut vram_ok = false;
        let mut vram_checksum = 0u64;
        let mut ccs_runtime: Option<CcsRuntime> = None;

        let probed_gpu: Option<ProbedGpu> = if let (Some(ecam), Some(dev)) = (ctx.ecam, intel_dev) {
            kprintln!(
                "[gpu]  found {:04x}:{:04x} ({})",
                dev.vendor_id,
                dev.device_id,
                gpu::card_name(dev.device_id)
            );
            match unsafe { gpu::probe_intel_gpu(&ecam, dev) } {
                Ok(g) => {
                    kprintln!(
                        "[gpu]  BAR0 (GTTMMADR)={:#018x} ({} MiB)  BAR2 (LMEMBAR)={:#018x} ({} MiB)",
                        g.bar0.addr,
                        g.bar0.size / (1024 * 1024),
                        g.bar2.map_or(0, |b| b.addr),
                        g.bar2.map_or(0, |b| b.size / (1024 * 1024))
                    );
                    kprintln!(
                        "[gpu]  GMD_ID={:#010x} (arch={} rel={} step={}) xe2_hpg={}",
                        g.gmd.raw,
                        g.gmd.arch,
                        g.gmd.release,
                        g.gmd.step,
                        g.gmd.is_xe2_hpg()
                    );
                    if let Some(m) = g.media_gmd {
                        kprintln!(
                            "[gpu]  MEDIA GMD_ID={:#010x} (arch={} rel={} step={})",
                            m.raw,
                            m.arch,
                            m.release,
                            m.step
                        );
                    }

                    let bar0 =
                        unsafe { MmioRegion::new(g.bar0.addr as usize, g.bar0.size as usize) };
                    let diag = guc::read_diagnostics(&bar0);
                    guc_status = diag.raw_status;
                    kprintln!(
                        "[guc]  status={:#010x} bootrom={:#04x} ukernel={:#x} auth={} wopcm_sz={:#010x} wopcm_off={:#010x}",
                        diag.raw_status,
                        diag.bootrom_status,
                        diag.ukernel_status,
                        diag.authenticated,
                        diag.wopcm_size_reg,
                        diag.wopcm_offset_reg
                    );

                    gpu_vram_bytes = g.vram.total_bytes;
                    let mut cpu_bar2_size = g.vram.cpu_visible_bytes;
                    if let Some(cap_mib) = parse_bar2_cap_mib(ctx) {
                        let cap_bytes = cap_mib.saturating_mul(1024 * 1024);
                        if cap_bytes >= 64 * 1024 * 1024 && cap_bytes < cpu_bar2_size {
                            cpu_bar2_size = cap_bytes;
                            kprintln!(
                                "[gpu]  BAR2 CPU aperture capped to {} MiB (forced non-ReBAR test; hw BAR2={} MiB)",
                                cap_mib,
                                g.bar2.map_or(0, |b| b.size / (1024 * 1024))
                            );
                        }
                    }
                    effective_bar2_size = cpu_bar2_size;
                    kprintln!(
                        "[vram] total={} MiB usable={} MiB bar2_cpu={} MiB gsm_base={:#x} rebar={}",
                        g.vram.total_bytes / (1024 * 1024),
                        g.vram.usable_bytes / (1024 * 1024),
                        cpu_bar2_size / (1024 * 1024),
                        g.vram.gsm_base,
                        cpu_bar2_size >= g.vram.usable_bytes
                    );

                    if let Some(bar2) = g.bar2 {
                        match unsafe {
                            guc::vram_selftest(bar2.addr, cpu_bar2_size, VRAM_SELFTEST_OFF, 512)
                        } {
                            Ok(sum) => {
                                vram_ok = true;
                                vram_checksum = sum;
                                kprintln!(
                                    "[vram] BAR2 LMEMBAR selftest PASS (4 KiB @ +{:#x}, fnv64={:#018x})",
                                    VRAM_SELFTEST_OFF,
                                    sum
                                );
                            }
                            Err(idx) => {
                                kprintln!("[vram] BAR2 LMEMBAR selftest FAILED at qword {}", idx);
                            }
                        }
                    }

                    if g.gmd.is_xe2_hpg() {
                        let (st, raw_st, hwcfg, exec_flags, rt) = try_boot_and_prove_gpu(
                            ctx,
                            bar0,
                            g.bar2.map_or(0, |b| b.addr),
                            cpu_bar2_size,
                            g.pci.device_id,
                            g.gmd,
                            gpu_vram_bytes,
                            g.vram.usable_bytes,
                        );
                        uc_state = st;
                        guc_status = raw_st;
                        hwconfig_bytes = hwcfg;
                        hw_exec_flags |= exec_flags;
                        ccs_runtime = rt;
                    }

                    Some(g)
                }
                Err(err) => {
                    kprintln!("[gpu]  probe failed: {:?}", err);
                    None
                }
            }
        } else {
            kprintln!("[gpu]  no Intel Battlemage GPU attached (local QEMU test mode)");
            None
        };

        let mut l2 = ctx.l2.take();
        let realm_tag = if let Some(ref fabric) = l2 {
            let m = fabric.mac();
            let tag = b70_proto::realm_tag_from_mac(m);
            kprintln!(
                "[l2]   0x88B5 ready mac={:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x} mtu={} realm_tag={} rx_irq={}",
                m[0],
                m[1],
                m[2],
                m[3],
                m[4],
                m[5],
                fabric.ip_mtu(),
                tag,
                fabric.rx_irq_capable()
            );
            tag
        } else {
            kprintln!("[l2]   no VirtIO-net 0x88B5 device present (ivshmem-only mode)");
            b70_proto::REALM_ANY
        };

        let last_gpu_us = ccs_runtime.as_ref().map_or(0, |rt| rt.last_gpu_us());
        let mut tel = B70Telemetry {
            realm_tag,
            device_id: probed_gpu.map_or(0, |g| g.pci.device_id),
            guc_ready: matches!(uc_state, GspState::Ready),
            vram_ok,
            guc_status,
            hwconfig_bytes,
            hw_exec_flags,
            vram_mib: (gpu_vram_bytes / (1024 * 1024)) as u32,
            bar2_addr: probed_gpu.and_then(|g| g.bar2).map_or(0, |b| b.addr),
            bar2_size: effective_bar2_size,
            jobs_served: 0,
            eco_tiles_in_vram: 0,
            last_job_us: last_gpu_us,
            last_gpu_us,
            vram_checksum,
        };

        let shm = ctx.ivshmem;
        if let Some(shm) = shm {
            shm.init_guest();
            shm.record_dma_pool_mib(dma_mib);
            shm.record_gsp_state(uc_state, gpu_vram_bytes);
            if let Some(g) = probed_gpu {
                shm.record_gpu_info(
                    g.pci.vendor_id,
                    g.pci.device_id,
                    g.gmd.raw,
                    g.media_gmd.map_or(0, |m| m.raw),
                    g.bar0.addr,
                    g.bar2.map_or(0, |b| b.addr),
                    effective_bar2_size,
                );
            }
            shm.set_guest_state(GuestState::Ready);
            kprintln!(
                "[ipc]  ShmLayout initialized (READY, ccs_gpu_offload={}). Entering B70 L2 + IPC loop.",
                ccs_runtime.is_some()
            );
        } else {
            kprintln!("[ipc]  no ivshmem device; entering B70 L2-only loop.");
        }

        b70_service_loop(shm, &mut l2, &mut tel, &mut ccs_runtime)
    }
}

fn try_boot_and_prove_gpu(
    ctx: &mut BootContext,
    bar0: MmioRegion,
    bar2_addr: u64,
    bar2_size: u64,
    device_id: u16,
    gmd: gpu::GmdId,
    vram_bytes: u64,
    usable_vram_bytes: u64,
) -> (GspState, u32, u32, u32, Option<CcsRuntime>) {
    let Some(guc_raw) = load_guc_firmware(ctx) else {
        kprintln!("[guc]  skipping GuC DMA boot (provide bmg_guc_70.bin via ESP or -initrd)");
        return (GspState::Skipped, 0, 0, 0, None);
    };

    let fw = match UcCssView::parse(guc_raw) {
        Ok(v) => v,
        Err(err) => {
            kprintln!("[fw]   invalid bmg_guc_70.bin CSS header: {:?}", err);
            return (GspState::Failed, 0, 0, 0, None);
        }
    };

    let mut sink = ctx.log_writer();
    let sess = match guc::boot_guc(
        &bar0,
        &mut ctx.dma,
        &fw,
        device_id,
        vram_bytes,
        &mut sink,
        200_000,
    ) {
        Ok(s) => s,
        Err(err) => {
            kprintln!("[guc]  boot failed: {:?}", err);
            return (
                GspState::Failed,
                guc::read_diagnostics(&bar0).raw_status,
                0,
                0,
                None,
            );
        }
    };

    let topo = sess.topology;
    let mut flags: u32 = (((topo.ccs_mask & 0xF) as u32) << 8)
        | (((topo.bcs_mask & 0xF) as u32) << 12);

    let mut ggtt = match GgttAllocator::new(bar0.len()) {
        Ok(g) => g,
        Err(err) => {
            kprintln!("[bmg]  GGTT allocator init failed: {:?}", err);
            return (GspState::Ready, sess.status.raw_status, 0, flags, None);
        }
    };

    // Gate M4A.1: Full GET_HWCONFIG KLV blob fetch + parse.
    let mut hwcfg_info: Option<guc::HwConfigInfo> = None;
    let hwcfg_bytes = match guc::fetch_hwconfig(&bar0, &mut ctx.dma, &mut ggtt, 200_000) {
        Ok(hc) => {
            flags |= ((hc.entry_count & 0xFFFF) as u32) << 16;
            kprintln!(
                "[guc]  H2G GET_HWCONFIG OK: size={}B entries={} slices={} dss={} eu/dss={} rcs={} ccs={} bcs={} l3={}KB",
                hc.raw_bytes,
                hc.entry_count,
                hc.max_slices,
                hc.max_subslices,
                hc.max_eu_per_dss,
                hc.max_rcs,
                hc.max_ccs,
                hc.max_bcs,
                hc.l3_cache_kb
            );
            hwcfg_info = Some(hc);
            hc.raw_bytes
        }
        Err(err) => {
            kprintln!("[guc]  H2G GET_HWCONFIG failed: {:?}", err);
            0
        }
    };
    let hw_xe_cores = guc::compute_xe_core_count(hwcfg_info.as_ref(), gmd);
    let hw_max_threads = guc::compute_max_hw_threads(hwcfg_info.as_ref(), gmd);

    // Gate M4A.2: Register coherent H2G/G2H CTB channel and verify live CTB round-trip.
    let mut ctb = match GucCtb::init(&bar0, &mut ctx.dma, &mut ggtt, 200_000) {
        Ok(c) => c,
        Err(err) => {
            kprintln!("[bmg]  ctb=FAIL init {:?}", err);
            return (GspState::Ready, sess.status.raw_status, hwcfg_bytes, flags, None);
        }
    };
    match ctb.selftest_roundtrip(&bar0, 500_000) {
        Ok(resp) => {
            flags |= HW_FLAG_CTB_OK;
            kprintln!(
                "[bmg]  ctb=OK self_cfg={} ggtt={:#010x} resp_hdr={:#010x}",
                ctb.registered_via_self_cfg,
                ctb.ggtt_base(),
                resp.dwords[0]
            );
        }
        Err(err) => {
            let (hh, ht, hs, gh, gt, gs) = ctb.snapshot_descs();
            kprintln!(
                "[bmg]  ctb=FAIL roundtrip {:?} h2g=({}/{}/{:#x}) g2h=({}/{}/{:#x})",
                err, hh, ht, hs, gh, gt, gs
            );
            return (GspState::Ready, sess.status.raw_status, hwcfg_bytes, flags, None);
        }
    }

    // Telemetry + direct RPNSWREQ boost to fused RP0 (`drm/xe` `skip_guc_pc` path) so identical
    // B70 cards run at full consistent boost clocks without SLPC drift.
    let tele_pre = guc::read_gt_freq_telemetry(&bar0);
    let target_mhz = if tele_pre.rp0_mhz >= 1000 {
        tele_pre.rp0_mhz
    } else {
        2400
    };
    guc::request_manual_gt_freq(&bar0, target_mhz);
    let tele_boost = guc::read_gt_freq_telemetry(&bar0);
    kprintln!(
        "[guc]  gt_freq pre=({}MHz/req={}MHz) -> boost=({}MHz/req={}MHz) rp0={}MHz rpn={}MHz limits={:#x} cc={}",
        tele_pre.act_mhz,
        tele_pre.req_mhz,
        tele_boost.act_mhz,
        tele_boost.req_mhz,
        tele_pre.rp0_mhz,
        tele_pre.rpn_mhz,
        tele_boost.perf_limit_reasons,
        tele_boost.cc_state
    );

    // Gate M4B: Build 5-level VRAM-backed Xe2 PPGTT + Xe2 LRCs for BCS0 and active CCS.
    let mut ppgtt = match unsafe { Ppgtt::new_in_vram(bar2_addr, bar2_size, VRAM_PPGTT_BASE) } {
        Ok(p) => p,
        Err(err) => {
            kprintln!("[bmg]  ppgtt=FAIL {:?}", err);
            return (GspState::Ready, sess.status.raw_status, hwcfg_bytes, flags, None);
        }
    };
    let pdp4 = ppgtt.pdp4_descriptor();
    let mut bcs_lrc = match Xe2Lrc::create(
        &bar0,
        &mut ctx.dma,
        &mut ggtt,
        EngineKind::Bcs0,
        0,
        pdp4,
        1,
    ) {
        Ok(l) => l,
        Err(err) => {
            kprintln!("[bmg]  bcs0_lrc=FAIL {:?}", err);
            return (GspState::Ready, sess.status.raw_status, hwcfg_bytes, flags, None);
        }
    };
    let mut ccs_lrc = if let Some(ccs_inst) = topo.first_ccs_instance() {
        match Xe2Lrc::create(
            &bar0,
            &mut ctx.dma,
            &mut ggtt,
            EngineKind::Ccs(ccs_inst),
            1,
            pdp4,
            1,
        ) {
            Ok(l) => Some(l),
            Err(err) => {
                kprintln!("[bmg]  ccs_lrc=FAIL {:?}", err);
                None
            }
        }
    } else {
        None
    };

    if let Err(err) = guc::enable_hw_engines(
        &bar0,
        &topo,
        bcs_lrc.hwsp_ggtt(),
        ccs_lrc.as_ref().map(|l| l.hwsp_ggtt()),
    ) {
        kprintln!("[bmg]  enable_hw_engines=FAIL {:?}", err);
        return (GspState::Ready, sess.status.raw_status, hwcfg_bytes, flags, None);
    }

    // Execute real Xe2 GPU command submission on BCS0 (`MI_STORE_DATA_IMM` + `XY_FAST_COPY_BLT`).
    match unsafe {
        submit::selftest_bcs_gpu_exec(
            &bar0,
            bar2_addr,
            bar2_size,
            &mut ctx.dma,
            &mut ctb,
            &mut ppgtt,
            &mut bcs_lrc,
            &mut sink,
            2_000_000,
        )
    } {
        Ok(rep) => {
            if rep.gpu_store_ok {
                flags |= HW_FLAG_GPU_STORE_OK;
            }
            if rep.blt_copy_ok {
                flags |= HW_FLAG_BLT_COPY_OK;
            }
        }
        Err(err) => {
            kprintln!("[bmg]  gpu_exec=FAIL {:?}", err);
        }
    }

    // Gate M4C: Execute real Xe2-HPG compute shader (`vecadd.bin`) on CCS0 if staged via ESP or PVH initrd.tar.
    let vecadd_blob = load_staged_kernel(ctx, KERNEL_VECADD_ESP, "vecadd.bin");

    if let (Some(lrc), Some(vecadd_bin)) = (ccs_lrc.as_mut(), vecadd_blob) {
        match ccs::selftest_ccs_vecadd(
            &bar0,
            &mut ctx.dma,
            &mut ctb,
            &mut ppgtt,
            lrc,
            vecadd_bin,
            &mut sink,
            2_000_000,
        ) {
            Ok(_rep) => {
                flags |= HW_FLAG_CCS_VECADD_OK;
            }
            Err(err) => {
                kprintln!("[bmg]  ccs_vecadd=FAIL {:?}", err);
            }
        }
    } else {
        kprintln!(
            "[bmg]  ccs_vecadd=SKIP (ccs_lrc={} vecadd_staged={})",
            ccs_lrc.is_some(),
            vecadd_blob.is_some()
        );
    }

    // Gate M5: Construct reusable multi-kernel CCS0 runtime (with BCS0 non-ReBAR DMA mover)
    // and prove high-VRAM DMA, ECO_STEP, AI_FLOW, ring-buffer wraparound, and Xe2 XMX GEMM!
    let mut runtime = if let Some(lrc) = ccs_lrc {
        match unsafe {
            CcsRuntime::new(
                bar0,
                bar2_addr,
                bar2_size,
                usable_vram_bytes,
                &mut ctx.dma,
                ctb,
                ppgtt,
                lrc,
                Some(bcs_lrc),
                2_000_000,
            )
        } {
            Ok(rt) => Some(rt),
            Err(err) => {
                kprintln!("[bmg]  ccs_runtime=FAIL {:?}", err);
                None
            }
        }
    } else {
        None
    };

    if let Some(rt) = runtime.as_mut() {
        rt.set_hw_geometry(hw_xe_cores, hw_max_threads);
        match rt.selftest_bcs_high_vram_dma(VRAM_BCS_DMA_SELFTEST_OFF) {
            Ok(hash) => {
                kprintln!(
                    "[bmg]  bcs_high_vram_dma=OK off={:#x} fnv64={:#018x} dma_ops={} dma_bytes={} rebar={} xe_cores={} max_threads={} pt_pages={}",
                    VRAM_BCS_DMA_SELFTEST_OFF,
                    hash,
                    rt.bcs_dma_ops(),
                    rt.bcs_dma_bytes(),
                    rt.has_rebar(),
                    rt.xe_cores(),
                    rt.hw_max_threads(),
                    rt.pt_pages_used()
                );
            }
            Err(err) => {
                kprintln!("[bmg]  bcs_high_vram_dma=FAIL off={:#x} {:?}", VRAM_BCS_DMA_SELFTEST_OFF, err);
            }
        }
        // Also prove top-of-VRAM BCS0 DMA (~23.8 GiB on 24 GiB B60, ~31.8 GiB on 32 GiB B70).
        if usable_vram_bytes >= 1024 * 1024 * 1024 {
            let top_off = (usable_vram_bytes - 64 * 1024 * 1024) & !0xFFF;
            match rt.selftest_bcs_high_vram_dma(top_off) {
                Ok(hash) => {
                    kprintln!(
                        "[bmg]  bcs_top_vram_dma=OK off={:#x} ({} MiB) fnv64={:#018x} dma_ops={} dma_bytes={}",
                        top_off,
                        top_off / (1024 * 1024),
                        hash,
                        rt.bcs_dma_ops(),
                        rt.bcs_dma_bytes()
                    );
                }
                Err(err) => {
                    kprintln!("[bmg]  bcs_top_vram_dma=FAIL off={:#x} {:?}", top_off, err);
                }
            }
        }
        let mut eco_v2_gpu_ok = false;
        let mut ai_v2_gpu_ok = false;
        if let Some(eco_bin) = load_staged_kernel(ctx, KERNEL_ECO_STEP_ESP, "eco_step.bin") {
            let (v1_ok, v2_ok) = run_boot_eco_step_parity(rt, eco_bin);
            if v1_ok {
                flags |= HW_FLAG_CCS_ECO_OK;
            }
            eco_v2_gpu_ok = v2_ok;
        } else {
            kprintln!("[bmg]  ccs_eco_step=SKIP (eco_step.bin not staged)");
        }

        if let Some(ai_bin) = load_staged_kernel(ctx, KERNEL_AI_FLOW_ESP, "ai_flow.bin") {
            let (v1_ok, v2_ok) = run_boot_ai_flow_parity(rt, ai_bin);
            if v1_ok {
                flags |= HW_FLAG_CCS_AI_OK;
            }
            ai_v2_gpu_ok = v2_ok;
        } else {
            kprintln!("[bmg]  ccs_ai_flow=SKIP (ai_flow.bin not staged)");
        }
        if eco_v2_gpu_ok && ai_v2_gpu_ok {
            flags |= HW_FLAG_CCS_V2_GPU_OK;
        }

        if let Some(los_bin) = load_staged_kernel(ctx, KERNEL_VOXEL_LOS_ESP, "voxel_los.bin") {
            let _ = run_boot_voxel_los_parity(rt, los_bin);
        }
        if let Some(cn_bin) = load_staged_kernel(ctx, KERNEL_COMBAT_NET_ESP, "combat_net.bin") {
            let _ = run_boot_combat_net_parity(rt, cn_bin);
        }

        if rt.has_kernel(SLOT_ECO_STEP) && rt.has_kernel(SLOT_AI_FLOW) {
            let _ = run_boot_chain_parity(rt);
        }

        if rt.has_kernel(SLOT_ECO_STEP) {
            if run_boot_ring_wrap_stress(rt) {
                flags |= HW_FLAG_RING_WRAP_OK;
            }
        }

        if let Some(xmx_bin) = load_staged_kernel(ctx, KERNEL_XMX_GEMM_ESP, "xmx_gemm.bin") {
            if run_boot_xmx_gemm_bench(rt, &bar0, xmx_bin) {
                flags |= HW_FLAG_CCS_XMX_OK;
            }
        } else {
            kprintln!("[bmg]  ccs_xmx_gemm=SKIP (xmx_gemm.bin not staged)");
        }

        // Gate M4 (LLM Inference Primitives): 128-GRF RMSNorm+RoPE, M-invariant W8A16 VNNI XMX
        // decode GEMV (M=1 vs M=8 exact parity), and 2 MiB PagedKvPool GQA FlashAttention decode.
        let rms_ok = match load_staged_kernel(ctx, KERNEL_RMSNORM_ROPE_ESP, "rmsnorm_rope.bin") {
            Some(bin) => llm_bench::run_boot_rmsnorm_rope_parity(rt, bin),
            None => {
                kprintln!("[bmg]  ccs_rmsnorm_rope=SKIP (rmsnorm_rope.bin not staged)");
                false
            }
        };
        let gemv_ok = match load_staged_kernel(ctx, KERNEL_W8A16_GEMV_ESP, "w8a16_gemv.bin") {
            Some(bin) => llm_bench::run_boot_w8a16_gemv_bench(rt, &bar0, bin),
            None => {
                kprintln!("[bmg]  ccs_w8a16_gemv=SKIP (w8a16_gemv.bin not staged)");
                false
            }
        };
        let attn_ok = match load_staged_kernel(ctx, KERNEL_FLASH_ATTN_ESP, "flash_attn_decode.bin") {
            Some(bin) => llm_bench::run_boot_flash_attn_decode_bench(rt, bin),
            None => {
                kprintln!("[bmg]  ccs_flash_attn=SKIP (flash_attn_decode.bin not staged)");
                false
            }
        };
        if let Some(bin) = load_staged_kernel(ctx, KERNEL_W8A16_GATE_UP_ESP, "w8a16_gate_up.bin") {
            let _ = llm_bench::run_boot_w8a16_gate_up_bench(rt, &bar0, bin);
        }
        if let Some(bin) = load_staged_kernel(ctx, KERNEL_W4A16_GEMV_ESP, "w4a16_gemv.bin") {
            let _ = llm_bench::run_boot_w4a16_gemv_bench(rt, &bar0, bin);
        }
        if let (Some(part_bin), Some(red_bin)) = (
            load_staged_kernel(ctx, KERNEL_FLASH_ATTN_SPLITK_PART_ESP, "flash_attn_splitk_part.bin"),
            load_staged_kernel(ctx, KERNEL_FLASH_ATTN_SPLITK_REDUCE_ESP, "flash_attn_splitk_reduce.bin"),
        ) {
            let _ = llm_bench::run_boot_flash_attn_splitk_bench(rt, part_bin, red_bin);
        }
        if rms_ok && gemv_ok && attn_ok {
            flags |= HW_FLAG_LLM_DECODE_OK;
        }
    }

    kprintln!(
        "[bmg]  M5 summary flags={:#010x} (ctb={} store={} blt={} vecadd={} eco={} ai={} xmx={} wrap={} llm={})",
        flags,
        (flags & HW_FLAG_CTB_OK) != 0,
        (flags & HW_FLAG_GPU_STORE_OK) != 0,
        (flags & HW_FLAG_BLT_COPY_OK) != 0,
        (flags & HW_FLAG_CCS_VECADD_OK) != 0,
        (flags & HW_FLAG_CCS_ECO_OK) != 0,
        (flags & HW_FLAG_CCS_AI_OK) != 0,
        (flags & HW_FLAG_CCS_XMX_OK) != 0,
        (flags & HW_FLAG_RING_WRAP_OK) != 0,
        (flags & HW_FLAG_LLM_DECODE_OK) != 0,
    );

    (GspState::Ready, sess.status.raw_status, hwcfg_bytes, flags, runtime)
}

fn make_test_eco_tiles() -> [EcoTileWork; 48] {
    let mut tiles = [EcoTileWork::default(); 48];
    // 6x8 spatial grid spanning negative & positive coords, varied biomass & refuge harvests.
    for row in 0..6usize {
        for col in 0..8usize {
            let idx = row * 8 + col;
            tiles[idx] = EcoTileWork {
                tx: (col as i16) - 3,
                tz: (row as i16) - 2,
                forage: 12_000 + ((idx as u32 * 1_117) % 50_000),
                prey: 10_000 + ((idx as u32 * 1_733) % 48_000),
                pred: 6_000 + ((idx as u32 * 997) % 36_000),
                h_forage: (idx as u32 * 313) % 9_000,
                h_prey: (idx as u32 * 419) % 8_000,
                h_pred: (idx as u32 * 211) % 6_000,
            };
        }
    }
    tiles
}

fn run_boot_eco_step_parity(rt: &mut CcsRuntime, eco_bin: &[u8]) -> (bool, bool) {
    // Allocate 24 KiB SLM (`6 * 1024 * 4 B`) so both v1 (64 tiles) and v2 (1,024 tiles) kernels fit.
    let isa_bytes = match rt.load_kernel(SLOT_ECO_STEP, eco_bin, KernelConfig::simd32_rpc(24_576)) {
        Ok(n) => n,
        Err(err) => {
            kprintln!("[bmg]  ccs_eco_step=FAIL load {:?}", err);
            return (false, false);
        }
    };
    let ze = rt.kernel_ze_info(SLOT_ECO_STEP).unwrap_or_default();

    let tiles = make_test_eco_tiles();
    let mut cpu_out = [0u32; 48 * 4];
    let mut gpu_out = [0u32; 48 * 4];
    b70_proto::eco_step_cpu_ref(&tiles, &mut cpu_out);

    let metrics = match b70_proto::eco_step_gpu(rt, &tiles, &mut gpu_out, chaos::time::now_us) {
        Ok(m) => m,
        Err(err) => {
            kprintln!("[bmg]  ccs_eco_step=FAIL dispatch {:?}", err);
            return (false, false);
        }
    };

    for i in 0..(48 * 4) {
        if gpu_out[i] != cpu_out[i] {
            kprintln!(
                "[bmg]  ccs_eco_step=FAIL parity word={} expected={:#010x} observed={:#010x}",
                i,
                cpu_out[i],
                gpu_out[i]
            );
            return (false, false);
        }
    }

    // Verify whether staged `eco_step.bin` supports v2 batches (> 64 tiles).
    let mut v2_ok = false;
    // SAFETY: single-threaded boot path prior to `service_loop`.
    let batch = unsafe { &mut *core::ptr::addr_of_mut!(BATCH_STATE) };
    for i in 0..128usize {
        let tx = (i % 16) as i16 - 8;
        let tz = (i / 16) as i16 - 4;
        batch.eco_tiles[i] = EcoTileWork {
            tx,
            tz,
            forage: 24_000 + ((i as u32 * 271) % 36_000),
            prey: 18_000 + ((i as u32 * 419) % 32_000),
            pred: 12_000 + ((i as u32 * 193) % 24_000),
            h_forage: (i as u32 % 5) * 1_100,
            h_prey: (i as u32 % 7) * 900,
            h_pred: (i as u32 % 3) * 600,
        };
    }
    let mut v2_cpu = [0u32; 128 * 4];
    b70_proto::eco_step_cpu_ref_v2(
        &batch.eco_tiles[..128],
        &mut batch.eco_next_f,
        &mut batch.eco_next_p,
        &mut batch.eco_next_r,
        &mut v2_cpu,
    );
    if let Ok(m2) = b70_proto::eco_step_gpu_v2(
        rt,
        &batch.eco_tiles[..128],
        &mut batch.eco_in_words,
        &mut batch.eco_out_words,
        chaos::time::now_us,
    ) {
        if batch.eco_out_words[..128 * 4] == v2_cpu[..] {
            v2_ok = true;
            kprintln!("[bmg]  ccs_eco_step_v2=OK tiles=128 parity=EXACT dt={}us", m2.gpu_us);
        }
    }

    kprintln!(
        "[bmg]  ccs_eco_step=OK tiles=48 parity=EXACT v2_gpu={} isa={}B slm={}B spill={} dt={}us ring_tail={:#x}",
        v2_ok,
        isa_bytes,
        ze.slm_size,
        ze.spill_mem_size,
        metrics.gpu_us,
        metrics.ring_tail
    );
    (true, v2_ok)
}

fn make_test_ai_agents() -> [AiAgentWork; 48] {
    let mut agents = [AiAgentWork::default(); 48];
    for (i, a) in agents.iter_mut().enumerate() {
        let cluster = (i / 6) as i32;
        let sub = (i % 6) as i32;
        *a = AiAgentWork {
            entity_id: 10_000 + i as u32,
            faction: (i % 3) as u8,
            role: (i % 4) as u8,
            flags: (i & 7) as u16,
            x_mm: (cluster - 4) * 5_500 + (sub - 2) * 750,
            z_mm: ((cluster % 3) - 1) * 4_200 + ((sub * 3) % 5 - 2) * 650,
        };
    }
    agents
}

fn run_boot_ai_flow_parity(rt: &mut CcsRuntime, ai_bin: &[u8]) -> (bool, bool) {
    // Allocate 3,072 B SLM (`256 * 3 * 4 B`) so both v1 (64 agents) and v2 tiled (2,048 agents) fit.
    let isa_bytes = match rt.load_kernel(SLOT_AI_FLOW, ai_bin, KernelConfig::simd32_rpc(3_072)) {
        Ok(n) => n,
        Err(err) => {
            kprintln!("[bmg]  ccs_ai_flow=FAIL load {:?}", err);
            return (false, false);
        }
    };
    let ze = rt.kernel_ze_info(SLOT_AI_FLOW).unwrap_or_default();

    let agents = make_test_ai_agents();
    let mut cpu_out = [0u32; 48 * 4];
    let mut gpu_out = [0u32; 48 * 4];
    b70_proto::ai_flow_cpu_ref(&agents, &mut cpu_out);

    let metrics = match b70_proto::ai_flow_gpu(rt, &agents, &mut gpu_out, chaos::time::now_us) {
        Ok(m) => m,
        Err(err) => {
            kprintln!("[bmg]  ccs_ai_flow=FAIL dispatch {:?}", err);
            return (false, false);
        }
    };

    for i in 0..(48 * 4) {
        if gpu_out[i] != cpu_out[i] {
            kprintln!(
                "[bmg]  ccs_ai_flow=FAIL parity word={} expected={:#010x} observed={:#010x}",
                i,
                cpu_out[i],
                gpu_out[i]
            );
            return (false, false);
        }
    }

    // Verify whether staged `ai_flow.bin` supports multi-workgroup v2 batches (> 64 agents).
    let mut v2_ok = false;
    // SAFETY: single-threaded boot path prior to `service_loop`.
    let batch = unsafe { &mut *core::ptr::addr_of_mut!(BATCH_STATE) };
    for i in 0..128usize {
        let cluster = (i / 8) as i32;
        let sub = (i % 8) as i32;
        batch.ai_agents[i] = AiAgentWork {
            entity_id: 20_000 + i as u32,
            faction: (i % 4) as u8,
            role: (i % 4) as u8,
            flags: (i & 7) as u16,
            x_mm: (cluster - 8) * 4_500 + (sub - 3) * 650,
            z_mm: ((cluster % 4) - 2) * 3_800 + ((sub * 3) % 7 - 3) * 600,
        };
    }
    let mut v2_cpu = [0u32; 128 * 4];
    b70_proto::ai_flow_cpu_ref_v2(&batch.ai_agents[..128], &mut v2_cpu);
    if let Ok(m2) = b70_proto::ai_flow_gpu_v2(
        rt,
        &batch.ai_agents[..128],
        &mut batch.ai_in_words,
        &mut batch.ai_out_words,
        chaos::time::now_us,
    ) {
        if batch.ai_out_words[..128 * 4] == v2_cpu[..] {
            v2_ok = true;
            kprintln!("[bmg]  ccs_ai_flow_v2=OK agents=128 parity=EXACT dt={}us", m2.gpu_us);
        }
    }

    kprintln!(
        "[bmg]  ccs_ai_flow=OK agents=48 parity=EXACT v2_gpu={} isa={}B slm={}B spill={} dt={}us ring_tail={:#x}",
        v2_ok,
        isa_bytes,
        ze.slm_size,
        ze.spill_mem_size,
        metrics.gpu_us,
        metrics.ring_tail
    );
    (true, v2_ok)
}

fn run_boot_voxel_los_parity(rt: &mut CcsRuntime, los_bin: &[u8]) -> bool {
    // `voxel_los.cl` uses unified-axis 3D Bresenham DDA, 0 B SLM, 128-GRF, SIMD16 (`local_size = [16, 1, 1]`).
    let los_cfg = KernelConfig {
        simd: SimdWidth::Simd16,
        large_grf: false,
        systolic: false,
        l1_uncached: false,
        slm_bytes: 0,
        num_barriers_enc: 0,
        threads_per_tg: 1,
        max_threads: 2047,
        local_size: [16, 1, 1],
    };
    let isa_bytes = match rt.load_kernel(SLOT_VOXEL_LOS, los_bin, los_cfg) {
        Ok(n) => n,
        Err(err) => {
            kprintln!("[bmg]  ccs_voxel_los=FAIL load {:?}", err);
            return false;
        }
    };
    // SAFETY: single-threaded boot path prior to `service_loop`.
    let batch = unsafe { &mut *core::ptr::addr_of_mut!(BATCH_STATE) };
    batch.los_occ_words.fill(0);
    // Solid stone wall at x = 32, y = 0..16, z = 16..48.
    for y in 0..16usize {
        for z in 16..48usize {
            let idx = (y * 64 + z) * 64 + 32;
            batch.los_occ_words[idx >> 5] |= 1u32 << (idx & 31);
        }
    }
    // Mix dominant X, Y, and Z rays across all 2,048 lanes to exercise axis divergence!
    for i in 0..b70_proto::MAX_VOXEL_LOS_RAYS {
        let mode = i % 3;
        batch.los_rays[i] = match mode {
            0 => VoxelLosRay {
                ray_id: i as u32,
                sx: 10,
                sy: (i % 24) as u8,
                sz: (8 + (i % 48)) as u8,
                max_steps: 96,
                ex: 54,
                ey: ((i * 3) % 24) as u8,
                ez: (8 + ((i * 5) % 48)) as u8,
                flags: 0,
                reserved: 0,
            },
            1 => VoxelLosRay {
                ray_id: i as u32,
                sx: (28 + (i % 9)) as u8,
                sy: 1,
                sz: (12 + (i % 40)) as u8,
                max_steps: 96,
                ex: (28 + ((i * 5) % 9)) as u8,
                ey: 30,
                ez: (12 + ((i * 3) % 40)) as u8,
                flags: 0,
                reserved: 0,
            },
            _ => VoxelLosRay {
                ray_id: i as u32,
                sx: (20 + (i % 24)) as u8,
                sy: (i % 20) as u8,
                sz: 4,
                max_steps: 96,
                ex: (20 + ((i * 7) % 24)) as u8,
                ey: ((i * 3) % 20) as u8,
                ez: 58,
                flags: 0,
                reserved: 0,
            },
        };
    }

    // 1) 64-ray parity vs CPU reference
    let mut cpu_out = [0u32; 64 * 2];
    b70_proto::voxel_los_cpu_ref(&batch.los_rays[..64], &batch.los_occ_words, &mut cpu_out);
    let m64 = match b70_proto::voxel_los_gpu(
        rt,
        &batch.los_rays[..64],
        &batch.los_occ_words,
        &mut batch.los_in_words,
        &mut batch.los_out_words,
        chaos::time::now_us,
    ) {
        Ok(m) if batch.los_out_words[..64 * 2] == cpu_out[..] => m,
        Ok(_) => {
            kprintln!("[bmg]  ccs_voxel_los=FAIL parity64");
            return false;
        }
        Err(err) => {
            kprintln!("[bmg]  ccs_voxel_los=FAIL dispatch64 {:?}", err);
            return false;
        }
    };
    let lane0_ref = [batch.los_out_words[0], batch.los_out_words[1]];

    // 2) Full 2,048-ray saturation timing + spot-check parity at indices 0, 1023, 2047
    let mut full_best_us = u32::MAX;
    for _ in 0..4 {
        match b70_proto::voxel_los_gpu(
            rt,
            &batch.los_rays[..b70_proto::MAX_VOXEL_LOS_RAYS],
            &batch.los_occ_words,
            &mut batch.los_in_words,
            &mut batch.los_out_words,
            chaos::time::now_us,
        ) {
            Ok(m) => {
                if m.gpu_us < full_best_us {
                    full_best_us = m.gpu_us;
                }
            }
            Err(err) => {
                kprintln!("[bmg]  ccs_voxel_los=FAIL dispatch2048 {:?}", err);
                return false;
            }
        }
    }
    let mut tail_cpu = [0u32; 64 * 2];
    let tail_start = b70_proto::MAX_VOXEL_LOS_RAYS - 64;
    b70_proto::voxel_los_cpu_ref(&batch.los_rays[tail_start..], &batch.los_occ_words, &mut tail_cpu);
    if batch.los_out_words[tail_start * 2..b70_proto::MAX_VOXEL_LOS_RAYS * 2] != tail_cpu[..] {
        kprintln!("[bmg]  ccs_voxel_los=FAIL parity2048_tail");
        return false;
    }

    // 3) Subgroup neighbor-invariance check: adversarially mutate neighbor lanes 1..31; lane 0 must be bit-identical!
    for i in 1..32usize {
        batch.los_rays[i] = VoxelLosRay {
            ray_id: 9000 + i as u32,
            sx: ((i * 7) % 63) as u8,
            sy: ((i * 11) % 31) as u8,
            sz: ((i * 13) % 63) as u8,
            max_steps: (1 + (i % 120)) as u8,
            ex: ((63 - i * 3) % 63) as u8,
            ey: ((31 - i) % 31) as u8,
            ez: ((63 - i * 5) % 63) as u8,
            flags: 0,
            reserved: 0,
        };
    }
    let neighbor_ok = match b70_proto::voxel_los_gpu(
        rt,
        &batch.los_rays[..32],
        &batch.los_occ_words,
        &mut batch.los_in_words,
        &mut batch.los_out_words,
        chaos::time::now_us,
    ) {
        Ok(_) => batch.los_out_words[0] == lane0_ref[0] && batch.los_out_words[1] == lane0_ref[1],
        Err(_) => false,
    };
    if !neighbor_ok {
        kprintln!("[bmg]  ccs_voxel_los=FAIL neighbor_invariance");
        return false;
    }
    kprintln!(
        "[bmg]  ccs_voxel_los=OK rays=64/2048 parity=EXACT neighbor=EXACT isa={}B dt64={}us dt2048={}us",
        isa_bytes,
        m64.gpu_us,
        full_best_us
    );
    true
}

fn run_boot_combat_net_parity(rt: &mut CcsRuntime, cn_bin: &[u8]) -> bool {
    // `combat_net.cl` uses hardware Xe2 `dp4a` with weights-only SLM (1,860 B <= 2,048 B), 128 GRF, SIMD32.
    let isa_bytes = match rt.load_kernel(SLOT_COMBAT_NET, cn_bin, KernelConfig::simd32_rpc(2_048)) {
        Ok(n) => n,
        Err(err) => {
            kprintln!("[bmg]  ccs_combat_net=FAIL load {:?}", err);
            return false;
        }
    };
    // SAFETY: single-threaded boot path prior to `service_loop`.
    let batch = unsafe { &mut *core::ptr::addr_of_mut!(BATCH_STATE) };
    let mut seed = 0x517C_C1B7_2722_0A95u64;
    for w in batch.combat_weights.iter_mut().take(464) {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *w = (seed >> 32) as u32;
    }
    // shifts: shift1=7, shift2=7, shift3=6
    batch.combat_weights[464] = 7u32 | (7u32 << 8) | (6u32 << 16);
    for i in 0..b70_proto::MAX_COMBAT_AGENTS {
        let base = i * 8;
        batch.combat_in_words[base] = 30_000 + i as u32;
        batch.combat_in_words[base + 1] = (0xFFu32 ^ ((i as u32 & 3) << 1)) & 0xFF;
        for k in 0..6 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            batch.combat_in_words[base + 2 + k] = (seed >> 32) as u32;
        }
    }

    // 1) 64-agent parity vs CPU reference
    let mut cpu_out = [0u32; 64 * 4];
    b70_proto::combat_net_cpu_ref(&batch.combat_weights, &batch.combat_in_words, 64, &mut cpu_out);
    let m64 = match b70_proto::combat_net_gpu(
        rt,
        &batch.combat_weights,
        &batch.combat_in_words,
        64,
        &mut batch.combat_out_words,
        chaos::time::now_us,
    ) {
        Ok(m) if batch.combat_out_words[..64 * 4] == cpu_out[..] => m,
        Ok(_) => {
            kprintln!("[bmg]  ccs_combat_net=FAIL parity64");
            return false;
        }
        Err(err) => {
            kprintln!("[bmg]  ccs_combat_net=FAIL dispatch64 {:?}", err);
            return false;
        }
    };
    let lane0_ref = [
        batch.combat_out_words[0],
        batch.combat_out_words[1],
        batch.combat_out_words[2],
        batch.combat_out_words[3],
    ];

    // 2) Full 2,048-agent saturation timing + tail parity check
    let mut full_best_us = u32::MAX;
    for _ in 0..4 {
        match b70_proto::combat_net_gpu(
            rt,
            &batch.combat_weights,
            &batch.combat_in_words,
            b70_proto::MAX_COMBAT_AGENTS,
            &mut batch.combat_out_words,
            chaos::time::now_us,
        ) {
            Ok(m) => {
                if m.gpu_us < full_best_us {
                    full_best_us = m.gpu_us;
                }
            }
            Err(err) => {
                kprintln!("[bmg]  ccs_combat_net=FAIL dispatch2048 {:?}", err);
                return false;
            }
        }
    }
    let tail_start = b70_proto::MAX_COMBAT_AGENTS - 64;
    let mut tail_cpu = [0u32; 64 * 4];
    b70_proto::combat_net_cpu_ref(
        &batch.combat_weights,
        &batch.combat_in_words[tail_start * 8..],
        64,
        &mut tail_cpu,
    );
    if batch.combat_out_words[tail_start * 4..b70_proto::MAX_COMBAT_AGENTS * 4] != tail_cpu[..] {
        kprintln!("[bmg]  ccs_combat_net=FAIL parity2048_tail");
        return false;
    }

    // 3) Subgroup neighbor-invariance check: overwrite neighbor lanes 1..31 with adversarial obs/masks; lane 0 must be bit-identical!
    for i in 1..32usize {
        let base = i * 8;
        batch.combat_in_words[base] = 99_000 + i as u32;
        batch.combat_in_words[base + 1] = 1u32 << (i & 7);
        for k in 0..6 {
            batch.combat_in_words[base + 2 + k] = 0x7F80_7F80u32 ^ ((i as u32) * 0x0101_0101u32);
        }
    }
    let neighbor_ok = match b70_proto::combat_net_gpu(
        rt,
        &batch.combat_weights,
        &batch.combat_in_words,
        32,
        &mut batch.combat_out_words,
        chaos::time::now_us,
    ) {
        Ok(_) => batch.combat_out_words[..4] == lane0_ref[..],
        Err(_) => false,
    };
    if !neighbor_ok {
        kprintln!("[bmg]  ccs_combat_net=FAIL neighbor_invariance");
        return false;
    }
    kprintln!(
        "[bmg]  ccs_combat_net=OK agents=64/2048 parity=EXACT neighbor=EXACT isa={}B dt64={}us dt2048={}us",
        isa_bytes,
        m64.gpu_us,
        full_best_us
    );
    true
}

/// Prove multi-walker CCS0 batching (`eco_step` + `ai_flow` chained in 1 GuC submit + 1 fence).
fn run_boot_chain_parity(rt: &mut CcsRuntime) -> bool {
    let tiles = make_test_eco_tiles();
    let agents = make_test_ai_agents();
    let mut eco_cpu = [0u32; 48 * 4];
    let mut ai_cpu = [0u32; 48 * 4];
    b70_proto::eco_step_cpu_ref(&tiles, &mut eco_cpu);
    b70_proto::ai_flow_cpu_ref(&agents, &mut ai_cpu);

    let mut eco_in = [0u32; 48 * 7];
    for (i, t) in tiles.iter().enumerate() {
        let b = i * 7;
        eco_in[b] = (t.tx as u16 as u32) | ((t.tz as u16 as u32) << 16);
        eco_in[b + 1] = t.forage;
        eco_in[b + 2] = t.prey;
        eco_in[b + 3] = t.pred;
        eco_in[b + 4] = t.h_forage;
        eco_in[b + 5] = t.h_prey;
        eco_in[b + 6] = t.h_pred;
    }
    let mut ai_in = [0u32; 48 * 4];
    for (i, a) in agents.iter().enumerate() {
        let b = i * 4;
        ai_in[b] = a.entity_id;
        ai_in[b + 1] = (a.faction as u32) | ((a.role as u32) << 8) | ((a.flags as u32) << 16);
        ai_in[b + 2] = a.x_mm as u32;
        ai_in[b + 3] = a.z_mm as u32;
    }

    let zeros = [0u32; 48 * 4];
    let eco_in_va = GPU_VA_CCS_RT_ARENA_BASE + ARENA_ECO_IN_OFF;
    let eco_out_va = GPU_VA_CCS_RT_ARENA_BASE + ARENA_ECO_OUT_OFF;
    let ai_in_va = GPU_VA_CCS_RT_ARENA_BASE + ARENA_AI_IN_OFF;
    let ai_out_va = GPU_VA_CCS_RT_ARENA_BASE + ARENA_AI_OUT_OFF;

    if rt.write_arena_u32(ARENA_ECO_IN_OFF, &eco_in).is_err()
        || rt.write_arena_u32(ARENA_ECO_OUT_OFF, &zeros).is_err()
        || rt.write_arena_u32(ARENA_AI_IN_OFF, &ai_in).is_err()
        || rt.write_arena_u32(ARENA_AI_OUT_OFF, &zeros).is_err()
    {
        kprintln!("[bmg]  ccs_chain=FAIL arena_stage");
        return false;
    }

    let steps = [
        ChainStep {
            slot: SLOT_ECO_STEP,
            num_groups: [1, 1, 1],
            inline_data: [
                eco_in_va as u32,
                (eco_in_va >> 32) as u32,
                eco_out_va as u32,
                (eco_out_va >> 32) as u32,
                48,
                0,
                0,
                0,
            ],
            indirect_data: &[],
            no_barrier: false,
        },
        ChainStep {
            slot: SLOT_AI_FLOW,
            num_groups: [48u32.div_ceil(32), 1, 1],
            inline_data: [
                ai_in_va as u32,
                (ai_in_va >> 32) as u32,
                ai_out_va as u32,
                (ai_out_va >> 32) as u32,
                48,
                0,
                0,
                0,
            ],
            indirect_data: &[],
            no_barrier: false,
        },
    ];

    let metrics = match rt.dispatch_chain(&steps, 2_000_000, chaos::time::now_us) {
        Ok(m) => m,
        Err(err) => {
            kprintln!("[bmg]  ccs_chain=FAIL dispatch {:?}", err);
            return false;
        }
    };

    let mut eco_gpu = [0u32; 48 * 4];
    let mut ai_gpu = [0u32; 48 * 4];
    let _ = rt.read_arena_u32(ARENA_ECO_OUT_OFF, &mut eco_gpu);
    let _ = rt.read_arena_u32(ARENA_AI_OUT_OFF, &mut ai_gpu);
    if eco_gpu != eco_cpu || ai_gpu != ai_cpu {
        kprintln!("[bmg]  ccs_chain=FAIL parity mismatch");
        return false;
    }
    kprintln!(
        "[bmg]  ccs_chain=OK walkers=2 (eco+ai) parity=EXACT dt={}us",
        metrics.gpu_us
    );
    true
}

/// Dispatch 272 consecutive GPU jobs (16 B/submit > 4096 B ring) to prove 4 KiB LRC ring
/// wraparound and H2G CTB stability on live Xe2 hardware.
fn run_boot_ring_wrap_stress(rt: &mut CcsRuntime) -> bool {
    const ITERS: usize = 272;
    let tiles = make_test_eco_tiles();
    let mut cpu_out = [0u32; 48 * 4];
    let mut gpu_out = [0u32; 48 * 4];
    b70_proto::eco_step_cpu_ref(&tiles, &mut cpu_out);

    let t0 = chaos::time::now_us();
    let mut prev_tail = rt.ring_tail_bytes();
    let mut wraps = 0u32;
    let mut last_head = 0u32;
    let mut last_tail = 0u32;

    for iter in 0..ITERS {
        let m = match b70_proto::eco_step_gpu(rt, &tiles, &mut gpu_out, chaos::time::now_us) {
            Ok(m) => m,
            Err(err) => {
                kprintln!("[bmg]  ccs_ring_wrap=FAIL iter={} err={:?}", iter, err);
                return false;
            }
        };
        let sw_tail = rt.ring_tail_bytes();
        if sw_tail < prev_tail {
            wraps += 1;
        }
        prev_tail = sw_tail;
        last_head = m.ring_head;
        last_tail = m.ring_tail;
    }

    let total_us = chaos::time::now_us().saturating_sub(t0);
    for i in 0..(48 * 4) {
        if gpu_out[i] != cpu_out[i] {
            kprintln!(
                "[bmg]  ccs_ring_wrap=FAIL final_parity word={} expected={:#010x} observed={:#010x}",
                i,
                cpu_out[i],
                gpu_out[i]
            );
            return false;
        }
    }

    if wraps == 0 {
        kprintln!("[bmg]  ccs_ring_wrap=FAIL expected >=1 ring wrap");
        return false;
    }

    kprintln!(
        "[bmg]  ccs_ring_wrap=OK dispatches={} wraps={} total_us={} avg_us={} ring_head={:#x} ring_tail={:#x}",
        ITERS,
        wraps,
        total_us,
        total_us / (ITERS as u64),
        last_head,
        last_tail
    );
    true
}

/// Encode exact small quarter-integers (`v * 0.25`, `v in -4..=4`) into IEEE-754 binary16 bits.
#[inline]
const fn exact_quarter_f16(v: i32) -> u16 {
    match v {
        -4 => 0xBC00, // -1.0
        -3 => 0xBA00, // -0.75
        -2 => 0xB800, // -0.50
        -1 => 0xB400, // -0.25
        0 => 0x0000,  //  0.00
        1 => 0x3400,  // +0.25
        2 => 0x3800,  // +0.50
        3 => 0x3A00,  // +0.75
        4 => 0x3C00,  // +1.00
        _ => 0x0000,
    }
}

#[inline]
const fn exact_quarter_f32(v: i32) -> f32 {
    (v as f32) * 0.25
}

#[inline]
const fn gemm_a_q(m: usize, k: usize) -> i32 {
    (((m * 7 + k * 3) & 7) as i32) - 3 // -3..=4
}

#[inline]
const fn gemm_b_q(k: usize, n: usize) -> i32 {
    (((k * 5 + n * 11) & 7) as i32) - 4 // -4..=3
}

/// Boot Xe2 XMX DPAS FP16 GEMM benchmark (`2048^3` = 17.18 GFLOP and `4096^3` = 137.44 GFLOP,
/// mapped via 2 MiB PPGTT huge pages).
fn run_boot_xmx_gemm_bench(rt: &mut CcsRuntime, bar0: &MmioRegion, xmx_bin: &[u8]) -> bool {
    // 32 SIMD16 subgroups/WG (`local=[16, 8, 4]`, 256x256 macro-tile filling one Xe2-core at
    // 256 GRF), systolic XMX enabled, L1 WBP cached.
    let xmx_cfg = KernelConfig {
        simd: SimdWidth::Simd16,
        large_grf: true,
        systolic: true,
        l1_uncached: false,
        slm_bytes: 0,
        num_barriers_enc: 0,
        threads_per_tg: 32,
        max_threads: 2047,
        local_size: [16, 8, 4],
    };
    let isa_bytes = match rt.load_kernel(SLOT_XMX_GEMM, xmx_bin, xmx_cfg) {
        Ok(n) => n,
        Err(err) => {
            kprintln!("[bmg]  ccs_xmx_gemm=FAIL load {:?}", err);
            return false;
        }
    };
    let ze = rt.kernel_ze_info(SLOT_XMX_GEMM).unwrap_or_default();

    // Pre-map 128 MiB (64 x 2 MiB huge pages) once to cover both 2048^3 (32 MiB) and 4096^3 (128 MiB).
    const MAX_TOTAL_BYTES: usize = 4096 * 4096 * (2 + 2 + 4); // 128 MiB
    let pt_before = rt.pt_pages_used();
    if let Err(err) =
        rt.map_vram_region(GPU_VA_XMX_GEMM_BASE, VRAM_XMX_GEMM_BASE, MAX_TOTAL_BYTES, true)
    {
        kprintln!("[bmg]  ccs_xmx_gemm=FAIL ppgtt map {:?}", err);
        return false;
    }
    let pt_delta = rt.pt_pages_used().saturating_sub(pt_before);

    if !run_single_xmx_gemm_case(rt, bar0, isa_bytes, ze.grf_count, ze.spill_mem_size, pt_delta, 2048, 8) {
        return false;
    }
    if !run_single_xmx_gemm_case(rt, bar0, isa_bytes, ze.grf_count, ze.spill_mem_size, pt_delta, 4096, 8) {
        return false;
    }
    true
}

fn run_single_xmx_gemm_case(
    rt: &mut CcsRuntime,
    bar0: &MmioRegion,
    isa_bytes: usize,
    grf_count: u16,
    spill_mem_size: u32,
    pt_delta: usize,
    dim: usize,
    runs: usize,
) -> bool {
    let m_dim = dim;
    let n_dim = dim;
    let k_dim = dim;
    let a_bytes = m_dim * k_dim * 2;
    let b_bytes = k_dim * n_dim * 2;

    let a_vram = VRAM_XMX_GEMM_BASE;
    let b_vram = a_vram + a_bytes as u64;
    let c_vram = b_vram + b_bytes as u64;

    let a_va = GPU_VA_XMX_GEMM_BASE;
    let b_va = a_va + a_bytes as u64;
    let c_va = b_va + b_bytes as u64;

    let last = dim - 1;
    let mid = dim / 2;
    let q1 = dim / 4;
    let q3 = (dim * 3) / 4;
    let samples: [(usize, usize); 32] = [
        (0, 0),
        (0, 1),
        (0, 15),
        (0, 16),
        (0, 63),
        (0, 64),
        (7, 31),
        (7, 63),
        (8, 0),
        (8, 48),
        (31, 63),
        (32, 64),
        (63, 127),
        (64, 128),
        (127, 127),
        (128, 128),
        (255, 256),
        (256, 255),
        (333, 777),
        (q1 - 1, q1 - 1),
        (q1, mid),
        (600, 123),
        (768, q3),
        (mid - 1, mid - 1),
        (mid, mid),
        (mid + 123, q3 + 45),
        (q3 - 1, last - 7),
        (last - 128, last - 128),
        (last - 64, last - 64),
        (last, 0),
        (0, last),
        (last, last),
    ];

    // Populate A[M, K], B[K, N], and C sentinels via `write_vram_bytes` (direct BAR2 or BCS0 DMA).
    let io_buf = unsafe { &mut *(&raw mut XMX_IO_BUF) };
    {
        let mut cursor = 0usize;
        let mut dst_off = a_vram;
        for m in 0..m_dim {
            for k in 0..k_dim {
                let b = exact_quarter_f16(gemm_a_q(m, k)).to_le_bytes();
                io_buf[cursor] = b[0];
                io_buf[cursor + 1] = b[1];
                cursor += 2;
                if cursor == io_buf.len() {
                    if let Err(err) = rt.write_vram_bytes(dst_off, io_buf) {
                        kprintln!("[bmg]  ccs_xmx_gemm=FAIL write A {:?}", err);
                        return false;
                    }
                    dst_off += cursor as u64;
                    cursor = 0;
                }
            }
        }
        if cursor > 0 {
            if let Err(err) = rt.write_vram_bytes(dst_off, &io_buf[..cursor]) {
                kprintln!("[bmg]  ccs_xmx_gemm=FAIL write A tail {:?}", err);
                return false;
            }
        }
    }
    {
        let mut cursor = 0usize;
        let mut dst_off = b_vram;
        for k in 0..k_dim {
            for n in 0..n_dim {
                let b = exact_quarter_f16(gemm_b_q(k, n)).to_le_bytes();
                io_buf[cursor] = b[0];
                io_buf[cursor + 1] = b[1];
                cursor += 2;
                if cursor == io_buf.len() {
                    if let Err(err) = rt.write_vram_bytes(dst_off, io_buf) {
                        kprintln!("[bmg]  ccs_xmx_gemm=FAIL write B {:?}", err);
                        return false;
                    }
                    dst_off += cursor as u64;
                    cursor = 0;
                }
            }
        }
        if cursor > 0 {
            if let Err(err) = rt.write_vram_bytes(dst_off, &io_buf[..cursor]) {
                kprintln!("[bmg]  ccs_xmx_gemm=FAIL write B tail {:?}", err);
                return false;
            }
        }
    }
    for &(m, n) in &samples {
        let elem_off = c_vram + ((m * n_dim + n) * 4) as u64;
        if let Err(err) = rt.write_vram_u32(elem_off, &[0xDEAD_BEEF]) {
            kprintln!("[bmg]  ccs_xmx_gemm=FAIL write C sentinel {:?}", err);
            return false;
        }
    }

    let dims_packed: u32 =
        ((m_dim / 128) as u32) | (((n_dim / 128) as u32) << 10) | (((k_dim / 16) as u32) << 20);
    let inline_data: [u32; 8] = [
        a_va as u32,
        (a_va >> 32) as u32,
        b_va as u32,
        (b_va >> 32) as u32,
        c_va as u32,
        (c_va >> 32) as u32,
        dims_packed,
        0,
    ];
    let params = DispatchParams {
        num_groups: [(n_dim / 256) as u32, (m_dim / 256) as u32, 1],
        inline_data,
        indirect_data: &[],
        max_polls: 80_000_000,
    };

    // 1. Warm-up dispatch (brings clocks up + warms L2/L3 caches).
    if let Err(err) = rt.dispatch(SLOT_XMX_GEMM, &params, chaos::time::now_us) {
        kprintln!("[bmg]  ccs_xmx_gemm=FAIL dim={} warmup {:?}", dim, err);
        return false;
    }

    // 2. Timed benchmark (steady-state single-dispatch latency & throughput).
    let mut best_ns = u64::MAX;
    let mut sum_ns = 0u64;
    for r in 0..runs {
        let t0 = chaos::time::now_ns();
        if let Err(err) = rt.dispatch(SLOT_XMX_GEMM, &params, chaos::time::now_us) {
            kprintln!("[bmg]  ccs_xmx_gemm=FAIL dim={} run={} err={:?}", dim, r, err);
            return false;
        }
        let dt_ns = chaos::time::now_ns().saturating_sub(t0).max(1);
        if dt_ns < best_ns {
            best_ns = dt_ns;
        }
        sum_ns = sum_ns.saturating_add(dt_ns);
    }
    let tele_post = guc::read_gt_freq_telemetry(bar0);

    // 3. Verify 32 representative output elements across tile boundaries against exact CPU dot products.
    let mut max_err: f32 = 0.0;
    for &(m, n) in &samples {
        let mut expected: f32 = 0.0;
        for k in 0..k_dim {
            expected += exact_quarter_f32(gemm_a_q(m, k)) * exact_quarter_f32(gemm_b_q(k, n));
        }
        let mut word = [0u32; 1];
        if let Err(err) = rt.read_vram_u32(c_vram + ((m * n_dim + n) * 4) as u64, &mut word) {
            kprintln!("[bmg]  ccs_xmx_gemm=FAIL read C {:?}", err);
            return false;
        }
        let observed = f32::from_bits(word[0]);
        let err = if observed >= expected {
            observed - expected
        } else {
            expected - observed
        };
        if err > max_err {
            max_err = err;
        }
        if err > 0.001 || observed.is_nan() {
            kprintln!(
                "[bmg]  ccs_xmx_gemm=FAIL dim={} mismatch at ({},{}) expected={} observed={} err={}",
                dim,
                m,
                n,
                expected,
                observed,
                err
            );
            return false;
        }
    }

    let flops: u128 = 2u128 * (m_dim as u128) * (n_dim as u128) * (k_dim as u128);
    let best_us = best_ns / 1_000;
    let avg_ns = sum_ns / (runs as u64);
    let avg_us = avg_ns / 1_000;
    let gflops_x10 = (flops * 10) / (best_ns as u128);
    let tflops_x100 = (flops * 100) / ((best_ns as u128) * 1_000);
    let avg_gflops_x10 = (flops * 10) / (avg_ns as u128);
    let max_err_milli = (max_err * 1000.0) as u32;

    kprintln!(
        "[bmg]  ccs_xmx_gemm=OK M=N=K={} isa={}B grf={} spill={} pt_delta={} best_dt={}us avg_dt={}us gflops={}.{} avg_gflops={}.{} (tflops={}.{:02}) gt={}MHz/req={}MHz/lim={:#x} max_err_milli={} samples={}",
        dim,
        isa_bytes,
        grf_count,
        spill_mem_size,
        pt_delta,
        best_us,
        avg_us,
        gflops_x10 / 10,
        gflops_x10 % 10,
        avg_gflops_x10 / 10,
        avg_gflops_x10 % 10,
        tflops_x100 / 100,
        tflops_x100 % 100,
        tele_post.act_mhz,
        tele_post.req_mhz,
        tele_post.perf_limit_reasons,
        max_err_milli,
        samples.len()
    );
    true
}

fn b70_service_loop(
    shm: Option<&ShmLayout>,
    l2: &mut Option<L2Fabric>,
    tel: &mut B70Telemetry,
    ccs: &mut Option<CcsRuntime>,
) -> ! {
    let mut idle_spins: u32 = 0;
    let mut rx_irq_armed = false;
    let mut reply_bufs = [[0u8; 2048]; 4];
    let mut pending_replies: [([u8; 6], u8, usize); 4] = [([0u8; 6], 0, 0); 4];

    loop {
        let mut did_work = false;

        // 1. Service raw L2 `0x88B5` Spatial Ecology & AI Flow batches on Xe2 CCS0 GPU.
        if let Some(fabric) = l2.as_mut() {
            if rx_irq_armed {
                fabric.set_rx_irq(false);
                rx_irq_armed = false;
            }
            let mut reply_count = 0usize;
            let mut v2_reply_count = 0usize;
            let mut pending_v2_replies: [([u8; 6], u8, usize); 6] = [([0u8; 6], 0, 0); 6];
            let mut handled_any = false;
            let my_mac = fabric.mac();
            // SAFETY: single-threaded Ring-0 service loop; exclusive mutable access to static BSS staging.
            let batch = unsafe { &mut *core::ptr::addr_of_mut!(BATCH_STATE) };
            let v2_bufs = unsafe { &mut *core::ptr::addr_of_mut!(V2_REPLY_BUFS) };
            let _ = fabric.poll_recv(|frame| {
                if frame.cluster_id != B70_CLUSTER_ID {
                    return;
                }
                if frame.dst_mac != my_mac && frame.dst_mac != chaos::l2::BROADCAST_MAC {
                    return;
                }
                handled_any = true;
                match frame.msg_type {
                    MSG_B70_PING_REQ => {
                        if reply_count < 4 && frame.payload.len() >= 12 {
                            let req_id =
                                u64::from_le_bytes(frame.payload[0..8].try_into().unwrap());
                            let req_realm =
                                u32::from_le_bytes(frame.payload[8..12].try_into().unwrap());
                            if b70_proto::realm_matches(tel.realm_tag, req_realm) {
                                let uptime_ms = chaos::time::now_us() / 1_000;
                                if let Some(n) = b70_proto::encode_ping_resp(
                                    &mut reply_bufs[reply_count],
                                    req_id,
                                    tel,
                                    uptime_ms,
                                ) {
                                    pending_replies[reply_count] =
                                        (frame.src_mac, MSG_B70_PING_RESP, n);
                                    reply_count += 1;
                                }
                            }
                        }
                    }
                    MSG_ECO_STEP_REQ => {
                        if reply_count < 4 {
                            if let Some(n) = b70_proto::handle_eco_step(
                                frame.payload,
                                tel,
                                ccs.as_mut(),
                                &mut reply_bufs[reply_count],
                                chaos::time::now_us,
                            ) {
                                pending_replies[reply_count] =
                                    (frame.src_mac, MSG_ECO_STEP_RESP, n);
                                reply_count += 1;
                            }
                        }
                    }
                    MSG_AI_FLOW_REQ => {
                        if reply_count < 4 {
                            if let Some(n) = b70_proto::handle_ai_flow(
                                frame.payload,
                                tel,
                                ccs.as_mut(),
                                &mut reply_bufs[reply_count],
                                chaos::time::now_us,
                            ) {
                                pending_replies[reply_count] = (frame.src_mac, MSG_AI_FLOW_RESP, n);
                                reply_count += 1;
                            }
                        }
                    }
                    MSG_ECO_STEP_V2_REQ => {
                        let src = frame.src_mac;
                        b70_proto::handle_eco_step_v2(
                            frame.payload,
                            tel,
                            ccs.as_mut(),
                            batch,
                            chaos::time::now_us,
                            |chunk| {
                                if v2_reply_count < 6 && chunk.len() <= 8_448 {
                                    v2_bufs[v2_reply_count][..chunk.len()].copy_from_slice(chunk);
                                    pending_v2_replies[v2_reply_count] =
                                        (src, MSG_ECO_STEP_V2_RESP, chunk.len());
                                    v2_reply_count += 1;
                                }
                            },
                        );
                    }
                    MSG_AI_FLOW_V2_REQ => {
                        let src = frame.src_mac;
                        b70_proto::handle_ai_flow_v2(
                            frame.payload,
                            tel,
                            ccs.as_mut(),
                            batch,
                            chaos::time::now_us,
                            |chunk| {
                                if v2_reply_count < 6 && chunk.len() <= 8_448 {
                                    v2_bufs[v2_reply_count][..chunk.len()].copy_from_slice(chunk);
                                    pending_v2_replies[v2_reply_count] =
                                        (src, MSG_AI_FLOW_V2_RESP, chunk.len());
                                    v2_reply_count += 1;
                                }
                            },
                        );
                    }
                    MSG_VOXEL_LOS_REQ => {
                        let src = frame.src_mac;
                        b70_proto::handle_voxel_los(
                            frame.payload,
                            tel,
                            ccs.as_mut(),
                            batch,
                            chaos::time::now_us,
                            |chunk| {
                                if v2_reply_count < 6 && chunk.len() <= 8_448 {
                                    v2_bufs[v2_reply_count][..chunk.len()].copy_from_slice(chunk);
                                    pending_v2_replies[v2_reply_count] =
                                        (src, MSG_VOXEL_LOS_RESP, chunk.len());
                                    v2_reply_count += 1;
                                }
                            },
                        );
                    }
                    MSG_AI_COMBAT_REQ => {
                        let src = frame.src_mac;
                        b70_proto::handle_ai_combat(
                            frame.payload,
                            tel,
                            ccs.as_mut(),
                            batch,
                            chaos::time::now_us,
                            |chunk| {
                                if v2_reply_count < 6 && chunk.len() <= 8_448 {
                                    v2_bufs[v2_reply_count][..chunk.len()].copy_from_slice(chunk);
                                    pending_v2_replies[v2_reply_count] =
                                        (src, MSG_AI_COMBAT_RESP, chunk.len());
                                    v2_reply_count += 1;
                                }
                            },
                        );
                    }
                    _ => {}
                }
            });
            if handled_any {
                did_work = true;
            }
            for (slot, &(dst_mac, msg_type, len)) in
                pending_replies.iter().take(reply_count).enumerate()
            {
                let _ = fabric.send(dst_mac, B70_CLUSTER_ID, msg_type, &reply_bufs[slot][..len]);
            }
            for (slot, &(dst_mac, msg_type, len)) in
                pending_v2_replies.iter().take(v2_reply_count).enumerate()
            {
                let _ = fabric.send(dst_mac, B70_CLUSTER_ID, msg_type, &v2_bufs[slot][..len]);
            }
        }

        // 2. Service ivshmem-plain host proxy IPC messages.
        if let Some(shm) = shm {
            if let Some(msg) = shm.h2g.try_pop() {
                did_work = true;
                match msg.kind() {
                    MsgType::Ping => {
                        kprintln!("[ipc]  rx Ping seq={} len={}", msg.seq, msg.flags);
                        let reply = Message::new(MsgType::Pong, msg.seq, msg.payload_slice());
                        while shm.g2h.try_push(reply).is_err() {
                            core::hint::spin_loop();
                        }
                    }
                    MsgType::InfoRequest => {
                        kprintln!("[ipc]  rx InfoRequest seq={}", msg.seq);
                        let reply = Message::new(
                            MsgType::InfoResponse,
                            msg.seq,
                            b"chaOS-sn-mc-battlemage-v0.4-m5",
                        );
                        while shm.g2h.try_push(reply).is_err() {
                            core::hint::spin_loop();
                        }
                    }
                    MsgType::Shutdown => {
                        kprintln!("[ipc]  rx Shutdown seq={} -> halting guest", msg.seq);
                        let reply = Message::new(MsgType::Pong, msg.seq, b"bye");
                        let _ = shm.g2h.try_push(reply);
                        shm.set_guest_state(GuestState::Offline);
                        chaos::halt();
                    }
                    other => {
                        kprintln!("[ipc]  rx unhandled msg {:?} seq={}", other, msg.seq);
                    }
                }
            }
        }

        if did_work {
            idle_spins = 0;
        } else if idle_spins < 2_048 {
            idle_spins += 1;
            core::hint::spin_loop();
        } else {
            if let Some(fabric) = l2.as_mut() {
                if fabric.rx_irq_capable() {
                    fabric.set_rx_irq(true);
                    rx_irq_armed = true;
                    if fabric.has_rx_ready() {
                        fabric.set_rx_irq(false);
                        rx_irq_armed = false;
                        idle_spins = 0;
                        continue;
                    }
                }
            }
            // Sleep in Ring-0 HLT via LAPIC one-shot timer (10 ms) or instant VirtIO MSI-X RX IRQ.
            let _ = chaos::idle_us(10_000);
        }
    }
}

chaos::entry!(BattlemageModule);

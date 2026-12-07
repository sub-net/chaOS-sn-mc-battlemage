#![no_std]
#![no_main]

//! `chaOS-sn-mc-battlemage` module compiled on top of `chaOS`.
//!
//! `chaOS` supplies UEFI boot, COM1 serial, ACPI MCFG, Ring-0 IDT fault handling,
//! PCIe ECAM, physical DMA, ESP file staging, `ivshmem-plain` IPC, raw Layer-2
//! `0x88B5` fabric (`vmbr3120`, MTU 9000, MSI-X RX wakeup), and the clean-room
//! MIT `gpu-bmg` driver (`ipv6` is disabled at compile time for a zero-L3 attack surface).

mod b70_proto;

use b70_proto::{
    B70_CLUSTER_ID, B70Telemetry, HW_FLAG_BLT_COPY_OK, HW_FLAG_CCS_VECADD_OK, HW_FLAG_CTB_OK,
    HW_FLAG_GPU_STORE_OK, MSG_AI_FLOW_REQ, MSG_AI_FLOW_RESP, MSG_B70_PING_REQ, MSG_B70_PING_RESP,
    MSG_ECO_STEP_REQ, MSG_ECO_STEP_RESP, VRAM_SELFTEST_OFF,
};
use chaos::bmg::ccs;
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
const FW_GUC_BIN: &str = "\\EFI\\INTEL\\bmg_guc_70.bin";
#[cfg(feature = "uefi")]
const KERNEL_VECADD_BIN: &str = "\\EFI\\INTEL\\vecadd.bin";

struct BattlemageModule;

fn load_guc_firmware(ctx: &BootContext) -> Option<&'static [u8]> {
    #[cfg(feature = "uefi")]
    if let Some(raw) = ctx.staged_file(FW_GUC_BIN) {
        return Some(raw);
    }
    #[cfg(feature = "pvh")]
    if let Some(raw) = ctx.initrd {
        return Some(raw);
    }
    let _ = ctx;
    None
}

fn load_vecadd_kernel(ctx: &BootContext) -> Option<&'static [u8]> {
    #[cfg(feature = "uefi")]
    if let Some(raw) = ctx.staged_file(KERNEL_VECADD_BIN) {
        return Some(raw);
    }
    let _ = ctx;
    None
}

impl Module for BattlemageModule {
    const NAME: &'static str = "chaOS-sn-mc-battlemage";
    const VERSION: &'static str = "0.3.0-m4-exec";
    #[cfg(feature = "uefi")]
    const STAGED_FILES: &'static [&'static str] = &[FW_GUC_BIN, KERNEL_VECADD_BIN];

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
        let mut guc_status = 0u32;
        let mut hwconfig_bytes = 0u32;
        let mut hw_exec_flags = 0u32;
        let mut vram_ok = false;
        let mut vram_checksum = 0u64;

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

                    gpu_vram_bytes = gpu::infer_vram_bytes(g.pci.device_id, g.bar2);

                    // Run BAR2 CPU VRAM selftest before GPU execution so we know LMEMBAR is healthy.
                    if let Some(bar2) = g.bar2 {
                        match unsafe {
                            guc::vram_selftest(bar2.addr, bar2.size, VRAM_SELFTEST_OFF, 512)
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
                        let (st, raw_st, hwcfg, exec_flags) = try_boot_and_prove_gpu(
                            ctx,
                            &bar0,
                            g.bar2.map_or(0, |b| b.addr),
                            g.bar2.map_or(0, |b| b.size),
                            g.pci.device_id,
                            gpu_vram_bytes,
                        );
                        uc_state = st;
                        guc_status = raw_st;
                        hwconfig_bytes = hwcfg;
                        hw_exec_flags = exec_flags;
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
            bar2_size: probed_gpu.and_then(|g| g.bar2).map_or(0, |b| b.size),
            jobs_served: 0,
            eco_tiles_in_vram: 0,
            last_job_us: 0,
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
                    g.bar2.map_or(0, |b| b.size),
                );
            }
            shm.set_guest_state(GuestState::Ready);
            kprintln!("[ipc]  ShmLayout initialized (READY). Entering B70 L2 + IPC loop.");
        } else {
            kprintln!("[ipc]  no ivshmem device; entering B70 L2-only loop.");
        }

        b70_service_loop(shm, &mut l2, &mut tel)
    }
}

fn try_boot_and_prove_gpu(
    ctx: &mut BootContext,
    bar0: &MmioRegion,
    bar2_addr: u64,
    bar2_size: u64,
    device_id: u16,
    vram_bytes: u64,
) -> (GspState, u32, u32, u32) {
    let Some(guc_raw) = load_guc_firmware(ctx) else {
        kprintln!("[guc]  skipping GuC DMA boot (provide bmg_guc_70.bin via ESP or -initrd)");
        return (GspState::Skipped, 0, 0, 0);
    };

    let fw = match UcCssView::parse(guc_raw) {
        Ok(v) => v,
        Err(err) => {
            kprintln!("[fw]   invalid bmg_guc_70.bin CSS header: {:?}", err);
            return (GspState::Failed, 0, 0, 0);
        }
    };

    let mut sink = ctx.log_writer();
    let sess = match guc::boot_guc(bar0, &mut ctx.dma, &fw, device_id, vram_bytes, &mut sink, 200_000) {
        Ok(s) => s,
        Err(err) => {
            kprintln!("[guc]  boot failed: {:?}", err);
            return (GspState::Failed, guc::read_diagnostics(bar0).raw_status, 0, 0);
        }
    };

    let topo = sess.topology;
    let mut flags: u32 = (((topo.ccs_mask & 0xF) as u32) << 8)
        | (((topo.bcs_mask & 0xF) as u32) << 12);

    let mut ggtt = match GgttAllocator::new(bar0.len()) {
        Ok(g) => g,
        Err(err) => {
            kprintln!("[bmg]  GGTT allocator init failed: {:?}", err);
            return (GspState::Ready, sess.status.raw_status, 0, flags);
        }
    };

    // Gate M4A.1: Full GET_HWCONFIG KLV blob fetch + parse.
    let hwcfg_bytes = match guc::fetch_hwconfig(bar0, &mut ctx.dma, &mut ggtt, 200_000) {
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
            hc.raw_bytes
        }
        Err(err) => {
            kprintln!("[guc]  H2G GET_HWCONFIG failed: {:?}", err);
            0
        }
    };

    // Gate M4A.2: Register coherent H2G/G2H CTB channel and verify live CTB round-trip.
    let mut ctb = match GucCtb::init(bar0, &mut ctx.dma, &mut ggtt, 200_000) {
        Ok(c) => c,
        Err(err) => {
            kprintln!("[bmg]  ctb=FAIL init {:?}", err);
            return (GspState::Ready, sess.status.raw_status, hwcfg_bytes, flags);
        }
    };
    match ctb.selftest_roundtrip(bar0, 500_000) {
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
            return (GspState::Ready, sess.status.raw_status, hwcfg_bytes, flags);
        }
    }

    // Gate M4B: Build 5-level VRAM-backed Xe2 PPGTT + Xe2 LRCs for BCS0 and active CCS.
    let mut ppgtt = match unsafe { Ppgtt::new_in_vram(bar2_addr, bar2_size, VRAM_PPGTT_BASE) } {
        Ok(p) => p,
        Err(err) => {
            kprintln!("[bmg]  ppgtt=FAIL {:?}", err);
            return (GspState::Ready, sess.status.raw_status, hwcfg_bytes, flags);
        }
    };
    let pdp4 = ppgtt.pdp4_descriptor();
    let mut bcs_lrc = match Xe2Lrc::create(
        bar0,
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
            return (GspState::Ready, sess.status.raw_status, hwcfg_bytes, flags);
        }
    };
    let mut ccs_lrc = if let Some(ccs_inst) = topo.first_ccs_instance() {
        match Xe2Lrc::create(
            bar0,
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
        bar0,
        &topo,
        bcs_lrc.hwsp_ggtt(),
        ccs_lrc.as_ref().map(|l| l.hwsp_ggtt()),
    ) {
        kprintln!("[bmg]  enable_hw_engines=FAIL {:?}", err);
        return (GspState::Ready, sess.status.raw_status, hwcfg_bytes, flags);
    }

    // Execute real Xe2 GPU command submission on BCS0 (`MI_STORE_DATA_IMM` + `XY_FAST_COPY_BLT`).
    match unsafe {
        submit::selftest_bcs_gpu_exec(
            bar0,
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

    // Gate M4C: Execute real Xe2-HPG compute shader (`vecadd.bin`) on CCS0 if staged on ESP!
    if let (Some(ccs_lrc), Some(vecadd_bin)) = (ccs_lrc.as_mut(), load_vecadd_kernel(ctx)) {
        match ccs::selftest_ccs_vecadd(
            bar0,
            &mut ctx.dma,
            &mut ctb,
            &mut ppgtt,
            ccs_lrc,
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
            load_vecadd_kernel(ctx).is_some()
        );
    }

    kprintln!(
        "[bmg]  M4 summary flags={:#010x} (ctb={} store={} blt={} ccs_vecadd={})",
        flags,
        (flags & HW_FLAG_CTB_OK) != 0,
        (flags & HW_FLAG_GPU_STORE_OK) != 0,
        (flags & HW_FLAG_BLT_COPY_OK) != 0,
        (flags & HW_FLAG_CCS_VECADD_OK) != 0
    );

    (GspState::Ready, sess.status.raw_status, hwcfg_bytes, flags)
}

fn b70_service_loop(
    shm: Option<&ShmLayout>,
    l2: &mut Option<L2Fabric>,
    tel: &mut B70Telemetry,
) -> ! {
    let mut idle_spins: u32 = 0;
    let mut rx_irq_armed = false;
    let mut reply_bufs = [[0u8; 2048]; 4];
    let mut pending_replies: [([u8; 6], u8, usize); 4] = [([0u8; 6], 0, 0); 4];

    loop {
        let mut did_work = false;

        // 1. Service raw L2 `0x88B5` Spatial Ecology & AI Flow batches.
        if let Some(fabric) = l2.as_mut() {
            if rx_irq_armed {
                fabric.set_rx_irq(false);
                rx_irq_armed = false;
            }
            let mut reply_count = 0usize;
            let mut handled_any = false;
            let my_mac = fabric.mac();
            let _ = fabric.poll_recv(|frame| {
                if frame.cluster_id != B70_CLUSTER_ID || reply_count >= 4 {
                    return;
                }
                if frame.dst_mac != my_mac && frame.dst_mac != chaos::l2::BROADCAST_MAC {
                    return;
                }
                handled_any = true;
                let dst_buf = &mut reply_bufs[reply_count];
                match frame.msg_type {
                    MSG_B70_PING_REQ => {
                        if frame.payload.len() >= 12 {
                            let req_id = u64::from_le_bytes(frame.payload[0..8].try_into().unwrap());
                            let req_realm =
                                u32::from_le_bytes(frame.payload[8..12].try_into().unwrap());
                            if b70_proto::realm_matches(tel.realm_tag, req_realm) {
                                let uptime_ms = chaos::time::now_us() / 1_000;
                                if let Some(n) = b70_proto::encode_ping_resp(
                                    dst_buf,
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
                        let t0 = chaos::time::now_us();
                        if let Some(n) = b70_proto::handle_eco_step(
                            frame.payload,
                            tel,
                            dst_buf,
                            || chaos::time::now_us().saturating_sub(t0) as u32,
                        ) {
                            pending_replies[reply_count] = (frame.src_mac, MSG_ECO_STEP_RESP, n);
                            reply_count += 1;
                        }
                    }
                    MSG_AI_FLOW_REQ => {
                        let t0 = chaos::time::now_us();
                        if let Some(n) = b70_proto::handle_ai_flow(
                            frame.payload,
                            tel,
                            dst_buf,
                            || chaos::time::now_us().saturating_sub(t0) as u32,
                        ) {
                            pending_replies[reply_count] = (frame.src_mac, MSG_AI_FLOW_RESP, n);
                            reply_count += 1;
                        }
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
                            b"chaOS-sn-mc-battlemage-v0.3-m4",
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

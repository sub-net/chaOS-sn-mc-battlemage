#![no_std]
#![no_main]

//! `chaOS-sn-mc-battlemage` module compiled on top of `chaOS`.
//!
//! `chaOS` supplies UEFI boot, COM1 serial, ACPI MCFG, Ring-0 IDT fault handling,
//! PCIe ECAM, physical DMA, ESP file staging, `ivshmem-plain` IPC, and the clean-room
//! MIT `gpu-bmg` driver (`ipv6` is disabled at compile time for a zero-network attack surface).

use chaos::bmg::firmware::UcCssView;
use chaos::bmg::gpu::{self, ProbedGpu};
use chaos::bmg::guc;
use chaos::ipc::{GspState, GuestState, Message, MsgType, ShmLayout};
use chaos::pci::MmioRegion;
use chaos::pci::pci::PciDevice;
use chaos::{BootContext, Module, kprintln};

#[cfg(feature = "uefi")]
const FW_GUC_BIN: &str = "\\EFI\\INTEL\\bmg_guc_70.bin";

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

impl Module for BattlemageModule {
    const NAME: &'static str = "chaOS-sn-mc-battlemage";
    const VERSION: &'static str = "0.1.0-m2";
    #[cfg(feature = "uefi")]
    const STAGED_FILES: &'static [&'static str] = &[FW_GUC_BIN];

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
                    if g.gmd.is_xe2_hpg() {
                        uc_state = try_boot_guc(ctx, &bar0, g.pci.device_id, gpu_vram_bytes);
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

        let Some(shm) = ctx.ivshmem else {
            kprintln!("[ipc]  no ivshmem-plain device mapped; halting.");
            chaos::halt();
        };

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
        kprintln!("[ipc]  ShmLayout initialized (READY). Entering poll loop.");

        ipc_poll_loop(shm)
    }
}

fn try_boot_guc(
    ctx: &mut BootContext,
    bar0: &MmioRegion,
    device_id: u16,
    vram_bytes: u64,
) -> GspState {
    let Some(guc_raw) = load_guc_firmware(ctx) else {
        kprintln!("[guc]  skipping GuC DMA boot (provide bmg_guc_70.bin via ESP or -initrd)");
        return GspState::Skipped;
    };

    let fw = match UcCssView::parse(guc_raw) {
        Ok(v) => v,
        Err(err) => {
            kprintln!("[fw]   invalid bmg_guc_70.bin CSS header: {:?}", err);
            return GspState::Failed;
        }
    };

    let mut sink = ctx.log_writer();
    match guc::boot_guc(bar0, &mut ctx.dma, &fw, device_id, vram_bytes, &mut sink, 200_000) {
        Ok(_) => GspState::Ready,
        Err(err) => {
            kprintln!("[guc]  boot failed: {:?}", err);
            GspState::Failed
        }
    }
}

fn ipc_poll_loop(shm: &ShmLayout) -> ! {
    let mut idle_spins: u32 = 0;
    loop {
        if let Some(msg) = shm.h2g.try_pop() {
            idle_spins = 0;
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
                        b"chaOS-sn-mc-battlemage",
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
        } else if idle_spins < 4_096 {
            idle_spins += 1;
            core::hint::spin_loop();
        } else {
            // Sleep in Ring-0 HLT via LAPIC one-shot timer (10 ms) for sub-1% idle host CPU.
            let _ = chaos::idle_us(10_000);
        }
    }
}

chaos::entry!(BattlemageModule);

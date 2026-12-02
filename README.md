# chaOS-sn-mc-battlemage

Bare-metal Ring-0 inference and compute module built on [chaOS](https://github.com/sub-net/chaOS) for Intel Arc Battlemage (Xe2-HPG / BMG-G31) GPUs — specifically **Intel Arc Pro B70 32 GB** (`8086:e223`) — on Proxmox VE.

## How It Composes with chaOS

`chaOS` provides the modular Ring-0 Rust OS, and `chaOS-sn-mc-battlemage` enables only the Cargo features this appliance needs:

- Enabled: `serial`, `acpi`, `idt`, `pci`, `dma`, `esp-fs`, `ivshmem`, `gpu-bmg`.
- Disabled: `ipv6` (zero-network attack surface; host communication runs over lock-free `ivshmem-plain`).

Compiling `chaos-sn-mc-battlemage` binds `BattlemageModule` into `chaOS` via `chaos::entry!(BattlemageModule)` and produces one self-contained `BOOTX64.EFI` binary.

## Layout

- `crates/unikernel/` — `chaos-sn-mc-battlemage` `chaOS` module (`BOOTX64.EFI`): BAR0 (`GTTMMADR`) + BAR2 (`LMEMBAR`) probe, `GMD_ID` (`0x0D8C`) silicon decode, GT Forcewake + GuC WOPCM/DMA bring-up, and `ivshmem-plain` poll loop.
- `crates/inference/` — `no_std` Xe2-HPG inference/compute workload scaffold.
- `crates/host-proxy/` — Linux host tool (`status`, `ping`, `shutdown`) sharing `chaos-ipc` over `/dev/shm`.
- `kernels/` — placeholder for clean-room Xe2-HPG compute kernel sources.
- `infra/tofu/` — sanitized example OpenTofu Proxmox VE VM definition (`q35`, `ovmf`, `hostpci`, `serial0`, `host-phys-bits=true`, `ivshmem-plain`).
- `infra/ansible/` — sanitized example Proxmox host playbook for early `vfio-pci` binding (`8086:e223,8086:e2f7`), 32 GiB ReBAR (`resource2_resize=15`), and persistent `/dev/shm` sizing.
- `scripts/run-qemu.sh` — local QEMU + OVMF + `ivshmem-plain` smoke test.
- `scripts/make-esp-image.sh` — rootless raw FAT32 UEFI ESP image builder (`esp.img`) for Proxmox VE.

## Run Locally (QEMU + OVMF)

```bash
./scripts/run-qemu.sh
```

## Build a Proxmox ESP Image

```bash
# Without firmware blobs (PCIe + BMG GMD_ID probe + ivshmem ping-pong)
./scripts/make-esp-image.sh --out /tmp/chaos-battlemage-esp.img

# With local Intel GuC firmware staged into /EFI/INTEL/bmg_guc_70.bin
./scripts/make-esp-image.sh --out /tmp/chaos-battlemage-esp.img --fw-dir /lib/firmware/xe
```

## Licensing and Legal Boundaries

- Clean-room MIT source code only.
- Do not commit Intel firmware (`bmg_guc_*.bin`), compiled binary shaders, or model weights.
- Keep private Proxmox inventories, PCIe bus addresses, hostnames, and state files in a private repository.

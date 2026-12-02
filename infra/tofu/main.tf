terraform {
  required_version = ">= 1.8.0"

  required_providers {
    proxmox = {
      source  = "bpg/proxmox"
      version = "~> 0.78"
    }
  }
}

provider "proxmox" {
  endpoint  = var.proxmox_endpoint
  api_token = var.proxmox_api_token
  insecure  = var.proxmox_insecure
}

resource "proxmox_virtual_environment_vm" "chaos_battlemage" {
  name        = var.vm_name
  node_name   = var.proxmox_node
  vm_id       = var.vm_id
  description = "chaOS-sn-mc-battlemage bare-metal Intel Arc Pro B70 (BMG-G31) unikernel"

  machine = "q35"
  bios    = "ovmf"
  on_boot = false
  started = var.vm_started

  cpu {
    cores = var.vm_cores
    type  = "host"
    numa  = true
  }

  memory {
    dedicated = var.vm_memory_mib
    floating  = 0
  }

  efi_disk {
    datastore_id = var.storage_pool
    type         = "4m"
  }

  disk {
    datastore_id = var.storage_pool
    file_id      = var.esp_image_file_id
    interface    = "virtio0"
    size         = 1
    file_format  = "raw"
  }

  # COM1 serial console -> `qm terminal <vmid>`
  serial_device {}

  # Direct VFIO PCIe passthrough for Intel Arc Pro B70 (8086:e223, 32 GiB ReBAR BAR2).
  hostpci {
    device = "hostpci0"
    id     = var.gpu_pci_address
    pcie   = true
    rombar = true
    xvga   = false
  }

  # Pass host-phys-bits=true so the 32 GiB ReBAR LMEMBAR (BAR2) maps cleanly,
  # and attach ivshmem-plain for lock-free host<->unikernel IPC.
  args = join(" ", [
    "-cpu host,host-phys-bits=true",
    "-object memory-backend-file,id=ivshm0,share=on,mem-path=${var.ivshmem_path},size=${var.ivshmem_size_mib}M",
    "-device ivshmem-plain,memdev=ivshm0",
  ])
}

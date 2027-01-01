---
title: "chaOS-sn-mc-battlemage (BMG-G31 / G21)"
summary: "Bare-metal Ring-0 inference and compute module for Intel Arc Pro B70 (32 GB) and B60 (24 GB) Battlemage GPUs on chaOS."
nav_group: "GPU Inference"
nav_order: 30
tags: ["chaos", "battlemage", "bmg-g31", "bmg-g21", "intel-arc", "xmx", "llm"]
slug: "battlemage"
---

# chaOS-sn-mc-battlemage (BMG-G31 / BMG-G21)

Bare-metal Ring-0 inference and compute module on [chaOS](/chaos/overview) for **Intel Arc Pro B70 `32 GB`** (`BMG-G31`, `8086:e223`) and **Intel Arc Pro B60 `24 GB`** (`BMG-G21`, `8086:e211`, with or without ReBAR). Disables `ipv6` inside the guest; host traffic runs over lock-free `ivshmem-plain` and optional raw Layer-2 `0x88B5`.

Source repository: [git.exil.es/chaos/chaOS-sn-mc-battlemage](https://git.exil.es/chaos/chaOS-sn-mc-battlemage) (MITNC-1.1 clean-room source; no Intel GuC firmware, compiled shaders, or weights committed).

## Architecture

![chaOS-sn-mc-battlemage Bare-Metal Ring-0 Architecture](./architecture.svg)

- **Driver (`chaos-drv-bmg`):** `GMD_ID`, Forcewake, GuC `v70.72.1+` WOPCM/DMA boot, CTB channels, 4-cslice `CCS0` routing, and 5-level `2 MiB` PPGTT.
- **No-ReBAR B60 support (`256 MiB` BAR2):** Reads `GSMBASE` (`0x108100`) to stay below Flat CCS/stolen memory and routes transfers above `256 MiB` over `BCS0` (`XY_FAST_COPY_BLT`) using a double-buffered `8 MiB` staging ring.
- **Workloads in one repo:**
  - Core LLM microbenchmarks (`crates/unikernel/`, `7` ZEBin v1.73 zero-spill kernels).
  - **Meta Muse Glimmer 1.5 30B** (`crates/b70-glimmer-unikernel/`, `crates/b70-glimmer-proxy/`): supports both `CHGL4NV4` v1 (`NVFP4`) and `CHGL3RCO` v1 (`GSQ-RCO` mixed-precision GGML, 13 quant formats) with `85` zero-spill OpenCL kernels + `11` optional Xe2 ESIMD kernels.
  - **FLUX.2-klein-4B + AlphaVAE** (`crates/b70-icon-unikernel/`, `crates/b70-icon-proxy/`): `14` zero-spill OpenCL kernels.

## Measured B70 `32 GB` Core Silicon Gates (`v0.6.0`)

| Kernel (`2800 MHz`, `spill=0`) | Shape | Latency | Result |
| :--- | :--- | ---: | :--- |
| `xmx_gemm` (`256-GRF`) | `2048^3` FP16 | `203 us` | `84.56 TFLOPS` |
| `xmx_gemm` (`256-GRF`) | `4096^3` FP16 | `1,151 us` | `119.39 TFLOPS` (`131.6` active) |
| `rmsnorm_rope` (`128-GRF`) | `M=64, H=4096, D=128` | `112 us` | Fused RMSNorm + RoPE |
| `w8a16_gemv` (`128-GRF`) | `M=1 & M=8, 4096x4096` | `121 us` | `138.2 GB/s` e2e (`~1 TB/s` L2-hot) |
| `flash_attn_decode` (`128-GRF`) | `T=2048, Hq=32, Hkv=4, D=128` | `689 us` | `2 MiB` `PagedKvPool` |

## Measured `Muse Glimmer 1.5 30B` (`v0.35.0` RCO, B70 `32 GB`)

- Optional `bmg_kv_q8=1` unlocks **`4 x 256K = 1,048,576` (`1M`) total KV tokens** on B70 (`21.65 GiB` total) and `3 x 256K = 768K` on B60.
- `64K` GQA attention (`1L`): `1,171 us` (`B=1` BF16), **`991 us`** (`B=1` Q8 `dp4a`), **`3,557 us`** (`M=16` Q8 INT8 XMX).
- Serial `B=1` decode: **`35.18 tok/s`** (`--no-spec`); Verify-16 Tree greedy primes: **`375.38 tok/s`**; Rust code: **`195.86 tok/s`**; math: **`241.51 tok/s`**.
- Continuous batching Verify-16 Tree (`B=2` HTTP SSE): **`242 tok/s`** aggregate decode.

## Measured `FLUX.2-klein-4B` + `AlphaVAE` (`512x512`, B70 `32 GB`)

- `Qwen3-4B` text encode: `57-59 ms`; `AlphaVAE` encode: `911 ms`.
- 20-step `CFG=4.0` + 6-step `extract_4b` RGBA (`INT8 W8A8`): **`18.75-19.2 s`**.
- `ConceptAttention` RGB part mask: **`1.37 s`**.

## Local Smoke Tests

```bash
./scripts/run-qemu.sh
./scripts/run-qemu-pvh.sh
```

See [Battlemage Workloads](/chaos/battlemage-workloads) for ZEBin gates, no-ReBAR paging, `CHGL3RCO` quants, and proxy routes.

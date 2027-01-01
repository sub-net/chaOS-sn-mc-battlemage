---
title: "Battlemage Workloads and No-ReBAR Guide"
summary: "ZEBin v1.73 build gates, no-ReBAR Arc Pro B60 256 MiB BAR2 paging, Muse Glimmer 1.5 binary formats, and FLUX.2-klein-4B HTTP proxies."
nav_group: "GPU Inference"
nav_order: 35
tags: ["chaos", "battlemage", "b60", "b70", "rebar", "flux2", "glimmer"]
slug: "battlemage-workloads"
---

# Battlemage Workloads and No-ReBAR Guide

`chaOS-sn-mc-battlemage` hosts three workloads in one repository: core XMX microbenchmarks, **Meta Muse Glimmer 1.5 30B**, and **FLUX.2-klein-4B + AlphaVAE**. Both production unikernels support `32 GB` Arc Pro B70 (`BMG-G31`) and `24 GB` Arc Pro B60 (`BMG-G21`, with or without ReBAR).

## ZEBin v1.73 Hard Kernel Gate

Core `bmg_g31` kernels pass a strict build gate before entering an ESP or `-initrd` image:

- `0 B` register spills and `0` scratch buffers.
- At most `32 B` inline payload and `0` implicit arguments.
- No macro self-shadowing.
- Single self-contained `.text` section per kernel.

Build kernels for B70 (`bmg_g31`) or B60 (`bmg_g21`) with `tools/build_kernels.py`, `tools/build_flux2_kernels.py`, and `tools/build_glimmer_kernels.py`. Pass `--esimd` to `build_glimmer_kernels.py` when Intel oneAPI `icpx` is available.

## No-ReBAR Arc Pro B60 (`256 MiB` BAR2)

Cards without Resizable BAR expose only a `256 MiB` CPU-visible `BAR2` aperture. The driver handles that constraint automatically:

1. **VRAM ceiling:** `chaos-drv-bmg` reads `GSMBASE` (`0x108100`) to stop allocations below Flat CCS and stolen memory.
2. **Copy-engine staging:** `CcsRuntime` routes transfers above `256 MiB` through `BCS0` (`XY_FAST_COPY_BLT`, `16 KiB` row pitch) using a double-buffered `8 MiB` (`2 x 4 MiB`) staging ring.
3. **20-core B60 tuning:** Selects `128x128` vs `256x256` GEMM tiles (`select_gemm_256_tile`), applies `18 MiB` L2 panel swizzle (`select_l2_panel`), and uses split-K GQA FlashAttention-2 decode.
4. **Small-BAR simulation:** Pass `bmg_bar2_mib=256` on the PVH command line (all guests), or place `256` in `/EFI/INTEL/bar2_cap.txt` on the UEFI ESP (core microbenchmark guest only).

## Meta Muse Glimmer 1.5 30B (`glimmer-proto`)

`crates/glimmer-proto/src/lib.rs` defines two packed model headers consumed by `b70-glimmer-unikernel`:

- **`CHGL4NV4` v1 (`MODEL_MAGIC`):** Shared NVFP4 format packed by `tools/pack_glimmer_nvfp4.py`.
- **`CHGL3RCO` v1 (`MODEL_MAGIC_RCO`):** Mixed-precision GGML `Tile16x256` SOA format with `13` quant IDs (`Q8_0`, `Q4_K`, `IQ4_XS`, `IQ3_S`, `Q3_K`, `IQ3_XXS`, `Q2_K`, `IQ2_S`, `IQ2_XS`, `Q2_0`, `IQ2_XXS`, `IQ1_M`, `IQ1_S`).
- **Model constants:** `52` layers (`39` SWA + `13` global), `6,656` hidden size, `19,968` intermediate size, `202,048` vocab, `SWA_WINDOW = 2048`, `SWA_RING_SLOTS = 4096`, and `DF_BLOCK_SIZE = 16` (`5`-layer DFlash-2 assistant).
- **KV cache modes:** Lossless BF16 gives `128K` per slot. Optional `bmg_kv_q8=1` gives `256K` per slot (`4 x 256K = 1M` on B70, `3 x 256K = 768K` on B60).

`b70-glimmer-proxy` exposes OpenAI HTTP/SSE routes:

- `GET /health` and `GET /healthz`
- `GET /v1/models` and `GET /models`
- `POST /v1/chat/completions` and `POST /chat/completions` (supports `CHAOS_DEFAULT_REASONING_EFFORT` and ATEM `<atem:function_calls>` parsing)

## FLUX.2-klein-4B + AlphaVAE (`flux2-proto`)

`crates/flux2-proto/src/lib.rs` defines the `CHFLX2B7` v1 image bundle (`HEADER_BYTES = 16,384`, `MAX_TENSORS = 1024`, `ICON_BULK_MAX = 32 MiB`). The `24 GiB` layout places the `16 MiB` `DESC_RING` at VRAM offset `0x0200_0000` inside BAR2 and starts packed weights at `0x0400_0000`.

`b70-icon-proxy` serves three endpoints:

- `GET /healthz`
- `POST /v1/icon/generate` (optional `use_int8=false` for BF16 mode)
- `POST /v1/icon/mask` (`mode=edit` or `mode=concept` `ConceptAttention`)

Set `B70_ICON_GPU_LABEL` to override the reported GPU label in proxy responses.

## Related Pages

- [chaOS-sn-mc-battlemage (BMG-G31 / G21)](/chaos/battlemage)
- [PCIe, DMA, and GPU Driver Stack](/chaos/gpu-driver-stack)
- [chaOS-ansible-snippets](/infra/ansible-snippets)

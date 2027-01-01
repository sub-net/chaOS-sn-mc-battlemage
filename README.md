# chaOS-sn-mc-battlemage

Bare-metal Ring-0 inference and compute module on [chaOS](https://git.exil.es/chaos/chaOS) for Intel Arc Battlemage GPUs on Proxmox VE.
Supports **Intel Arc Pro B70 32 GB** (`BMG-G31`, `8086:e223`, `183.5 TFLOPS` FP16 XMX, `608 GB/s`) and **Intel Arc Pro B60 24 GB** (`BMG-G21`, `8086:e211`, with or without ReBAR).

## Live Measured Silicon Benchmarks (`v0.6.0`, `1x Intel Arc Pro B70 32 GB`)

All 7 `bmg_g31` kernels pass our hard ZEBin v1.73 build gate (`0 B` spills, `0` scratch buffers, `<= 32 B` inline payload, `0` implicit args, `0` macro self-shadowing, single self-contained `.text` section) and verify exact CPU parity on live B70 hardware:

| Gate / Kernel (`2800 MHz`, `spill=0`) | Shape | Best Latency | Measured Result | Parity |
|---|---|---:|---:|---|
| `xmx_gemm` (`256-GRF`, `256x256`, 32 SGs) | `2048^3` FP16 | `203 us` | **`84.56 TFLOPS`** | `max_err_milli=0` (32 samples) |
| `xmx_gemm` (`256-GRF`, `256x256`, 32 SGs) | `4096^3` FP16 | `1151 us` | **`119.39 TFLOPS`** (`131.6` active) | `max_err_milli=0` (32 samples) |
| `rmsnorm_rope` (`128-GRF`, SIMD16) | `M=64, H=4096, D=128` | `112 us` | Fused RMSNorm + half-split RoPE | `max_err_milli=2` |
| `w8a16_gemv` (`128-GRF`, XMX VNNI) | `M=1 & M=8, 4096x4096` | `121 us` (`M=1` & `M=8`) | `138.2 GB/s` e2e (`~1 TB/s` L2-hot) | `M=1 == M=8` `0/4096` diffs, `max_err_milli=0` |
| `flash_attn_decode` (`128-GRF`, 2 MiB `PagedKvPool`) | `T=2048, Hq=32, Hkv=4, D=128` | `689 us` | `2x2 MiB` PPGTT pages reclaimed | `max_err_milli=0` |
| `eco_step` + `ai_flow` (`0x88B5` coprocessor) | 48 tiles / 48 agents | `132 us` / `137 us` | Chained 2-walker `311 us`, 272-dispatch wrap | `EXACT` |

## Architecture

![chaOS-sn-mc-battlemage Bare-Metal Ring-0 Architecture](docs/architecture.svg)

*Source: [`docs/architecture.d2`](docs/architecture.d2), rendered to self-contained SVG via [d.sub-net.at](https://d.sub-net.at/llms.txt) (`D2 + ELK`).*

## How It Composes with chaOS

`chaOS` provides the modular Ring-0 Rust OS, and `chaOS-sn-mc-battlemage` enables only the Cargo features this appliance needs:

- Enabled: `serial`, `acpi`, `time`, `idt`, `pci`, `dma`, `esp-fs` (or `pvh`), `ivshmem`, `gpu-bmg`, `l2-fabric`.
- Disabled: `ipv6` (zero-L3 attack surface; host communication runs over lock-free `ivshmem-plain` and raw Layer-2 `0x88B5`).

## Layout

- `crates/unikernel/` — `chaos-sn-mc-battlemage` `chaOS` module (`BOOTX64.EFI` / PVH ELF): BAR0 + BAR2 probe, GuC v70.72.1 boot, 4-cslice CCS0 routing, 5-level 2 MiB PPGTT, boot parity/benchmark suite (`llm_bench.rs`), and L2 `0x88B5` + `ivshmem` service loop.
- `crates/inference/` — `#![no_std]` Ring-0 2 MiB Unified Paged KV Pool (`PagedKvPool`), INT8 VNNI weight packers, and inline-data ABI encoders.
- `crates/host-proxy/` — Linux host tool (`status`, `ping`, `shutdown`) sharing `chaos-ipc` over `/dev/shm`.
- `crates/flux2-proto/` — `#![no_std]` `CHFLX2B7` weight format, 22.5 GiB VRAM map (24 GiB B60 and 32 GiB B70), and `ivshmem` RPC types.
- `crates/b70-icon-unikernel/` — Ring-0 PVH unikernel for Qwen3-4B, FLUX.2-klein-base-4B, and AlphaVAE on B60 (`BMG-G21`) and B70 (`BMG-G31`), with or without ReBAR.
- `crates/b70-icon-proxy/` — Linux IPv6 HTTP/PNG host proxy (`GET /healthz`, `POST /v1/icon/generate`, `POST /v1/icon/mask`) over lock-free `ivshmem-plain`.
- `crates/glimmer-proto/` — `#![no_std]` `CHGL4NV4` v1 (`NVFP4`) and `CHGL3RCO` v1 (`GSQ-RCO` mixed-precision GGML) binary headers, 24 GiB B60 / 32 GiB B70 lossless BF16 (`128K`/slot) and optional `Q8_0` (`256K`/slot, `4 x 256K = 1M` on B70) KV layouts, dual-VA `PAT_IDX_VRAM_UC` weight alias (`GPU_VA_WEIGHTS_UC_BASE`), and `ivshmem` RPC types.
- `crates/b70-glimmer-unikernel/` — Ring-0 PVH unikernel auto-detecting and serving 52-layer `Meta Muse Glimmer 1.5 30B` in either `CHGL4NV4` v1 (`NVFP4`) or `CHGL3RCO` v1 (`GSQ-RCO` mixed-precision GGML, 13 quant formats) + NVFP4 DFlash-2 on B60 (with or without ReBAR) and B70.
- `crates/b70-glimmer-proxy/` — Linux IPv6 OpenAI HTTP/SSE host proxy (`GET /health`, `GET /v1/models` with `context_length`/`max_model_len`, `POST /v1/chat/completions` with full OpenAI tool calling: `tools`, `tool_choice`, `role: "tool"`, `tool_calls`, `reasoning_content`, `stream_options.include_usage`, `max_completion_tokens`, HTTP 400 `context_length_exceeded` guard, schema-aware Muse Glimmer ATEM `<atem:function_calls>` streaming/non-streaming parser, chunked prefill interleaving with decode bursts, automatic model re-upload after VM reboot, official Meta Muse Glimmer 1.5 prompting defaults `temperature=1.0`, `top_p=0.95`, `top_k=64`, `reasoning_effort="xhigh"` (`512`), `Current date: YYYY-MM-DD.`, and `OutputLoopGuard` cycle detector + `16,384`-token backstop) + CLI client with `GlimmerTokenizer` (`o200k` BPE).
- `kernels/` — 13 clean-room MITNC-1.1 Xe2-HPG (`bmg_g21` / `bmg_g31`) OpenCL C kernels (`xmx_gemm`, `rmsnorm_rope`, `w8a16_gemv`, `w8a16_gate_up`, `w4a16_gemv`, `flash_attn_decode`, `flash_attn_splitk_part`, `flash_attn_splitk_reduce`, `eco_step`, `ai_flow`, `voxel_los`, `combat_net`, `vecadd`).
- `kernels/glimmer/` — 85 zero-spill Xe2 (`bmg_g21` / `bmg_g31`) OpenCL C kernels (`33` NVFP4/shared + `46` GSQ-RCO GGML + Basalt Q2 LM head + `4` `Q8_0` Global KV + hardware `dp4a`/INT8 XMX GQA + `2` Verify-16 ZE+PASTree tree kernels) plus optional `icpx -vc-codegen` Xe2 ESIMD (`SimdWidth::Simd1`) drop-in overrides (`gl_esimd.cpp`, `--esimd`) for `Meta Muse Glimmer 1.5 30B` + DFlash-2 (`B=16`) speculative decoding:
  - **Verify-16 ZE + PASTree Tree Drafting (`gl_df_tree_build.cl` + `gl_tree_kv_compact.cl`, `arxiv:2612.25280` + `arxiv:2612.38485`, on by default; disable via `bmg_no_tree=1`):** builds a topological 16-node best-first draft tree from DFlash-2 CandidateSelector's bilinear pair scores (`DF_PAIR_SCORES`) using calibrated PASTree conditional probabilities (`T=0`) and target-coupled Zero-Entropy Gumbel-Max (`T>0`, exact per-depth seed `base_seed ^ ((base_pos + depth) * K)` + post-Gumbel posterior ranking), verifies all 16 nodes in the exact same `B=16` target pass via per-node RoPE depth (`gl_qk_norm_rope_kv`), 16-bit ancestor attention masks (`gl_gqa_m16_xmx` & `gl_gqa_m16_xmx_q8`), and per-depth verify seeds, and compacts non-spine accepted branches across all 39 SWA + 13 Global KV layers (BF16 or Q8_0) + 5 DFlash-2 tap slots in ONE GPU dispatch (`3.2 KB` ISA, `0` spill; skipped on spine hits). Also enabled in multi-user continuous batching (`decode_batch_rco` & `decode_batch`, `B=2..4`, per-user 64B slots in `DF_TREE_*` + concurrent `TREE_KV_COMPACT`: **`242 tok/s`** aggregate `B=2` decode on live B70).
  - **Xe2 ESIMD (`--esimd`, `11` kernels, `grf=128, simd=1, spill=0, ok <= 21.9 KB`):** explicit LSC `L1::streaming, L2::uncached` (`ld.st.uc`) 512B/256B cross-`nb` ping-pong weight bursts paired with `L1::cached, L2::cached` (`ld.ca.ca`) activations & `RCO_TABLES_FP16` LUT gathers across `gl_rco_lm_q2_screen_m16` (`941-952 us`, `446.6 GB/s`), `gl_rco_lm_q2_screen_b1` (`dpas<8,1>` + cached 512B `x_nb`, `855 -> 828-837 us`), `gl_ggml_m16_q1` (`Q4_K`), `q2` (`IQ4_XS`, 1 KB `half2` SLM LUT), `q6` (`Q2_K`, `165 -> 129 us`), `q7` (`IQ2_S`, `168 -> 139-141 us`), `q8` (`IQ2_XS`), `q9` (`Q2_0`, `170 -> 114 us`), `q10` (`IQ2_XXS`), `q11` (`IQ1_M`), and `q12` (`IQ1_S`).
  - **Zero-Barrier-In-Loop 2D-Block-IO 64K GQA & L1-I (`0 OVER`) OpenCL Wave (`v0.35.0`):** `gl_gqa_m16_xmx_q8` (`SLM 19.4 -> 10.6 KB`, `K_TILE=32` INT8 QK DPAS + 2x-MLP ping-pong V: **`gqa_64k_m16_q8` `5,753 -> 3,557 us` = `1.62x` faster!**), software-pipelined `gl_gqa_splitk_part_q8` (**`gqa_64k_b1_q8dp4a` `1,467 -> 991 us` = `1.48x` sub-ms at 64K!**) and `gl_gqa_splitk_part` (**`gqa_64k_b1_bf16` `1,685 -> 1,171 us` = `1.44x`!**), compact 4-way `s_red` `gl_gqa_m16_xmx` (`20.1 KB ok`), `gl_gqa_m128_xmx` (`38.9 OVER -> 32.7 KB`) & `_q8` (`44.8 OVER -> 30.4 KB`, native INT8 QK DPAS), `gl_df_tree_build` (`35.2 OVER -> 10.4 KB ok`), Transposed XMX FP16 DPAS `gl_df_hidden_proj` (`3.8 KB`) overlapped with `RCO_LM_RESCORE_IQ4XS` (`no_barrier`: **`df2_selector_tail` `148 -> 91-97 us`, `-39.7%`!**), 1-barrier register-RoPE `gl_qk_norm_rope_kv` / `gl_df_qk_rope_ring`, 2-barrier `gl_post_add_pre_norm` (`20 -> 15 us`), 5-layer concurrent `df_commit_taps` (`457 -> 432 us`, -8 barriers), per-qtype `rco_down_sk` (`sk=13` on `IQ2_S`/`Q2_0`/`Q2_K`, `sk=6` on SLM formats), and 1-batch serial `B=1` CCS chains (`MAX_CHAIN=720`, `4 KiB` Xe2 CS prefetch guard).
  - **Zero-Entropy coupled Gumbel-Max DFlash-2 drafting (`gl_df_select_walk.cl`, `arxiv:2612.25280`):** matches the target verifier's exact per-position seed `base_seed ^ ((base_pos + e) * 0x517CC1B727220A95ul)` + `top_k`/`min_p`/`top_p` nucleus masking with calibrated drafter scale (`DF_ZE_OUT_MULT = 2.0`), lifting `T=1.0` sampled creative generation by **`+22.5%`** (`30.61 -> 37.51 tok/s`, flipping high-entropy haiku faster than serial `32.2 tok/s`) and sampled math (`124.78 -> 128.59 tok/s`, `avg_acc 5.08 -> 5.29`) with bit-exact parity.
  - **Dual-VA `PAT_IDX_VRAM_UC` weight alias (`bmg_uc_weights=1`, default on):** routes large 1-use NVFP4 `w_data` (`n * k >= 64M`, e.g. DFlash-2 `w_gu_swiglu` `284 -> 263 us`, `w_down` `171 -> 152 us`) through `GPU_VA_WEIGHTS_UC_BASE` while keeping `w_scale` and small split-K matrices on WB.
  - **L1-I (`32 KiB`) shrink & prefetch tuning:** compact 2-half `GGML_M64` loops cut `gl_ggml_m64_q3` (`47.9 -> 22.3 KB`) and `gl_ggml_m64_q5` (`47.0 -> 21.8 KB`) inside Xe2's 32 KiB L1-I (`m64_down` `494 -> 469 us` / `72.5 TFLOPS`, `m64_fgate` `561 -> 542 us` / `62.7 TFLOPS`), `gl_nvfp4_prefill_gate_up_swiglu` (`62.3 -> 51.2 KB`), rotating `ib` + cross-`nb` prefetch on `gl_rco_lm_q2_screen_m16.cl`, and skipping wasted final-step `df_commit_taps` on `EOS/EOT/EOM`.
  - **Optional `Q8_0` Global-NoPE KV cache + hardware `dp4a` / INT8 XMX DPAS (`bmg_kv_q8=1`):** stores the 13 Global-NoPE layers in planar `Q8_0` (`528 B/row` vs `1,024 B/row` BF16 = `48.4%` less DRAM; SWA-2048 & DFlash-2 rings remain lossless BF16), unlocking **`4 x 256K = 1,048,576` (1M!) total KV tokens** on 32 GiB B70 (`22,168 / 32,768 MiB` VRAM!) and **`3 x 256K = 768K`** on 24 GiB B60, with native Xe2 `__builtin_IB_dp4a_ss` `B=1` attention (`gqa_64k_b1`: `1,694 -> 1,469 us` = **`-13.3%`**) and native INT8 XMX DPAS (`intel_sub_group_i8_i8_matrix_mad_k32`) `Q=16` verify attention (`gqa_64k_m16_q8`: **`5,364 us`** vs `5,577 us` BF16, zero `K` dequantization, `19.4 KB` ISA, `19.4 KB` SLM), with bit-exact math & primes parity vs lossless BF16.
  - **NVFP4 & Shared Attention (`CHGL4NV4` v1, 33 kernels):** on-GPU `Tile16x32` NVFP4 + `Tile16x16` BF16 weight repacker (`132 ms` at `ModelFinalize`), `256N/WG` staggered-prefetch matvec (`dec_down` `158 us` / `473.1 GB/s`), `256N sk=4` prefill `pf_down` (`566 us` / `56.3 TFLOPS`), `568.7 GB/s` `B=1` LM head, `539.1 GB/s` batched LM head, `1,006.8 GB/s` L2-hot `df_conv2_proj`, `64.3 TFLOPS` fused `256-GRF` prefill Gate+Up+SwiGLU, and `gl_gqa_m128_xmx` (`256-GRF`, `Q_TILE=128, K_TILE=32` pipelined native BF16 XMX causal GQA FlashAttention-2 + core-balanced Split-K: `8x` lower global KV DRAM traffic, `3.02x` faster SWA-2048, `3.31x` faster `4K` global, `3.73x` faster `85K` global attention).
  - **GSQ-RCO Mixed-Precision GGML (`CHGL3RCO` v1, 46 kernels):** native zero-padding Xe2 `Tile16x256` SOA decoders for all 13 GGML quant formats (`Q8_0`, `Q4_K`, `IQ4_XS`, `IQ3_S`, `Q3_K`, `IQ3_XXS`, `Q2_K`, `IQ2_S`, `IQ2_XS`, `Q2_0`, `IQ2_XXS`, `IQ1_M`, `IQ1_S`) using zero-conversion FP16-magic (`0x64006400u`) `half2` unpacking for `Q8_0`/`Q3_K`/`Q2_K`/`Q4_K`/`Q2_0` and `0x40008000u` multiply-mask sign-XOR for `IQ2_S` & `M=64`, plus a **2-stage Basalt Q2 LM-head screener + exact `IQ4_XS` top-32/64/128 rescore** (`386 MiB` Q2 proxy packed on GPU at `ModelFinalize` in `13 ms` with zero disk format change: `B=1` `1,308 -> 855 us` = `1.53x` faster at `531.3 GB/s`, `M=16` `1,475 -> 1,129 us` = `1.31x` faster at `40.6 TFLOPS`, 100% bit-exact greedy & sampled parity!), across `128-GRF` `B=1` matvec (`dec_down` `IQ3_S sk=13` `130 us` / `439.2 GB/s`, `IQ3_XXS` `120 us` / `423.9 GB/s`, `dec_gu+sw sk=4` `213 us` / `467.9 GB/s`, `dec_wo sk=8` `33 us`), `128-GRF` `M=16` XMX DPAS (`m16_qkvg sk=8` `73 us`, `m16_wo sk=8` `40 us`, `m16_gu+sw sk=2` `272 us` / `366.4 GB/s` with `IQ2_S` pipelining, `m16_down` `IQ3_S` `160 us` / `356.9 GB/s`, `IQ3_XXS` `152 us` / `334.7 GB/s`), and `256-GRF` `M=64` XMX DPAS prefill with `M`-inner L2 weight-sharing swizzle + `q_next` weight prefetch (`m64_fup IQ2_S` `72.6 TFLOPS`, `m64_down IQ2_S` `67.7 TFLOPS`, `m64_fgate Q3_K` `60.9 TFLOPS`), using SLM LUTs on `IQ3_XXS` (`2 KiB`) / `IQ3_S` (`4 KiB`) / `IQ4_XS` (`32 B`), zero SLM on all other formats, `block_read8` + `q8_1` weight pipelining on `IQ3_S`/`IQ3_XXS`, `IQ2_S` sub-tile prefetch, XMX prefill attention (`b >= 3`), DFlash-2 `w_qkv sk=8` (`46 us`), and concurrent `no_barrier` walkers for `Q/K/V/Gate` (`sk=8`) and `FFN Gate+Up+SwiGLU` (`sk=4` `B<=2` / `sk=2` `M<=16`).
  - **Shared runtime:** multi-slot lossless BF16 KV cache (`4 x 128K` = `512K` total on 32 GiB B70, `3 x 128K` = `384K` total on 24 GiB B60; strict `max_seq_len` bounds enforcement across guest + proxy; O(1) zero-DMA `CMD_SELECT_SLOT` with continuation-first / LRU prefix matching and per-slot `TOKEN_COUNTS`), **multi-user continuous batching** (`CMD_DECODE_SPEC_BATCH = 9` executing `2–4` concurrent OpenAI HTTP/SSE sessions in one GPU step with batched 5-layer DFlash-2 drafting, batched `fc`+`w_kv` tap commits, one shared `M <= 16` 52-layer target pass, one shared LM head, per-user Stage-2 sampling, chunked prefill interleaving with 4-step decode bursts, zero head-of-line blocking, and `1.4 ms` `/health` probes), exact Stage-2 GPU sampling (`gl_lm_head_m16_reduce mode=2`: global top-64 merge + `top_k` + `softmax(1/T)` + `min_p` + `top_p` + deterministic Gumbel-max + VRAM `TOKEN_COUNTS` `presence_penalty`/`frequency_penalty`, bit-exact between serial `--no-spec` and DFlash-2 `B=16`), alias-free `4096`-slot SWA-2048 & DFlash-2 rings with lossless KV prefix caching (`CMD_TRUNCATE`), 1-shot `128 KiB` CCS chain (`640` walkers) with periodic long-context global-layer flushes (`pos >= 8192`), CPU-speed-independent wall-clock CCS0 (`30 s`) & BCS0 (`15 s`) fence timeouts with in-flight drain guards, 3-dword `STATE_COMPUTE_MODE` GRF switching, and compute-only inter-walker `PIPE_CONTROL` barriers.
- `kernels/flux2/` — 14 zero-spill `bmg_g31` OpenCL C kernels for FLUX.2 + Qwen3 + AlphaVAE (`flux2_gemm_bf16`, `flux2_gemm_bf16_256`, `flux2_gemm_w8a8_256`, `flux2_quant_i8`, `flux2_flash_attn_bf16`, `flux2_rmsnorm_bf16`, `flux2_rope_1d_bf16`, `flux2_rope_4d_bf16`, `flux2_adaln_mod_bf16`, `flux2_swiglu_bf16`, `flux2_elem_ops`, `vae_conv2d_f32`, `vae_gn_silu_f32`, `vae_spatial_f32`).
- `tools/build_kernels.py` & `tools/build_flux2_kernels.py` — `ocloc` compiler wrappers with ZEBin v1.73 zero-spill, exact GRF, `has_dpas`, inline payload, single-`.text`, and `gcc -E` macro self-shadowing gates.
- `tools/pack_flux2_b70.py` — Offline safetensors packer that merges Qwen3-4B, FLUX.2-klein-base-4B, `extract_4b` LoRA, and AlphaVAE weights into `CHFLX2B7`.
- `infra/tofu/` & `infra/ansible/` — sanitized Proxmox VE VFIO + 32 GiB ReBAR + `ivshmem-plain` setup.

## Measured Meta Muse Glimmer 1.5 30B Timings (`v0.35.0`, `1x Intel Arc Pro B70 32 GB`)

Supports both **`CHGL4NV4` v1 (`NVFP4`)** and **`CHGL3RCO` v1 (`ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` `IQ3_XXS`, `99.7%` BF16 recovery, `13.49 GiB` weights)** with **multi-slot lossless BF16 KV (`4 x 128K` = `512K` on 32 GiB B70, `3 x 128K` = `384K` on 24 GiB B60)** or optional **`bmg_kv_q8=1` `4 x 256K = 1M` KV**, **multi-user Verify-16 tree continuous batching** (`2–4` concurrent OpenAI HTTP/SSE sessions with chunked prefill interleaving, batched 5L DFlash-2 drafting, per-user ZE+PASTree trees, batched tap commits, and `--no-spec` `M=4` serial batching), **`Q_TILE=128` BF16/INT8 XMX GQA prefill attention + Split-K**, **2-stage Basalt Q2 LM head + exact `IQ4_XS` rescore**, exact GPU `top_k`/`top_p`/`min_p`/penalty sampling (HTTP defaults: `temperature=1.0`, `top_p=0.95`, `top_k=64`, `reasoning_effort="xhigh"`), and **Verify-16 ZE + PASTree DFlash-2 (`B=16`) tree speculative decoding**, verified bit-exact (`42/42` `PARITY=EXACT`) across `rebar=true`, forced `bmg_bar2_mib=256` `rebar=false`, greedy (`temp=0.0`), sampled (`temp=1.0, top_p=0.95, top_k=64`), BF16 & Q8_0 KV, and concurrent HTTP SSE streams:

| Workload (`85` zero-spill CL [0 `OVER`] + `11` ESIMD kernels on `bmg_g31` & `bmg_g21`) | `v0.8.0` NVFP4 | `v0.34.0` RCO | **`v0.35.0` RCO (BF16 / `kv_q8=1`)** | Notes (`v0.35.0` vs `v0.34.0`, 3x-median live B70) |
|---|---:|---:|---:|---|
| Weights + Q2 LM proxy + KV (BF16 `4x128K` / `bmg_kv_q8=1` **`4x256K = 1M`**) | `18.32 GiB` (`1x128K`) | `21.45 / 21.65 GiB` | **`21.45` / `21.65 GiB` B70 (`19.6` B60)** | `bmg_kv_q8=1`: **`4x256K = 1M` KV on B70** (`3x256K = 768K` B60) |
| `64K` GQA attention (`1L`: `B=1` BF16 / `B=1` Q8 `dp4a` / `M=16` Q8 INT8 XMX) | — | `1,685 / 1,467 / 5,753 us` | **`1,171 / 991 / 3,557 us`** | **`1.44x` / `1.48x` (sub-ms!) / `1.62x` (`-2,196 us`) faster** |
| Serial `B=1` decode (`b1_primes`, 63 steps, `--no-spec`) | `13.28 tok/s` | `33.87 / 33.84 tok/s` | **`35.18` / `35.10 tok/s`** (`pk 35.4`) | **`+3.9%` (`-1.11 ms/tok`)**: 1-batch CCS + ESIMD `q2_b1` (`828-837 us`) |
| Verify-16 Tree greedy primes (`acc=14.40`, 5 steps) | `13.28 tok/s` | `351.02 / 367.08 tok/s` | **`375.38` / `373.49 tok/s`** (`pk 376.0`) | **`+6.9%` (`-2.70 ms/st`)**, **`28.3x`** over `v0.8.0`, **`PARITY=EXACT`** |
| Verify-16 Tree greedy prose (`acc=3.11`, 37 steps) | `13.28 tok/s` | `75.30 / 75.94 tok/s` | **`76.80` / `76.81 tok/s`** (`pk 77.5`) | **`+2.0%` (`-0.82 ms/st`)**, `df2_selector_tail` **`91-97 us`** (`-39.7%`) |
| Verify-16 Tree greedy Rust code (`acc=7.95`/Q8 `7.23`) | `13.28 tok/s` | `192.86 / 172.92 tok/s` | **`195.86` / `179.45 tok/s`** (`pk 200.7`) | **`+1.6%` / `+3.8%` (`-1.53 ms/st` Q8)**, **`PARITY=EXACT`** |
| Verify-16 Tree greedy math (`acc=9.86`, 14 steps) | `13.28 tok/s` | `245.43 / 235.44 tok/s` | **`241.51` (`pk 251.6`) / `240.59 tok/s`** | Q8 **`+2.2%`** (`pk 249.2`), **`PARITY=EXACT`** |
| Verify-16 Tree sampled haiku (`T=1.0, p=0.95, k=64`, `acc=2.00`) | — | `49.50 / 51.63 tok/s` | **`54.28` / `54.01 tok/s`** | **`+9.7%` (`-3.78 ms/st`)** BF16 / **`+4.6%`** Q8, **`PARITY=EXACT`** |
| Verify-16 Tree sampled math (`T=1.0, p=0.95, k=64`, `acc=8.00`) | — | `193.25 / 187.76 tok/s` | **`205.40` / `202.22 tok/s`** (`pk 207.2`) | **`+6.3%` (`-2.48 ms/st`)** BF16 / **`+7.7%`** Q8, **`PARITY=EXACT`** |
| Multi-turn prefix-cache reuse (`turn=2`, 239 cached tok) | `~2,000 ms` | `183.31 / 216.48 tok/s` | **`219.62` / `219.96 tok/s`** (`pf 66.2ms`) | **`+19.8%`** BF16 / **`+1.6%`** Q8, **`PARITY=EXACT`** |
| **Continuous batching Verify-16 Tree (`B=2` concurrent HTTP SSE)** | — | — | **`242 tok/s` aggregate decode** | `288` tok in `1563 ms` (`slot0 acc=7.11`, `slot1 acc=5.93`), exact outputs |
| Long-context GQA prefill attn (`B=128`, SWA / `4K` / `85K`, `1L`) | — | `0.13 / 0.25 / 5.77 ms` | **`0.13 / 0.25 / 5.77 ms` (`0 OVER`)** | `gl_gqa_m128_xmx(_q8)` shrunk `<32.7 KB` (`0 OVER`), native INT8 QK DPAS |

## Measured FLUX.2-klein-4B + AlphaVAE Timings (`1x Intel Arc Pro B70 32 GB`)

| Stage (`512x512`, `2800 MHz`, `spill=0`, `22,075 / 32,768 MiB` VRAM) | Measured Time | Notes |
|---|---:|---|
| INT8 W8A8 base + pre-merged `extract_4b` GPU quant (`160` matrices, `7,027 MiB`) | `737 ms` | One-time at `ModelFinalize` |
| Qwen3-4B text encode (`27` layers, `512` tok) | `57–59 ms` | `256x256` BF16 XMX GEMM + `Q_TILE=128` XMX FA-2 |
| AlphaVAE encode (`512x512` -> `1024` tok) | `911 ms` | F32 SLM-tiled conv + 256-GRF spatial attn |
| Single-stream `gemm_in` (`5120x3072x27648`, `B=2` batched, `INT8 W8A8`) | `4.29 ms` | **`202.8 TOPS`** e2e (incl. dynamic quant; `1.67x` vs BF16 `7.15 ms`) |
| Single-stream `gemm_out` (`5120x12288x3072`, split attn/MLP, `INT8 W8A8`) | `3.62 ms` | **`106.7 TOPS`** e2e (Panel-M swizzle; `2.63x` vs BF16 `9.52 ms`) |
| 20-step `CFG=4.0` base + 6-step `extract_4b` RGBA (`INT8 W8A8`, default) | **`18.75–19.2 s`** | **`5.03x` faster than v1 (`94.4 s`)** (`use_int8=false` BF16: `23.9–24.1 s`) |
| 16-step `CFG=4.0` RGB part mask (`mode=edit`, `INT8 W8A8`, default) | **`8.05–9.01 s`** | **`5.90x` faster than v1 (`47.5 s`)** (`use_int8=false` BF16: `10.0–10.8 s`) |
| `ConceptAttention` RGB part mask (`mode=concept`) | **`1.37 s`** | **`34.7x` faster than v1** (`321 ms` GPU probe + bilateral upsample) |

## Intel Arc Pro B60 Without ReBAR (`256 MiB` BAR2)

Both unikernels run on the 24 GiB Intel Arc Pro B60 (`BMG-G21`, `8086:e211`) without ReBAR.

- **VRAM bounds:** `chaos-drv-bmg` reads `GSMBASE` (`0x108100`) to cap usable VRAM below Flat CCS and stolen memory.
- **High-VRAM DMA:** `CcsRuntime` routes transfers above `256 MiB` over `BCS0` (`XY_FAST_COPY_BLT`, `16 KiB` row pitch) using a double-buffered `8 MiB` (`2 x 4 MiB`) pipelined staging ring.
- **20-core B60 tuning:** Core-aware `128x128` vs `256x256` GEMM tile selection (`select_gemm_256_tile`), `18 MiB` L2 panel swizzle (`select_l2_panel`), split-K GQA FlashAttention-2 decode (`flash_attn_splitk_part`/`reduce`), fused `w8a16_gate_up` SwiGLU GEMV, and 4-bit `w4a16_gemv` (`0.5625 B/weight`).
- **24 GiB FLUX.2 layout:** `DESC_RING` (`16 MiB`) sits at `0x0200_0000` inside BAR2, and all arenas fit under `22.5 GiB`.
- **Small-BAR test:** Pass `bmg_bar2_mib=256` on PVH cmdline, or stage `/EFI/INTEL/bar2_cap.txt` (`256`) on UEFI ESP.

## Build Kernels and Proxmox ESP Image

```bash
# Compile and verify all zero-spill kernels (default: bmg_g31; pass --device bmg_g21 for Arc Pro B60)
./tools/build_kernels.py --ssh <build-host> --out-dir /tmp/b70-fw
./tools/build_flux2_kernels.py --ssh <build-host> --out-dir /tmp/b70-flux2-fw
./tools/build_kernels.py --ssh <build-host> --device bmg_g21 --out-dir /tmp/b60-fw
./tools/build_flux2_kernels.py --ssh <build-host> --device bmg_g21 --out-dir /tmp/b60-flux2-fw
./tools/build_glimmer_kernels.py --ssh <build-host> --device bmg_g21 --out-dir /tmp/b60-glimmer-fw
./tools/build_glimmer_kernels.py --ssh <build-host> --device bmg_g31 --esimd --out-dir /tmp/b70-glimmer-fw   # add --esimd when Intel oneAPI icpx is installed
python3 ./tools/pack_glimmer_nvfp4.py --model-dir /path/to/muse-glimmer-1.5-30b-nvfp4 --out /tmp/muse-glimmer.chaosbin
python3 ./tools/pack_glimmer_rco.py --gguf /path/to/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf --assistant-dir /path/to/muse-glimmer-1.5-30b-nvfp4-assistant --out /tmp/muse-glimmer-rco-df2.chaosbin
cp /lib/firmware/xe/bmg_guc_70.bin /tmp/b70-fw/   # requires GuC v70.72.1+ for BMG-G21 / BMG-G31

# Package UEFI GPT ESP image with GuC firmware and all 9 kernels
./scripts/make-esp-image.sh --out /tmp/chaos-battlemage-esp.img --fw-dir /tmp/b70-fw
```

## Run Locally (QEMU)

```bash
./scripts/run-qemu.sh       # UEFI + OVMF ivshmem smoke test
./scripts/run-qemu-pvh.sh   # Direct PVH ELF (~50 ms boot) smoke test
```

## Licensing and Legal Boundaries

- Clean-room MITNC-1.1 source code only.
- Do not commit Intel firmware (`bmg_guc_*.bin`), compiled binary shaders, or model weights.
- Keep private Proxmox inventories, PCIe bus addresses, hostnames, and state files in a private repository.

> **Contributing:** Development happens on [git.exil.es](https://git.exil.es) (GitHub is a mirror). If you want to contribute to this project, email **florian.berthold@sub-net.at** to request a `git.exil.es` account.

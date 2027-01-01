# Precompiled Xe2-HPG (BMG-G31) Compute Kernels

Clean-room MITNC-1.1 OpenCL C compute kernel sources targeting Intel Xe2-HPG (`bmg_g31`, 32 Xe2-cores / 256 XMX engines). Compile and verify all 7 kernels with [`tools/build_kernels.py`](../tools/build_kernels.py).

## Zero-Spill Kernel Table (`bmg_g31`, `0 B` spills, `32 B` inline payload)

| Kernel | GRF | SIMD | Local WG | DPAS | Purpose |
|---|---:|---:|---|---|---|
| `vecadd.cl` | 128 | 32 | `[32, 1, 1]` | No | Gate M4C CCS0 compute bring-up |
| `eco_step.cl` | 128 | 32 | `[32, 1, 1]` | No | Spatial ecology step (1536 B SLM) |
| `ai_flow.cl` | 128 | 32 | `[32, 1, 1]` | No | Spatial AI flow field (1024 B SLM) |
| `xmx_gemm.cl` | 256 | 16 | `[16, 8, 4]` | Yes | `256x256` L2-swizzled FP16 XMX GEMM (`119.39 TFLOPS` at `4096^3`) |
| `rmsnorm_rope.cl` | 128 | 16 | `[16, 1, 1]` | No | Fused RMSNorm + half-split RoPE (`D=128`) |
| `w8a16_gemv.cl` | 128 | 16 | `[64, 1, 1]` | Yes | M-invariant (`M=1..8`) INT8 VNNI XMX decode (`0/4096` `M=1` vs `M=8` diffs) |
| `flash_attn_decode.cl` | 128 | 16 | `[16, 1, 1]` | No | GQA FlashAttention-2 online-softmax decode (`D=128`, `exp2` skip) |

Do not commit compiled binary blobs (`.bin`, `.spv`), Intel firmware (`bmg_guc_*.bin`), or model weights.

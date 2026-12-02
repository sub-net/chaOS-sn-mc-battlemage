# Precompiled Xe2-HPG (BMG-G31) Compute Kernels

This directory holds clean-room OpenCL C / SYCL / SPIR-V compute kernel sources targeting Intel Xe2-HPG (`bmg_g31`, XMX DPAS) for Milestones 3 and 4:

- Quantized GEMV / GEMM (`Q4_K`, `FP8`, `BF16`) using Xe2 XMX DPAS instructions.
- RMSNorm, RoPE, and FlashAttention decode kernels.

Do not commit compiled binary blobs (`.spv`, `.igc`), Intel firmware (`bmg_guc_*.bin`), or model weights.

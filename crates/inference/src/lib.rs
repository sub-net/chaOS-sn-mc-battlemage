#![no_std]

//! Bare-metal Xe2-HPG (Intel Arc Pro B70 / BMG-G31) compute and inference scaffold.
//!
//! Populated in Milestone 4 with `virtio-pmem` / NVDIMM zero-copy weight mapping,
//! GGTT/PPGTT VRAM bindings, and precompiled SPIR-V / Xe2 ISA compute kernels.

/// Target workload profile for Arc Pro B70 (32 GiB VRAM, XMX DPAS).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkloadProfile {
    /// Dense / MoE LLM decode (e.g. Qwen3.8-Flash-Next Q4/FP8 on 32 GiB VRAM).
    LlmInference,
    /// Off-tick macro field / spatial compute coprocessor.
    SpatialCompute,
}

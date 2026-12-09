//! Qwen3-4B text encoder (layers 0..26, extracting hidden_states[9, 18, 27] -> [512, 7680] BF16).

use chaos::bmg::ccs::CcsError;
use flux2_proto::{Flux2Header, TXT_SEQ_LEN, tid};

use crate::gpu_ops::{GpuExec, act, act_va};

/// Run Qwen3-4B layers 0..26 on input BF16 embeddings already staged at `act::Q_X` (`[512, 2560]`),
/// writing concatenated `[h9, h18, h27]` (`[512, 7680]` BF16) to `out_embeds_va`.
pub fn encode_text(
    gpu: &mut GpuExec<'_>,
    hdr: &Flux2Header,
    valid_len: u32,
    out_embeds_va: u64,
) -> Result<(), CcsError> {
    let s = TXT_SEQ_LEN as u32; // 512
    let h = 2560u32;
    let ffn = 9728u32;
    let q_x = act_va(act::Q_X);
    let q_norm = act_va(act::Q_NORM);
    let q_qkv = act_va(act::Q_QKV);
    let q_attn = act_va(act::Q_ATTN);
    let q_proj = act_va(act::Q_PROJ);
    let q_gu = act_va(act::Q_MLP_GU);
    let q_act = act_va(act::Q_MLP_ACT);

    for l in 0..27usize {
        // 1. Input RMSNorm
        gpu.rmsnorm(q_x, hdr.va(tid::qwen_in_norm(l)), q_norm, s, 1, h, h, h, 0, 0, false, 1e-6)?;
        // 2. Fused QKV projection [512, 2560] @ [2560, 6144] -> [512, 6144]
        gpu.gemm(q_norm, hdr.va(tid::qwen_qkv(l)), q_qkv, s, 6144, h, 0, h, 6144, 6144, 0, 0)?;
        // 3. Per-head QK RMSNorm (in-place on fused QKV)
        gpu.rmsnorm(q_qkv, hdr.va(tid::qwen_q_norm(l)), q_qkv, s, 32, 128, 6144, 6144, 0, 0, false, 1e-6)?;
        gpu.rmsnorm(q_qkv, hdr.va(tid::qwen_k_norm(l)), q_qkv, s, 8, 128, 6144, 6144, 4096, 4096, false, 1e-6)?;
        // 4. 1D half-split RoPE (theta = 1_000_000)
        gpu.rope_1d(q_qkv, s, 6144, 32, 8, 0, 4096, 1_000_000.0)?;
        // 5. Causal + right-padding masked GQA FlashAttention (32 Q, 8 KV)
        gpu.flash_attn(
            q_qkv, q_qkv, q_qkv, q_attn,
            s, valid_len, 32, 8,
            6144, 6144, 6144, 4096,
            0, 4096, 5120, 0,
            true,
        )?;
        // 6. O projection + residual
        gpu.gemm(q_attn, hdr.va(tid::qwen_o_proj(l)), q_proj, s, h, 4096, 0, 4096, h, h, 0, 0)?;
        gpu.resid_add(q_x, q_proj, s * h)?;
        // 7. Post-attention RMSNorm
        gpu.rmsnorm(q_x, hdr.va(tid::qwen_post_norm(l)), q_norm, s, 1, h, h, h, 0, 0, false, 1e-6)?;
        // 8. Fused Gate+Up [512, 2560] @ [2560, 19456] -> SwiGLU -> Down -> residual
        gpu.gemm(q_norm, hdr.va(tid::qwen_gate_up(l)), q_gu, s, 2 * ffn, h, 0, h, 2 * ffn, 2 * ffn, 0, 0)?;
        gpu.swiglu(q_gu, q_act, s, ffn, 2 * ffn, 0, ffn, 0)?;
        gpu.gemm(q_act, hdr.va(tid::qwen_down(l)), q_proj, s, h, ffn, 0, ffn, h, h, 0, 0)?;
        gpu.resid_add(q_x, q_proj, s * h)?;

        // Extract hidden_states[9], [18], [27] = outputs of layers 8, 17, 26 into [512, 7680]
        if l == 8 || l == 17 || l == 26 {
            let dst_off = match l {
                8 => 0u32,
                17 => 2560u32,
                _ => 5120u32,
            };
            gpu.copy_strided_bf16(out_embeds_va, q_x, s, h, h, 0, 7680, dst_off)?;
        }
        gpu.flush()?;
    }

    Ok(())
}

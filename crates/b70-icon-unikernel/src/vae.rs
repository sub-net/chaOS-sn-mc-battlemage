//! `AutoencoderKLFlux2` 4-channel RGBA AlphaVAE Encoder & Decoder (F32 NCHW).

use chaos::bmg::ccs::CcsError;
use flux2_proto::{Flux2Header, tid};

use crate::gpu_ops::{GpuExec, act, act_va};

/// Run one `ResnetBlock2D` (`norm1->silu->conv1 -> norm2->silu->conv2 + skip(x)`).
/// Reads `in_va`, uses `tmp_va` as scratch, writes final result to `out_va` (`out_va` may NOT equal `in_va` or `tmp_va`).
#[allow(clippy::too_many_arguments)]
fn vae_resnet(
    gpu: &mut GpuExec<'_>,
    hdr: &Flux2Header,
    base_slot: usize,
    in_va: u64,
    tmp_va: u64,
    out_va: u64,
    c_in: u32,
    c_out: u32,
    h: u32,
    w: u32,
) -> Result<(), CcsError> {
    let n1_w = hdr.va(base_slot + 0);
    let n1_b = hdr.va(base_slot + 1);
    let c1_w = hdr.va(base_slot + 2);
    let c1_b = hdr.va(base_slot + 3);
    let n2_w = hdr.va(base_slot + 4);
    let n2_b = hdr.va(base_slot + 5);
    let c2_w = hdr.va(base_slot + 6);
    let c2_b = hdr.va(base_slot + 7);
    let sc_w = hdr.va(base_slot + 8);
    let sc_b = hdr.va(base_slot + 9);

    // norm1 + silu: in -> tmp
    gpu.vae_gn_silu(in_va, n1_w, n1_b, tmp_va, c_in, h, w, true)?;
    // conv1 (3x3 pad=1): tmp -> out
    gpu.vae_conv2d(tmp_va, c1_w, c1_b, 0, out_va, c_in, c_out, h, w, h, w, 3, 1)?;
    // norm2 + silu: out -> tmp
    gpu.vae_gn_silu(out_va, n2_w, n2_b, tmp_va, c_out, h, w, true)?;

    // Shortcut: if C_in != C_out, compute 1x1 shortcut into out_va first, then conv2 adds it!
    let skip_va = if sc_w != 0 {
        gpu.vae_conv2d(in_va, sc_w, sc_b, 0, out_va, c_in, c_out, h, w, h, w, 1, 1)?;
        out_va
    } else {
        in_va
    };
    // conv2 (3x3 pad=1) + skip -> out
    gpu.vae_conv2d(tmp_va, c2_w, c2_b, skip_va, out_va, c_out, c_out, h, w, h, w, 3, 1)?;
    gpu.flush()?;
    Ok(())
}

/// Run `UNetMidBlock2D` (`resnets.0 -> attentions.0 (1 head, 512 dim) -> resnets.1`).
/// Input at `in_va` (`[512, h, w]`), output left at `in_va`.
fn vae_mid_block(
    gpu: &mut GpuExec<'_>,
    hdr: &Flux2Header,
    mid_base: usize,
    in_va: u64,
    tmp_va: u64,
    out_va: u64,
    h: u32,
    w: u32,
) -> Result<(), CcsError> {
    // resnets.0: in -> out
    vae_resnet(gpu, hdr, mid_base + 0, in_va, tmp_va, out_va, 512, 512, h, w)?;

    // attentions.0 on out -> result in out (residual)
    let gn_w = hdr.va(mid_base + 20);
    let gn_b = hdr.va(mid_base + 21);
    let q_w = hdr.va(mid_base + 22);
    let q_b = hdr.va(mid_base + 23);
    let k_w = hdr.va(mid_base + 24);
    let k_b = hdr.va(mid_base + 25);
    let v_w = hdr.va(mid_base + 26);
    let v_b = hdr.va(mid_base + 27);
    let o_w = hdr.va(mid_base + 28);
    let o_b = hdr.va(mid_base + 29);

    let vq = act_va(act::V_Q);
    let vk = act_va(act::V_K);
    let vv = act_va(act::V_V);
    let vo = act_va(act::V_O);

    gpu.vae_gn_silu(out_va, gn_w, gn_b, tmp_va, 512, h, w, false)?;
    gpu.vae_conv2d(tmp_va, q_w, q_b, 0, vq, 512, 512, h, w, h, w, 1, 1)?;
    gpu.vae_conv2d(tmp_va, k_w, k_b, 0, vk, 512, 512, h, w, h, w, 1, 1)?;
    gpu.vae_conv2d(tmp_va, v_w, v_b, 0, vv, 512, 512, h, w, h, w, 1, 1)?;
    gpu.vae_mid_attn(vq, vk, vv, vo, h * w)?;
    // to_out + residual(out_va) -> out_va (write via tmp_va then swap? No: out_va != vo, safe to read skip=out_va into tmp_va?
    // Wait: writing out_va while reading skip=out_va is safe per-pixel since each pixel reads its own skip[o_idx]!)
    gpu.vae_conv2d(vo, o_w, o_b, out_va, tmp_va, 512, 512, h, w, h, w, 1, 1)?;
    gpu.flush()?;

    // resnets.1: tmp -> in_va (using out_va as scratch)
    vae_resnet(gpu, hdr, mid_base + 10, tmp_va, out_va, in_va, 512, 512, h, w)?;
    Ok(())
}

/// Encode `[4, H, W]` F32 RGBA (already staged at `act::V_A`, normalized `[-1, 1]`) ->
/// patchified BN-normalized `[Hp*Wp, 128]` BF16 at `out_latents_va`.
pub fn vae_encode_rgba(
    gpu: &mut GpuExec<'_>,
    hdr: &Flux2Header,
    h_px: u32,
    w_px: u32,
    out_latents_va: u64,
) -> Result<(), CcsError> {
    let va = act_va(act::V_A);
    let vb = act_va(act::V_B);
    let vc = act_va(act::V_C);

    // conv_in (4 -> 128): V_A -> V_B
    gpu.vae_conv2d(va, hdr.va(tid::VAE_ENC_CONV_IN_W), hdr.va(tid::VAE_ENC_CONV_IN_B), 0, vb, 4, 128, h_px, w_px, h_px, w_px, 3, 1)?;
    gpu.flush()?;

    // Down blocks: channels [128, 256, 512, 512]
    let specs: [(u32, u32, bool); 4] = [
        (128, 128, true),
        (128, 256, true),
        (256, 512, true),
        (512, 512, false),
    ];
    let mut cur = vb;
    let mut alt = va;
    let mut ch = h_px;
    let mut cw = w_px;

    for (b, &(c_in, c_out, has_ds)) in specs.iter().enumerate() {
        vae_resnet(gpu, hdr, tid::vae_enc_down_resnet(b, 0), cur, vc, alt, c_in, c_out, ch, cw)?;
        core::mem::swap(&mut cur, &mut alt);
        vae_resnet(gpu, hdr, tid::vae_enc_down_resnet(b, 1), cur, vc, alt, c_out, c_out, ch, cw)?;
        core::mem::swap(&mut cur, &mut alt);
        if has_ds {
            let nh = ch / 2;
            let nw = cw / 2;
            gpu.vae_conv2d(
                cur,
                hdr.va(tid::vae_enc_down_ds_w(b)),
                hdr.va(tid::vae_enc_down_ds_b(b)),
                0,
                alt,
                c_out,
                c_out,
                ch,
                cw,
                nh,
                nw,
                3,
                2,
            )?;
            gpu.flush()?;
            core::mem::swap(&mut cur, &mut alt);
            ch = nh;
            cw = nw;
        }
    }

    // Mid block: result stays in `cur` ([512, H/8, W/8])
    vae_mid_block(gpu, hdr, tid::VAE_ENC_MID_BASE, cur, vc, alt, ch, cw)?;

    // conv_norm_out + silu -> conv_out (512 -> 64) -> quant_conv (64 -> 64)
    gpu.vae_gn_silu(cur, hdr.va(tid::VAE_ENC_NORM_OUT_W), hdr.va(tid::VAE_ENC_NORM_OUT_B), vc, 512, ch, cw, true)?;
    gpu.vae_conv2d(vc, hdr.va(tid::VAE_ENC_CONV_OUT_W), hdr.va(tid::VAE_ENC_CONV_OUT_B), 0, alt, 512, 64, ch, cw, ch, cw, 3, 1)?;
    gpu.vae_conv2d(alt, hdr.va(tid::VAE_QUANT_CONV_W), hdr.va(tid::VAE_QUANT_CONV_B), 0, cur, 64, 64, ch, cw, ch, cw, 1, 1)?;
    // Deterministic mode() = first 32 channels of `cur` -> patchify + BN -> [Hp*Wp, 128] BF16
    gpu.vae_patch_bn_encode(
        cur,
        out_latents_va,
        hdr.va(tid::VAE_BN_MEAN),
        hdr.va(tid::VAE_BN_VAR),
        ch / 2,
        cw / 2,
    )?;
    gpu.flush()?;
    Ok(())
}

/// Decode packed F32 latents `[Hp*Wp, 128]` at `in_latents_f32_va` -> `[4, H, W]` F32 RGBA
/// normalized `[-1, 1]`, returning the VRAM offset (relative to `VRAM_ACT_BASE`) holding the output.
pub fn vae_decode_rgba(
    gpu: &mut GpuExec<'_>,
    hdr: &Flux2Header,
    in_latents_f32_va: u64,
    h_px: u32,
    w_px: u32,
) -> Result<u64, CcsError> {
    let va = act_va(act::V_A);
    let vb = act_va(act::V_B);
    let vc = act_va(act::V_C);

    let hp = h_px / 16;
    let wp = w_px / 16;
    let mut ch = hp * 2; // H / 8
    let mut cw = wp * 2; // W / 8

    // 1. Inv-BN + unpatchify -> V_A ([32, H/8, W/8])
    gpu.vae_unpatch_bn_decode(
        in_latents_f32_va,
        va,
        hdr.va(tid::VAE_BN_MEAN),
        hdr.va(tid::VAE_BN_VAR),
        hp,
        wp,
    )?;
    // 2. post_quant_conv (32 -> 32): V_A -> V_B
    gpu.vae_conv2d(va, hdr.va(tid::VAE_POST_QUANT_W), hdr.va(tid::VAE_POST_QUANT_B), 0, vb, 32, 32, ch, cw, ch, cw, 1, 1)?;
    // 3. decoder.conv_in (32 -> 512): V_B -> V_A
    gpu.vae_conv2d(vb, hdr.va(tid::VAE_DEC_CONV_IN_W), hdr.va(tid::VAE_DEC_CONV_IN_B), 0, va, 32, 512, ch, cw, ch, cw, 3, 1)?;
    gpu.flush()?;

    // 4. decoder.mid_block: result stays in V_A
    vae_mid_block(gpu, hdr, tid::VAE_DEC_MID_BASE, va, vc, vb, ch, cw)?;

    // 5. 4 Up blocks (3 ResNets each + 2x nearest upsample + 3x3 conv on blocks 0, 1, 2)
    let specs: [(u32, u32, bool); 4] = [
        (512, 512, true),
        (512, 512, true),
        (512, 256, true),
        (256, 128, false),
    ];
    let mut cur = va;
    let mut alt = vb;

    for (b, &(c_in, c_out, has_us)) in specs.iter().enumerate() {
        vae_resnet(gpu, hdr, tid::vae_dec_up_resnet(b, 0), cur, vc, alt, c_in, c_out, ch, cw)?;
        core::mem::swap(&mut cur, &mut alt);
        vae_resnet(gpu, hdr, tid::vae_dec_up_resnet(b, 1), cur, vc, alt, c_out, c_out, ch, cw)?;
        core::mem::swap(&mut cur, &mut alt);
        vae_resnet(gpu, hdr, tid::vae_dec_up_resnet(b, 2), cur, vc, alt, c_out, c_out, ch, cw)?;
        core::mem::swap(&mut cur, &mut alt);
        if has_us {
            let nh = ch * 2;
            let nw = cw * 2;
            gpu.vae_upsample2x(cur, vc, c_out, ch, cw)?;
            gpu.vae_conv2d(
                vc,
                hdr.va(tid::vae_dec_up_us_w(b)),
                hdr.va(tid::vae_dec_up_us_b(b)),
                0,
                alt,
                c_out,
                c_out,
                nh,
                nw,
                nh,
                nw,
                3,
                1,
            )?;
            gpu.flush()?;
            core::mem::swap(&mut cur, &mut alt);
            ch = nh;
            cw = nw;
        }
    }

    // 6. decoder.conv_norm_out (GN32, 128) + SiLU -> decoder.conv_out (128 -> 4 RGBA)
    gpu.vae_gn_silu(cur, hdr.va(tid::VAE_DEC_NORM_OUT_W), hdr.va(tid::VAE_DEC_NORM_OUT_B), vc, 128, ch, cw, true)?;
    gpu.vae_conv2d(vc, hdr.va(tid::VAE_DEC_CONV_OUT_W), hdr.va(tid::VAE_DEC_CONV_OUT_B), 0, alt, 128, 4, ch, cw, ch, cw, 3, 1)?;
    gpu.flush()?;

    // Return activation-relative offset of `alt` (either act::V_A or act::V_B)
    Ok(if alt == va { act::V_A } else { act::V_B })
}

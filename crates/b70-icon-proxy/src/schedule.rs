//! Exact `FlowMatchEulerDiscreteScheduler`, 4D axial RoPE `(cos, sin)` tables, sinusoidal
//! timestep embeddings, and deterministic Box-Muller Gaussian noise for FLUX.2-klein-base-4B.

use flux2_proto::TXT_SEQ_LEN;

#[inline]
pub fn f32_to_bf16_bits(f: f32) -> u16 {
    let mut u = f.to_bits();
    let lsb = (u >> 16) & 1;
    u = u.wrapping_add(0x7FFF + lsb);
    (u >> 16) as u16
}

#[inline]
pub fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Exact `compute_empirical_mu(image_seq_len, num_steps)` from `diffusers` `pipeline_flux2_klein.py`.
pub fn compute_empirical_mu(image_seq_len: usize, num_steps: usize) -> f64 {
    const A1: f64 = 8.738_095_24e-5;
    const B1: f64 = 1.898_333_33;
    const A2: f64 = 0.000_169_27;
    const B2: f64 = 0.456_666_66;

    let seq = image_seq_len as f64;
    if image_seq_len > 4300 {
        return A2 * seq + B2;
    }
    let m_200 = A2 * seq + B2;
    let m_10 = A1 * seq + B1;
    let a = (m_200 - m_10) / 190.0;
    let b = m_200 - 200.0 * a;
    a * (num_steps as f64) + b
}

/// Compute `FlowMatchEulerDiscreteScheduler` exponential-shifted `sigmas` (length `steps + 1`, terminal 0.0).
pub fn build_sigmas(image_seq_len: usize, steps: usize) -> Vec<f32> {
    let mu = compute_empirical_mu(image_seq_len, steps);
    let exp_mu = mu.exp();
    let mut sigmas = Vec::with_capacity(steps + 1);
    if steps == 1 {
        sigmas.push(1.0f32);
    } else {
        for i in 0..steps {
            let s_raw = 1.0 - (i as f64) * (1.0 - 1.0 / (steps as f64)) / ((steps - 1) as f64);
            let shifted = exp_mu / (exp_mu + (1.0 / s_raw - 1.0));
            sigmas.push(shifted as f32);
        }
    }
    sigmas.push(0.0f32);
    sigmas
}

/// Precompute sinusoidal timestep embeddings `[steps, 256]` BF16 (`flip_sin_to_cos=True`: cos first, sin second).
/// Matches `timestep = bf16(sigma) * 1000.0` in `Flux2Transformer2DModel.forward`.
pub fn build_timestep_projs_bf16(sigmas: &[f32]) -> Vec<u8> {
    let steps = sigmas.len().saturating_sub(1);
    let mut out = Vec::with_capacity(steps * 256 * 2);
    let ln10000 = 10_000.0f64.ln();
    for &sigma in &sigmas[..steps] {
        // Match `timestep.to(bf16) * 1000`
        let ts = (bf16_bits_to_f32(f32_to_bf16_bits(sigma)) as f64) * 1000.0;
        let mut c_vals = [0u16; 128];
        let mut s_vals = [0u16; 128];
        for k in 0..128 {
            let freq = (-ln10000 * (k as f64) / 128.0).exp();
            let arg = ts * freq;
            c_vals[k] = f32_to_bf16_bits(arg.cos() as f32);
            s_vals[k] = f32_to_bf16_bits(arg.sin() as f32);
        }
        for &v in &c_vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &s_vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// Precompute FLUX.2 4D axial RoPE `(cos, sin)` F32 tables (`[S_tot, 128]` each) for:
///   - text: `[(0, 0, 0, l) for l in 0..512]`
///   - noise latents: `[(0, hp, wp, 0)]`
///   - ref image `i` (`0..num_refs`): `[(10 + 10*i, hp, wp, 0)]`
/// Adjacent-pair interleaved (`cos[s, 2j] == cos[s, 2j+1]`), `axes_dims=[32,32,32,32]`, `theta=2000`.
pub fn build_rope_4d(
    noise_hp: u32,
    noise_wp: u32,
    ref_shapes: &[(u32, u32)],
) -> (Vec<f32>, Vec<f32>) {
    let mut ids: Vec<[f64; 4]> = Vec::new();
    for l in 0..TXT_SEQ_LEN {
        ids.push([0.0, 0.0, 0.0, l as f64]);
    }
    for hp in 0..noise_hp {
        for wp in 0..noise_wp {
            ids.push([0.0, hp as f64, wp as f64, 0.0]);
        }
    }
    for (ri, &(rhp, rwp)) in ref_shapes.iter().enumerate() {
        let t = (10 + 10 * ri) as f64;
        for hp in 0..rhp {
            for wp in 0..rwp {
                ids.push([t, hp as f64, wp as f64, 0.0]);
            }
        }
    }

    let mut inv_freq = [0.0f64; 16];
    for j in 0..16 {
        inv_freq[j] = 1.0 / 2000.0f64.powf((2 * j) as f64 / 32.0);
    }

    let s_tot = ids.len();
    let mut cos_tbl = vec![0.0f32; s_tot * 128];
    let mut sin_tbl = vec![0.0f32; s_tot * 128];

    for (s, coord) in ids.iter().enumerate() {
        let base = s * 128;
        for axis in 0..4 {
            let pos = coord[axis];
            let abase = base + axis * 32;
            for j in 0..16 {
                let ang = pos * inv_freq[j];
                let c = ang.cos() as f32;
                let sn = ang.sin() as f32;
                cos_tbl[abase + 2 * j] = c;
                cos_tbl[abase + 2 * j + 1] = c;
                sin_tbl[abase + 2 * j] = sn;
                sin_tbl[abase + 2 * j + 1] = sn;
            }
        }
    }

    (cos_tbl, sin_tbl)
}

/// Deterministic SplitMix64 + Box-Muller standard normal N(0, 1) noise generator.
pub fn sample_gaussian_noise(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut next_u01 = || -> f64 {
        // Uniform in (0, 1]
        let u = (next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        if u < 1e-12 { 1e-12 } else { u }
    };

    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let u1 = next_u01();
        let u2 = next_u01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        out.push((r * theta.cos()) as f32);
        if out.len() < count {
            out.push((r * theta.sin()) as f32);
        }
    }
    out
}

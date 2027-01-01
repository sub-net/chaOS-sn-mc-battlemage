/* Clean-room MITNC-1.1 Intel Xe2-HPG (BMG-G31) Spatial Ecology Step compute kernel (v2: up to 1,024 tiles).
 *
 * Exact Q16.16 Filippov-refuge Lotka-Volterra + 4-neighbor spatial dispersal kernel
 * matching `eco_step_cpu_ref` in `crates/unikernel/src/b70_proto.rs` bit-for-bit.
 *
 * Input layout (`in_tiles`, 7 u32s = 28 bytes per tile, matches `EcoTileWork`):
 *   [0] = (tx: i16) | ((tz: i16) << 16)
 *   [1] = forage (Q16.16 u32)
 *   [2] = prey   (Q16.16 u32)
 *   [3] = pred   (Q16.16 u32)
 *   [4] = h_forage
 *   [5] = h_prey
 *   [6] = h_pred
 *
 * Output layout (`out_tiles`, 4 u32s = 16 bytes per tile, matches `ECO_TILE_OUT_BYTES`):
 *   [0] = (tx: i16) | ((tz: i16) << 16)
 *   [1] = next_forage (Q16.16 u32)
 *   [2] = next_prey   (Q16.16 u32)
 *   [3] = next_pred   (Q16.16 u32)
 *
 * Compile for Intel Arc Pro B70 (`bmg`) with Intel `ocloc` (never commit `.bin`/`.spv`):
 *   ocloc compile -file kernels/eco_step.cl -device bmg \
 *     -options "-cl-std=CL2.0 -cl-intel-greater-than-4GB-buffer-required" \
 *     -output /tmp/eco_step -output_no_suffix
 * Stage onto UEFI ESP at `\EFI\INTEL\eco_step.bin`.
 */

#define MAX_TILES     1024u
#define Q16_ONE       65536L
#define REFUGE_Q16    16384L
#define ETA_Q16_U32   58982u
#define DISP_RATE_I32 5243

static inline long qmul(long a, long b) {
    return (a * b) >> 16;
}

static inline uint clamp_q16_i32(int v) {
    if (v <= 0) return 0u;
    if (v >= 65536) return 65536u;
    return (uint)v;
}

static inline int clamp_i64_to_i32(long v, long lo, long hi) {
    if (v < lo) return (int)lo;
    if (v > hi) return (int)hi;
    return (int)v;
}

static inline int div_neighbors(int sum, int neighbors) {
    switch (neighbors) {
        case 1:  return sum;
        case 2:  return sum / 2;
        case 3:  return sum / 3;
        case 4:  return sum / 4;
        default: return sum / neighbors;
    }
}

__attribute__((intel_reqd_sub_group_size(32)))
__attribute__((reqd_work_group_size(32, 1, 1)))
__kernel void eco_step(
    __global const uint *in_tiles,
    __global uint *out_tiles,
    uint count
) {
    // Clamped biomass fits in [4096, 65536] -> 32-bit int keeps 1,024 tiles in 24 KiB SLM
    // (18.75% of Xe2's 128 KiB per-Xe-core SLM) with zero global barriers.
    __local int  next_f[MAX_TILES];
    __local int  next_p[MAX_TILES];
    __local int  next_r[MAX_TILES];
    __local int  tile_tx[MAX_TILES];
    __local int  tile_tz[MAX_TILES];
    __local uint tile_xy[MAX_TILES];

    uint lid = get_sub_group_local_id();
    uint n = count > MAX_TILES ? MAX_TILES : count;

    // Pass 1: Local Q16.16 logistic regrowth + Lotka-Volterra predation + Filippov refuge harvest.
    for (uint i = lid; i < n; i += 32u) {
        uint base = i * 7u;
        uint xy = in_tiles[base + 0u];
        tile_xy[i] = xy;
        tile_tx[i] = (int)(short)(xy & 0xFFFFu);
        tile_tz[i] = (int)(short)(xy >> 16);

        long f     = (long)in_tiles[base + 1u];
        long p     = (long)in_tiles[base + 2u];
        long r     = (long)in_tiles[base + 3u];
        long hf_in = (long)in_tiles[base + 4u];
        long hp_in = (long)in_tiles[base + 5u];
        long hr_in = (long)in_tiles[base + 6u];

        long df_grow = qmul(3932L, qmul(f, Q16_ONE - f));
        long graze   = qmul(2621L, qmul(f, p));
        long p_cap   = f - (p / 2L);
        if (p_cap < 0L) p_cap = 0L;
        long dp_grow = qmul(2621L, qmul(p, p_cap));
        long hunt    = qmul(3277L, qmul(p, r));
        long dr_grow = qmul(1966L, qmul(r, p)) - qmul(1311L, r);

        long hf_lim = f - REFUGE_Q16; if (hf_lim < 0L) hf_lim = 0L;
        long hp_lim = p - REFUGE_Q16; if (hp_lim < 0L) hp_lim = 0L;
        long hr_lim = r - REFUGE_Q16; if (hr_lim < 0L) hr_lim = 0L;

        long hf = hf_in < hf_lim ? hf_in : hf_lim;
        long hp = hp_in < hp_lim ? hp_in : hp_lim;
        long hr = hr_in < hr_lim ? hr_in : hr_lim;

        next_f[i] = clamp_i64_to_i32(f + df_grow - graze - hf, REFUGE_Q16 / 2L, Q16_ONE);
        next_p[i] = clamp_i64_to_i32(p + dp_grow - hunt - hp,  REFUGE_Q16 / 2L, Q16_ONE);
        next_r[i] = clamp_i64_to_i32(r + dr_grow - hr,         REFUGE_Q16 / 4L, Q16_ONE);
    }

    sub_group_barrier(CLK_LOCAL_MEM_FENCE);

    // Pass 2: 4-neighbor spatial dispersal with survival factor eta = 0.90 (exact 32-bit math).
    for (uint i = lid; i < n; i += 32u) {
        int txi = tile_tx[i];
        int tzi = tile_tz[i];
        int nfi = next_f[i];
        int npi = next_p[i];
        int nri = next_r[i];

        int df_in = 0;
        int dp_in = 0;
        int dr_in = 0;
        int neighbors = 0;

        for (uint j = 0u; j < n; j++) {
            if (i == j) continue;
            int dx = abs(txi - tile_tx[j]);
            int dz = abs(tzi - tile_tz[j]);
            if (dx + dz == 1) {
                neighbors += 1;
                df_in += (int)((ETA_Q16_U32 * (uint)next_f[j]) >> 16) - nfi;
                dp_in += (int)((ETA_Q16_U32 * (uint)next_p[j]) >> 16) - npi;
                dr_in += (int)((ETA_Q16_U32 * (uint)next_r[j]) >> 16) - nri;
            }
        }

        uint out_f, out_p, out_r;
        if (neighbors > 0) {
            out_f = clamp_q16_i32(nfi + ((DISP_RATE_I32 * div_neighbors(df_in, neighbors)) >> 16));
            out_p = clamp_q16_i32(npi + ((DISP_RATE_I32 * div_neighbors(dp_in, neighbors)) >> 16));
            out_r = clamp_q16_i32(nri + ((DISP_RATE_I32 * div_neighbors(dr_in, neighbors)) >> 16));
        } else {
            out_f = clamp_q16_i32(nfi);
            out_p = clamp_q16_i32(npi);
            out_r = clamp_q16_i32(nri);
        }

        uint ob = i * 4u;
        out_tiles[ob + 0u] = tile_xy[i];
        out_tiles[ob + 1u] = out_f;
        out_tiles[ob + 2u] = out_p;
        out_tiles[ob + 3u] = out_r;
    }
}

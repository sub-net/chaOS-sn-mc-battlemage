/* Clean-room MITNC-1.1 Intel Xe2-HPG (BMG-G31) AI Crowd Flow & Tactical Density compute kernel (v2: up to 2,048 agents).
 *
 * Exact multi-workgroup SLM-tiled O(N^2) crowd repulsion + tactical enemy/ally density kernel
 * matching `ai_flow_cpu_ref` in `crates/unikernel/src/b70_proto.rs` bit-for-bit.
 *
 * Dispatch with `num_groups = [ceil(count / 32), 1, 1]`, `local_size = [32, 1, 1]`, `slm = 3072 B`.
 * Scales across all 24 Xe2-HPG cores (up to 64 concurrent SIMD32 workgroups for 2,048 NPCs).
 *
 * Input layout (`in_agents`, 4 u32s = 16 bytes per agent, matches `AiAgentWork`):
 *   [0] = entity_id (u32)
 *   [1] = faction (u8) | (role << 8) | (flags << 16)
 *   [2] = x_mm (i32)
 *   [3] = z_mm (i32)
 *
 * Output layout (`out_results`, 4 u32s = 16 bytes per agent, matches `AI_AGENT_OUT_BYTES`):
 *   [0] = entity_id (u32)
 *   [1] = (repel_x_mm: i16) | ((repel_z_mm: i16) << 16)
 *   [2] = (nearest_enemy_idx: i16) | ((nearest_enemy_dist_dm: u16) << 16)
 *   [3] = nearby_allies (u8) | (nearby_enemies << 8) | (pressure_flags << 16)
 *
 * Compile for Intel Arc Pro B70 (`bmg`) with Intel `ocloc` (never commit `.bin`/`.spv`):
 *   ocloc compile -file kernels/ai_flow.cl -device bmg \
 *     -options "-cl-std=CL2.0 -cl-intel-greater-than-4GB-buffer-required" \
 *     -output /tmp/ai_flow -output_no_suffix
 * Stage onto UEFI ESP at `\EFI\INTEL\ai_flow.bin`.
 */

#define MAX_AGENTS 2048u
#define TILE_SIZE  256u

// Exact floor(sqrt(u)) for u < 2^24 (16,777,216) using hardware FP32 sqrt + exact integer fixup.
static inline uint isqrt_u24(uint u) {
    uint r = (uint)sqrt((float)u);
    while ((r + 1u) * (r + 1u) <= u) r++;
    while (r * r > u) r--;
    return r;
}

// Exact 64-bit floor(sqrt(un)) using u24 fast path or clz-seeded Newton iteration.
static inline ulong isqrt_u64(ulong un) {
    if (un == 0UL) return 0UL;
    if (un < 16777216UL) return (ulong)isqrt_u24((uint)un);
    ulong x = 1UL << ((65u - (uint)clz(un)) >> 1);
    ulong y = (x + un / x) >> 1;
    while (y < x) {
        x = y;
        y = (x + un / x) >> 1;
    }
    return x;
}

__attribute__((intel_reqd_sub_group_size(32)))
__attribute__((reqd_work_group_size(32, 1, 1)))
__kernel void ai_flow(
    __global const uint *in_agents,
    __global uint *out_results,
    uint count
) {
    // 256-agent SLM tile = 3,072 B per workgroup -> full occupancy across all 24 Xe2 cores.
    __local uint s_fac[TILE_SIZE];
    __local int  s_x[TILE_SIZE];
    __local int  s_z[TILE_SIZE];

    uint lid = get_sub_group_local_id();
    uint gid = get_group_id(0) * 32u + lid;
    uint n = count > MAX_AGENTS ? MAX_AGENTS : count;
    int active = (gid < n) ? 1 : 0;

    uint entity_id = 0u;
    uint fi = 0u;
    long xi = 0L;
    long zi = 0L;
    if (active) {
        uint ib = gid * 4u;
        entity_id = in_agents[ib + 0u];
        fi = in_agents[ib + 1u] & 0xFFu;
        xi = (long)(int)in_agents[ib + 2u];
        zi = (long)(int)in_agents[ib + 3u];
    }

    int rx = 0;
    int rz = 0;
    int best_enemy_idx = -1;
    long best_enemy_d2 = 0x7FFFFFFFFFFFFFFFL;
    uint allies = 0u;
    uint enemies = 0u;

    for (uint tile_base = 0u; tile_base < n; tile_base += TILE_SIZE) {
        uint tile_len = n - tile_base;
        if (tile_len > TILE_SIZE) tile_len = TILE_SIZE;

        // Cooperatively load this 256-agent tile into 1-cycle SLM.
        for (uint t = lid; t < tile_len; t += 32u) {
            uint jb = (tile_base + t) * 4u;
            s_fac[t] = in_agents[jb + 1u] & 0xFFu;
            s_x[t]   = (int)in_agents[jb + 2u];
            s_z[t]   = (int)in_agents[jb + 3u];
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);

        if (active) {
            for (uint t = 0u; t < tile_len; t++) {
                uint j = tile_base + t;
                if (gid == j) continue;
                uint fj = s_fac[t];
                long dx = xi - (long)s_x[t];
                long dz = zi - (long)s_z[t];
                long d2 = dx * dx + dz * dz;

                // Crowd separation within 2.4 m (2400 mm, d2 < 5_760_000 < 2^23): exact 32-bit math.
                if (d2 > 0L && d2 < 5760000L) {
                    uint d_mm = isqrt_u24((uint)d2);
                    if (d_mm < 1u) d_mm = 1u;
                    int push = (int)(((2400u - d_mm) * 512u) / 2400u);
                    rx += ((int)dx * push) / (int)d_mm;
                    rz += ((int)dz * push) / (int)d_mm;
                }
                // Tactical proximity within 18 m (18_000 mm, d2 <= 324_000_000)
                if (fi == fj) {
                    if (d2 <= 324000000L && allies < 255u) {
                        allies += 1u;
                    }
                } else {
                    if (d2 <= 324000000L && enemies < 255u) {
                        enemies += 1u;
                    }
                    if (d2 < best_enemy_d2) {
                        best_enemy_d2 = d2;
                        best_enemy_idx = (int)j;
                    }
                }
            }
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (!active) return;

    uint dist_dm = 65535u;
    if (best_enemy_idx >= 0) {
        ulong d = isqrt_u64((ulong)best_enemy_d2) / 100UL;
        if (d > 65535UL) d = 65535UL;
        dist_dm = (uint)d;
    }

    uint pflags = 0u;
    if (enemies >= 2u && enemies > allies) {
        pflags |= 1u;
    }
    if (dist_dm <= 35u) {
        pflags |= 2u;
    }

    if (rx < -32768) rx = -32768;
    if (rx >  32767) rx =  32767;
    if (rz < -32768) rz = -32768;
    if (rz >  32767) rz =  32767;

    uint rx_u16  = (uint)(ushort)(short)rx;
    uint rz_u16  = (uint)(ushort)(short)rz;
    uint idx_u16 = (uint)(ushort)(short)best_enemy_idx;

    uint ob = gid * 4u;
    out_results[ob + 0u] = entity_id;
    out_results[ob + 1u] = rx_u16 | (rz_u16 << 16);
    out_results[ob + 2u] = idx_u16 | (dist_dm << 16);
    out_results[ob + 3u] = (allies & 0xFFu) | ((enemies & 0xFFu) << 8) | (pflags << 16);
}

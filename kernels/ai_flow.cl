/* Clean-room MIT Intel Xe2-HPG (BMG-G31) AI Crowd Flow & Tactical Density compute kernel.
 *
 * Exact O(N^2) crowd repulsion + tactical enemy/ally density kernel matching
 * `handle_ai_flow` in `crates/unikernel/src/b70_proto.rs` bit-for-bit.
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

static inline long isqrt_i64(long n) {
    if (n <= 0L) return 0L;
    ulong un = (ulong)n;
    ulong x = un;
    ulong y = (x + 1UL) >> 1;
    while (y < x) {
        x = y;
        y = (x + un / x) >> 1;
    }
    return (long)x;
}

__attribute__((intel_reqd_sub_group_size(32)))
__attribute__((reqd_work_group_size(32, 1, 1)))
__kernel void ai_flow(
    __global const uint *in_agents,
    __global uint *out_results,
    uint count
) {
    uint i = get_group_id(0) * 32u + get_sub_group_local_id();
    if (i >= count) return;

    uint ib = i * 4u;
    uint entity_id = in_agents[ib + 0u];
    uint fi = in_agents[ib + 1u] & 0xFFu;
    long xi = (long)(int)in_agents[ib + 2u];
    long zi = (long)(int)in_agents[ib + 3u];

    long rx = 0L;
    long rz = 0L;
    int best_enemy_idx = -1;
    long best_enemy_d2 = 0x7FFFFFFFFFFFFFFFL;
    uint allies = 0u;
    uint enemies = 0u;

    for (uint j = 0u; j < count; j++) {
        if (i == j) continue;
        uint jb = j * 4u;
        uint fj = in_agents[jb + 1u] & 0xFFu;
        long xj = (long)(int)in_agents[jb + 2u];
        long zj = (long)(int)in_agents[jb + 3u];

        long dx = xi - xj;
        long dz = zi - zj;
        long d2 = dx * dx + dz * dz;

        // Crowd separation within 2.4 m (2400 mm, d2 < 5_760_000)
        if (d2 > 0L && d2 < 5760000L) {
            long d_mm = isqrt_i64(d2);
            if (d_mm < 1L) d_mm = 1L;
            long push = (2400L - d_mm) * 512L / 2400L;
            rx += dx * push / d_mm;
            rz += dz * push / d_mm;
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

    uint dist_dm = 65535u;
    if (best_enemy_idx >= 0) {
        long d = isqrt_i64(best_enemy_d2) / 100L;
        if (d > 65535L) d = 65535L;
        dist_dm = (uint)d;
    }

    uint pflags = 0u;
    if (enemies >= 2u && enemies > allies) {
        pflags |= 1u;
    }
    if (dist_dm <= 35u) {
        pflags |= 2u;
    }

    if (rx < -32768L) rx = -32768L;
    if (rx >  32767L) rx =  32767L;
    if (rz < -32768L) rz = -32768L;
    if (rz >  32767L) rz =  32767L;

    uint rx_u16  = (uint)(ushort)(short)rx;
    uint rz_u16  = (uint)(ushort)(short)rz;
    uint idx_u16 = (uint)(ushort)(short)best_enemy_idx;

    uint ob = i * 4u;
    out_results[ob + 0u] = entity_id;
    out_results[ob + 1u] = rx_u16 | (rz_u16 << 16);
    out_results[ob + 2u] = idx_u16 | (dist_dm << 16);
    out_results[ob + 3u] = (allies & 0xFFu) | ((enemies & 0xFFu) << 8) | (pflags << 16);
}

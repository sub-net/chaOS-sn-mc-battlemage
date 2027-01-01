/* Clean-room MITNC-1.1 Intel Xe2-HPG (BMG-G21 / BMG-G31) Unified-Axis SIMD16 3D Voxel Line-of-Sight DDA Kernel.
 *
 * Evaluates up to 2,048 3D integer-DDA line-of-sight rays per submit against a compact
 * 1-bit-per-voxel occupancy grid (`64 x 32 x 64` = 131,072 cells = 16 KiB, 100% L1-resident
 * inside Xe2's 256 KiB/core L1!), matching `voxel_los_cpu_ref` in `crates/unikernel/src/b70_proto.rs`
 * bit-for-bit.
 *
 * Xe2 optimizations:
 *   - Unified single-loop axis-agnostic 3D Bresenham eliminates 3-way X/Y/Z branch serialization
 *     when lanes in a subgroup cast rays along different dominant axes!
 *   - Narrower `SIMD16` (`local_size = (16, 1, 1)`) halves worst-ray lockstep tail latency vs SIMD32
 *     and doubles subgroup parallelism across 32-core B70 / 20-core B60.
 *
 * Input layout (`in_rays`, 4 u32s = 16 bytes per ray, matches `VoxelLosRay`):
 *   [0] = ray_id (u32)
 *   [1] = sx (u8) | (sy << 8) | (sz << 16) | (max_steps << 24)
 *   [2] = ex (u8) | (ey << 8) | (ez << 16) | (flags << 24)
 *   [3] = reserved (u32)
 *
 * Occupancy bitset (`occ_bits`, 4096 u32s = 16 KiB):
 *   linear index = ((y & 31) * 64 + (z & 63)) * 64 + (x & 63)
 *   solid = (occ_bits[idx >> 5] >> (idx & 31)) & 1
 *
 * Output layout (`out_hits`, 2 u32s = 8 bytes per ray, matches `VOXEL_LOS_OUT_BYTES`):
 *   [0] = ray_id (u32)
 *   [1] = blocked (bit 0) | (hit_steps << 8) | (hit_x << 16) | (hit_y << 24)
 */

#define GRID_X 64u
#define GRID_Y 32u
#define GRID_Z 64u

static inline uint is_solid(__global const uint *occ_bits, int x, int y, int z) {
    if ((uint)x >= GRID_X || (uint)y >= GRID_Y || (uint)z >= GRID_Z) {
        return 0u;
    }
    uint idx = (((uint)y << 6) + (uint)z) * 64u + (uint)x;
    return (occ_bits[idx >> 5] >> (idx & 31u)) & 1u;
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
__kernel void voxel_los(
    __global const uint *in_rays,
    __global const uint *occ_bits,
    __global uint *out_hits,
    uint count
) {
    uint gid = get_group_id(0) * 16u + get_sub_group_local_id();
    if (gid >= count) return;

    uint4 r = vload4(gid, in_rays);
    uint ray_id = r.s0;
    uint p0 = r.s1;
    uint p1 = r.s2;

    int x0 = (int)(p0 & 0xFFu);
    int y0 = (int)((p0 >> 8) & 0xFFu);
    int z0 = (int)((p0 >> 16) & 0xFFu);
    uint max_steps = (p0 >> 24) & 0xFFu;
    if (max_steps == 0u) max_steps = 128u;

    int x1 = (int)(p1 & 0xFFu);
    int y1 = (int)((p1 >> 8) & 0xFFu);
    int z1 = (int)((p1 >> 16) & 0xFFu);

    int dx = abs(x1 - x0);
    int dy = abs(y1 - y0);
    int dz = abs(z1 - z0);
    int sx = (x1 >= x0) ? 1 : -1;
    int sy = (y1 >= y0) ? 1 : -1;
    int sz = (z1 >= z0) ? 1 : -1;

    // Axis-agnostic setup: maps dominant axis -> major step, remaining two -> minor steps (1, 2).
    // Eliminates 3-way divergent Bresenham loop serialization across SIMD16 lanes!
    int d_maj, d_1, d_2;
    int mx, my, mz;
    int a1x, a1y, a1z;
    int a2x, a2y, a2z;

    if (dx >= dy && dx >= dz) {
        d_maj = dx; d_1 = dy; d_2 = dz;
        mx = sx; my = 0;  mz = 0;
        a1x = 0; a1y = sy; a1z = 0;
        a2x = 0; a2y = 0;  a2z = sz;
    } else if (dy >= dx && dy >= dz) {
        d_maj = dy; d_1 = dx; d_2 = dz;
        mx = 0;  my = sy; mz = 0;
        a1x = sx; a1y = 0; a1z = 0;
        a2x = 0;  a2y = 0; a2z = sz;
    } else {
        d_maj = dz; d_1 = dy; d_2 = dx;
        mx = 0;  my = 0;  mz = sz;
        a1x = 0; a1y = sy; a1z = 0;
        a2x = sx; a2y = 0; a2z = 0;
    }

    int x = x0;
    int y = y0;
    int z = z0;
    uint blocked = 0u;
    uint steps = 0u;
    uint lim = ((uint)d_maj < max_steps) ? (uint)d_maj : max_steps;

    int two_dmaj = 2 * d_maj;
    int two_d1   = 2 * d_1;
    int two_d2   = 2 * d_2;
    int p1e      = two_d1 - d_maj;
    int p2e      = two_d2 - d_maj;

    __attribute__((opencl_unroll_hint(1)))
    while (steps < lim) {
        x += mx; y += my; z += mz;
        if (p1e >= 0) { x += a1x; y += a1y; z += a1z; p1e -= two_dmaj; }
        if (p2e >= 0) { x += a2x; y += a2y; z += a2z; p2e -= two_dmaj; }
        p1e += two_d1;
        p2e += two_d2;
        steps += 1u;
        if (x == x1 && y == y1 && z == z1) break;
        if (is_solid(occ_bits, x, y, z)) {
            blocked = 1u;
            break;
        }
    }

    uint hit_word = (blocked & 1u)
        | ((steps & 0xFFu) << 8)
        | (((uint)x & 0xFFu) << 16)
        | (((uint)y & 0xFFu) << 24);
    vstore2((uint2)(ray_id, hit_word), gid, out_hits);
}

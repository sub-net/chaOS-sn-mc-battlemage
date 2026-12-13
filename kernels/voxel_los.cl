/* Clean-room MIT Intel Xe2-HPG (BMG-G31) Batched 3D Voxel Line-of-Sight DDA kernel.
 *
 * Evaluates up to 2,048 3D integer-DDA line-of-sight rays per submit against a compact
 * 1-bit-per-voxel occupancy grid (`64 x 32 x 64` = 131,072 cells = 16 KiB) staged in
 * BAR2 VRAM, matching `voxel_los_cpu_ref` in `crates/unikernel/src/b70_proto.rs` bit-for-bit.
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
 *
 * Compile for Intel Arc Pro B70 (`bmg`) with Intel `ocloc` (never commit `.bin`/`.spv`):
 *   ocloc compile -file kernels/voxel_los.cl -device bmg \
 *     -options "-cl-std=CL2.0 -cl-intel-greater-than-4GB-buffer-required" \
 *     -output /tmp/voxel_los -output_no_suffix
 * Stage onto UEFI ESP at `\EFI\INTEL\voxel_los.bin`.
 */

#define GRID_X 64
#define GRID_Y 32
#define GRID_Z 64

static inline uint is_solid(__global const uint *occ_bits, int x, int y, int z) {
    if (x < 0 || x >= GRID_X || y < 0 || y >= GRID_Y || z < 0 || z >= GRID_Z) {
        return 0u;
    }
    uint idx = ((uint)y * 64u + (uint)z) * 64u + (uint)x;
    return (occ_bits[idx >> 5] >> (idx & 31u)) & 1u;
}

__attribute__((intel_reqd_sub_group_size(32)))
__attribute__((reqd_work_group_size(32, 1, 1)))
__kernel void voxel_los(
    __global const uint *in_rays,
    __global const uint *occ_bits,
    __global uint *out_hits,
    uint count
) {
    uint gid = get_group_id(0) * 32u + get_sub_group_local_id();
    if (gid >= count) return;

    uint ib = gid * 4u;
    uint ray_id = in_rays[ib + 0u];
    uint p0 = in_rays[ib + 1u];
    uint p1 = in_rays[ib + 2u];

    int x0 = (int)(p0 & 0xFFu);
    int y0 = (int)((p0 >> 8) & 0xFFu);
    int z0 = (int)((p0 >> 16) & 0xFFu);
    uint max_steps = (p0 >> 24) & 0xFFu;
    if (max_steps == 0u) max_steps = 128u;

    int x1 = (int)(p1 & 0xFFu);
    int y1 = (int)((p1 >> 8) & 0xFFu);
    int z1 = (int)((p1 >> 16) & 0xFFu);

    // Exact 3D Bresenham integer supercover-free line walk (100% deterministic, zero floats).
    int dx = abs(x1 - x0);
    int dy = abs(y1 - y0);
    int dz = abs(z1 - z0);
    int sx = (x1 >= x0) ? 1 : -1;
    int sy = (y1 >= y0) ? 1 : -1;
    int sz = (z1 >= z0) ? 1 : -1;

    int x = x0;
    int y = y0;
    int z = z0;

    uint blocked = 0u;
    uint steps = 0u;

    if (dx >= dy && dx >= dz) {
        int p1e = 2 * dy - dx;
        int p2e = 2 * dz - dx;
        while (x != x1 && steps < max_steps) {
            x += sx;
            if (p1e >= 0) { y += sy; p1e -= 2 * dx; }
            if (p2e >= 0) { z += sz; p2e -= 2 * dx; }
            p1e += 2 * dy;
            p2e += 2 * dz;
            steps += 1u;
            if (x == x1 && y == y1 && z == z1) break;
            if (is_solid(occ_bits, x, y, z)) {
                blocked = 1u;
                break;
            }
        }
    } else if (dy >= dx && dy >= dz) {
        int p1e = 2 * dx - dy;
        int p2e = 2 * dz - dy;
        while (y != y1 && steps < max_steps) {
            y += sy;
            if (p1e >= 0) { x += sx; p1e -= 2 * dy; }
            if (p2e >= 0) { z += sz; p2e -= 2 * dy; }
            p1e += 2 * dx;
            p2e += 2 * dz;
            steps += 1u;
            if (x == x1 && y == y1 && z == z1) break;
            if (is_solid(occ_bits, x, y, z)) {
                blocked = 1u;
                break;
            }
        }
    } else {
        int p1e = 2 * dy - dz;
        int p2e = 2 * dx - dz;
        while (z != z1 && steps < max_steps) {
            z += sz;
            if (p1e >= 0) { y += sy; p1e -= 2 * dz; }
            if (p2e >= 0) { x += sx; p2e -= 2 * dz; }
            p1e += 2 * dy;
            p2e += 2 * dx;
            steps += 1u;
            if (x == x1 && y == y1 && z == z1) break;
            if (is_solid(occ_bits, x, y, z)) {
                blocked = 1u;
                break;
            }
        }
    }

    uint ob = gid * 2u;
    out_hits[ob + 0u] = ray_id;
    out_hits[ob + 1u] = (blocked & 1u)
        | ((steps & 0xFFu) << 8)
        | (((uint)x & 0xFFu) << 16)
        | (((uint)y & 0xFFu) << 24);
}

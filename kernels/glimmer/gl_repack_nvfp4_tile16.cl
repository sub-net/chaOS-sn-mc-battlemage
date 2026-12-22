/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) On-GPU NVFP4 Row-Major -> Tile16x32 Repacker.
 *
 * Keeps `CHGL4NV4` v1 100% binary-compatible on disk (zero weight file repack needed!) while
 * transposing all 230 linear + lm_head NVFP4 matrices in-place at `ModelFinalize` (~140 ms total)
 * into Xe2 hardware-native `Tile16x32` layout:
 *   - Weights: `uint [N/16, K/32, 4, 16]` (256 B contiguous per 16-row x 32-K tile -> 1 `block_read4`!)
 *   - Scales:  `uint [N/16, K/64, 16]`    ( 64 B contiguous per 16-row x 64-K tile -> 1 `block_read`!)
 *
 * Mode 0 (`repack`): `groups_x = n_tiles`, `local = (256, 1, 1)` (1 WG per 16-row tile: 100% coalesced
 *   reads from row-major `src`, 0-bank-conflict SLM transpose, 100% coalesced writes to `dst`).
 * Mode 1 (`copy`):   `groups_x = ceil(total_u32 / 1024)`, `local = (256, 1, 1)` (fast `uint4` commit).
 *
 * Descriptor (`__global const ulong *desc`, 6 x u64):
 *   desc[0]: dst_data_ptr  (uint *)
 *   desc[1]: dst_scale_ptr (uint *)  [unused in mode 1]
 *   desc[2]: src_data_ptr  (const uint *)
 *   desc[3]: src_scale_ptr (const uint *) [unused in mode 1]
 *   desc[4]: (ulong)n_tiles | ((ulong)K << 32)   [mode 1: total_u32 in low 32b, 0 in high 32b]
 *   desc[5]: (ulong)mode   (0 = repack row-major -> Tile16x32, 1 = uint4 copy)
 */

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gl_repack_nvfp4_tile16(
    __global const ulong * restrict desc
) {
    __global uint *dst_data        = (__global uint *)desc[0];
    __global uint *dst_scale       = (__global uint *)desc[1];
    __global const uint *src_data  = (__global const uint *)desc[2];
    __global const uint *src_scale = (__global const uint *)desc[3];
    uint arg0                      = (uint)(desc[4] & 0xFFFFFFFFul);
    uint K                         = (uint)(desc[4] >> 32);
    uint mode                      = (uint)(desc[5] & 0xFFFFFFFFul);

    uint wg   = get_group_id(0);
    uint sg   = get_sub_group_id();       // 0..15
    uint lane = get_sub_group_local_id(); // 0..15
    uint tid  = sg * 16u + lane;          // 0..255

    if (mode == 1u) {
        uint total_u4 = arg0 >> 2;
        uint idx4 = wg * 256u + tid;
        if (idx4 < total_u4) {
            vstore4(vload4(idx4, src_data), idx4, dst_data);
        }
        return;
    }

    // Mode 0: Repack 16-row tile `nt = wg` from row-major `[16, K/8]` to `[K/32, 4, 16]` `uint`.
    // 16 SGs = 16 rows (`sg = 0..15`); each step processes 16 `uint`s = `K=128` (`4` K=32 tiles)
    // across all 16 rows via 100% coalesced reads -> 0-bank-conflict SLM -> 100% coalesced writes!
    __local uint s_buf[16][17]; // 1,088 B

    uint nt            = wg;
    uint k_u32_stride  = K >> 3;
    uint tile_u32_base = nt * (K * 2u); // (K/32)*64 = 2*K uints per 16-row tile

    __global const uint *src_row = src_data + (ulong)(nt * 16u + sg) * (ulong)k_u32_stride;
    __global uint       *dst_t   = dst_data + (ulong)tile_u32_base;

    __attribute__((opencl_unroll_hint(1)))
    for (uint ku = 0u; ku < k_u32_stride; ku += 16u) {
        // Coalesced read: sg = row 0..15, lane = word 0..15 within K=128 block.
        s_buf[lane][sg] = (ku + lane < k_u32_stride) ? src_row[ku + lane] : 0u;
        barrier(CLK_LOCAL_MEM_FENCE);

        // Coalesced write: sg = word 0..15 (`kb_off*4 + c`), lane = row 0..15!
        if (ku + sg < k_u32_stride) {
            dst_t[(ulong)(ku + sg) * 16ul + (ulong)lane] = s_buf[sg][lane];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Repack scales for the same 16-row tile: row-major `[16, K/64]` -> `[K/64, 16]` `uint`.
    uint k_sc_u32  = K >> 6;
    __global const uint *sc_row = src_scale + (ulong)(nt * 16u + sg) * (ulong)k_sc_u32;
    __global uint       *dst_st = dst_scale + (ulong)nt * (ulong)(K >> 2);

    __attribute__((opencl_unroll_hint(1)))
    for (uint ks = 0u; ks < k_sc_u32; ks += 16u) {
        s_buf[lane][sg] = (ks + lane < k_sc_u32) ? sc_row[ks + lane] : 0u;
        barrier(CLK_LOCAL_MEM_FENCE);

        if (ks + sg < k_sc_u32) {
            dst_st[(ulong)(ks + sg) * 16ul + (ulong)lane] = s_buf[sg][lane];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

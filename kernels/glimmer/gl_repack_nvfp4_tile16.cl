/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) On-GPU Row-Major -> Hardware-Native Tile16 Repacker.
 *
 * Keeps `CHGL4NV4` v1 100% binary-compatible on disk (zero weight file repack needed!) while
 * transposing all linear + lm_head NVFP4 matrices and DFlash-2 BF16 conv2 projection weights in-place
 * at `ModelFinalize` (~134 ms total) into Xe2 hardware-native `block_read` layout:
 *   - Mode 0 (`NVFP4 Tile16x32`): weights `uint [N/16, K/32, 4, 16]`, scales `uint [N/16, K/64, 16]`
 *   - Mode 1 (`uint4 copy`):      fast `uint4` commit back to VRAM in-place
 *   - Mode 2 (`BF16 Tile16x16`):  weights `uint [N/16, K/16, 8, 16]` (512 B/tile -> 1 `block_read8`!)
 *
 * Descriptor (`__global const ulong *desc`, 6 x u64):
 *   desc[0]: dst_data_ptr  (uint *)
 *   desc[1]: dst_scale_ptr (uint *)  [unused in modes 1, 2]
 *   desc[2]: src_data_ptr  (const uint *)
 *   desc[3]: src_scale_ptr (const uint *) [unused in modes 1, 2]
 *   desc[4]: (ulong)n_tiles | ((ulong)K << 32)   [mode 1: total_u32 in low 32b, 0 in high 32b]
 *   desc[5]: (ulong)mode   (0 = NVFP4 Tile16x32, 1 = uint4 copy, 2 = BF16 VNNI Tile16x16)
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

    __local uint s_buf[16][17]; // 1,088 B

    uint nt = wg;
    if (mode == 2u) {
        // Mode 2: BF16 row-major `uint [N, K/2]` -> `Tile16x16` VNNI `uint [N/16, K/16, 8, 16]`.
        uint k_u32_stride = K >> 1;
        __global const uint *src_row = src_data + (ulong)(nt * 16u + sg) * (ulong)k_u32_stride;
        __global uint       *dst_t   = dst_data + (ulong)nt * (ulong)(K * 8u);

        __attribute__((opencl_unroll_hint(1)))
        for (uint ku = 0u; ku < k_u32_stride; ku += 16u) {
            s_buf[lane][sg] = (ku + lane < k_u32_stride) ? src_row[ku + lane] : 0u;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (ku + sg < k_u32_stride) {
                dst_t[(ulong)(ku + sg) * 16ul + (ulong)lane] = s_buf[sg][lane];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        return;
    }

    // Mode 0: NVFP4 row-major `[16, K/8]` -> `Tile16x32` `[K/32, 4, 16]` `uint` + scales `[K/64, 16]`.
    uint k_u32_stride  = K >> 3;
    uint tile_u32_base = nt * (K * 2u);

    __global const uint *src_row = src_data + (ulong)(nt * 16u + sg) * (ulong)k_u32_stride;
    __global uint       *dst_t   = dst_data + (ulong)tile_u32_base;

    __attribute__((opencl_unroll_hint(1)))
    for (uint ku = 0u; ku < k_u32_stride; ku += 16u) {
        s_buf[lane][sg] = (ku + lane < k_u32_stride) ? src_row[ku + lane] : 0u;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (ku + sg < k_u32_stride) {
            dst_t[(ulong)(ku + sg) * 16ul + (ulong)lane] = s_buf[sg][lane];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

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

/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) 1-Dispatch Tree KV & DFlash-2 Tap Compactor.
 *
 * When a Verify-16 speculative tree accepts a non-spine branch `acc_map[0..acc_cnt-1]`
 * (`0 == acc_map[0] < acc_map[1] < ... < acc_map[acc_cnt-1] < 16`, guaranteed strictly increasing
 * by topological invariant `parent[c] < c`), compacts all 39 SWA BF16 KV layers, all 13 Global
 * KV layers (BF16 or planar Q8_0), and optionally all 5 DFlash-2 residual tap slots in ONE launch!
 *
 * Launch grid: groups_x = 52 (KV only, e.g. on EOS) or 57 (KV + 5 DF_TAPS slots), local = (256, 1, 1).
 *   wg  0..38: SWA BF16 KV layer `wg` (4096-slot ring, 1024 B = 256 u32 / row)
 *   wg 39..51: Global KV layer `wg - 39` (BF16: 1024 B/row; Q8_0: 512 B data + 16 B scales / row)
 *   wg 52..56: DFlash-2 tap slot `wg - 52` (6656 f32 = 1664 float4 / row in DF_TAPS)
 *
 * Descriptor (`__global const ulong *desc`, 6 x u64):
 *   desc[0]: kv_slot_base_va   (active KV slot base VA)
 *   desc[1]: df_taps_va        (DF_TAPS VA, or 0 to skip tap compaction)
 *   desc[2]: acc_map_va        (uint [16], accepted tree node indices in strictly increasing order)
 *   desc[3]: (ulong)base_pos   | ((ulong)acc_cnt << 32)
 *   desc[4]: (ulong)max_seq_len | ((ulong)kv_q8 << 32)
 *   desc[5]: global_kv_base_off (SWA_KV_BYTES + DF_KV_RING_BYTES)
 */

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gl_tree_kv_compact(
    __global const ulong * restrict desc
) {
    ulong kv_slot_base        = desc[0];
    ulong df_taps_va          = desc[1];
    __global const uint *amap = (__global const uint *)desc[2];
    uint base_pos             = (uint)(desc[3] & 0xFFFFFFFFul);
    uint acc_cnt              = (uint)(desc[3] >> 32);
    uint max_seq_len          = (uint)(desc[4] & 0xFFFFFFFFul);
    uint kv_q8                = (uint)(desc[4] >> 32);
    ulong global_base_off     = desc[5];

    if (acc_cnt <= 1u) return;

    uint wg  = get_group_id(0);
    uint tid = get_sub_group_id() * 16u + get_sub_group_local_id(); // 0..255

    if (wg < 39u) {
        // SWA BF16 KV layer: 4096 ring slots x 256 u32 (1024 B) per row.
        __global uint *layer = (__global uint *)(kv_slot_base + (ulong)wg * (4096ul * 1024ul));
        __attribute__((opencl_unroll_hint(1)))
        for (uint k = 1u; k < acc_cnt; ++k) {
            uint src_i = amap[k];
            if (src_i != k) {
                uint s_slot = (base_pos + src_i) & 4095u;
                uint d_slot = (base_pos + k) & 4095u;
                layer[(ulong)d_slot * 256ul + (ulong)tid] = layer[(ulong)s_slot * 256ul + (ulong)tid];
            }
        }
    } else if (wg < 52u) {
        uint gl = wg - 39u;
        if (kv_q8 == 0u) {
            __global uint *layer = (__global uint *)(
                kv_slot_base + global_base_off + (ulong)gl * (ulong)max_seq_len * 1024ul
            );
            __attribute__((opencl_unroll_hint(1)))
            for (uint k = 1u; k < acc_cnt; ++k) {
                uint src_i = amap[k];
                if (src_i != k) {
                    ulong s_row = (ulong)(base_pos + src_i);
                    ulong d_row = (ulong)(base_pos + k);
                    layer[d_row * 256ul + (ulong)tid] = layer[s_row * 256ul + (ulong)tid];
                }
            }
        } else {
            ulong layer_base = kv_slot_base + global_base_off + (ulong)gl * (ulong)max_seq_len * 528ul;
            __global uint *kv_data   = (__global uint *)layer_base;
            __global uint *kv_scales = (__global uint *)(layer_base + (ulong)max_seq_len * 512ul);
            __attribute__((opencl_unroll_hint(1)))
            for (uint k = 1u; k < acc_cnt; ++k) {
                uint src_i = amap[k];
                if (src_i != k) {
                    ulong s_row = (ulong)(base_pos + src_i);
                    ulong d_row = (ulong)(base_pos + k);
                    if (tid < 128u) {
                        kv_data[d_row * 128ul + (ulong)tid] = kv_data[s_row * 128ul + (ulong)tid];
                    }
                    if (tid < 4u) {
                        kv_scales[d_row * 4ul + (ulong)tid] = kv_scales[s_row * 4ul + (ulong)tid];
                    }
                }
            }
        }
    } else if (wg < 57u && df_taps_va != 0ul) {
        uint ts = wg - 52u;
        __global float *taps = (__global float *)df_taps_va;
        __attribute__((opencl_unroll_hint(1)))
        for (uint k = 1u; k < acc_cnt; ++k) {
            uint src_i = amap[k];
            if (src_i != k) {
                __global const float *src = taps + ((ulong)src_i * 5ul + (ulong)ts) * 6656ul;
                __global float *dst       = taps + ((ulong)k     * 5ul + (ulong)ts) * 6656ul;
                __attribute__((opencl_unroll_hint(1)))
                for (uint i = tid; i < 1664u; i += 256u) {
                    vstore4(vload4(i, src), i, dst);
                }
            }
        }
    }
}

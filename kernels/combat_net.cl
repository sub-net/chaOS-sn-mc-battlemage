/* Clean-room MITNC-1.1 Intel Xe2-HPG (BMG-G21 / BMG-G31) Hardware `dp4a` QuantizedCombatNet Inference Kernel.
 *
 * Evaluates up to 2,048 NPCs' bit-exact INT8 combat policy MLP (`24 -> 32 -> 24 -> 8`)
 * per submit using native Xe2 signed-int8 dot-product-accumulate (`__builtin_IB_dp4a_ss`)
 * and 100% in-register hidden layers (ZERO activation SLM: `1,860 B` weights-only SLM vs
 * `3,652 B` scalar, `0 B` spill, `128-GRF`), matching
 * `nfa_sim_core::ai::combat_policy::QuantizedCombatNet::forward_logits` and `select_action`
 * bit-for-bit.
 *
 * Dispatch with `num_groups = [ceil(count / 32), 1, 1]`, `local_size = [32, 1, 1]`, `slm = 2048 B`.
 *
 * Weights layout (`weights_u32`, 465 u32s = 1,860 bytes, all sections 4-byte aligned):
 *   u32 [  0..192) / bytes    0..768  : w1[32 * 24] (i8, 6 u32s/row)
 *   u32 [192..208) / bytes  768..832  : b1[32]      (i16 LE)
 *   u32 [208..400) / bytes  832..1600 : w2[24 * 32] (i8, 8 u32s/row)
 *   u32 [400..412) / bytes 1600..1648 : b2[24]      (i16 LE)
 *   u32 [412..460) / bytes 1648..1840 : w3[8 * 24]  (i8, 6 u32s/row)
 *   u32 [460..464) / bytes 1840..1856 : b3[8]       (i16 LE)
 *   u32 [464]      / bytes 1856..1860 : shift1 | (shift2 << 8) | (shift3 << 16)
 *
 * Input layout (`in_agents`, 8 u32s = 32 bytes per agent):
 *   [0]    = entity_id (u32)
 *   [1]    = legal_mask (u8) | (flags << 8)
 *   [2..7] = obs[24] (packed i8, 6 u32s)
 *
 * Output layout (`out_results`, 4 u32s = 16 bytes per agent):
 *   [0] = entity_id (u32)
 *   [1] = best_action (u8) | (legal_mask << 8) | (second_action << 16)
 *   [2] = best_logit (i32)
 *   [3] = logits_hash (u32 FNV-1a mix over all 8 i32 logits for bit-exact verification)
 */

#define WEIGHT_WORDS 465u
#define W1_U32_OFF   0u
#define W2_U32_OFF   208u
#define W3_U32_OFF   412u
#define H1_GROUPS    8u   /* 32 / 4 */
#define H2_GROUPS    6u   /* 24 / 4 */
#define ACT_DIM      8u

int __builtin_IB_dp4a_ss(int acc, int a, int b) __attribute__((const));

static inline uint clamp_relu_i8(int v) {
    return (uint)clamp(v, 0, 127);
}

__attribute__((intel_reqd_sub_group_size(32)))
__attribute__((reqd_work_group_size(32, 1, 1)))
__kernel void combat_net(
    __global const uint *weights_u32,
    __global const uint *in_agents,
    __global uint *out_results,
    uint count
) {
    // Weights-only SLM (1,860 B <= 2 KiB); h1[8] & h2[6] stay 100% packed in GRFs!
    __local uint s_w[WEIGHT_WORDS];

    uint lid = get_sub_group_local_id();
    uint gid = get_group_id(0) * 32u + lid;

    for (uint i = lid; i < WEIGHT_WORDS; i += 32u) {
        s_w[i] = weights_u32[i];
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);

    if (gid >= count) return;

    __local const short *b1 = (__local const short *)((__local const uchar *)s_w + 768u);
    __local const short *b2 = (__local const short *)((__local const uchar *)s_w + 1600u);
    __local const short *b3 = (__local const short *)((__local const uchar *)s_w + 1840u);
    uint shifts = s_w[464u];
    uint s1 = shifts & 0xFFu;         if (s1 > 20u) s1 = 20u;
    uint s2 = (shifts >> 8) & 0xFFu;  if (s2 > 20u) s2 = 20u;
    uint s3 = (shifts >> 16) & 0xFFu; if (s3 > 20u) s3 = 20u;

    uint ib = gid * 8u;
    uint entity_id  = in_agents[ib + 0u];
    uint meta       = in_agents[ib + 1u];
    uint legal_mask = meta & 0xFFu;
    if (legal_mask == 0u) legal_mask = 1u;

    int o0 = (int)in_agents[ib + 2u];
    int o1 = (int)in_agents[ib + 3u];
    int o2 = (int)in_agents[ib + 4u];
    int o3 = (int)in_agents[ib + 5u];
    int o4 = (int)in_agents[ib + 6u];
    int o5 = (int)in_agents[ib + 7u];

    // Layer 1: 32 x 24 via 6 hardware dp4a ops/neuron -> 8 packed u32 registers (ZERO SLM!).
    int h1[H1_GROUPS];
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = 0u; g < H1_GROUPS; ++g) {
        uint packed = 0u;
        #pragma unroll
        for (uint lane4 = 0u; lane4 < 4u; ++lane4) {
            uint o = g * 4u + lane4;
            uint rw = W1_U32_OFF + o * 6u;
            int acc = ((int)b1[o]) << s1;
            acc = __builtin_IB_dp4a_ss(acc, (int)s_w[rw + 0u], o0);
            acc = __builtin_IB_dp4a_ss(acc, (int)s_w[rw + 1u], o1);
            acc = __builtin_IB_dp4a_ss(acc, (int)s_w[rw + 2u], o2);
            acc = __builtin_IB_dp4a_ss(acc, (int)s_w[rw + 3u], o3);
            acc = __builtin_IB_dp4a_ss(acc, (int)s_w[rw + 4u], o4);
            acc = __builtin_IB_dp4a_ss(acc, (int)s_w[rw + 5u], o5);
            packed |= clamp_relu_i8(acc >> s1) << (lane4 * 8u);
        }
        h1[g] = (int)packed;
    }

    // Layer 2: 24 x 32 via 8 hardware dp4a ops/neuron -> 6 packed u32 registers (ZERO SLM!).
    int h2[H2_GROUPS];
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = 0u; g < H2_GROUPS; ++g) {
        uint packed = 0u;
        #pragma unroll
        for (uint lane4 = 0u; lane4 < 4u; ++lane4) {
            uint o = g * 4u + lane4;
            uint rw = W2_U32_OFF + o * 8u;
            int acc = ((int)b2[o]) << s2;
            acc = __builtin_IB_dp4a_ss(acc, (int)s_w[rw + 0u], h1[0]);
            acc = __builtin_IB_dp4a_ss(acc, (int)s_w[rw + 1u], h1[1]);
            acc = __builtin_IB_dp4a_ss(acc, (int)s_w[rw + 2u], h1[2]);
            acc = __builtin_IB_dp4a_ss(acc, (int)s_w[rw + 3u], h1[3]);
            acc = __builtin_IB_dp4a_ss(acc, (int)s_w[rw + 4u], h1[4]);
            acc = __builtin_IB_dp4a_ss(acc, (int)s_w[rw + 5u], h1[5]);
            acc = __builtin_IB_dp4a_ss(acc, (int)s_w[rw + 6u], h1[6]);
            acc = __builtin_IB_dp4a_ss(acc, (int)s_w[rw + 7u], h1[7]);
            packed |= clamp_relu_i8(acc >> s2) << (lane4 * 8u);
        }
        h2[g] = (int)packed;
    }

    // Layer 3: 8 x 24 via 6 hardware dp4a ops/neuron -> exact action logits + masked argmax.
    uint best_a = 0u;
    int best_v = -2147483647 - 1;
    uint second_a = 0u;
    int second_v = -2147483647 - 1;
    uint lhash = 0x811c9dc5u;

    __attribute__((opencl_unroll_hint(1)))
    for (uint o3_i = 0u; o3_i < ACT_DIM; ++o3_i) {
        uint rw = W3_U32_OFF + o3_i * 6u;
        int acc = ((int)b3[o3_i]) << s3;
        acc = __builtin_IB_dp4a_ss(acc, (int)s_w[rw + 0u], h2[0]);
        acc = __builtin_IB_dp4a_ss(acc, (int)s_w[rw + 1u], h2[1]);
        acc = __builtin_IB_dp4a_ss(acc, (int)s_w[rw + 2u], h2[2]);
        acc = __builtin_IB_dp4a_ss(acc, (int)s_w[rw + 3u], h2[3]);
        acc = __builtin_IB_dp4a_ss(acc, (int)s_w[rw + 4u], h2[4]);
        acc = __builtin_IB_dp4a_ss(acc, (int)s_w[rw + 5u], h2[5]);
        int logit = acc >> s3;
        lhash ^= (uint)logit;
        lhash *= 0x01000193u;

        if ((legal_mask & (1u << o3_i)) != 0u) {
            if (logit > best_v) {
                second_v = best_v;
                second_a = best_a;
                best_v = logit;
                best_a = o3_i;
            } else if (logit > second_v) {
                second_v = logit;
                second_a = o3_i;
            }
        }
    }

    uint ob = gid * 4u;
    out_results[ob + 0u] = entity_id;
    out_results[ob + 1u] = (best_a & 0xFFu) | ((legal_mask & 0xFFu) << 8) | ((second_a & 0xFFu) << 16);
    out_results[ob + 2u] = (uint)best_v;
    out_results[ob + 3u] = lhash;
}

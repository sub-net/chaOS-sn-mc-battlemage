/* Clean-room MIT Intel Xe2-HPG (BMG-G31) Batched QuantizedCombatNet Inference Kernel.
 *
 * Evaluates up to 2,048 NPCs' bit-exact INT8 combat policy MLP (`24 -> 32 -> 24 -> 8`)
 * per submit, matching `nfa_sim_core::ai::combat_policy::QuantizedCombatNet::forward_logits`
 * and `select_action` bit-for-bit.
 *
 * Dispatch with `num_groups = [ceil(count / 32), 1, 1]`, `local_size = [32, 1, 1]`, `slm = 4096 B`.
 *
 * Weights layout (`weights_u32`, 465 u32s = 1,860 bytes):
 *   bytes    0..768  : w1[32 * 24] (i8)
 *   bytes  768..832  : b1[32]      (i16 LE)
 *   bytes  832..1600 : w2[24 * 32] (i8)
 *   bytes 1600..1648 : b2[24]      (i16 LE)
 *   bytes 1648..1840 : w3[8 * 24]  (i8)
 *   bytes 1840..1856 : b3[8]       (i16 LE)
 *   bytes 1856..1860 : u32 = shift1 | (shift2 << 8) | (shift3 << 16)
 *
 * Input layout (`in_agents`, 8 u32s = 32 bytes per agent):
 *   [0]    = entity_id (u32)
 *   [1]    = legal_mask (u8) | (flags << 8)
 *   [2..7] = obs[24] (packed i8)
 *
 * Output layout (`out_results`, 4 u32s = 16 bytes per agent):
 *   [0] = entity_id (u32)
 *   [1] = best_action (u8) | (legal_mask << 8) | (second_action << 16)
 *   [2] = best_logit (i32)
 *   [3] = logits_hash (u32 FNV-1a mix over all 8 i32 logits for bit-exact verification)
 *
 * Compile for Intel Arc Pro B70 (`bmg`) with Intel `ocloc` (never commit `.bin`/`.spv`):
 *   ocloc compile -file kernels/combat_net.cl -device bmg \
 *     -options "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-greater-than-4GB-buffer-required" \
 *     -output /tmp/combat_net -output_no_suffix
 * Stage onto UEFI ESP at `\EFI\INTEL\combat_net.bin`.
 */

#define WEIGHT_WORDS 465u
#define OBS_DIM      24u
#define H1_DIM       32u
#define H2_DIM       24u
#define ACT_DIM      8u

__attribute__((intel_reqd_sub_group_size(32)))
__attribute__((reqd_work_group_size(32, 1, 1)))
__kernel void combat_net(
    __global const uint *weights_u32,
    __global const uint *in_agents,
    __global uint *out_results,
    uint count
) {
    // Shared weights (1,860 B) + per-lane hidden activations (1,024 B + 768 B) = 3,652 B SLM (< 4 KiB).
    // Staging h1/h2 in SLM keeps GRF pressure tiny and guarantees 0 spill across all 24 Xe2 cores.
    __local uint s_w[WEIGHT_WORDS];
    __local char s_h1[32 * H1_DIM];
    __local char s_h2[32 * H2_DIM];

    uint lid = get_sub_group_local_id();
    uint gid = get_group_id(0) * 32u + lid;

    for (uint i = lid; i < WEIGHT_WORDS; i += 32u) {
        s_w[i] = weights_u32[i];
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);

    if (gid >= count) return;

    __local const char  *w1 = (__local const char  *)s_w;
    __local const short *b1 = (__local const short *)((__local const uchar *)s_w + 768u);
    __local const char  *w2 = (__local const char  *)((__local const uchar *)s_w + 832u);
    __local const short *b2 = (__local const short *)((__local const uchar *)s_w + 1600u);
    __local const char  *w3 = (__local const char  *)((__local const uchar *)s_w + 1648u);
    __local const short *b3 = (__local const short *)((__local const uchar *)s_w + 1840u);
    uint shifts = s_w[464u];
    uint s1 = shifts & 0xFFu; if (s1 > 20u) s1 = 20u;
    uint s2 = (shifts >> 8) & 0xFFu; if (s2 > 20u) s2 = 20u;
    uint s3 = (shifts >> 16) & 0xFFu; if (s3 > 20u) s3 = 20u;

    uint ib = gid * 8u;
    uint entity_id  = in_agents[ib + 0u];
    uint meta       = in_agents[ib + 1u];
    uint legal_mask = meta & 0xFFu;
    if (legal_mask == 0u) legal_mask = 1u;

    // Load 24 i8 observations into 6 scalar uint registers (zero private-mem spill).
    uint o0 = in_agents[ib + 2u];
    uint o1 = in_agents[ib + 3u];
    uint o2 = in_agents[ib + 4u];
    uint o3 = in_agents[ib + 5u];
    uint o4 = in_agents[ib + 6u];
    uint o5 = in_agents[ib + 7u];

    __local char *my_h1 = &s_h1[lid * H1_DIM];
    __local char *my_h2 = &s_h2[lid * H2_DIM];

    // Layer 1: 32 x 24 (`i8 * i8 -> i32`, shift, clamped ReLU [0, 127])
    for (uint o = 0u; o < H1_DIM; o++) {
        int acc = ((int)b1[o]) << s1;
        uint row = o * OBS_DIM;
        acc += (int)w1[row +  0u] * (int)(char)(o0 & 0xFFu);
        acc += (int)w1[row +  1u] * (int)(char)((o0 >> 8) & 0xFFu);
        acc += (int)w1[row +  2u] * (int)(char)((o0 >> 16) & 0xFFu);
        acc += (int)w1[row +  3u] * (int)(char)((o0 >> 24) & 0xFFu);
        acc += (int)w1[row +  4u] * (int)(char)(o1 & 0xFFu);
        acc += (int)w1[row +  5u] * (int)(char)((o1 >> 8) & 0xFFu);
        acc += (int)w1[row +  6u] * (int)(char)((o1 >> 16) & 0xFFu);
        acc += (int)w1[row +  7u] * (int)(char)((o1 >> 24) & 0xFFu);
        acc += (int)w1[row +  8u] * (int)(char)(o2 & 0xFFu);
        acc += (int)w1[row +  9u] * (int)(char)((o2 >> 8) & 0xFFu);
        acc += (int)w1[row + 10u] * (int)(char)((o2 >> 16) & 0xFFu);
        acc += (int)w1[row + 11u] * (int)(char)((o2 >> 24) & 0xFFu);
        acc += (int)w1[row + 12u] * (int)(char)(o3 & 0xFFu);
        acc += (int)w1[row + 13u] * (int)(char)((o3 >> 8) & 0xFFu);
        acc += (int)w1[row + 14u] * (int)(char)((o3 >> 16) & 0xFFu);
        acc += (int)w1[row + 15u] * (int)(char)((o3 >> 24) & 0xFFu);
        acc += (int)w1[row + 16u] * (int)(char)(o4 & 0xFFu);
        acc += (int)w1[row + 17u] * (int)(char)((o4 >> 8) & 0xFFu);
        acc += (int)w1[row + 18u] * (int)(char)((o4 >> 16) & 0xFFu);
        acc += (int)w1[row + 19u] * (int)(char)((o4 >> 24) & 0xFFu);
        acc += (int)w1[row + 20u] * (int)(char)(o5 & 0xFFu);
        acc += (int)w1[row + 21u] * (int)(char)((o5 >> 8) & 0xFFu);
        acc += (int)w1[row + 22u] * (int)(char)((o5 >> 16) & 0xFFu);
        acc += (int)w1[row + 23u] * (int)(char)((o5 >> 24) & 0xFFu);
        int act = acc >> s1;
        if (act < 0) act = 0;
        if (act > 127) act = 127;
        my_h1[o] = (char)act;
    }

    // Layer 2: 24 x 32 (`i8 * i8 -> i32`, shift, clamped ReLU [0, 127])
    for (uint o2_i = 0u; o2_i < H2_DIM; o2_i++) {
        int acc = ((int)b2[o2_i]) << s2;
        uint row = o2_i * H1_DIM;
        for (uint i = 0u; i < H1_DIM; i++) {
            acc += (int)w2[row + i] * (int)my_h1[i];
        }
        int act = acc >> s2;
        if (act < 0) act = 0;
        if (act > 127) act = 127;
        my_h2[o2_i] = (char)act;
    }

    // Layer 3: 8 x 24 (`i8 * i8 -> i32`, shift -> exact action logits + masked argmax)
    uint best_a = 0u;
    int best_v = -2147483647 - 1;
    uint second_a = 0u;
    int second_v = -2147483647 - 1;
    uint lhash = 0x811c9dc5u;

    for (uint o3_i = 0u; o3_i < ACT_DIM; o3_i++) {
        int acc = ((int)b3[o3_i]) << s3;
        uint row = o3_i * H2_DIM;
        for (uint i = 0u; i < H2_DIM; i++) {
            acc += (int)w3[row + i] * (int)my_h2[i];
        }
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

/* Clean-room MITNC-1.1 Intel Xe2-HPG (BMG-G31) vector-add compute proof kernel.
 *
 * Compile for Intel Arc Pro B70 (`bmg`) with Intel `ocloc` (never commit `.bin`/`.spv`):
 *   ocloc compile -file kernels/vecadd.cl -device bmg \
 *     -options "-cl-std=CL2.0 -cl-intel-greater-than-4GB-buffer-required" \
 *     -output /tmp/vecadd -output_no_suffix
 * Stage the resulting `/tmp/vecadd.bin` onto the UEFI ESP at `\EFI\INTEL\vecadd.bin`.
 */
__attribute__((reqd_work_group_size(32, 1, 1)))
__kernel void vecadd(__global const uint *a, __global const uint *b, __global uint *out) {
    uint gid = get_global_id(0);
    out[gid] = a[gid] + b[gid];
}

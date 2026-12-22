#!/usr/bin/env python3
"""Pack ISTA-DASLab Muse-Glimmer-1.5-30B-GSQ-RCO GGUF (+ optional NVFP4 DFlash-2 assistant)
into Xe2 hardware-coalesced `CHGL3RCO` v1 `.chaosbin`.

Every quantized matrix `[N, K]` (`N % 16 == 0`, `K % 256 == 0`) is repacked offline into zero-padding
`Tile16x256` SOA layout so Xe2 subgroups read 16 contiguous rows via `intel_sub_group_block_read8`:
  - Body words (`W32 * 16` contiguous `uint32`s) -> `block_read8/4/2/1`
  - Optional odd-halfword trailing `d` (`16` contiguous `uint16`s) -> `block_read_us`

Also packs the verified 32 KiB `GGML_TABLES` VRAM blob, keeps `token_embd.weight` in exact BF16,
and optionally merges Meta's NVFP4 DFlash-2 assistant (`--assistant-dir`) so speculative decoding
works out of the box.

Usage:
    python3 tools/pack_glimmer_rco.py \
        --gguf /srv/ai-models/muse-glimmer-1.5-30b-gsq-rco/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf \
        --assistant-dir /srv/ai-models/muse-glimmer-1.5-30b-nvfp4-assistant \
        --out /srv/ai-models/muse-glimmer-1.5-30b-gsq-rco-iq3xxs-df2.chaosbin
"""

import argparse
import os
import struct
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ggml_tables import get_ggml_tables_blob
from pack_glimmer_nvfp4 import (
    ShardReader,
    tensor_to_f32_bytes,
    tensor_to_bf16_bytes,
    DF_NUM_LAYERS,
    DF_NUM_TAPS,
    DF_BLOCK_SIZE,
    DF_LAYER_FMT,
    DF_PREFIX_FMT,
)
import json

MODEL_MAGIC_RCO = b"CHGL3RCO"
MODEL_VERSION = 1
FLAG_HAS_DFLASH2 = 1 << 0
HEADER_AREA = 16384
ALIGN = 256

HIDDEN_SIZE = 6656
INTERMEDIATE_SIZE = 19968
VOCAB_SIZE = 202048
NUM_LAYERS = 52
Q_HEADS = 32
KV_HEADS = 2
HEAD_DIM = 128
SWA_WINDOW = 2048

# GGML type ID -> (rco_qtype, name, bytes_per_256)
GGML_TO_RCO = {
    8:  (0,  "Q8_0",    272),
    12: (1,  "Q4_K",    144),
    23: (2,  "IQ4_XS",  136),
    21: (3,  "IQ3_S",   110),
    11: (4,  "Q3_K",    110),
    18: (5,  "IQ3_XXS",  98),
    10: (6,  "Q2_K",     84),
    22: (7,  "IQ2_S",    82),
    17: (8,  "IQ2_XS",   74),
    42: (9,  "Q2_0",     72),
    16: (10, "IQ2_XXS",  66),
    29: (11, "IQ1_M",    56),
    19: (12, "IQ1_S",    50),
}

MAT_DESC_FMT = "<Q2I"                         # 16 B
RCO_LAYER_FMT = "<2I4Q" + "Q2I" * 8           # 168 B
RCO_TOP_FMT = "<8s14I6f2I16Q"                 # 224 B

assert struct.calcsize(MAT_DESC_FMT) == 16
assert struct.calcsize(RCO_LAYER_FMT) == 168
assert struct.calcsize(RCO_TOP_FMT) == 224
RCO_HDR_TOTAL = 224 + 104 + DF_NUM_LAYERS * 144 + NUM_LAYERS * 168
assert RCO_HDR_TOTAL == 9784, f"unexpected RCO_HDR_TOTAL={RCO_HDR_TOTAL}"


def read_gguf_index(path: str):
    f = open(path, "rb")
    magic = f.read(4)
    assert magic == b"GGUF", f"not a GGUF file: {magic!r}"
    ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

    def rstr():
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", "replace")

    def rval(t):
        if t == 0: return struct.unpack("<B", f.read(1))[0]
        if t == 1: return struct.unpack("<b", f.read(1))[0]
        if t == 2: return struct.unpack("<H", f.read(2))[0]
        if t == 3: return struct.unpack("<h", f.read(2))[0]
        if t == 4: return struct.unpack("<I", f.read(4))[0]
        if t == 5: return struct.unpack("<i", f.read(4))[0]
        if t == 6: return struct.unpack("<f", f.read(4))[0]
        if t == 7: return struct.unpack("<?", f.read(1))[0]
        if t == 8: return rstr()
        if t == 9:
            et, ln = struct.unpack("<IQ", f.read(12))
            if et in (0, 1, 7):
                raw = f.read(ln)
                return list(raw)
            if et in (4, 5, 6):
                raw = f.read(ln * 4)
                return list(struct.unpack(f"<{ln}" + {4: "I", 5: "i", 6: "f"}[et], raw))
            return [rval(et) for _ in range(ln)]
        if t == 10: return struct.unpack("<Q", f.read(8))[0]
        if t == 11: return struct.unpack("<q", f.read(8))[0]
        if t == 12: return struct.unpack("<d", f.read(8))[0]
        raise ValueError(f"unknown gguf type {t}")

    meta = {}
    for _ in range(n_kv):
        k = rstr()
        vt = struct.unpack("<I", f.read(4))[0]
        meta[k] = rval(vt)

    tensors = {}
    for _ in range(n_tensors):
        name = rstr()
        ndim = struct.unpack("<I", f.read(4))[0]
        dims = struct.unpack(f"<{ndim}Q", f.read(8 * ndim))
        qtype, off = struct.unpack("<IQ", f.read(12))
        tensors[name] = (dims, qtype, off)

    align = int(meta.get("general.alignment", 32))
    data_off = ((f.tell() + align - 1) // align) * align
    return f, meta, tensors, data_off


def repack_tile16x256_soa(raw: bytes, n_rows: int, k_cols: int, rco_qt: int) -> bytes:
    """Repack row-major GGML quantized `[N, K]` bytes into zero-padding Xe2 `Tile16x256` SOA.

    Each `(nt, kb)` tile covers 16 output rows x 256 K-elements:
      - `W32` stripes of `16 x uint32` (contiguous across lanes `0..15` for `block_read8/4/2/1`)
      - Optional trailing `16 x uint16` for odd-halfword `d` (`block_read_us`).
    """
    assert n_rows % 16 == 0 and k_cols % 256 == 0, f"bad shape ({n_rows}, {k_cols})"
    nt = n_rows // 16
    nb = k_cols // 256
    arr = np.frombuffer(raw, dtype=np.uint8)

    if rco_qt == 0:
        # Q8_0: 8 sub-blocks of 34 B (u16 d + 32 i8 qs) -> 4 u32 d + 64 u32 qs = 68 u32
        b = arr.reshape(nt, 16, nb, 8, 34)
        d16 = b[..., :2].reshape(nt, 16, nb, 16)         # 16 B = 4 u32
        qs  = b[..., 2:].reshape(nt, 16, nb, 256)        # 256 B = 64 u32
        body = np.concatenate([d16, qs], axis=-1).view(np.uint32)  # (nt, 16, nb, 68)
        return np.ascontiguousarray(body.transpose(0, 2, 3, 1)).tobytes()

    if rco_qt == 9:
        # Q2_0: 4 sub-blocks of 18 B (u16 d + 16 u8 qs) -> 2 u32 d + 16 u32 qs = 18 u32
        b = arr.reshape(nt, 16, nb, 4, 18)
        d16 = b[..., :2].reshape(nt, 16, nb, 8)          # 8 B = 2 u32
        qs  = b[..., 2:].reshape(nt, 16, nb, 64)         # 64 B = 16 u32
        body = np.concatenate([d16, qs], axis=-1).view(np.uint32)  # (nt, 16, nb, 18)
        return np.ascontiguousarray(body.transpose(0, 2, 3, 1)).tobytes()

    if rco_qt in (1, 2, 6, 11):
        # Even-u32 QK_K=256 blocks: Q4_K (144=36u32), IQ4_XS (136=34u32), Q2_K (84=21u32), IQ1_M (56=14u32)
        bsize = {1: 144, 2: 136, 6: 84, 11: 56}[rco_qt]
        w32 = bsize // 4
        b = arr.view(np.uint32).reshape(nt, 16, nb, w32)
        return np.ascontiguousarray(b.transpose(0, 2, 3, 1)).tobytes()

    if rco_qt == 4:
        # Q3_K (110 B): hmask[32] + qs[64] + scales[12] + d[2] (d ALREADY at end!)
        b = arr.reshape(nt, 16, nb, 110)
        body = np.ascontiguousarray(b[..., :108]).view(np.uint32).transpose(0, 2, 3, 1)  # (nt, nb, 27, 16)
        d16  = np.ascontiguousarray(b[..., 108:]).view(np.uint16).transpose(0, 2, 3, 1)  # (nt, nb, 1, 16)
    else:
        # Leading-d QK_K=256 blocks: d[2] + body[bsize-2]
        # IQ3_S(3):110, IQ3_XXS(5):98, IQ2_S(7):82, IQ2_XS(8):74, IQ2_XXS(10):66, IQ1_S(12):50
        bsize = {3: 110, 5: 98, 7: 82, 8: 74, 10: 66, 12: 50}[rco_qt]
        b = arr.reshape(nt, 16, nb, bsize)
        body = np.ascontiguousarray(b[..., 2:]).view(np.uint32).transpose(0, 2, 3, 1)    # (nt, nb, w32, 16)
        d16  = np.ascontiguousarray(b[..., :2]).view(np.uint16).transpose(0, 2, 3, 1)    # (nt, nb, 1, 16)

    # Interleave per (nt, nb) tile: [body_u32 (w32*16*4 B) | d16 (16*2 B)]
    body_b = np.ascontiguousarray(body).view(np.uint8).reshape(nt, nb, -1)
    d16_b  = np.ascontiguousarray(d16).view(np.uint8).reshape(nt, nb, 32)
    return np.ascontiguousarray(np.concatenate([body_b, d16_b], axis=-1)).tobytes()


def pack_dflash2_assistant(assistant_dir: str, write_vram):
    with open(os.path.join(assistant_dir, "config.json"), "r") as f:
        df_cfg = json.load(f)
    asr = ShardReader(assistant_dir)

    def write_f32(key: str) -> int:
        dt, _, raw = asr.get(key)
        return write_vram(tensor_to_f32_bytes(dt, raw, add_one=False))

    def write_bf16(key: str) -> int:
        dt, _, raw = asr.get(key)
        return write_vram(tensor_to_bf16_bytes(dt, raw))

    def write_nvfp4(prefix: str, exp_shape: tuple[int, int]):
        dt_w, sh_w, raw_w = asr.get(prefix + ".weight")
        dt_s, sh_s, raw_s = asr.get(prefix + ".weight_scale")
        s2 = asr.get_f32_scalar(prefix + ".weight_scale_2")
        assert sh_w == [exp_shape[0], exp_shape[1] // 2], f"{prefix}: {sh_w}"
        assert sh_s == [exp_shape[0], exp_shape[1] // 16], f"{prefix} scale: {sh_s}"
        return write_vram(raw_w), write_vram(raw_s), s2

    def write_nvfp4_concat(prefixes: list[str], rows: list[int], k: int):
        w_parts, s_parts = [], []
        s2_ref = None
        for pfx, r in zip(prefixes, rows):
            _, sh_w, raw_w = asr.get(pfx + ".weight")
            _, sh_s, raw_s = asr.get(pfx + ".weight_scale")
            s2 = asr.get_f32_scalar(pfx + ".weight_scale_2")
            assert sh_w == [r, k // 2], f"{pfx}: {sh_w}"
            assert sh_s == [r, k // 16], f"{pfx} scale: {sh_s}"
            if s2_ref is None:
                s2_ref = s2
            else:
                assert abs(s2 - s2_ref) <= 1e-12 * max(1.0, abs(s2_ref)), f"{pfx} s2 mismatch"
            w_parts.append(raw_w)
            s_parts.append(raw_s)
        return write_vram(b"".join(w_parts)), write_vram(b"".join(s_parts)), s2_ref

    taps = [int(x) for x in df_cfg["dflash_config"]["target_layer_ids"]]
    assert len(taps) == DF_NUM_TAPS
    fc_data, fc_scale, fc_s2 = write_nvfp4("fc", (HIDDEN_SIZE, DF_NUM_TAPS * HIDDEN_SIZE))
    hidden_norm = write_f32("hidden_norm.weight")
    final_norm = write_f32("norm.weight")
    sel_hidden_proj = write_bf16("candidate_selector.hidden_projection.weight")
    sel_pred_codebook = write_bf16("candidate_selector.predecessor_codebook")
    sel_succ_codebook = write_bf16("candidate_selector.successor_codebook")

    dfl_records = []
    for i in range(DF_NUM_LAYERS):
        p = f"layers.{i}."
        in_norm = write_f32(p + "input_layernorm.weight")
        post_attn_norm = write_f32(p + "post_attention_layernorm.weight")
        q_norm = write_f32(p + "self_attn.q_norm.weight")
        k_norm = write_f32(p + "self_attn.k_norm.weight")
        attn_conv_base = write_bf16(p + "attention_conv.base_kernel")
        attn_conv_proj = write_bf16(p + "attention_conv.kernel_projection.weight")
        mlp_conv_base = write_bf16(p + "mlp_conv.base_kernel")
        mlp_conv_proj = write_bf16(p + "mlp_conv.kernel_projection.weight")
        w_qkv_data, w_qkv_scale, qkv_s2 = write_nvfp4_concat(
            [p + "self_attn.q_proj", p + "self_attn.k_proj", p + "self_attn.v_proj"],
            [4096, 1024, 1024],
            HIDDEN_SIZE,
        )
        w_o_data, w_o_scale, wo_s2 = write_nvfp4(p + "self_attn.o_proj", (HIDDEN_SIZE, 4096))
        w_gu_data, w_gu_scale, gu_s2 = write_nvfp4_concat(
            [p + "mlp.gate_proj", p + "mlp.up_proj"],
            [INTERMEDIATE_SIZE, INTERMEDIATE_SIZE],
            HIDDEN_SIZE,
        )
        w_down_data, w_down_scale, wd_s2 = write_nvfp4(p + "mlp.down_proj", (HIDDEN_SIZE, INTERMEDIATE_SIZE))
        dfl_records.append(struct.pack(
            DF_LAYER_FMT,
            qkv_s2, wo_s2, gu_s2, wd_s2,
            in_norm, post_attn_norm, q_norm, k_norm,
            attn_conv_base, attn_conv_proj, mlp_conv_base, mlp_conv_proj,
            w_qkv_data, w_qkv_scale, w_o_data, w_o_scale,
            w_gu_data, w_gu_scale, w_down_data, w_down_scale,
        ))
    asr.close()

    prefix = struct.pack(
        DF_PREFIX_FMT,
        1,
        int(df_cfg["dflash_config"]["block_size"]),
        int(df_cfg["dflash_config"]["mask_token_id"]),
        int(df_cfg["dflash_config"]["selector_rank"]),
        int(df_cfg["dflash_config"]["selector_top_k"]),
        *taps,
        fc_s2, 0,
        fc_data, fc_scale, hidden_norm, final_norm,
        sel_hidden_proj, sel_pred_codebook, sel_succ_codebook,
    )
    return prefix + b"".join(dfl_records)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--assistant-dir", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    gf, meta, tensors, data_off = read_gguf_index(args.gguf)
    print(f"[pack-rco] opened {args.gguf} ({len(tensors)} tensors, data_off={data_off})")

    def read_tensor_raw(name: str):
        dims, qt, off = tensors[name]
        gf.seek(data_off + off)
        if qt == 0:  # F32
            n = 1
            for d in dims: n *= d
            return dims, qt, gf.read(n * 4)
        if qt == 30:  # BF16
            n = 1
            for d in dims: n *= d
            return dims, qt, gf.read(n * 2)
        rco_qt, qname, b256 = GGML_TO_RCO[qt]
        k_cols, n_rows = dims[0], dims[1]
        assert k_cols % 256 == 0 and n_rows % 16 == 0, f"{name}: bad dims {dims}"
        nbytes = n_rows * (k_cols // 256) * b256
        return (n_rows, k_cols), rco_qt, gf.read(nbytes)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out = open(args.out, "wb")
    out.write(b"\x00" * HEADER_AREA)
    vram_file_off = HEADER_AREA
    vram_cur = 0

    def write_vram(blob: bytes) -> int:
        nonlocal vram_cur
        pad = (ALIGN - (vram_cur % ALIGN)) % ALIGN
        if pad:
            out.write(b"\x00" * pad)
            vram_cur += pad
        off = vram_cur
        out.write(blob)
        vram_cur += len(blob)
        return off

    # 1. GGML_TABLES (32 KiB)
    tables_off = write_vram(get_ggml_tables_blob())

    # 2. Exact BF16 token_embd.weight ([202048, 6656])
    dims, qt, emb_raw = read_tensor_raw("token_embd.weight")
    assert qt == 30 and dims == (HIDDEN_SIZE, VOCAB_SIZE), f"unexpected embed {dims} qt={qt}"
    embed_off = write_vram(emb_raw)
    print(f"[pack-rco] token_embd BF16: {len(emb_raw)/1e9:.3f} GB @ 0x{embed_off:x}")

    # 3. Final norm (F32 [6656]) + LM head (Tile16x256 SOA)
    dims, qt, fn_raw = read_tensor_raw("output_norm.weight")
    assert qt == 0 and dims == (HIDDEN_SIZE,), f"unexpected output_norm {dims} qt={qt}"
    final_norm_off = write_vram(fn_raw)

    (n_v, k_v), lm_qt, lm_raw = read_tensor_raw("output.weight")
    assert (n_v, k_v) == (VOCAB_SIZE, HIDDEN_SIZE)
    lm_soa = repack_tile16x256_soa(lm_raw, n_v, k_v, lm_qt)
    lm_head_off = write_vram(lm_soa)
    print(f"[pack-rco] output.weight qtype={lm_qt}: {len(lm_soa)/1e6:.1f} MB @ 0x{lm_head_off:x}")

    # 4. 52 transformer layers
    swa_pat = meta.get("muse-glimmer.attention.sliding_window_pattern", [1, 1, 1, 0] * 13)
    swa_idx = 0
    glob_idx = 0
    layer_records = []
    for li in range(NUM_LAYERS):
        is_swa = int(swa_pat[li]) != 0
        if is_swa:
            lkind, kv_idx = 0, swa_idx
            swa_idx += 1
        else:
            lkind, kv_idx = 1, glob_idx
            glob_idx += 1

        in_norm = write_vram(read_tensor_raw(f"blk.{li}.attn_norm.weight")[2])
        post_attn_norm = write_vram(read_tensor_raw(f"blk.{li}.post_attention_norm.weight")[2])
        pre_ffn_norm = write_vram(read_tensor_raw(f"blk.{li}.ffn_norm.weight")[2])
        post_ffn_norm = write_vram(read_tensor_raw(f"blk.{li}.post_ffw_norm.weight")[2])

        descs = []
        for suffix in (
            "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight",
            "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
        ):
            (nr, kc), rqt, raw_w = read_tensor_raw(f"blk.{li}.{suffix}")
            # llama.cpp GGUF converter permutes attn_q and attn_k rows from NeoX half-split [0..63, 64..127]
            # into Llama interleaved [0, 64, 1, 65, ...]. Un-permute back to NeoX before Tile16x256 SOA!
            if suffix in ("attn_q.weight", "attn_k.weight"):
                row_bytes = len(raw_w) // nr
                raw_w = np.ascontiguousarray(
                    np.frombuffer(raw_w, dtype=np.uint8)
                    .reshape(nr // HEAD_DIM, HEAD_DIM // 2, 2, row_bytes)
                    .transpose(0, 2, 1, 3)
                ).tobytes()
            soa = repack_tile16x256_soa(raw_w, nr, kc, rqt)
            off = write_vram(soa)
            descs.extend((off, rqt, 0))

        layer_records.append(struct.pack(
            RCO_LAYER_FMT,
            lkind, kv_idx,
            in_norm, post_attn_norm, pre_ffn_norm, post_ffn_norm,
            *descs,
        ))
        if (li + 1) % 13 == 0 or li == 0:
            print(f"[pack-rco] packed layer {li+1}/{NUM_LAYERS} (vram={vram_cur/1e9:.3f} GB, {time.time()-t0:.1f}s)")

    # 5. Optional NVFP4 DFlash-2 assistant
    flags = 0
    if args.assistant_dir:
        df_blob = pack_dflash2_assistant(args.assistant_dir, write_vram)
        flags |= FLAG_HAS_DFLASH2
        print(f"[pack-rco] merged NVFP4 DFlash-2 assistant (total vram={vram_cur/1e9:.3f} GB)")
    else:
        df_blob = b"\x00" * (104 + DF_NUM_LAYERS * 144)

    vram_total_bytes = vram_cur

    top = struct.pack(
        RCO_TOP_FMT,
        MODEL_MAGIC_RCO, MODEL_VERSION, flags,
        HIDDEN_SIZE, INTERMEDIATE_SIZE, VOCAB_SIZE, NUM_LAYERS,
        Q_HEADS, KV_HEADS, HEAD_DIM, SWA_WINDOW,
        200000, 200001, 200007, 200008,
        500000.0, 3.87, float(meta.get("muse-glimmer.logit_scale", 0.19611614)),
        float(meta.get("muse-glimmer.final_logit_softcapping", 20.0)),
        1e-5, 1e-8,
        lm_qt, 0,
        vram_file_off, vram_total_bytes,
        embed_off, final_norm_off, lm_head_off, tables_off,
        *([0] * 10),
    )
    hdr = top + df_blob + b"".join(layer_records)
    assert len(hdr) == RCO_HDR_TOTAL
    out.seek(0)
    out.write(hdr)
    out.close()
    gf.close()
    print(f"[pack-rco] DONE -> {args.out} ({(HEADER_AREA + vram_total_bytes)/1e9:.3f} GB in {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()

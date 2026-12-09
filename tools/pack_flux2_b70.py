#!/usr/bin/env python3
"""Offline model packer for chaOS Ring-0 B70 Icon Unikernel (`CHFLX2B7` v1).

Packs:
  - black-forest-labs/FLUX.2-klein-base-4B:
      * Qwen3-4B text encoder layers 0..26 (BF16, fused QKV + GateUp, pre-transposed [K, N])
      * Flux2Transformer2DModel (5 double + 20 single blocks, BF16, pre-transposed [K, N])
  - trmz/flux2-klein-alpha:
      * AlphaVAE 4-channel RGBA AutoencoderKLFlux2 (F32, 250 tensors)
      * extract_4b.safetensors LoRA (BF16, rank 32, pre-transposed A[K,32] & B[32,N])

Also exports `flux2-klein-embed.bf16` (Qwen3 `model.embed_tokens.weight` [151936, 2560] BF16)
for host-proxy token lookup, saving 742 MiB of B70 VRAM.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

MAGIC = b"CHFLX2B7"
VERSION = 1
HEADER_BYTES = 16384  # 16 KiB header: 64 B meta + 1024 x u64 offsets (8 KiB) + 1024 x u32 sizes (4 KiB) + pad
MAX_TENSORS = 1024
ALIGN = 256

# Fixed tensor table slot bases (must match crates/flux2-proto/src/lib.rs 1:1)
QWEN_BASE = 0          # 27 layers * 8 = 216 (0..215)
DIT_GLOBAL_BASE = 224  # 9 tensors (224..232)
DIT_DOUBLE_BASE = 240  # 5 blocks * 12 = 60 (240..299)
DIT_SINGLE_BASE = 304  # 20 blocks * 4 = 80 (304..383)
LORA_DOUBLE_BASE = 400 # 5 blocks * 16 = 80 (400..479)
LORA_SINGLE_BASE = 480 # 20 blocks * 4 = 80 (480..559)
VAE_BASE = 576         # 258 tensors (576..833)

# VAE ResNet slot stride = 10:
#   +0 norm1.w, +1 norm1.b, +2 conv1.w, +3 conv1.b,
#   +4 norm2.w, +5 norm2.b, +6 conv2.w, +7 conv2.b,
#   +8 conv_shortcut.w (0 if absent), +9 conv_shortcut.b (0 if absent)
# VAE MidBlock stride = 30:
#   +0..9 resnets.0, +10..19 resnets.1,
#   +20 attn.gn.w, +21 attn.gn.b, +22 q.w, +23 q.b, +24 k.w, +25 k.b, +26 v.w, +27 v.b, +28 o.w, +29 o.b
# VAE EncDown stride = 22 (2 resnets * 10 + 2 downsample w/b) -> 4 blocks = 88
# VAE DecUp stride   = 32 (3 resnets * 10 + 2 upsample w/b)   -> 4 blocks = 128

VAE_BN_MEAN = VAE_BASE + 0
VAE_BN_VAR = VAE_BASE + 1
VAE_ENC_CONV_IN_W = VAE_BASE + 2
VAE_ENC_CONV_IN_B = VAE_BASE + 3
VAE_ENC_DOWN_BASE = VAE_BASE + 4          # 4 * 22 = 88 (580..667)
VAE_ENC_MID_BASE = VAE_BASE + 92          # 30 (668..697)
VAE_ENC_NORM_OUT_W = VAE_BASE + 122
VAE_ENC_NORM_OUT_B = VAE_BASE + 123
VAE_ENC_CONV_OUT_W = VAE_BASE + 124
VAE_ENC_CONV_OUT_B = VAE_BASE + 125
VAE_QUANT_CONV_W = VAE_BASE + 126
VAE_QUANT_CONV_B = VAE_BASE + 127

VAE_POST_QUANT_W = VAE_BASE + 128
VAE_POST_QUANT_B = VAE_BASE + 129
VAE_DEC_CONV_IN_W = VAE_BASE + 130
VAE_DEC_CONV_IN_B = VAE_BASE + 131
VAE_DEC_MID_BASE = VAE_BASE + 132         # 30 (708..737)
VAE_DEC_UP_BASE = VAE_BASE + 162          # 4 * 32 = 128 (738..865)
VAE_DEC_NORM_OUT_W = VAE_BASE + 290
VAE_DEC_NORM_OUT_B = VAE_BASE + 291
VAE_DEC_CONV_OUT_W = VAE_BASE + 292
VAE_DEC_CONV_OUT_B = VAE_BASE + 293


class SafetensorsReader:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.fp = open(path, "rb")
        n = struct.unpack("<Q", self.fp.read(8))[0]
        self.hdr = json.loads(self.fp.read(n).decode("utf-8"))
        self.data_start = 8 + n

    def has(self, key: str) -> bool:
        return key in self.hdr

    def read_raw(self, key: str) -> tuple[str, list[int], bytes]:
        m = self.hdr[key]
        s, e = m["data_offsets"]
        self.fp.seek(self.data_start + s)
        return m["dtype"], m["shape"], self.fp.read(e - s)

    def read_u16_bf16(self, key: str) -> np.ndarray:
        dt, shape, raw = self.read_raw(key)
        assert dt == "BF16", f"{key}: expected BF16, got {dt}"
        return np.frombuffer(raw, dtype=np.uint16).reshape(shape)

    def read_f32(self, key: str) -> np.ndarray:
        dt, shape, raw = self.read_raw(key)
        if dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape)
        if dt == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
            u32 = u16.astype(np.uint32) << 16
            return u32.view(np.float32)
        raise ValueError(f"{key}: unsupported dtype {dt}")

    def close(self) -> None:
        self.fp.close()


class ShardedSafetensors:
    def __init__(self, dir_path: Path, index_name: str) -> None:
        idx = json.loads((dir_path / index_name).read_text())
        self.wmap = idx["weight_map"]
        self.readers: dict[str, SafetensorsReader] = {}
        for fn in set(self.wmap.values()):
            self.readers[fn] = SafetensorsReader(dir_path / fn)

    def read_u16_bf16(self, key: str) -> np.ndarray:
        return self.readers[self.wmap[key]].read_u16_bf16(key)

    def close(self) -> None:
        for r in self.readers.values():
            r.close()


class ChaosBinWriter:
    def __init__(self, out_path: Path) -> None:
        self.out_path = out_path
        self.tmp_path = out_path.with_suffix(".chaosbin.part")
        self.fp = open(self.tmp_path, "wb")
        self.fp.write(b"\x00" * HEADER_BYTES)
        self.cursor = HEADER_BYTES
        self.offsets = [0] * MAX_TENSORS
        self.sizes = [0] * MAX_TENSORS

    def write_tensor(self, slot: int, arr: np.ndarray) -> None:
        assert 0 <= slot < MAX_TENSORS, f"slot {slot} out of range"
        assert self.offsets[slot] == 0, f"duplicate slot {slot}"
        pad = (ALIGN - (self.cursor % ALIGN)) % ALIGN
        if pad:
            self.fp.write(b"\x00" * pad)
            self.cursor += pad
        raw = np.ascontiguousarray(arr).tobytes()
        self.offsets[slot] = self.cursor
        self.sizes[slot] = len(raw)
        self.fp.write(raw)
        self.cursor += len(raw)

    def finalize(self) -> int:
        # Pad total file size to 2 MiB boundary for clean 2 MiB PPGTT mapping.
        align_2m = 2 * 1024 * 1024
        pad = (align_2m - (self.cursor % align_2m)) % align_2m
        if pad:
            self.fp.write(b"\x00" * pad)
            self.cursor += pad

        hdr = bytearray(HEADER_BYTES)
        # Header meta (64 B): magic(8), version(u32), num_tensors(u32), total_bytes(u64), reserved(40)
        struct.pack_into("<8sIIQ", hdr, 0, MAGIC, VERSION, MAX_TENSORS, self.cursor)
        for i in range(MAX_TENSORS):
            struct.pack_into("<Q", hdr, 64 + i * 8, self.offsets[i])
        for i in range(MAX_TENSORS):
            struct.pack_into("<I", hdr, 64 + MAX_TENSORS * 8 + i * 4, self.sizes[i])

        self.fp.seek(0)
        self.fp.write(hdr)
        self.fp.flush()
        os.fsync(self.fp.fileno())
        self.fp.close()
        os.replace(self.tmp_path, self.out_path)
        return self.cursor


def transpose_bf16(arr_nk: np.ndarray) -> np.ndarray:
    """Transpose [N, K] BF16 -> contiguous [K, N] BF16 for XMX DPAS A[M,K] @ B[K,N]."""
    assert arr_nk.ndim == 2
    return np.ascontiguousarray(arr_nk.T)


def pack_vae_resnet(w: ChaosBinWriter, vae: SafetensorsReader, prefix: str, base_slot: int) -> None:
    keys = [
        "norm1.weight", "norm1.bias",
        "conv1.weight", "conv1.bias",
        "norm2.weight", "norm2.bias",
        "conv2.weight", "conv2.bias",
    ]
    for i, k in enumerate(keys):
        w.write_tensor(base_slot + i, vae.read_f32(f"{prefix}.{k}"))
    if vae.has(f"{prefix}.conv_shortcut.weight"):
        w.write_tensor(base_slot + 8, vae.read_f32(f"{prefix}.conv_shortcut.weight"))
        w.write_tensor(base_slot + 9, vae.read_f32(f"{prefix}.conv_shortcut.bias"))


def pack_vae_mid(w: ChaosBinWriter, vae: SafetensorsReader, prefix: str, base_slot: int) -> None:
    pack_vae_resnet(w, vae, f"{prefix}.resnets.0", base_slot + 0)
    pack_vae_resnet(w, vae, f"{prefix}.resnets.1", base_slot + 10)
    attn_keys = [
        "attentions.0.group_norm.weight", "attentions.0.group_norm.bias",
        "attentions.0.to_q.weight", "attentions.0.to_q.bias",
        "attentions.0.to_k.weight", "attentions.0.to_k.bias",
        "attentions.0.to_v.weight", "attentions.0.to_v.bias",
        "attentions.0.to_out.0.weight", "attentions.0.to_out.0.bias",
    ]
    for i, k in enumerate(attn_keys):
        w.write_tensor(base_slot + 20 + i, vae.read_f32(f"{prefix}.{k}"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default="/srv/ai-models/flux2-klein-base-4b")
    ap.add_argument("--alpha-dir", default="/srv/ai-models/flux2-klein-alpha")
    ap.add_argument("--out", default="/srv/ai-models/flux2-klein-b70.chaosbin")
    ap.add_argument("--embed-out", default="/srv/ai-models/flux2-klein-embed.bf16")
    args = ap.parse_args()

    t0 = time.time()
    base_dir = Path(args.base_dir)
    alpha_dir = Path(args.alpha_dir)
    out_path = Path(args.out)
    embed_path = Path(args.embed_out)

    w = ChaosBinWriter(out_path)

    # 1. Qwen3-4B text encoder (layers 0..26 only) + host-side embed_tokens.bf16
    print("[1/4] Packing Qwen3-4B text encoder (layers 0..26)...", flush=True)
    te = ShardedSafetensors(base_dir / "text_encoder", "model.safetensors.index.json")
    emb = te.read_u16_bf16("model.embed_tokens.weight")
    assert emb.shape == (151936, 2560), f"unexpected embed shape {emb.shape}"
    tmp_emb = embed_path.with_suffix(".bf16.part")
    tmp_emb.write_bytes(np.ascontiguousarray(emb).tobytes())
    os.replace(tmp_emb, embed_path)
    print(f"  wrote {embed_path} ({embed_path.stat().st_size / (1024**2):.1f} MiB)", flush=True)
    del emb

    for l in range(27):
        s = QWEN_BASE + l * 8
        p = f"model.layers.{l}"
        w.write_tensor(s + 0, te.read_u16_bf16(f"{p}.input_layernorm.weight"))
        q = te.read_u16_bf16(f"{p}.self_attn.q_proj.weight")  # [4096, 2560]
        k = te.read_u16_bf16(f"{p}.self_attn.k_proj.weight")  # [1024, 2560]
        v = te.read_u16_bf16(f"{p}.self_attn.v_proj.weight")  # [1024, 2560]
        qkv = np.concatenate([q, k, v], axis=0)               # [6144, 2560]
        w.write_tensor(s + 1, transpose_bf16(qkv))            # [2560, 6144]
        w.write_tensor(s + 2, te.read_u16_bf16(f"{p}.self_attn.q_norm.weight"))
        w.write_tensor(s + 3, te.read_u16_bf16(f"{p}.self_attn.k_norm.weight"))
        w.write_tensor(s + 4, transpose_bf16(te.read_u16_bf16(f"{p}.self_attn.o_proj.weight")))
        w.write_tensor(s + 5, te.read_u16_bf16(f"{p}.post_attention_layernorm.weight"))
        gate = te.read_u16_bf16(f"{p}.mlp.gate_proj.weight")  # [9728, 2560]
        up = te.read_u16_bf16(f"{p}.mlp.up_proj.weight")      # [9728, 2560]
        gu = np.concatenate([gate, up], axis=0)               # [19456, 2560]
        w.write_tensor(s + 6, transpose_bf16(gu))             # [2560, 19456]
        w.write_tensor(s + 7, transpose_bf16(te.read_u16_bf16(f"{p}.mlp.down_proj.weight")))
    te.close()
    print(f"  Qwen3 packed ({w.cursor / (1024**3):.2f} GiB so far, {time.time()-t0:.1f}s)", flush=True)

    # 2. Flux2Transformer2DModel (5 double + 20 single blocks)
    print("[2/4] Packing Flux2-klein-base-4B DiT...", flush=True)
    dit = SafetensorsReader(base_dir / "transformer" / "diffusion_pytorch_model.safetensors")
    global_keys = [
        "time_guidance_embed.timestep_embedder.linear_1.weight",
        "time_guidance_embed.timestep_embedder.linear_2.weight",
        "x_embedder.weight",
        "context_embedder.weight",
        "double_stream_modulation_img.linear.weight",
        "double_stream_modulation_txt.linear.weight",
        "single_stream_modulation.linear.weight",
        "norm_out.linear.weight",
        "proj_out.weight",
    ]
    for i, k in enumerate(global_keys):
        w.write_tensor(DIT_GLOBAL_BASE + i, transpose_bf16(dit.read_u16_bf16(k)))

    for b in range(5):
        s = DIT_DOUBLE_BASE + b * 12
        p = f"transformer_blocks.{b}"
        iq = dit.read_u16_bf16(f"{p}.attn.to_q.weight")
        ik = dit.read_u16_bf16(f"{p}.attn.to_k.weight")
        iv = dit.read_u16_bf16(f"{p}.attn.to_v.weight")
        w.write_tensor(s + 0, transpose_bf16(np.concatenate([iq, ik, iv], axis=0)))
        w.write_tensor(s + 1, dit.read_u16_bf16(f"{p}.attn.norm_q.weight"))
        w.write_tensor(s + 2, dit.read_u16_bf16(f"{p}.attn.norm_k.weight"))
        w.write_tensor(s + 3, transpose_bf16(dit.read_u16_bf16(f"{p}.attn.to_out.0.weight")))
        w.write_tensor(s + 4, transpose_bf16(dit.read_u16_bf16(f"{p}.ff.linear_in.weight")))
        w.write_tensor(s + 5, transpose_bf16(dit.read_u16_bf16(f"{p}.ff.linear_out.weight")))

        tq = dit.read_u16_bf16(f"{p}.attn.add_q_proj.weight")
        tk = dit.read_u16_bf16(f"{p}.attn.add_k_proj.weight")
        tv = dit.read_u16_bf16(f"{p}.attn.add_v_proj.weight")
        w.write_tensor(s + 6, transpose_bf16(np.concatenate([tq, tk, tv], axis=0)))
        w.write_tensor(s + 7, dit.read_u16_bf16(f"{p}.attn.norm_added_q.weight"))
        w.write_tensor(s + 8, dit.read_u16_bf16(f"{p}.attn.norm_added_k.weight"))
        w.write_tensor(s + 9, transpose_bf16(dit.read_u16_bf16(f"{p}.attn.to_add_out.weight")))
        w.write_tensor(s + 10, transpose_bf16(dit.read_u16_bf16(f"{p}.ff_context.linear_in.weight")))
        w.write_tensor(s + 11, transpose_bf16(dit.read_u16_bf16(f"{p}.ff_context.linear_out.weight")))

    for b in range(20):
        s = DIT_SINGLE_BASE + b * 4
        p = f"single_transformer_blocks.{b}.attn"
        w.write_tensor(s + 0, transpose_bf16(dit.read_u16_bf16(f"{p}.to_qkv_mlp_proj.weight")))
        w.write_tensor(s + 1, dit.read_u16_bf16(f"{p}.norm_q.weight"))
        w.write_tensor(s + 2, dit.read_u16_bf16(f"{p}.norm_k.weight"))
        w.write_tensor(s + 3, transpose_bf16(dit.read_u16_bf16(f"{p}.to_out.weight")))
    dit.close()
    print(f"  DiT packed ({w.cursor / (1024**3):.2f} GiB so far, {time.time()-t0:.1f}s)", flush=True)

    # 3. extract_4b LoRA (rank 32, BF16, pre-transposed A[K,32], B[32,N])
    print("[3/4] Packing extract_4b RGBA LoRA...", flush=True)
    lora = SafetensorsReader(alpha_dir / "loras" / "extract_4b.safetensors")
    double_targets = [
        "img_attn.qkv", "img_attn.proj", "img_mlp.0", "img_mlp.2",
        "txt_attn.qkv", "txt_attn.proj", "txt_mlp.0", "txt_mlp.2",
    ]
    for b in range(5):
        s = LORA_DOUBLE_BASE + b * 16
        for i, tgt in enumerate(double_targets):
            kA = f"diffusion_model.double_blocks.{b}.{tgt}.lora_A.weight"
            kB = f"diffusion_model.double_blocks.{b}.{tgt}.lora_B.weight"
            w.write_tensor(s + i * 2 + 0, transpose_bf16(lora.read_u16_bf16(kA)))
            w.write_tensor(s + i * 2 + 1, transpose_bf16(lora.read_u16_bf16(kB)))
    for b in range(20):
        s = LORA_SINGLE_BASE + b * 4
        for i, tgt in enumerate(("linear1", "linear2")):
            kA = f"diffusion_model.single_blocks.{b}.{tgt}.lora_A.weight"
            kB = f"diffusion_model.single_blocks.{b}.{tgt}.lora_B.weight"
            w.write_tensor(s + i * 2 + 0, transpose_bf16(lora.read_u16_bf16(kA)))
            w.write_tensor(s + i * 2 + 1, transpose_bf16(lora.read_u16_bf16(kB)))
    lora.close()
    print(f"  LoRA packed ({w.cursor / (1024**3):.2f} GiB so far, {time.time()-t0:.1f}s)", flush=True)

    # 4. AlphaVAE 4-channel RGBA (F32)
    print("[4/4] Packing AlphaVAE 4-ch RGBA (F32)...", flush=True)
    vae = SafetensorsReader(alpha_dir / "vae" / "diffusion_pytorch_model.safetensors")
    w.write_tensor(VAE_BN_MEAN, vae.read_f32("bn.running_mean"))
    w.write_tensor(VAE_BN_VAR, vae.read_f32("bn.running_var"))
    w.write_tensor(VAE_ENC_CONV_IN_W, vae.read_f32("encoder.conv_in.weight"))
    w.write_tensor(VAE_ENC_CONV_IN_B, vae.read_f32("encoder.conv_in.bias"))
    for b in range(4):
        s = VAE_ENC_DOWN_BASE + b * 22
        pack_vae_resnet(w, vae, f"encoder.down_blocks.{b}.resnets.0", s + 0)
        pack_vae_resnet(w, vae, f"encoder.down_blocks.{b}.resnets.1", s + 10)
        if b < 3:
            w.write_tensor(s + 20, vae.read_f32(f"encoder.down_blocks.{b}.downsamplers.0.conv.weight"))
            w.write_tensor(s + 21, vae.read_f32(f"encoder.down_blocks.{b}.downsamplers.0.conv.bias"))
    pack_vae_mid(w, vae, "encoder.mid_block", VAE_ENC_MID_BASE)
    w.write_tensor(VAE_ENC_NORM_OUT_W, vae.read_f32("encoder.conv_norm_out.weight"))
    w.write_tensor(VAE_ENC_NORM_OUT_B, vae.read_f32("encoder.conv_norm_out.bias"))
    w.write_tensor(VAE_ENC_CONV_OUT_W, vae.read_f32("encoder.conv_out.weight"))
    w.write_tensor(VAE_ENC_CONV_OUT_B, vae.read_f32("encoder.conv_out.bias"))
    w.write_tensor(VAE_QUANT_CONV_W, vae.read_f32("quant_conv.weight"))
    w.write_tensor(VAE_QUANT_CONV_B, vae.read_f32("quant_conv.bias"))

    w.write_tensor(VAE_POST_QUANT_W, vae.read_f32("post_quant_conv.weight"))
    w.write_tensor(VAE_POST_QUANT_B, vae.read_f32("post_quant_conv.bias"))
    w.write_tensor(VAE_DEC_CONV_IN_W, vae.read_f32("decoder.conv_in.weight"))
    w.write_tensor(VAE_DEC_CONV_IN_B, vae.read_f32("decoder.conv_in.bias"))
    pack_vae_mid(w, vae, "decoder.mid_block", VAE_DEC_MID_BASE)
    for b in range(4):
        s = VAE_DEC_UP_BASE + b * 32
        pack_vae_resnet(w, vae, f"decoder.up_blocks.{b}.resnets.0", s + 0)
        pack_vae_resnet(w, vae, f"decoder.up_blocks.{b}.resnets.1", s + 10)
        pack_vae_resnet(w, vae, f"decoder.up_blocks.{b}.resnets.2", s + 20)
        if b < 3:
            w.write_tensor(s + 30, vae.read_f32(f"decoder.up_blocks.{b}.upsamplers.0.conv.weight"))
            w.write_tensor(s + 31, vae.read_f32(f"decoder.up_blocks.{b}.upsamplers.0.conv.bias"))
    w.write_tensor(VAE_DEC_NORM_OUT_W, vae.read_f32("decoder.conv_norm_out.weight"))
    w.write_tensor(VAE_DEC_NORM_OUT_B, vae.read_f32("decoder.conv_norm_out.bias"))
    w.write_tensor(VAE_DEC_CONV_OUT_W, vae.read_f32("decoder.conv_out.weight"))
    w.write_tensor(VAE_DEC_CONV_OUT_B, vae.read_f32("decoder.conv_out.bias"))
    vae.close()

    total = w.finalize()
    used = sum(1 for o in w.offsets if o != 0)
    print(f"DONE: {out_path} ({total / (1024**3):.2f} GiB, {used} tensors) in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

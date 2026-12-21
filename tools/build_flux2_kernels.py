#!/usr/bin/env python3
"""Compile all 14 FLUX.2-klein-4B + Qwen3-4B + AlphaVAE Xe2-HPG (`bmg_g31` / `bmg_g21`) kernels
via `ocloc` with the hard ZEBin v1.73 zero-spill, exact GRF, <=32 B inline payload, single-.text gate.

Usage:
    ./tools/build_flux2_kernels.py --ssh <build-host> --out-dir /tmp/b70-flux2-fw
    ./tools/build_flux2_kernels.py --ssh <build-host> --device bmg_g21 --out-dir /tmp/b60-flux2-fw
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

BASE_OPTS = (
    "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt "
    "-cl-intel-greater-than-4GB-buffer-required"
)

# (kernel_stem, ocloc_options, expected_grf_count, expected_has_dpas)
FLUX2_KERNELS: list[tuple[str, str, int, bool]] = [
    (
        "flux2_gemm_bf16",
        f"{BASE_OPTS} -cl-intel-256-GRF-per-thread -ze-opt-large-register-file",
        256,
        True,
    ),
    (
        "flux2_gemm_bf16_256",
        f"{BASE_OPTS} -cl-intel-256-GRF-per-thread -ze-opt-large-register-file",
        256,
        True,
    ),
    (
        "flux2_gemm_w8a8_256",
        f"{BASE_OPTS} -cl-intel-256-GRF-per-thread -ze-opt-large-register-file",
        256,
        True,
    ),
    ("flux2_quant_i8", BASE_OPTS, 128, False),
    ("flux2_rmsnorm_bf16", BASE_OPTS, 128, False),
    ("flux2_rope_1d_bf16", BASE_OPTS, 128, False),
    ("flux2_rope_4d_bf16", BASE_OPTS, 128, False),
    (
        "flux2_flash_attn_bf16",
        f"{BASE_OPTS} -cl-intel-256-GRF-per-thread -ze-opt-large-register-file",
        256,
        True,
    ),
    ("flux2_adaln_mod_bf16", BASE_OPTS, 128, False),
    ("flux2_swiglu_bf16", BASE_OPTS, 128, False),
    ("flux2_elem_ops", BASE_OPTS, 128, False),
    ("vae_gn_silu_f32", BASE_OPTS, 128, False),
    ("vae_conv2d_f32", BASE_OPTS, 128, False),
    (
        "vae_spatial_f32",
        f"{BASE_OPTS} -cl-intel-256-GRF-per-thread -ze-opt-large-register-file",
        256,
        False,
    ),
]


def parse_zebin_info(blob: bytes) -> dict[str, object]:
    if len(blob) < 64 or blob[:4] != b"\x7fELF":
        raise ValueError("not an ELF64 ZEBin")
    e_machine = struct.unpack_from("<H", blob, 18)[0]
    if e_machine != 0xCD:
        raise ValueError(f"unexpected e_machine={e_machine:#x}")
    shoff = struct.unpack_from("<Q", blob, 40)[0]
    shent, shnum, shstr = struct.unpack_from("<HHH", blob, 58)

    def sh(idx: int) -> tuple[int, ...]:
        return struct.unpack_from("<IIQQQQIIQQ", blob, shoff + idx * shent)

    _, _, _, _, soff, ssz, _, _, _, _ = sh(shstr)
    strtab = blob[soff : soff + ssz]

    isa_bytes = 0
    text_sections: list[str] = []
    ze_info_text = ""
    for i in range(shnum):
        nm, _, _, _, off, sz, _, _, _, _ = sh(i)
        name = strtab[nm : strtab.find(b"\0", nm)].decode("ascii", errors="replace")
        if name.startswith(".text."):
            text_sections.append(name)
            if isa_bytes == 0:
                isa_bytes = sz
        elif name == ".ze_info":
            ze_info_text = blob[off : off + sz].decode("utf-8", errors="replace")

    def find_int(key: str, default: int = 0) -> int:
        m = re.search(rf"^\s*{key}:\s*(\d+)", ze_info_text, re.MULTILINE)
        return int(m.group(1)) if m else default

    def find_bool(key: str) -> bool:
        m = re.search(rf"^\s*{key}:\s*(true|1)\b", ze_info_text, re.MULTILINE)
        return bool(m)

    spill = max(find_int("spill_size"), find_int("spill_mem_size"))
    scratch = 0
    in_ptmb = False
    is_scratch = False
    for ln in ze_info_text.splitlines():
        s = ln.strip().lstrip("-").strip()
        if s.startswith("per_thread_memory_buffers:"):
            in_ptmb = True
            is_scratch = False
        elif s.startswith(("execution_env:", "payload_arguments:", "user_attributes:", "kernels_misc_info:")):
            in_ptmb = False
            is_scratch = False
        elif in_ptmb and s.startswith("type:"):
            is_scratch = "scratch" in s
        elif in_ptmb and is_scratch and s.startswith("size:"):
            m = re.search(r"(\d+)", s)
            if m:
                scratch = max(scratch, int(m.group(1)))

    # Detect implicit args AND per_thread_payload_arguments local_id (CcsRuntime runs Emit Local = 0!)
    implicit_args = re.findall(r"arg_type:\s*(implicit_\w+|local_id)", ze_info_text)

    return {
        "isa_bytes": isa_bytes,
        "text_sections": text_sections,
        "grf_count": find_int("grf_count"),
        "simd_size": find_int("simd_size"),
        "slm_size": find_int("slm_size"),
        "spill_size": spill,
        "scratch_size": scratch,
        "barrier_count": find_int("barrier_count"),
        "inline_bytes": find_int("inline_data_payload_size"),
        "has_dpas": find_bool("has_dpas"),
        "implicit_args": implicit_args,
    }


def _assert_no_ocloc_spill_log(name: str, out: str, err: str) -> None:
    combined = f"{out}\n{err}"
    m = re.search(r"(Spill memory used\s*=\s*[1-9]\d*|spilled around)", combined, re.IGNORECASE)
    if m:
        raise RuntimeError(f"{name}: ocloc reported hidden register spill ({m.group(0)})")


def compile_one(
    cl_path: Path, opts: str, out_bin: Path, ssh_host: str | None, device: str
) -> None:
    if ssh_host:
        stem = cl_path.stem
        remote_cl = f"/tmp/b70_f2_{stem}.cl"
        remote_out = f"/tmp/b70_f2_{stem}"
        subprocess.run(["scp", "-q", str(cl_path), f"{ssh_host}:{remote_cl}"], check=True)
        cmd = (
            f"ocloc compile -file {remote_cl} -device {device} "
            f"-options '{opts}' -output {remote_out} -output_no_suffix && "
            f"rm -f {remote_cl} {remote_out}.gen {remote_out}.spv {remote_out}.dbg"
        )
        r = subprocess.run(["ssh", ssh_host, cmd], check=True, capture_output=True, text=True)
        _assert_no_ocloc_spill_log(cl_path.name, r.stdout, r.stderr)
        subprocess.run(["scp", "-q", f"{ssh_host}:{remote_out}.bin", str(out_bin)], check=True)
        subprocess.run(["ssh", ssh_host, f"rm -f {remote_out}.bin"], check=True)
    else:
        with tempfile.TemporaryDirectory() as td:
            out_stem = Path(td) / cl_path.stem
            r = subprocess.run(
                [
                    "ocloc",
                    "compile",
                    "-file",
                    str(cl_path),
                    "-device",
                    device,
                    "-options",
                    opts,
                    "-output",
                    str(out_stem),
                    "-output_no_suffix",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            _assert_no_ocloc_spill_log(cl_path.name, r.stdout, r.stderr)
            shutil.copy2(f"{out_stem}.bin", out_bin)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ssh", default=None, help="Compile remotely via SSH host with ocloc")
    ap.add_argument(
        "--device",
        default="bmg_g31",
        help="ocloc target device (default: bmg_g31; use bmg_g21 for Arc Pro B60/B50/B580)",
    )
    ap.add_argument("--out-dir", required=True, help="Output directory for verified ZEBin .bin files")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent
    kdir = repo / "kernels" / "flux2"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    failed = False
    print(f"{'KERNEL':24s} {'ISA':>7s} {'GRF':>4s} {'SIMD':>4s} {'SLM':>5s} {'SPILL':>5s} {'SCR':>5s} {'INL':>4s} {'DPAS':>5s} {'IMPL':>4s}")
    for stem, opts, exp_grf, exp_dpas in FLUX2_KERNELS:
        cl_path = kdir / f"{stem}.cl"
        out_bin = out_dir / f"{stem}.bin"
        compile_one(cl_path, opts, out_bin, args.ssh, args.device)
        info = parse_zebin_info(out_bin.read_bytes())
        print(
            f"{stem:24s} {info['isa_bytes']:7d} {info['grf_count']:4d} {info['simd_size']:4d} "
            f"{info['slm_size']:5d} {info['spill_size']:5d} {info['scratch_size']:5d} "
            f"{info['inline_bytes']:4d} {str(info['has_dpas']):>5s} {len(info['implicit_args']):4d}"
        )
        errs = []
        if len(info["text_sections"]) != 1:
            errs.append(f"text_sections={info['text_sections']}")
        if info["spill_size"] != 0 or info["scratch_size"] != 0:
            errs.append(f"spill={info['spill_size']} scratch={info['scratch_size']}")
        if info["grf_count"] != exp_grf:
            errs.append(f"grf={info['grf_count']} != {exp_grf}")
        if info["has_dpas"] != exp_dpas:
            errs.append(f"has_dpas={info['has_dpas']} != {exp_dpas}")
        if info["inline_bytes"] > 32:
            errs.append(f"inline={info['inline_bytes']} > 32")
        if info["implicit_args"]:
            errs.append(f"implicit={info['implicit_args']}")
        if errs:
            print(f"  FAIL {stem}: {', '.join(errs)}", file=sys.stderr)
            failed = True

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

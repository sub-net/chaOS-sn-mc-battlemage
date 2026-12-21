#!/usr/bin/env python3
"""Compile Battlemage (Xe2-HPG / BMG-G31) OpenCL kernels via `ocloc` with a hard 0-spill `.ze_info` gate.

Usage:
    ./tools/build_kernels.py --out-dir /tmp/b70-kernels
    ./tools/build_kernels.py --ssh gpu04 --out-dir /tmp/b70-kernels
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
KERNELS: list[tuple[str, str, int, bool]] = [
    ("vecadd", BASE_OPTS, 128, False),
    ("eco_step", BASE_OPTS, 128, False),
    ("ai_flow", BASE_OPTS, 128, False),
    (
        "xmx_gemm",
        f"{BASE_OPTS} -cl-intel-256-GRF-per-thread -ze-opt-large-register-file",
        256,
        True,
    ),
    ("rmsnorm_rope", BASE_OPTS, 128, False),
    ("w8a16_gemv", BASE_OPTS, 128, True),
    ("w8a16_gate_up", BASE_OPTS, 128, True),
    ("w4a16_gemv", BASE_OPTS, 128, True),
    ("flash_attn_decode", BASE_OPTS, 128, False),
    ("flash_attn_splitk_part", BASE_OPTS, 128, False),
    ("flash_attn_splitk_reduce", BASE_OPTS, 128, False),
    ("voxel_los", BASE_OPTS, 128, False),
    ("combat_net", BASE_OPTS, 128, False),
]


def audit_macro_self_shadowing(cl_path: Path) -> None:
    """Catch OpenCL macro self-shadowing UB (`type var = (var);`) after C preprocessing."""
    if not shutil.which("gcc"):
        return
    r = subprocess.run(
        ["gcc", "-E", "-P", "-x", "c", str(cl_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    hits = re.findall(
        r"\b(?:const\s+)?(?:int|uint|long|ulong|float|ushort|short|char|uchar|half|bool)\s+"
        r"([A-Za-z_]\w*)\s*=\s*\(?\s*\1\s*\)?\s*[;,]",
        r.stdout,
    )
    if hits:
        raise ValueError(f"{cl_path.name}: OpenCL macro self-shadowing UB detected: {hits}")


def parse_zebin_info(blob: bytes) -> dict[str, object]:
    if len(blob) < 64 or blob[:4] != b"\x7fELF":
        raise ValueError("not an ELF64 ZEBin")
    e_machine = struct.unpack_from("<H", blob, 18)[0]
    if e_machine != 0xCD:
        raise ValueError(f"unexpected e_machine={e_machine:#x} (expected 0xcd EM_INTELGT)")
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

    wg_m = re.search(r"^\s*required_work_group_size:\s*\[([^\]]+)\]", ze_info_text, re.MULTILINE)
    req_wg = wg_m.group(1).strip() if wg_m else "-"

    # ocloc ZEBin v1.73+ emits `spill_size:` under `execution_env:` and `type: scratch` / `size:`
    # under `per_thread_memory_buffers:`; legacy builds used `spill_mem_size:`. Check all three.
    spill_size = max(find_int("spill_size", 0), find_int("spill_mem_size", 0))
    scratch_m = re.search(
        r"per_thread_memory_buffers:.*?type:\s*scratch\b.*?size:\s*(\d+)",
        ze_info_text,
        re.S,
    )
    scratch_size = int(scratch_m.group(1)) if scratch_m else 0
    spill_total = max(spill_size, scratch_size)

    implicit_args = re.findall(r"arg_type:\s*implicit_\w+", ze_info_text)

    return {
        "isa_bytes": isa_bytes,
        "grf_count": find_int("grf_count", 128),
        "simd_size": find_int("simd_size", 0),
        "slm_size": find_int("slm_size", 0),
        "spill_size": spill_total,
        "private_mem_size": find_int("private_mem_size", 0),
        "has_dpas": find_bool("has_dpas"),
        "inline_bytes": find_int("inline_data_payload_size", 0),
        "req_wg": req_wg,
        "implicit_args": implicit_args,
        "text_sections": text_sections,
    }


def _assert_no_ocloc_spill_log(name: str, out: str, err: str) -> None:
    """Reject hidden IGC/ESIMD spills reported only in ocloc stdout/stderr (`XE2_BMG_HARDWARE_LAWS`)."""
    combined = f"{out}\n{err}"
    m = re.search(r"(Spill memory used\s*=\s*[1-9]\d*|spilled around)", combined, re.IGNORECASE)
    if m:
        raise RuntimeError(f"{name}: ocloc reported hidden register spill ({m.group(0)})")


def compile_local(src: Path, dst_bin: Path, opts: str, device: str) -> None:
    out_prefix = str(dst_bin.with_suffix(""))
    cmd = [
        "ocloc",
        "compile",
        "-file",
        str(src),
        "-device",
        device,
        "-options",
        opts,
        "-output",
        out_prefix,
        "-output_no_suffix",
    ]
    r = subprocess.run(cmd, check=True, capture_output=True, text=True)
    _assert_no_ocloc_spill_log(src.name, r.stdout, r.stderr)
    # `ocloc -output_no_suffix` appends `.bin` when given a prefix without `.bin`.
    if not dst_bin.exists():
        raise FileNotFoundError(f"expected compiled ZEBin at {dst_bin}")


def compile_remote(host: str, src: Path, dst_bin: Path, opts: str, device: str) -> None:
    remote_dir = f"/tmp/b70-ocloc-{os.getpid()}"
    remote_cl = f"{remote_dir}/{src.name}"
    remote_out = f"{remote_dir}/{src.stem}"
    remote_bin = f"{remote_out}.bin"
    subprocess.run(["ssh", host, f"mkdir -p {remote_dir}"], check=True)
    try:
        subprocess.run(["scp", "-q", str(src), f"{host}:{remote_cl}"], check=True)
        r = subprocess.run(
            [
                "ssh",
                host,
                f"ocloc compile -file {remote_cl} -device {device} -options '{opts}' -output {remote_out} -output_no_suffix",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        _assert_no_ocloc_spill_log(src.name, r.stdout, r.stderr)
        subprocess.run(["scp", "-q", f"{host}:{remote_bin}", str(dst_bin)], check=True)
    finally:
        subprocess.run(["ssh", host, f"rm -rf {remote_dir}"], check=False)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", required=True, help="Output directory for compiled *.bin ZEBins")
    ap.add_argument(
        "--device",
        default="bmg_g31",
        help="ocloc target device (default: bmg_g31; use bmg_g21 for Arc Pro B60/B50/B580)",
    )
    ap.add_argument("--ssh", default="", help="Optional remote host with ocloc (e.g. gpu04)")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    kernels_dir = repo_root / "kernels"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    failed = False
    print(f"{'kernel':<18} {'isa_B':>7} {'grf':>4} {'simd':>4} {'slm_B':>6} {'spill':>6} {'dpas':>5} {'inline':>6}  req_wg")
    for name, opts, exp_grf, exp_dpas in KERNELS:
        src = kernels_dir / f"{name}.cl"
        dst = out_dir / f"{name}.bin"
        audit_macro_self_shadowing(src)
        if args.ssh:
            compile_remote(args.ssh, src, dst, opts, args.device)
        else:
            compile_local(src, dst, opts, args.device)

        info = parse_zebin_info(dst.read_bytes())
        print(
            f"{name:<18} {info['isa_bytes']:>7} {info['grf_count']:>4} {info['simd_size']:>4} "
            f"{info['slm_size']:>6} {info['spill_size']:>6} {str(info['has_dpas']):>5} "
            f"{info['inline_bytes']:>6}  [{info['req_wg']}]"
        )
        if int(info["spill_size"]) > 0:
            print(f"ERROR: {name} has register spills ({info['spill_size']} B)!", file=sys.stderr)
            failed = True
        if int(info["grf_count"]) != exp_grf:
            print(
                f"ERROR: {name} compiled at {info['grf_count']} GRF (expected {exp_grf})!",
                file=sys.stderr,
            )
            failed = True
        if bool(info["has_dpas"]) != exp_dpas:
            print(
                f"ERROR: {name} has_dpas={info['has_dpas']} (expected {exp_dpas})!",
                file=sys.stderr,
            )
            failed = True
        if int(info["inline_bytes"]) > 32:
            print(
                f"ERROR: {name} inline_data_payload_size={info['inline_bytes']} > 32 B!",
                file=sys.stderr,
            )
            failed = True
        if info["implicit_args"]:
            print(
                f"ERROR: {name} requires unsupported implicit payload args: {info['implicit_args']}!",
                file=sys.stderr,
            )
            failed = True
        if len(info["text_sections"]) != 1:
            print(
                f"ERROR: {name} must be a single self-contained .text section (got {info['text_sections']})!",
                file=sys.stderr,
            )
            failed = True

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

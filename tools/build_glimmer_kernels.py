#!/usr/bin/env python3
"""Compile and verify all 79 Muse-Glimmer 1.5 Xe2-HPG (`bmg_g21` / `bmg_g31`) OpenCL kernels
via `ocloc` with the hard ZEBin v1.73 zero-spill, exact GRF, <=32 B inline payload, single-.text,
and zero-implicit-args gate.

Usage:
    ./tools/build_glimmer_kernels.py --ssh root@gpu04.corp.sub-net.at --device bmg_g31 --out-dir /tmp/b70-glimmer-fw
    ./tools/build_glimmer_kernels.py --ssh root@gpu04.corp.sub-net.at --device bmg_g21 --out-dir /tmp/b60-glimmer-fw
"""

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
LARGE_GRF_OPTS = BASE_OPTS + " -cl-intel-256-GRF-per-thread -ze-opt-large-register-file"

# (name, ocloc_opts, expected_grf, expect_dpas)
KERNELS: list[tuple[str, str, int, bool]] = [
    ("gl_embed_lookup", BASE_OPTS, 128, False),
    ("gl_rms_norm", BASE_OPTS, 128, False),
    ("gl_post_add_pre_norm", BASE_OPTS, 128, False),
    ("gl_nvfp4_matvec", BASE_OPTS, 128, False),
    ("gl_nvfp4_gate_up_swiglu", BASE_OPTS, 128, False),
    ("gl_nvfp4_gemm_prefill", LARGE_GRF_OPTS, 256, True),
    ("gl_nvfp4_gemm_prefill_256", LARGE_GRF_OPTS, 256, True),
    ("gl_swiglu", BASE_OPTS, 128, False),
    ("gl_qk_norm_rope_kv", BASE_OPTS, 128, False),
    ("gl_gqa_splitk_part", BASE_OPTS, 128, False),
    ("gl_gqa_reduce_gate", BASE_OPTS, 128, False),
    ("gl_gqa_prefill", BASE_OPTS, 128, False),
    ("gl_lm_head_part", BASE_OPTS, 128, False),
    ("gl_lm_head_reduce", BASE_OPTS, 128, False),
    ("gl_nvfp4_gemm_m16", BASE_OPTS, 128, True),
    ("gl_df_tap_copy", BASE_OPTS, 128, False),
    ("gl_df_conv2_proj_pre", BASE_OPTS, 128, True),
    ("gl_df_conv2_apply", BASE_OPTS, 128, False),
    ("gl_df_conv2_post_add_norm", BASE_OPTS, 128, False),
    ("gl_df_qk_rope_ring", BASE_OPTS, 128, False),
    ("gl_df_window_gqa", BASE_OPTS, 128, True),
    ("gl_lm_head_m16_part", BASE_OPTS, 128, True),
    ("gl_lm_head_m16_reduce", BASE_OPTS, 128, False),
    ("gl_df_hidden_proj", BASE_OPTS, 128, False),
    ("gl_df_pair_scores", BASE_OPTS, 128, False),
    ("gl_df_select_walk", BASE_OPTS, 128, False),
    ("gl_f32_to_f16", BASE_OPTS, 128, False),
    ("gl_nvfp4_m16_gate_up_swiglu", BASE_OPTS, 128, True),
    ("gl_repack_nvfp4_tile16", BASE_OPTS, 128, False),
    ("gl_nvfp4_gemm_m16_256", BASE_OPTS, 128, True),
    ("gl_gqa_m16_xmx", BASE_OPTS, 128, True),
    ("gl_gqa_m128_xmx", LARGE_GRF_OPTS, 256, True),
    ("gl_nvfp4_prefill_gate_up_swiglu", LARGE_GRF_OPTS, 256, True),
]

# 46 GSQ-RCO (`CHGL3RCO`) kernels: (out_name, src_stem, extra_opts, exp_grf, exp_dpas)
RCO_KERNELS: list[tuple[str, str, str, int, bool]] = [
    ("gl_embed_bf16", "gl_embed_bf16", BASE_OPTS, 128, False),
    *[
        (f"gl_ggml_matvec_q{q}", "gl_ggml_matvec", f"{BASE_OPTS} -DQTYPE={q}", 128, False)
        for q in range(13)
    ],
    *[
        (f"gl_ggml_m16_q{q}", "gl_ggml_m16", f"{BASE_OPTS} -DQTYPE={q}", 128, True)
        for q in range(13)
    ],
    *[
        (f"gl_ggml_m64_q{q}", "gl_ggml_m16", f"{LARGE_GRF_OPTS} -DQTYPE={q} -DGGML_M64", 256, True)
        for q in range(13)
    ],
    ("gl_ggml_lm_head_iq4xs", "gl_ggml_lm_head_iq4xs", f"{BASE_OPTS} -DQTYPE=2", 128, False),
    ("gl_ggml_lm_head_m16_iq4xs", "gl_ggml_lm_head_m16_iq4xs", f"{BASE_OPTS} -DQTYPE=2", 128, True),
    ("gl_rco_lm_iq4xs_to_q2", "gl_rco_lm_iq4xs_to_q2", f"{LARGE_GRF_OPTS} -DQTYPE=2", 256, False),
    ("gl_rco_lm_q2_screen_b1", "gl_rco_lm_q2_screen_b1", BASE_OPTS, 128, False),
    ("gl_rco_lm_q2_screen_m16", "gl_rco_lm_q2_screen_m16", BASE_OPTS, 128, True),
    ("gl_rco_lm_rescore_iq4xs", "gl_rco_lm_rescore_iq4xs", f"{BASE_OPTS} -DQTYPE=2", 128, False),
]


def audit_macro_self_shadowing(cl_path: Path) -> None:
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

    spill = max(find_int("spill_size"), find_int("spill_mem_size"))
    scratch = 0
    in_ptmb = False
    is_scratch = False
    for line in ze_info_text.splitlines():
        s = line.strip()
        if s.startswith("per_thread_memory_buffers:"):
            in_ptmb = True
            is_scratch = False
        elif in_ptmb and not line.startswith(" "):
            in_ptmb = False
        elif in_ptmb and s.startswith("- type:"):
            is_scratch = "scratch" in s
        elif in_ptmb and is_scratch and s.startswith("size:"):
            m = re.search(r"(\d+)", s)
            if m:
                scratch = max(scratch, int(m.group(1)))

    implicit_args = re.findall(r"arg_type:\s*(implicit_\w+|local_id)", ze_info_text)

    return {
        "isa_bytes": isa_bytes,
        "text_sections": text_sections,
        "grf_count": find_int("grf_count", 128),
        "simd_size": find_int("simd_size", 0),
        "slm_size": find_int("slm_size", 0),
        "spill_size": spill,
        "scratch_size": scratch,
        "inline_bytes": find_int("inline_data_payload_size", 0),
        "has_dpas": find_bool("has_dpas"),
        "implicit_args": implicit_args,
    }


def _assert_no_ocloc_spill_log(name: str, out: str, err: str) -> None:
    combined = f"{out}\n{err}"
    m = re.search(r"(Spill memory used\s*=\s*[1-9]\d*|spilled around)", combined, re.IGNORECASE)
    if m:
        raise RuntimeError(f"{name}: ocloc reported hidden register spill ({m.group(0)})")


def compile_one(
    cl_path: Path, opts: str, out_bin: Path, ssh_host: str | None, device: str, out_name: str, remote_inc_dir: str | None = None
) -> None:
    if ssh_host:
        remote_cl = f"/tmp/b70_gl_{os.getpid()}_{out_name}.cl"
        remote_out = f"/tmp/b70_gl_{os.getpid()}_{out_name}"
        subprocess.run(["scp", "-q", str(cl_path), f"{ssh_host}:{remote_cl}"], check=True)
        inc_opt = f" -I{remote_inc_dir}" if remote_inc_dir else ""
        cmd = (
            f"ocloc compile -file {remote_cl} -device {device} "
            f"-options '{opts}{inc_opt}' -output {remote_out} -output_no_suffix && "
            f"rm -f {remote_cl} {remote_out}.gen {remote_out}.spv {remote_out}.dbg"
        )
        r = subprocess.run(["ssh", ssh_host, cmd], check=False, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"{out_name}: ocloc failed:\n{r.stdout}\n{r.stderr}")
        _assert_no_ocloc_spill_log(out_name, r.stdout, r.stderr)
        subprocess.run(["scp", "-q", f"{ssh_host}:{remote_out}.bin", str(out_bin)], check=True)
        subprocess.run(["ssh", ssh_host, f"rm -f {remote_out}.bin"], check=True)
    else:
        with tempfile.TemporaryDirectory() as td:
            out_stem = Path(td) / out_name
            inc_opt = f" -I{cl_path.parent}"
            r = subprocess.run(
                [
                    "ocloc",
                    "compile",
                    "-file",
                    str(cl_path),
                    "-device",
                    device,
                    "-options",
                    f"{opts}{inc_opt}",
                    "-output",
                    str(out_stem),
                    "-output_no_suffix",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            if r.returncode != 0:
                raise RuntimeError(f"{out_name}: ocloc failed:\n{r.stdout}\n{r.stderr}")
            _assert_no_ocloc_spill_log(out_name, r.stdout, r.stderr)
            shutil.copy2(f"{out_stem}.bin", out_bin)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ssh", default=None, help="Compile remotely via SSH host with ocloc")
    ap.add_argument(
        "--device",
        default="bmg_g31",
        help="ocloc target device (default: bmg_g31; use bmg_g21 for Arc Pro B60)",
    )
    ap.add_argument("--out-dir", required=True, help="Output directory for verified ZEBin .bin files")
    ap.add_argument("--rco-only", action="store_true", help="Compile only the 46 GSQ-RCO GGML + Q2-LM kernels")
    ap.add_argument("--nvfp4-only", action="store_true", help="Compile only the 33 NVFP4 + shared attention kernels")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    kdir = repo_root / "kernels" / "glimmer"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, str, str, int, bool]] = []
    if not args.rco_only:
        jobs.extend([(n, n, opts, grf, dpas) for (n, opts, grf, dpas) in KERNELS])
    if not args.nvfp4_only:
        jobs.extend(RCO_KERNELS)

    remote_inc_dir: str | None = None
    if args.ssh:
        remote_inc_dir = f"/tmp/b70_gl_inc_{os.getpid()}"
        subprocess.run(["ssh", args.ssh, f"mkdir -p {remote_inc_dir}"], check=True)
        for hdr in kdir.glob("*.h"):
            subprocess.run(["scp", "-q", str(hdr), f"{args.ssh}:{remote_inc_dir}/{hdr.name}"], check=True)

    print(
        f"{'KERNEL':<28} {'ISA':>6} {'GRF':>4} {'SIMD':>4} {'SLM':>5} "
        f"{'SPILL':>5} {'SCR':>5} {'INL':>4} {'DPAS':>5} {'IMPL':>4}"
    )
    failed = False
    try:
        for out_name, src_stem, opts, exp_grf, exp_dpas in jobs:
            cl_path = kdir / f"{src_stem}.cl"
            if src_stem == out_name:
                audit_macro_self_shadowing(cl_path)
            out_bin = out_dir / f"{out_name}.bin"
            try:
                compile_one(cl_path, opts, out_bin, args.ssh, args.device, out_name, remote_inc_dir)
                info = parse_zebin_info(out_bin.read_bytes())
            except Exception as e:
                print(f"  FAIL {out_name}: {e}", file=sys.stderr)
                failed = True
                continue
            print(
                f"{out_name:<28} {info['isa_bytes']:6d} {info['grf_count']:4d} {info['simd_size']:4d} "
                f"{info['slm_size']:5d} {info['spill_size']:5d} {info['scratch_size']:5d} "
                f"{info['inline_bytes']:4d} {str(info['has_dpas']):>5} {len(info['implicit_args']):4d}",
                flush=True,
            )
            errs = []
            if info["spill_size"] != 0 or info["scratch_size"] != 0:
                errs.append(f"spill={info['spill_size']} scratch={info['scratch_size']}")
            if info["grf_count"] != exp_grf:
                errs.append(f"grf={info['grf_count']} != {exp_grf}")
            if info["inline_bytes"] > 32:
                errs.append(f"inline={info['inline_bytes']} > 32")
            if info["implicit_args"]:
                errs.append(f"implicit_args={info['implicit_args']}")
            if len(info["text_sections"]) != 1:
                errs.append(f"text_sections={info['text_sections']}")
            if exp_dpas and not info["has_dpas"]:
                errs.append("missing DPAS instructions")
            if info["slm_size"] > 32768:
                errs.append(f"slm={info['slm_size']} > 32768 (Xe2 occupancy cliff)")
            if info["isa_bytes"] > 65536:
                errs.append(f"isa={info['isa_bytes']} > 65536 (CcsRuntime 64 KiB slot stride)")
            if errs:
                print(f"  FAIL {out_name}: {'; '.join(errs)}", file=sys.stderr)
                failed = True
    finally:
        if args.ssh and remote_inc_dir:
            subprocess.run(["ssh", args.ssh, f"rm -rf {remote_inc_dir}"], check=False)

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

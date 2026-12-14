#!/usr/bin/env python3
"""
bench_sm120.py — Benchmark runner for zplane-bf16 (Zero-Plane 12+4 BF16 GEMV + KV-cache
and Zero-Plane 24+8 / 28+4 FP32 FusedAdamW).

Builds compiled binaries via `make` if needed and runs cold-L2 benchmarks on either
deterministic synthetic LLM weights or user-supplied raw `.bf16` model weight tensors.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / "build"


def detect_nvcc() -> str:
    env_nvcc = os.environ.get("NVCC")
    if env_nvcc and Path(env_nvcc).exists():
        return env_nvcc
    found = shutil.which("nvcc")
    if found:
        return found
    for cand in [
        "/usr/local/cuda/bin/nvcc",
        "/usr/local/cuda-13.3/bin/nvcc",
        "/usr/local/cuda-13.0/bin/nvcc",
    ]:
        if Path(cand).exists():
            return cand
    raise FileNotFoundError("nvcc not found; pass --nvcc or set NVCC=/path/to/nvcc")


def build_binaries(nvcc: str, sm_arch: str) -> None:
    cmd = ["make", "-C", str(ROOT), f"NVCC={nvcc}", f"SM_ARCH={sm_arch}", "all"]
    subprocess.run(cmd, check=True)


def run_cmd(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, check=True, text=True, capture_output=True)
    return proc.stdout


def parse_gemv_output(text: str) -> list[dict]:
    rows = []
    cur_tensor = ""
    for line in text.splitlines():
        m_hdr = re.match(r"^\[(.+?)\]\s+shape=\[(\d+)\s+x\s+(\d+)\].*128B-zero=([\d.]+)%", line)
        if m_hdr:
            cur_tensor = m_hdr.group(1)
            continue
        m_row = re.match(
            r"^\s+B=(\d+)\s+\|\s+cuBLAS:\s+([\d.]+)\s+us\s+\(([\d.]+)\s+GB/s\)\s+\|"
            r"\s+RAW:\s+([\d.]+)\s+us\s+\|\s+ZP-NOCMP:\s+([\d.]+)\s+us\s+\|"
            r"\s+ZP-COMP:\s+([\d.]+)\s+us\s+\(([\d.]+)\s+GB/s\)\s+\|"
            r"\s+vs cuBLAS:\s+([\d.]+)x\s+\|\s+vs RAW:\s+([\d.]+)x\s+\|\s+diffs=(\d+)",
            line,
        )
        if m_row:
            rows.append(
                {
                    "tensor": cur_tensor,
                    "batch": int(m_row.group(1)),
                    "cublas_us": float(m_row.group(2)),
                    "cublas_gbs": float(m_row.group(3)),
                    "raw_us": float(m_row.group(4)),
                    "zp_nocmp_us": float(m_row.group(5)),
                    "zp_comp_us": float(m_row.group(6)),
                    "zp_comp_gbs": float(m_row.group(7)),
                    "speedup_vs_cublas": float(m_row.group(8)),
                    "speedup_vs_raw": float(m_row.group(9)),
                    "bit_diffs": int(m_row.group(10)),
                }
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Run zplane-bf16 SM120 / Blackwell benchmarks")
    parser.add_argument("--nvcc", default=None, help="Path to nvcc binary")
    parser.add_argument("--arch", default="sm_120", help="CUDA SM architecture (sm_120, sm_103a, sm_100a)")
    parser.add_argument("--weights", default=None, help="Optional raw .bf16 weight file path")
    parser.add_argument("--M", type=int, default=65536, help="M dimension for --weights")
    parser.add_argument("--K", type=int, default=5120, help="K dimension for --weights")
    parser.add_argument("--adamw-mb", type=int, default=512, help="MiB per FP32 tensor for FusedAdamW")
    parser.add_argument("--skip-build", action="store_true", help="Skip make build step")
    parser.add_argument("--json", dest="json_out", default=None, help="Optional path to dump JSON results")
    args = parser.parse_args()

    if not args.skip_build:
        nvcc = args.nvcc or detect_nvcc()
        build_binaries(nvcc, args.arch)

    gemv_cmd = [str(BUILD_DIR / "zplane_bf16_gemv")]
    if args.weights:
        gemv_cmd += ["--weights", args.weights, "--M", str(args.M), "--K", str(args.K)]
    gemv_out = run_cmd(gemv_cmd)
    print(gemv_out)

    # RD8 Front R C7: >= 100 ms thermal/governor cooldown between heavy benchmark sections so
    # steady-state metrology never lands inside Blackwell's 10 ms post-TDP recovery dead-zone
    # (tau_rec ~= 25 ms SM120 / 38 ms B300).
    time.sleep(0.12)

    adamw_cmd = [str(BUILD_DIR / "zplane_fp32_adamw"), "--mb", str(args.adamw_mb)]
    adamw_out = run_cmd(adamw_cmd)
    print(adamw_out)

    if args.json_out:
        payload = {
            "arch": args.arch,
            "gemv_rows": parse_gemv_output(gemv_out),
            "gemv_raw": gemv_out,
            "adamw_raw": adamw_out,
        }
        Path(args.json_out).write_text(json.dumps(payload, indent=2))
        print(f"Wrote JSON report to {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

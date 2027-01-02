#!/usr/bin/env python3
"""
Read-only MFU (Model FLOPs Utilization) and MBU (Memory Bandwidth Utilization)
reference calculator for AccelMark community submissions.

Formulas (active-parameter basis for MoE):
  MFU_total  = (2 * N_active * total_tok_s) / peak_compute_flops * 100%
  MFU_decode = (2 * N_active * output_tok_s) / peak_compute_flops * 100%
  MBU_b1     = (N_active * bytes_per_param * (1000 / tpot_ms_p50)) / hbm_bw_Bps * 100%

Note:
  - Speculative decoding runs extra draft/verify FLOPs and reads extra draft weights;
    reported MFU/MBU reflects *effective accepted output* utilization relative to the
    target model (so MBU_b1 can legitimately exceed nominal dense single-step efficiency).
  - Does NOT modify any result.json or leaderboard files.
"""

from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import os
import sys
from typing import Any

# (match_substring_lower, label, bf16_tflops_dense, int8_or_fp8_tops, hbm_bw_gbs)
HW_SPECS: list[tuple[str, str, float, float, float]] = [
    ("910b2", "Ascend 910B2 (64GB)", 376.0, 752.0, 1600.0),
    ("910b3", "Ascend 910B3 (64GB)", 313.0, 626.0, 1600.0),
    ("910b1", "Ascend 910B1 (64GB)", 400.0, 800.0, 1600.0),
    ("910b4", "Ascend 910B4 (32GB)", 280.0, 560.0, 1200.0),
    ("h800 pcie", "NVIDIA H800 PCIe (80GB)", 756.0, 1513.0, 2039.0),
    ("h800", "NVIDIA H800 SXM (80GB)", 989.0, 1979.0, 3350.0),
    ("h200", "NVIDIA H200 SXM", 989.0, 1979.0, 4800.0),
    ("h100", "NVIDIA H100 SXM", 989.0, 1979.0, 3350.0),
    ("h20", "NVIDIA H20", 148.0, 296.0, 4000.0),
    ("a800", "NVIDIA A800 SXM4", 312.0, 624.0, 2039.0),
    ("a100", "NVIDIA A100", 312.0, 624.0, 1935.0),
    ("l40s", "NVIDIA L40S", 362.05, 733.0, 864.0),
    ("pro 6000", "NVIDIA RTX PRO 6000 Blackwell", 419.0, 838.0, 1792.0),
    ("6000d", "NVIDIA RTX 6000D", 350.0, 700.0, 1792.0),
    ("5090", "NVIDIA RTX 5090", 209.5, 419.0, 1792.0),
    ("4090", "NVIDIA RTX 4090", 165.2, 330.3, 1008.0),
    ("3090", "NVIDIA RTX 3090", 71.0, 142.0, 936.0),
    ("gb10", "NVIDIA GB10", 90.0, 180.0, 273.0),
    ("s4000", "MTT S4000", 200.0, 400.0, 768.0),
]

# Active parameter count in billions (MoE uses activated params per token).
ACTIVE_PARAMS_B: dict[str, float] = {
    "Qwen/Qwen3-0.6B": 0.60,
    "Qwen/Qwen3.5-0.8B": 0.80,
    "Qwen/Qwen3-8B": 8.19,
    "Qwen/Qwen3-VL-8B-Instruct": 8.19,
    "Qwen/Qwen4-35B-A3B": 3.00,
    "Qwen/Qwen4-35B-A3B-FP8": 3.00,
    "Qwen/Qwen3-30B-A3B": 3.30,
    "Qwen/Qwen3-32B": 32.80,
    "Qwen/Qwen3.8-27B": 27.00,
    "openai/gpt-oss-20b": 3.60,
    "meta-llama/Meta-Llama-3-8B-Instruct": 8.03,
    "meta-llama/Llama-3.1-8B-Instruct": 8.03,
    "google/gemma-3-1b-it": 1.00,
    "google/gemma-3-12b-it": 12.19,
    "Qwen/Qwen2.5-VL-7B-Instruct": 8.29,
}


def resolve_hw_spec(submission_name: str, result: dict[str, Any]) -> tuple[str, float, float, float] | None:
    hw = result.get("hardware") or {}
    chip_v1 = result.get("chip") or {}
    chip_legacy = hw.get("chip") or {}
    haystack = " ".join(
        str(x or "")
        for x in (
            submission_name,
            chip_v1.get("name"),
            hw.get("chip_name"),
            hw.get("gpu_name"),
            chip_legacy.get("model"),
        )
    ).lower()
    for key, label, bf16, int8, bw in HW_SPECS:
        if key in haystack:
            return label, bf16, int8, bw
    return None


def resolve_active_params_b(result: dict[str, Any]) -> float | None:
    model = result.get("model") or {}
    mid = model.get("model_id") or ""
    if mid in ACTIVE_PARAMS_B:
        return ACTIVE_PARAMS_B[mid]
    p = model.get("parameter_count_b")
    if isinstance(p, (int, float)) and p > 0:
        return float(p)
    return None


def infer_effective_precision(result: dict[str, Any], submission_name: str = "") -> tuple[str, str | None]:
    """Infer effective weight precision and quantization hint for MFU/MBU calculation.

    Some HTTP endpoint submissions (e.g. `other_openai_endpoint_1ca16e26`) record
    `model.precision="BF16"` even when the served checkpoint is FP8, Q4_K_M, or MXFP4,
    putting the actual quantization in `software.framework`, `model.model_id`, or the
    submission folder name. Ignore `fp8kv` / `fp8_kv` / `fp8-kv` because that refers
    to KV-cache quantization with BF16 weights.
    """
    model = result.get("model") or {}
    sw = result.get("software") or {}
    prec = str(model.get("precision") or "BF16").upper()
    qmethod = model.get("quantization_method")
    if qmethod or prec != "BF16":
        return prec, qmethod

    haystack = " ".join(
        str(x or "")
        for x in (
            sw.get("framework"),
            model.get("model_id"),
            submission_name,
        )
    ).lower()
    for kv_tag in ("fp8kv", "fp8_kv", "fp8-kv", "kv_fp8", "kv-fp8"):
        haystack = haystack.replace(kv_tag, "")

    if "w4a8" in haystack:
        return "W4A8", "w4a8"
    for w4_tag in ("mxfp4", "q4_k_m", "q4_k_s", "ud-q4", "q4_0", "int4", "w4a16", "awq", "gptq"):
        if w4_tag in haystack:
            return "W4A16", "q4"
    for w8_tag in ("fp8", "w8a8", "q8_0", "int8"):
        if w8_tag in haystack:
            return "FP8", "fp8"
    return prec, qmethod


def bytes_per_param(precision: str, quant_method: str | None = None) -> float:
    p = (precision or "BF16").upper()
    qm = (quant_method or "").lower()
    if p in ("W8A8", "FP8", "INT8"):
        return 1.0
    if p in ("W4A16", "W4A8", "INT4"):
        return 0.5
    if p == "MIXED" and ("w4" in qm or "int4" in qm or "mxfp4" in qm):
        return 0.5
    if p == "FP32":
        return 4.0
    return 2.0


def peak_tflops_for_precision(bf16_tflops: float, int8_tops: float, precision: str, quant_method: str | None = None) -> float:
    p = (precision or "BF16").upper()
    qm = (quant_method or "").lower()
    # W8A8 / FP8 / INT8 (and W4A8 activation-INT8 Cube matmul) use the 8-bit peak.
    if p in ("W8A8", "W4A8", "FP8", "INT8") or (p == "MIXED" and "w4a8" in qm):
        return int8_tops
    return bf16_tflops


def compute_row(result_path: str) -> dict[str, Any] | None:
    sub_name = os.path.basename(os.path.dirname(result_path))
    with open(result_path, encoding="utf-8") as f:
        d = json.load(f)

    spec = resolve_hw_spec(sub_name, d)
    if spec is None:
        return None
    hw_label, bf16_tflops, int8_tops, hbm_bw_gbs = spec

    n_act_b = resolve_active_params_b(d)
    if not n_act_b:
        return None

    model = d.get("model") or {}
    sw = d.get("software") or {}
    prec, qmethod = infer_effective_precision(d, sub_name)
    peak_t = peak_tflops_for_precision(bf16_tflops, int8_tops, prec, qmethod)
    bpp = bytes_per_param(prec, qmethod)

    off = ((d.get("metrics") or {}).get("offline") or {}).get("results_by_concurrency") or []
    best = max(off, key=lambda r: r.get("throughput_tokens_per_sec") or 0.0) if off else {}
    out_s = float(best.get("throughput_tokens_per_sec") or 0.0)
    tot_s = float(best.get("throughput_tokens_per_sec_total") or 0.0)
    best_c = best.get("client_concurrency")
    power_w = best.get("power_watts_avg")

    mfu_tot = (2.0 * n_act_b * 1e9 * tot_s) / (peak_t * 1e12) * 100.0 if tot_s > 0 else None
    mfu_out = (2.0 * n_act_b * 1e9 * out_s) / (peak_t * 1e12) * 100.0 if out_s > 0 else None

    inter = (d.get("metrics") or {}).get("interactive") or {}
    tpot_ms = inter.get("tpot_ms_p50")
    mbu_b1 = ((n_act_b * bpp) * (1000.0 / float(tpot_ms))) / hbm_bw_gbs * 100.0 if tpot_ms and float(tpot_ms) > 0 else None

    onl = (d.get("metrics") or {}).get("online") or {}
    acc = (d.get("accuracy") or {}).get("subset_score")

    return {
        "submission": sub_name,
        "hardware": hw_label,
        "suite": d.get("suite_id") or "",
        "model": model.get("model_id") or "",
        "framework": sw.get("framework") or "",
        "precision": prec,
        "active_params_b": n_act_b,
        "peak_tflops_or_tops": peak_t,
        "hbm_bw_gbs": hbm_bw_gbs,
        "accuracy": acc,
        "best_concurrency": best_c,
        "out_tok_s": round(out_s, 2) if out_s else None,
        "total_tok_s": round(tot_s, 2) if tot_s else None,
        "mfu_total_pct": round(mfu_tot, 2) if mfu_tot is not None else None,
        "mfu_decode_pct": round(mfu_out, 2) if mfu_out is not None else None,
        "inter_tpot_ms_p50": round(float(tpot_ms), 2) if tpot_ms else None,
        "mbu_b1_pct": round(mbu_b1, 1) if mbu_b1 is not None else None,
        "power_watts_avg": round(float(power_w), 2) if power_w else None,
        "max_valid_qps": onl.get("max_valid_qps"),
        "tok_s_per_w": round(out_s / float(power_w), 2) if out_s and power_w and float(power_w) > 0 else None,
    }


def _fmt(v: Any, suffix: str = "") -> str:
    if v is None:
        return "-"
    return f"{v}{suffix}"


def render_markdown(rows: list[dict[str, Any]]) -> str:
    headers = [
        "Submission", "Suite", "Prec", "Acc", "Out/s", "Tot/s",
        "MFU_tot", "MFU_dec", "TPOT(ms)", "MBU_b1", "W", "tok/s/W", "maxQPS",
    ]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        lines.append(
            "| "
            + " | ".join([
                f"`{r['submission']}`",
                r["suite"],
                r["precision"],
                _fmt(r["accuracy"]),
                _fmt(r["out_tok_s"]),
                _fmt(r["total_tok_s"]),
                _fmt(r["mfu_total_pct"], "%"),
                _fmt(r["mfu_decode_pct"], "%"),
                _fmt(r["inter_tpot_ms_p50"]),
                _fmt(r["mbu_b1_pct"], "%"),
                _fmt(r["power_watts_avg"]),
                _fmt(r["tok_s_per_w"]),
                _fmt(r["max_valid_qps"]),
            ])
            + " |"
        )
    return "\n".join(lines)


def render_csv(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return ""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().rstrip()


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute MFU and MBU reference metrics from AccelMark results.")
    parser.add_argument("--results-dir", default="results/community", help="Path to results directory.")
    parser.add_argument("--filter", default="", help="Substring filter on submission directory name.")
    parser.add_argument("--suite", default="", help="Exact or prefix filter on suite_id.")
    parser.add_argument("--all", action="store_true", help="Include all recognized hardware platforms.")
    parser.add_argument("--format", choices=["markdown", "json", "csv"], default="markdown")
    parser.add_argument("--sort-by", choices=["submission", "mfu_total_pct", "mfu_decode_pct", "mbu_b1_pct", "out_tok_s"], default="submission")
    args = parser.parse_args()

    pattern = os.path.join(args.results_dir, "*", "result.json")
    rows: list[dict[str, Any]] = []
    for path in sorted(glob.glob(pattern)):
        row = compute_row(path)
        if row is None:
            continue
        if args.filter and args.filter.lower() not in row["submission"].lower():
            continue
        if args.suite and not row["suite"].startswith(args.suite):
            continue
        if not args.all and not args.filter and not args.suite:
            if "910b" not in row["submission"].lower():
                continue
        rows.append(row)

    if args.sort_by != "submission":
        rows.sort(key=lambda r: (r[args.sort_by] is not None, r[args.sort_by] or 0.0), reverse=True)

    if args.format == "json":
        print(json.dumps(rows, indent=2, ensure_ascii=False))
    elif args.format == "csv":
        print(render_csv(rows))
    else:
        print(render_markdown(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

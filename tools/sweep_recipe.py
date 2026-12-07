#!/usr/bin/env python3
"""
Hyperparameter sweep helper for AccelMark Closed reference & custom runners.

Searches inference engine settings (`max_num_seqs`, `gpu_memory_utilization` /
`mem_fraction_static`, `enforce_eager`) via temporary overrides in
`configs/runner_configs/runner_<id>.yaml` without ever modifying `runner.py`
(keeping content-hash integrity and Closed-division eligibility intact).

Usage:
    # Preview sweep candidates without running GPU inference
    python3 tools/sweep_recipe.py --runner vllm --suite suite_A --model-track qwen3_8b --dry-run

    # Run offline throughput sweep and apply winning params to runner config YAML
    python3 tools/sweep_recipe.py --runner vllm --suite suite_A --model-track qwen3_8b \
        --max-num-seqs 128,256,512 --gpu-mem 0.88,0.92 --apply
"""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from run import resolve_runner_id


def _parse_bool(raw: str) -> bool:
    v = raw.strip().lower()
    if v in ("1", "true", "yes", "y"):
        return True
    if v in ("0", "false", "no", "n"):
        return False
    raise ValueError(f"Invalid boolean value: {raw!r}")


def _parse_csv_ints(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_csv_floats(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_csv_bools(raw: str) -> list[bool]:
    return [_parse_bool(x) for x in raw.split(",") if x.strip()]


SWEEP_PROFILES: dict[str, dict[str, Any]] = {
    "sla": {
        "scenario": "online",
        "goal": "sla",
        "vllm": {
            "max_num_seqs": [32, 64, 128],
            "gpu_mem": [0.88, 0.92],
            "eager": [False],
            "engine_kwargs": [
                {"enable_chunked_prefill": True, "enable_prefix_caching": True, "max_num_batched_tokens": 2048},
                {"enable_chunked_prefill": True, "enable_prefix_caching": True, "max_num_batched_tokens": 4096},
            ],
        },
        "sglang": {
            "gpu_mem": [0.86, 0.90],
            "eager": [False],
            "engine_kwargs": [
                {"chunked_prefill_size": 2048},
                {"chunked_prefill_size": 4096},
            ],
        },
    },
    "throughput": {
        "scenario": "offline",
        "goal": "throughput",
        "vllm": {
            "max_num_seqs": [256, 512],
            "gpu_mem": [0.92, 0.95],
            "eager": [False],
            "engine_kwargs": [
                {"enable_prefix_caching": True, "max_num_batched_tokens": 8192},
                {"enable_prefix_caching": True, "max_num_batched_tokens": 16384},
            ],
        },
        "sglang": {
            "gpu_mem": [0.90, 0.94],
            "eager": [False],
            "engine_kwargs": [{}],
        },
    },
    "low-vram": {
        "scenario": "offline",
        "goal": "throughput",
        "vllm": {
            "max_num_seqs": [16, 32, 64],
            "gpu_mem": [0.80, 0.85],
            "eager": [False, True],
            "engine_kwargs": [
                {"swap_space": 8, "enable_prefix_caching": True},
            ],
        },
        "sglang": {
            "gpu_mem": [0.78, 0.84],
            "eager": [False, True],
            "engine_kwargs": [{}],
        },
    },
    "longctx": {
        "scenario": "offline",
        "goal": "throughput",
        "vllm": {
            "max_num_seqs": [16, 32],
            "gpu_mem": [0.90, 0.94],
            "eager": [False],
            "engine_kwargs": [
                {"enable_chunked_prefill": True, "enable_prefix_caching": True, "max_num_batched_tokens": 4096},
                {"enable_chunked_prefill": True, "enable_prefix_caching": True, "max_num_batched_tokens": 8192},
            ],
        },
        "sglang": {
            "gpu_mem": [0.88, 0.92],
            "eager": [False],
            "engine_kwargs": [
                {"chunked_prefill_size": 4096},
                {"chunked_prefill_size": 8192},
            ],
        },
    },
}


def build_candidates(
    runner_id: str,
    max_num_seqs_list: list[int],
    gpu_mem_list: list[float],
    eager_list: list[bool],
    profile: str = "custom",
) -> list[dict[str, Any]]:
    """Build engine-aware hyperparameter grid dictionaries (with optional environment profile presets)."""
    is_sglang = "sglang" in runner_id.lower()
    candidates: list[dict[str, Any]] = []

    if profile != "custom" and profile in SWEEP_PROFILES:
        preset = SWEEP_PROFILES[profile]["sglang" if is_sglang else "vllm"]
        mem_vals = preset["gpu_mem"]
        eager_vals = preset["eager"]
        ek_vals = preset.get("engine_kwargs") or [{}]
        if is_sglang:
            for mem, eager, ek in itertools.product(mem_vals, eager_vals, ek_vals):
                cand: dict[str, Any] = {
                    "mem_fraction_static": mem,
                    "disable_cuda_graph": eager,
                }
                if ek:
                    cand["engine_kwargs"] = dict(ek)
                candidates.append(cand)
        else:
            seq_vals = preset["max_num_seqs"]
            for seqs, mem, eager, ek in itertools.product(seq_vals, mem_vals, eager_vals, ek_vals):
                cand = {
                    "max_num_seqs": seqs,
                    "gpu_memory_utilization": mem,
                    "enforce_eager": eager,
                }
                if ek:
                    cand["engine_kwargs"] = dict(ek)
                candidates.append(cand)
        return candidates

    if is_sglang:
        for mem, eager in itertools.product(gpu_mem_list, eager_list):
            candidates.append({
                "mem_fraction_static": mem,
                "disable_cuda_graph": eager,
            })
    else:
        for seqs, mem, eager in itertools.product(max_num_seqs_list, gpu_mem_list, eager_list):
            candidates.append({
                "max_num_seqs": seqs,
                "gpu_memory_utilization": mem,
                "enforce_eager": eager,
            })
    return candidates


def _format_yaml_scalar(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    return str(v)


def _dump_simple_yaml(data: dict[str, Any]) -> str:
    """Serialize simple YAML (including nested dicts) without requiring PyYAML if missing."""
    try:
        import yaml
        return yaml.safe_dump(data, sort_keys=False)
    except ImportError:
        lines: list[str] = []
        for k, v in data.items():
            if isinstance(v, dict):
                lines.append(f"{k}:")
                for nk, nv in v.items():
                    lines.append(f"  {nk}: {_format_yaml_scalar(nv)}")
            else:
                lines.append(f"{k}: {_format_yaml_scalar(v)}")
        return "\n".join(lines) + "\n"


def _load_yaml_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        import yaml
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except ImportError:
        return {}


def _extract_score(result: dict[str, Any], scenario: str, goal: str) -> tuple[float, str]:
    metrics = result.get("metrics") or {}
    if scenario == "online" or goal == "sla":
        online = metrics.get("online") or {}
        qps = online.get("max_valid_qps")
        if qps is not None:
            return float(qps), f"{qps} QPS (500ms SLA)"
    off = (metrics.get("offline") or {}).get("results_by_concurrency") or []
    best_tps = max(
        (float(r.get("throughput_tokens_per_sec") or 0) for r in off if not r.get("oom")),
        default=0.0,
    )
    return best_tps, f"{best_tps:.1f} tok/s"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Search inference hyperparameters via runner config YAML.")
    parser.add_argument("--runner", required=True, help="Runner ID, alias (vllm, sglang...), or auto")
    parser.add_argument("--suite", default="suite_A", help="Suite ID (default: suite_A)")
    parser.add_argument("--model-track", default=None, dest="model_track", help="Optional model track slug")
    parser.add_argument("--scenario", default=None, choices=["offline", "online"], help="Sweep objective scenario")
    parser.add_argument("--goal", default=None, choices=["throughput", "sla"], help="Ranking goal (default matches scenario/profile)")
    parser.add_argument("--profile", default="custom", choices=["custom", "sla", "throughput", "low-vram", "longctx"], help="Environment preset grid (overrides manual grid flags unless custom)")
    parser.add_argument("--max-num-seqs", default="64,128,256", help="Comma-separated max_num_seqs values (vLLM)")
    parser.add_argument("--gpu-mem", default="0.88,0.92", help="Comma-separated memory fraction values")
    parser.add_argument("--enforce-eager", default="false", help="Comma-separated eager/disable-cuda-graph booleans")
    parser.add_argument("--tp", type=int, default=None, help="Optional tensor_parallel_size override")
    parser.add_argument("--apply", action="store_true", help="Persist winning config to configs/runner_configs/runner_<id>.yaml")
    parser.add_argument("--save-report", default=None, dest="save_report", help="Optional path to save ranked sweep results as JSON")
    parser.add_argument("--dry-run", action="store_true", help="Print sweep matrix without running inference")
    args = parser.parse_args(argv)

    profile_meta = SWEEP_PROFILES.get(args.profile, {})
    scenario = args.scenario or profile_meta.get("scenario") or "offline"
    goal = args.goal or profile_meta.get("goal") or ("sla" if scenario == "online" else "throughput")
    runner_id, note = resolve_runner_id(args.runner, suite_id=args.suite)
    if note:
        print(f"[INFO] {note}")
    if not runner_id:
        print(f"Error: could not resolve runner {args.runner!r}", file=sys.stderr)
        return 1

    candidates = build_candidates(
        runner_id=runner_id,
        max_num_seqs_list=_parse_csv_ints(args.max_num_seqs),
        gpu_mem_list=_parse_csv_floats(args.gpu_mem),
        eager_list=_parse_csv_bools(args.enforce_eager),
        profile=args.profile,
    )

    cfg_dir = REPO_ROOT / "configs" / "runner_configs"
    cfg_path = cfg_dir / f"runner_{runner_id}.yaml"

    print(f"Sweep plan: runner={runner_id} suite={args.suite} track={args.model_track or 'default'} scenario={scenario} goal={goal} profile={args.profile}")
    print(f"Candidates ({len(candidates)}):")
    for idx, c in enumerate(candidates, 1):
        print(f"  [{idx}] {c}")

    if args.save_report and args.dry_run:
        report_payload = {
            "runner_id": runner_id,
            "suite": args.suite,
            "model_track": args.model_track or "default",
            "scenario": scenario,
            "goal": goal,
            "profile": args.profile,
            "dry_run": True,
            "candidates": candidates,
            "ranked": [],
        }
        report_path = Path(args.save_report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report_payload, indent=2) + "\n", encoding="utf-8")

    if args.dry_run:
        return 0

    orig_exists = cfg_path.exists()
    orig_bytes = cfg_path.read_bytes() if orig_exists else None
    base_cfg = _load_yaml_if_exists(cfg_path)
    if args.tp is not None:
        base_cfg["tensor_parallel_size"] = args.tp

    ranked: list[tuple[float, dict[str, Any], str]] = []
    sweep_tmp = Path(tempfile.mkdtemp(prefix="accelmark_sweep_"))

    try:
        for idx, cand in enumerate(candidates, 1):
            merged = dict(base_cfg)
            merged.update(cand)
            cfg_dir.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text(_dump_simple_yaml(merged), encoding="utf-8")

            out_dir = sweep_tmp / f"cand_{idx:02d}"
            cmd = [
                sys.executable,
                str(REPO_ROOT / "run.py"),
                "--runner", runner_id,
                "--suite", args.suite,
                "--scenario", scenario,
                "--output-dir", str(out_dir),
                "--force",
            ]
            if args.model_track:
                cmd += ["--model-track", args.model_track]
            if args.tp is not None:
                cmd += ["--tensor-parallel-size", str(args.tp)]

            print(f"\n--- Candidate {idx}/{len(candidates)}: {cand} ---")
            rc = subprocess.call(cmd, cwd=str(REPO_ROOT))
            res_file = out_dir / scenario / "result.json"
            if rc == 0 and res_file.exists():
                result = json.loads(res_file.read_text(encoding="utf-8"))
                score, summary = _extract_score(result, scenario, goal)
            else:
                score, summary = -1.0, f"failed (rc={rc})"
            ranked.append((score, cand, summary))

        ranked.sort(key=lambda x: x[0], reverse=True)
        print("\n=== Sweep Leaderboard ===")
        for rank, (score, cand, summary) in enumerate(ranked, 1):
            print(f"  #{rank}: {summary:<20} | {cand}")

        if args.save_report:
            report_payload = {
                "runner_id": runner_id,
                "suite": args.suite,
                "model_track": args.model_track or "default",
                "scenario": scenario,
                "goal": goal,
                "profile": args.profile,
                "dry_run": False,
                "candidates": candidates,
                "ranked": [
                    {"rank": rank, "score": score, "summary": summary, "params": cand}
                    for rank, (score, cand, summary) in enumerate(ranked, 1)
                ],
            }
            report_path = Path(args.save_report)
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(report_payload, indent=2) + "\n", encoding="utf-8")

        best_score, best_cand, best_summary = ranked[0]
        if args.apply and best_score >= 0:
            winning = dict(base_cfg)
            winning.update(best_cand)
            cfg_path.write_text(_dump_simple_yaml(winning), encoding="utf-8")
            print(f"\n[OK] Applied winner ({best_summary}) to {cfg_path}")
            print(f"     Run full validated submission next:")
            track_arg = f" --model-track {args.model_track}" if args.model_track else ""
            print(f"     python3 run.py --runner {runner_id} --suite {args.suite}{track_arg} --scenario default")
            return 0
    finally:
        if not (args.apply and ranked and ranked[0][0] >= 0):
            if orig_exists and orig_bytes is not None:
                cfg_path.write_bytes(orig_bytes)
            elif cfg_path.exists():
                cfg_path.unlink()
        shutil.rmtree(sweep_tmp, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

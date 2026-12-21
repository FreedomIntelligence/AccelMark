#!/usr/bin/env python3
"""
Read-only audit of AccelMark benchmark results and 2026 readiness.

Never modifies or deletes any files in results/. Distinguishes valid submission
directories (with top-level result.json) from incomplete local log-only folders
and verified/community local overlaps.

Usage:
    python tools/audit_results.py
    python tools/audit_results.py --json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_RESULTS_DIR = _REPO_ROOT / "results"


def _scan_dir_metrics(sub_dir: Path) -> dict[str, bool]:
    """Scan JSON files inside a submission directory for key signal coverage."""
    has_power = False
    has_joint_sla = False
    has_multiturn = (sub_dir / "multiturn").is_dir()
    for jf in sub_dir.rglob("*.json"):
        try:
            text = jf.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if not has_power and '"power_watts_avg":' in text and '"power_watts_avg": null' not in text:
            has_power = True
        if not has_joint_sla and '"joint_sla_met":' in text and '"joint_sla_met": null' not in text:
            has_joint_sla = True
        if not has_multiturn and jf.parent.name == "multiturn":
            has_multiturn = True
        if has_power and has_joint_sla and has_multiturn:
            break
    return {
        "has_power": has_power,
        "has_joint_sla": has_joint_sla,
        "has_multiturn": has_multiturn,
    }


def collect_audit(results_dir: Path = _RESULTS_DIR) -> dict[str, Any]:
    tier_dirs: dict[str, set[str]] = {"verified": set(), "community": set()}
    complete_count = 0
    incomplete_dirs: list[str] = []
    unknown_impl: list[str] = []

    by_suite: Counter[str] = Counter()
    by_vendor: Counter[str] = Counter()
    by_framework: Counter[str] = Counter()
    by_month: Counter[str] = Counter()
    by_track_kind: Counter[str] = Counter()

    suite_i_count = 0
    track_2026_count = 0
    multiturn_count = 0
    joint_sla_count = 0
    power_count = 0
    topology_count = 0
    engine_kwargs_count = 0
    amd_count = 0
    hygon_count = 0

    for tier in ("verified", "community"):
        base = results_dir / tier
        if not base.is_dir():
            continue
        for entry in sorted(base.iterdir()):
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            tier_dirs[tier].add(entry.name)
            rel_name = f"{tier}/{entry.name}"
            rj = entry / "result.json"
            if not rj.exists():
                incomplete_dirs.append(rel_name)
                if "unknown" in entry.name:
                    unknown_impl.append(rel_name)
                continue

            try:
                data = json.loads(rj.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                incomplete_dirs.append(rel_name)
                continue

            complete_count += 1
            sid = str(data.get("suite_id") or "unknown")
            by_suite[sid] += 1

            # Determine base suite vs 2026 model track
            is_track_2026 = False
            if sid.startswith("suite_") and len(sid) > 7 and sid[7] == "_":
                is_track_2026 = True
            if sid == "suite_I" or sid.startswith("suite_I_"):
                suite_i_count += 1
            if is_track_2026:
                track_2026_count += 1
                by_track_kind["2026_track"] += 1
            else:
                by_track_kind["classic"] += 1

            impl = data.get("implementation_id")
            if not impl or "unknown" in str(impl).lower():
                unknown_impl.append(rel_name)

            sw = data.get("software") or {}
            fw = str(sw.get("framework") or "unknown")
            by_framework[fw] += 1

            chip = data.get("chip") or {}
            vendor = str(chip.get("vendor") or "unknown")
            by_vendor[vendor] += 1
            v_low = vendor.lower()
            if "amd" in v_low:
                amd_count += 1
            if "hygon" in v_low or "dcu" in v_low:
                hygon_count += 1

            meta = data.get("meta") or {}
            dt = str(meta.get("date") or meta.get("timestamp") or "unknown")[:7]
            by_month[dt] += 1

            task = data.get("task") or {}
            if task.get("deployment_topology"):
                topology_count += 1
            if (task.get("engine_kwargs") or sw.get("engine_kwargs")):
                engine_kwargs_count += 1

            sig = _scan_dir_metrics(entry)
            if sig["has_power"]:
                power_count += 1
            if sig["has_joint_sla"]:
                joint_sla_count += 1
            if sig["has_multiturn"]:
                multiturn_count += 1

    overlaps = sorted(tier_dirs["verified"] & tier_dirs["community"])
    prof_dir = results_dir / "profiling"
    profiling_count = (
        sum(1 for p in prof_dir.iterdir() if not p.name.startswith("."))
        if prof_dir.is_dir()
        else 0
    )

    return {
        "totals": {
            "total_dirs": len(tier_dirs["verified"]) + len(tier_dirs["community"]),
            "verified_dirs": len(tier_dirs["verified"]),
            "community_dirs": len(tier_dirs["community"]),
            "complete_result_json": complete_count,
            "incomplete_dirs": len(incomplete_dirs),
            "tier_overlaps": len(overlaps),
            "unknown_impl": len(unknown_impl),
        },
        "by_suite": dict(sorted(by_suite.items())),
        "by_track_kind": dict(sorted(by_track_kind.items())),
        "by_vendor": dict(by_vendor.most_common()),
        "by_framework": dict(by_framework.most_common()),
        "by_month": dict(sorted(by_month.items())),
        "readiness_2026": {
            "suite_I": suite_i_count,
            "model_tracks_2026": track_2026_count,
            "multiturn": multiturn_count,
            "joint_sla_met": joint_sla_count,
            "power_watts_avg": power_count,
            "deployment_topology": topology_count,
            "engine_kwargs": engine_kwargs_count,
            "profiling_entries": profiling_count,
            "amd_submissions": amd_count,
            "hygon_submissions": hygon_count,
        },
        "incomplete_dirs": incomplete_dirs,
        "tier_overlaps": overlaps,
        "unknown_impl": unknown_impl,
    }


def _print_report(report: dict[str, Any]) -> None:
    totals = report["totals"]
    r26 = report["readiness_2026"]

    print("=== AccelMark Results Audit (read-only) ===")
    print(
        f"Total dirs: {totals['total_dirs']} "
        f"(verified={totals['verified_dirs']}, community={totals['community_dirs']})"
    )
    print(
        f"Complete (result.json): {totals['complete_result_json']} | "
        f"Incomplete/log-only: {totals['incomplete_dirs']} | "
        f"Tier overlaps: {totals['tier_overlaps']} | "
        f"Unknown impl: {totals['unknown_impl']}"
    )

    print("\n-- By Suite --")
    for k, v in report["by_suite"].items():
        print(f"  {k:22s}: {v}")

    print("\n-- By Vendor --")
    for k, v in report["by_vendor"].items():
        print(f"  {k:22s}: {v}")

    print("\n-- By Month --")
    for k, v in report["by_month"].items():
        print(f"  {k:10s}: {v}")

    print("\n-- 2026 Readiness Scorecard --")
    for k, v in r26.items():
        print(f"  {k:22s}: {v}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only audit of AccelMark results/.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args()

    report = collect_audit()
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        _print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

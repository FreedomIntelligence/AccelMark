"""
AccelMark Submission Validator
Validates all files in a submission directory before opening a PR.

Usage:
    python runners/validate_submission.py --dir results/community/a100x1_llama3-8b_suite-A_2026-03-22
    Exit code 0 = ready to submit. Exit code 1 = fix required.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

try:
    import jsonschema
    HAS_JSONSCHEMA = True
except ImportError:
    jsonschema = None  # type: ignore[assignment]
    HAS_JSONSCHEMA = False


# Repo root — runners/validate_submission.py is two levels down from root
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCHEMA_DIR = REPO_ROOT / "schema"
MAX_VARIANCE_PCT = 15.0
ANOMALY_MULTIPLIER = 2.0
VALID_DEPLOYMENT_TOPOLOGIES = {
    "colocated",
    "pd_disaggregated",
    "cpu_gpu_hybrid",
    "kv_tiered",
    "external_endpoint",
}


def load_schema(name: str) -> dict:
    with open(SCHEMA_DIR / name) as f:
        return json.load(f)


def load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def validate_schema(data: dict, schema: dict, label: str) -> list[str]:
    if not HAS_JSONSCHEMA or jsonschema is None:
        return []
    errors = []
    validator = jsonschema.Draft7Validator(schema)
    for error in sorted(validator.iter_errors(data), key=str):
        errors.append(f"[{label}] {error.path}: {error.message}")
    return errors


def _find_runner_successor(old_runner_id: str) -> str | None:
    """
    Scan runners/ for a meta.json whose supersedes_chain contains old_runner_id.

    supersedes_chain is an ordered list of all ancestor runner IDs from
    most-recent to oldest, so a single membership test covers any generation
    depth.  For example, if the lineage is A → B → C and only C exists, C's
    supersedes_chain is ["B", "A"], so both A and B resolve to C.

    Returns the successor runner ID, or None if not found.
    """
    runners_dir = REPO_ROOT / "runners"
    if not runners_dir.is_dir():
        return None
    for meta_path in runners_dir.glob("*/meta.json"):
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        chain = meta.get("supersedes_chain") or []
        if old_runner_id in chain:
            return meta.get("id")
    return None


def check_hard_failures(result: dict, result_dir: Path) -> tuple[list[str], list[str]]:
    """
    Returns (failures, extra_warnings) where failures are hard errors and
    extra_warnings are warnings that were downgraded from would-be hard errors
    (e.g. a reproduce_script path referencing a superseded runner).
    """
    failures       = []
    extra_warnings = []

    # num_runs >= 3
    suite_id = result.get("suite_id")
    min_runs = 3
    try:
        from suites.resolver import load_suite
        suite_config = load_suite(suite_id) if suite_id else {}
        min_runs = suite_config.get("num_runs", 3)
    except Exception:
        suite_path = REPO_ROOT / f"suites/{suite_id}/suite.json"
        if suite_path.exists():
            with open(suite_path) as f:
                suite_config = json.load(f)
            min_runs = suite_config.get("num_runs", 3)

    if result.get("task", {}).get("num_runs", 0) < min_runs:
        failures.append(f"task.num_runs must be >= {min_runs} (required by {suite_id})")

    # accuracy.valid for inference suites
    scenarios_run = result.get("task", {}).get("scenarios_run", [])
    if "training" not in scenarios_run:
        accuracy = result.get("accuracy")
        # Suite C stores accuracy per-format in metrics.quantization; top-level accuracy is null
        if accuracy is not None:
            if not accuracy.get("valid", False) and not accuracy.get("notes"):
                failures.append(
                    "accuracy.valid is false but accuracy.notes is empty. "
                    "Explain why accuracy is below threshold, or fix the precision configuration."
                )

    # referenced files must exist — search recursively under result_dir
    # Note: log_file (run.log) and samples_file (samples.jsonl) are gitignored
    # and will never be present in a PR submission — do not check them here.
    #
    # Special case for reproduce_script: if it points to a runner that has been
    # superseded (identified via the successor's meta.json supersedes_chain),
    # downgrade the missing-file error to a warning.
    # env_info_file is always a hard error when missing — it is not runner-versioned.
    meta = result.get("meta", {})

    for field in ["reproduce_script", "env_info_file"]:
        ref = meta.get(field)
        if not ref:
            continue
        ref_path = Path(ref)
        ref_name = ref_path.name
        if ref_path.exists() or (REPO_ROOT / ref_path).exists() or any(result_dir.rglob(ref_name)):
            continue

        if field == "reproduce_script":
            # Check whether this is a superseded runner path (runners/<old_id>/runner.py)
            ref_parts = ref_path.parts   # e.g. ('runners', 'nvidia_vllm_6e78e779', 'runner.py')
            old_runner_id = ref_parts[-2] if len(ref_parts) >= 2 else None
            successor = _find_runner_successor(old_runner_id) if old_runner_id else None
            if successor:
                extra_warnings.append(
                    f"meta.reproduce_script references '{ref}' which no longer exists — "
                    f"runner '{old_runner_id}' has been superseded by '{successor}'. "
                    f"This result was produced with the older runner and is still valid."
                )
                continue   # downgraded: not a hard error

        failures.append(f"meta.{field} references '{ref}' which does not exist")

    # model_revision must not be placeholder
    model_revision = result.get("model", {}).get("model_revision", "")
    if "TO_BE_LOCKED" in model_revision or model_revision == "":
        failures.append("model.model_revision must be set to an actual git commit hash")

    # Validate optional serving topology tag
    task = result.get("task") or {}
    topo = task.get("deployment_topology")
    if topo is not None and topo not in VALID_DEPLOYMENT_TOPOLOGIES:
        failures.append(
            f"task.deployment_topology '{topo}' is invalid; expected one of {sorted(VALID_DEPLOYMENT_TOPOLOGIES)}"
        )

    # Multimodal Suite I checks
    base_suite = suite_id.split("_", 2)[:2] if suite_id else []
    base_suite_str = "_".join(base_suite) if len(base_suite) >= 2 else (suite_id or "")
    if base_suite_str == "suite_I":
        if task.get("modality") != "multimodal":
            extra_warnings.append("Suite I submission should set task.modality = 'multimodal'")
        metrics = result.get("metrics") or {}
        if not any(metrics.get(k) for k in ("offline", "online", "interactive")):
            failures.append("Suite I submission is missing multimodal inference metrics (offline/online/interactive)")

    return failures, extra_warnings


def check_soft_warnings(result: dict) -> list[str]:
    warnings = []

    meta = result.get("meta", {})
    if not meta.get("samples_file"):
        warnings.append("meta.samples_file is null — samples.jsonl is optional but strongly recommended")

    # Check power data availability
    metrics = result.get("metrics", {})
    offline = metrics.get("offline")
    # Suite E stores per-chip offline results under metrics.scaling
    if not offline:
        scaling = metrics.get("scaling", {})
        counts = scaling.get("results_by_chip_count", [])
        if counts:
            offline = counts[0]  # check first chip count for power presence
    if offline:
        has_power = any(
            row.get("power_watts_avg") is not None
            for row in (offline.get("results_by_concurrency") or offline.get("results_by_batch_size", []))
        )
        if not has_power:
            warnings.append(
                "No power data in offline metrics — "
                "tokens_per_sec_per_watt cannot be computed. "
                "Consider adding power measurement to your script."
            )

    # implementation_id check (soft — old results won't have this)
    impl_id = result.get("implementation_id")
    if not impl_id:
        warnings.append(
            "implementation_id not set. For new submissions, use a runner from "
            "runners/ so results are reproducible."
        )
    else:
        runner_dir = REPO_ROOT / "runners" / impl_id
        if not runner_dir.exists():
            successor = _find_runner_successor(impl_id)
            if successor:
                warnings.append(
                    f"implementation_id '{impl_id}' no longer exists — "
                    f"it has been superseded by '{successor}'. "
                    "This result is still valid; future runs should use the newer runner."
                )
            else:
                warnings.append(
                    f"implementation_id '{impl_id}' does not match any folder in runners/. "
                    "Check the ID or submit your runner first."
                )

    multiturn = metrics.get("multiturn")
    if isinstance(multiturn, dict) and multiturn:
        if (multiturn.get("conversations_total") or 0) < 1 or multiturn.get("cold_ttft_ms_p50") is None:
            warnings.append("metrics.multiturn is missing conversations_total or cold_ttft_ms_p50")
        spd = multiturn.get("prefix_cache_speedup") or multiturn.get("cache_speedup_ratio")
        if spd is not None and spd < 0.5:
            warnings.append(f"metrics.multiturn prefix_cache_speedup ({spd}x) looks unusually low — verify prefix caching behavior")

    task = result.get("task") or {}
    if task.get("deployment_topology") == "pd_disaggregated" and not (task.get("topology_detail") or {}).get("pd_ratio"):
        warnings.append("pd_disaggregated topology should include topology_detail.pd_ratio (pass --pd-ratio e.g. 2P:4D)")

    return warnings


def check_protocol_integrity(result: dict) -> tuple[list[str], list[str]]:
    """Lightweight protocol-integrity checks ported from AccelMark-Agent audits.

    Returns (hard_errors, soft_warnings).
    """
    errors: list[str] = []
    warnings: list[str] = []

    # 1. Accuracy gate bypass guard: flag suspiciously low scores (<0.25, below
    #    4-choice random guess) that passed only because baseline_delta was null.
    acc = result.get("accuracy")
    if isinstance(acc, dict):
        score = acc.get("subset_score")
        if (
            acc.get("valid") is True
            and acc.get("baseline_delta") is None
            and isinstance(score, (int, float))
            and score < 0.25
        ):
            warnings.append(
                f"accuracy.subset_score is {score:.2f} with baseline_delta=null "
                "(below 0.25 random-guess floor) — verify model weights and precision."
            )

    # 2. Offline throughput & token accounting sanity (output-only vs total).
    metrics = result.get("metrics") or {}
    offline = metrics.get("offline")
    if isinstance(offline, dict):
        rows = (
            offline.get("results_by_concurrency")
            or offline.get("results_by_batch_size")
            or []
        )
        suite_id = result.get("suite_id", "")
        for idx, row in enumerate(rows):
            if not isinstance(row, dict) or row.get("oom"):
                continue
            out_tps = row.get("throughput_tokens_per_sec")
            tot_tps = row.get("throughput_tokens_per_sec_total")
            if (
                isinstance(out_tps, (int, float))
                and isinstance(tot_tps, (int, float))
                and tot_tps > 0
                and out_tps > tot_tps * 1.05
            ):
                errors.append(
                    f"metrics.offline row {idx}: throughput_tokens_per_sec ({out_tps}) "
                    f"exceeds throughput_tokens_per_sec_total ({tot_tps}) — "
                    "output-only and total throughput metrics appear swapped."
                )

            tot_out = row.get("total_output_tokens")
            if (
                isinstance(tot_out, (int, float))
                and tot_out == 0
                and isinstance(out_tps, (int, float))
                and out_tps > 0
            ):
                errors.append(
                    f"metrics.offline row {idx}: total_output_tokens is 0 "
                    f"but throughput_tokens_per_sec is {out_tps}."
                )

            # Long-context truncation sanity check for Suite D (~28K prompts).
            tot_in = row.get("total_input_tokens")
            n_req = row.get("num_requests")
            if (
                (suite_id == "suite_D" or suite_id.startswith("suite_D_"))
                and isinstance(tot_in, (int, float))
                and isinstance(n_req, (int, float))
                and n_req > 0
            ):
                avg_in = tot_in / n_req
                if avg_in < 8000:
                    warnings.append(
                        f"metrics.offline row {idx}: Suite D average input length is "
                        f"{avg_in:.0f} tokens (< 8,000) — check for silent prompt truncation."
                    )

    return errors, warnings


def check_run_id_integrity(result: dict) -> list[str]:
    """
    Verify meta.run_id matches a recomputation from the result's own fields.
    Catches manual edits to result.json that forget to update run_id.
    Silently skips results that don't have run_id (older submissions).
    """
    meta          = result.get("meta", {})
    stored_run_id = meta.get("run_id")

    if not stored_run_id:
        return []  # Old result without run_id — skip

    chip       = result.get("chip", {})
    sw         = result.get("software", {})
    model      = result.get("model", {})
    chip_count = chip.get("count", 1)

    legacy_key = {
        "chip_name":         chip.get("name", "unknown"),
        "chip_memory_gb":    round(float(chip.get("memory_gb") or 0)),
        "chip_count":        chip_count,
        "interconnect":      chip.get("interconnect_intra_node") if chip_count > 1 else None,
        "runner_id":         result.get("implementation_id", "unknown"),
        "framework_version": sw.get("framework_version", "unknown"),
        "suite_id":          result.get("suite_id", "unknown"),
        "model_id":          model.get("model_id", "unknown"),
        "precision":         model.get("precision", "BF16"),
        "submitted_by":      meta.get("submitted_by", "unknown"),
    }
    current_key = {
        **legacy_key,
        "dies_per_card":     chip.get("dies_per_card", 1) or 1,
    }

    expected_current = hashlib.sha256(json.dumps(current_key, sort_keys=True).encode()).hexdigest()[:8]
    expected_legacy  = hashlib.sha256(json.dumps(legacy_key, sort_keys=True).encode()).hexdigest()[:8]

    if stored_run_id not in (expected_current, expected_legacy):
        return [
            f"meta.run_id mismatch — stored '{stored_run_id}' "
            f"but recomputed '{expected_current}'. "
            f"result.json may have been manually edited after the run."
        ]
    return []


def compute_derived(result: dict) -> dict:
    """Compute and inject derived metrics."""
    metrics = result.setdefault("metrics", {})
    derived = metrics.setdefault("derived", {})

    # tokens_per_sec_per_watt and tokens_per_joule from offline metrics
    # (mathematically equivalent: tok/s ÷ W = tok/J)
    # Suite E stores per-chip offline results under metrics.scaling
    offline = metrics.get("offline")
    if not offline:
        scaling = metrics.get("scaling", {})
        counts = scaling.get("results_by_chip_count", [])
        if counts:
            offline = counts[0]  # use base chip count (1x) for efficiency baseline
    if offline:
        rows = offline.get("results_by_concurrency") or offline.get("results_by_batch_size", [])
        valid_rows = [r for r in rows if not r.get("oom") and r.get("power_watts_avg")]
        if valid_rows:
            best = max(valid_rows, key=lambda r: r.get("throughput_tokens_per_sec", 0))
            thr = best.get("throughput_tokens_per_sec", 0)
            pwr = best.get("power_watts_avg", 0)
            elapsed = best.get("elapsed_seconds_median", 0)
            if pwr > 0:
                derived["tokens_per_sec_per_watt"] = round(thr / pwr, 4)
                derived["tokens_per_joule"] = round(thr / pwr, 4)
                if elapsed > 0:
                    derived["energy_joules"] = round(pwr * elapsed, 2)

    # tokens_per_sec_per_chip
    chip_count = result.get("chip", {}).get("count", 1)
    training = metrics.get("training")
    if training and training.get("tokens_per_sec"):
        derived["tokens_per_sec_per_chip"] = round(
            training["tokens_per_sec"] / chip_count, 2
        )

    # interactivity_tps (tok/s/user = 1000 / tpot_ms_p50)
    interactive = metrics.get("interactive") or {}
    online = metrics.get("online") or {}
    online_rows = online.get("results_by_qps") or []
    tpot_p50 = interactive.get("tpot_ms_p50")
    if not (tpot_p50 and tpot_p50 > 0) and online_rows:
        candidates = [r for r in online_rows if r.get("tpot_ms_p50") and r["tpot_ms_p50"] > 0]
        if candidates:
            tpot_p50 = min(candidates, key=lambda r: r.get("target_qps", 0)).get("tpot_ms_p50")
    if tpot_p50 and tpot_p50 > 0:
        derived["interactivity_tps"] = round(1000.0 / float(tpot_p50), 2)

    # max_joint_sla_qps & online_goodput_tokens_per_sec
    if online:
        joint_qps = online.get("max_joint_sla_qps")
        if joint_qps is None and online_rows:
            hits = [r.get("target_qps") for r in online_rows if r.get("joint_sla_met") and r.get("target_qps") is not None]
            if hits:
                joint_qps = max(hits)
        if joint_qps is not None:
            derived["max_joint_sla_qps"] = joint_qps
        goodput_vals = [r.get("goodput_tokens_per_sec") for r in online_rows if r.get("goodput_tokens_per_sec") is not None]
        if goodput_vals:
            derived["online_goodput_tokens_per_sec"] = max(goodput_vals)

    return result


def check_env_info(submission_dir: Path) -> list[str]:
    errors = []
    env_info_path = submission_dir / "env_info.json"
    if not env_info_path.exists():
        errors.append(
            "env_info.json not found — it must be in the task root directory"
        )
    return errors


def check_suite_e(result: dict) -> list[str]:
    """Check Suite E specific requirements."""
    errors = []

    if result.get("suite_id") != "suite_E":
        return errors

    # Load suite config to get required counts
    suite_path = REPO_ROOT / "suites/suite_E/suite.json"
    if not suite_path.exists():
        return errors

    with open(suite_path) as f:
        suite = json.load(f)

    required_counts = suite.get("chip_counts_required", [1, 2])

    # Check chip_counts_run in task
    counts_run = result.get("task", {}).get("chip_counts_run", [])
    missing = [c for c in required_counts if c not in counts_run]
    if missing:
        errors.append(
            f"Suite E: required chip counts {missing} not found in task.chip_counts_run. "
            f"Re-run with at least --max-chips {max(required_counts)}."
        )

    return errors


def find_env_info(submission_dir: Path) -> Path | None:
    """Return path to env_info.json at the task root, or None if not found."""
    top = submission_dir / "env_info.json"
    return top if top.exists() else None


def check_accuracy(submission_dir: Path, result: dict) -> list[str]:
    errors = []

    # Find all accuracy.json files anywhere under the submission directory
    candidates = list(submission_dir.rglob("accuracy.json"))

    if not candidates:
        # Suite C stores accuracy per-format in subdirectories; top-level accuracy is null.
        # For community submissions those subdirs don't exist, so skip the "not found" error.
        if result.get("accuracy") is None:
            return errors
        errors.append("accuracy.json not found — run --scenario accuracy first")
        return errors

    for acc_path in candidates:
        with open(acc_path) as f:
            acc = json.load(f)
        if not acc.get("valid") and not acc.get("notes"):
            rel = acc_path.relative_to(submission_dir)
            errors.append(
                f"{rel}: accuracy.valid is false (score={acc.get('subset_score')}) "
                f"— model output quality check failed"
            )
    return errors


def main():
    parser = argparse.ArgumentParser(
        description="Validate an AccelMark submission directory before opening a PR."
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=None,
        help="Submission directory (or path to its result.json)",
    )
    parser.add_argument(
        "--dir",
        dest="dir_arg",
        default=None,
        help="Submission directory (equivalent to positional path)",
    )
    args = parser.parse_args()

    raw_target = args.dir_arg or args.path
    if not raw_target:
        parser.error("Provide a submission directory via --dir <dir> or as a positional argument.")

    target = Path(raw_target)
    result_dir = target.parent if target.is_file() or target.name == "result.json" else target
    result_path = result_dir / "result.json"

    all_errors = []
    all_warnings = []

    # --- Validate result.json ---
    if not result_path.exists():
        print(f"ERROR: result.json not found in {result_dir}")
        sys.exit(1)

    result = load_json(result_path)
    result_schema = load_schema("result.schema.json")
    all_errors.extend(validate_schema(result, result_schema, "result.json"))

    if not all_errors:
        hard_failures, downgraded_warnings = check_hard_failures(result, result_dir)
        all_errors.extend(hard_failures)
        all_warnings.extend(downgraded_warnings)
        all_warnings.extend(check_soft_warnings(result))
        all_errors.extend(check_run_id_integrity(result))
        all_errors.extend(check_suite_e(result))
        proto_errors, proto_warnings = check_protocol_integrity(result)
        all_errors.extend(proto_errors)
        all_warnings.extend(proto_warnings)
        result = compute_derived(result)
        # Write back computed fields
        with open(result_path, "w") as f:
            json.dump(result, f, indent=2)
        print("Derived metrics computed and written to result.json")

    # --- Validate env_info.json ---
    env_errors = check_env_info(result_dir)
    all_errors.extend(env_errors)
    if not env_errors:
        env_path = find_env_info(result_dir)
        env = load_json(env_path)
        env_schema = load_schema("env.schema.json")
        all_errors.extend(validate_schema(env, env_schema, "env_info.json"))

    # --- Validate accuracy.json ---
    all_errors.extend(check_accuracy(result_dir, result))

    # --- Report ---
    if all_warnings:
        print("\nWARNINGS (submission will be accepted but flagged):")
        for w in all_warnings:
            print(f"  ⚠  {w}")

    if all_errors:
        print("\nERRORS (fix before submitting PR):")
        for e in all_errors:
            print(f"  ✗  {e}")
        print(f"\n{len(all_errors)} error(s) found. Fix all errors before opening a PR.")
        sys.exit(1)
    else:
        print("\n✓ Validation passed. Ready to submit PR.")
        print(f"  Submission directory: {result_dir}")
        print(f"  Copy to: results/community/{{your_submission_name}}/")
        sys.exit(0)


if __name__ == "__main__":
    main()
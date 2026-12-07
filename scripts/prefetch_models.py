#!/usr/bin/env python3
"""
AccelMark — HuggingFace model prefetcher for GPU validation packs.

Resolves exact (model_id, revision) pairs from suite contracts via suites.resolver
and downloads them in advance using snapshot_download (with optional hf-mirror
and hf_transfer acceleration), avoiding mid-benchmark download stalls.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from suites.resolver import load_suite

PROFILES: dict[str, list[str]] = {
    "starter":   ["suite_F:qwen3_06b"],
    "vlm":       ["suite_I"],
    "a800-core": ["suite_F:qwen3_06b", "suite_A:qwen3_8b", "suite_I"],
    "a800-full": ["suite_F:qwen3_06b", "suite_A:qwen3_8b", "suite_I", "suite_D:qwen3_32b"],
}


def resolve_models(specs: Iterable[str]) -> list[dict[str, str | None]]:
    """Resolve suite[:track] specs into deduplicated HuggingFace (model_id, revision) dicts."""
    seen: set[tuple[str, str | None]] = set()
    resolved: list[dict[str, str | None]] = []

    for raw in specs:
        item = raw.strip()
        if not item:
            continue
        if ":" in item:
            suite_id, track = item.split(":", 1)
            track = track.strip() or None
        else:
            suite_id, track = item, None

        suite = load_suite(suite_id.strip(), model_track=track)
        model_id = suite.get("model_id")
        revision = suite.get("model_revision") or None
        if not model_id:
            continue
        key = (model_id, revision)
        if key in seen:
            continue
        seen.add(key)
        resolved.append({
            "spec": item,
            "suite_id": suite.get("suite_id"),
            "model_id": model_id,
            "revision": revision,
        })
    return resolved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prefetch HuggingFace models for AccelMark validation packs.")
    parser.add_argument(
        "--profile",
        default="a800-core",
        choices=sorted(PROFILES.keys()),
        help="Model pack preset to prefetch (default: a800-core).",
    )
    parser.add_argument(
        "--suite",
        action="append",
        dest="suites",
        default=[],
        help="Explicit suite[:track] entry to prefetch (repeatable; overrides --profile when given).",
    )
    parser.add_argument("--mirror", action="store_true", help="Set HF_ENDPOINT=https://hf-mirror.com if unset.")
    parser.add_argument("--cache-dir", default=None, help="Override HF_HOME / HF_HUB_CACHE target directory.")
    parser.add_argument("--max-workers", type=int, default=8, help="Concurrent file workers per snapshot_download.")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved models without downloading.")
    args = parser.parse_args(argv)

    if args.mirror and not os.environ.get("HF_ENDPOINT"):
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

    if args.cache_dir:
        cache_path = str(Path(args.cache_dir).expanduser().resolve())
        os.environ["HF_HOME"] = cache_path
        os.environ["HF_HUB_CACHE"] = str(Path(cache_path) / "hub")

    try:
        import hf_transfer  # noqa: F401
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
        has_hf_transfer = True
    except ImportError:
        has_hf_transfer = False

    specs = args.suites if args.suites else PROFILES[args.profile]
    models = resolve_models(specs)

    print(
        f"[prefetch] specs={specs} endpoint={os.environ.get('HF_ENDPOINT', 'https://huggingface.co')} "
        f"hf_home={os.environ.get('HF_HOME', '(default)')} hf_transfer={has_hf_transfer}"
    )
    for idx, entry in enumerate(models, 1):
        rev = entry["revision"] or "main"
        print(f"  [{idx}/{len(models)}] {entry['model_id']} @ {rev} ({entry['suite_id']})")

    if args.dry_run:
        return 0

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print(
            "Error: huggingface_hub is not installed in the active Python environment.\n"
            "Run inside the runner venv or install: pip install huggingface_hub hf_transfer",
            file=sys.stderr,
        )
        return 1

    if args.cache_dir:
        Path(os.environ["HF_HUB_CACHE"]).mkdir(parents=True, exist_ok=True)

    for idx, entry in enumerate(models, 1):
        model_id = entry["model_id"]
        revision = entry["revision"]
        print(f"\n==> [{idx}/{len(models)}] Downloading {model_id} (revision={revision or 'default'})...")
        local_dir = snapshot_download(
            repo_id=model_id,
            revision=revision,
            max_workers=args.max_workers,
            resume_download=True,
        )
        print(f"    Ready: {local_dir}")

    print("\n[prefetch] All models ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

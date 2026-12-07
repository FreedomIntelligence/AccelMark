"""Unit tests for run.py Suite I/Hygon resolution, run_pack.sh, and sweep_recipe.py."""

import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from run import resolve_runner_id
from tools.sweep_recipe import build_candidates, _extract_score


class TestCliAndSweep(unittest.TestCase):
    def test_suite_i_and_hygon_resolution(self):
        rid_vl, note_vl = resolve_runner_id("vllm", suite_id="suite_I")
        self.assertEqual(rid_vl, "nvidia_vllm_vlm_75a7e4e5")
        self.assertIn("Suite I", note_vl)

        rid_sg, _ = resolve_runner_id("sglang", suite_id="suite_I")
        self.assertEqual(rid_sg, "nvidia_sglang_vlm_b309c2c5")

        rid_text, _ = resolve_runner_id("vllm", suite_id="suite_A")
        self.assertEqual(rid_text, "nvidia_vllm_47f5d58e")

        rid_hygon, _ = resolve_runner_id("hygon")
        self.assertEqual(rid_hygon, "hygon_vllm_dcu_8fd8047e")

    def test_sweep_candidates_and_dry_run(self):
        c_vllm = build_candidates("nvidia_vllm_47f5d58e", [64, 128], [0.85, 0.90], [False])
        self.assertEqual(len(c_vllm), 4)
        self.assertIn("max_num_seqs", c_vllm[0])

        c_sg = build_candidates("nvidia_sglang_c43a8309", [64, 128], [0.85, 0.90], [False, True])
        self.assertEqual(len(c_sg), 4)
        self.assertIn("mem_fraction_static", c_sg[0])

        score, desc = _extract_score(
            {"metrics": {"offline": {"results_by_concurrency": [{"client_concurrency": 8, "throughput_tokens_per_sec": 3210.5, "oom": False}]}}},
            "offline",
            "throughput",
        )
        self.assertAlmostEqual(score, 3210.5)
        self.assertIn("3210.5", desc)

        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools" / "sweep_recipe.py"), "--runner", "vllm", "--suite", "suite_A", "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("max_num_seqs", proc.stdout)

    def test_run_pack_dry_run(self):
        proc = subprocess.run(
            ["bash", str(REPO_ROOT / "scripts" / "run_pack.sh"), "--profile", "vlm", "--runner", "vllm", "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("nvidia_vllm_vlm_75a7e4e5", proc.stdout)
        self.assertIn("--suite suite_I", proc.stdout)


if __name__ == "__main__":
    unittest.main()

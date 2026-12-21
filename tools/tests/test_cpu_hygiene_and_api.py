"""Tests for cwd-independent API exports, results audit CLI, runner audit, and Py3.14 cleanliness."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestCpuHygieneAndApi(unittest.TestCase):
    def test_generate_api_per_suite_and_cwd_independent(self) -> None:
        from leaderboard.generate import _collect_suite_specs, generate_api

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            orig_cwd = os.getcwd()
            try:
                os.chdir(tmp_path)
                # Confirm _collect_suite_specs works from outside repo root
                specs = _collect_suite_specs()
                self.assertIn("suite_I", specs)

                sample_results = [
                    {
                        "suite_id": "suite_A",
                        "implementation_id": "nvidia_vllm_47f5d58e",
                        "chip": {"name": "NVIDIA A100-SXM4-80GB", "vendor": "NVIDIA"},
                        "software": {"framework": "vLLM"},
                        "metrics": {
                            "offline": {
                                "results_by_concurrency": [
                                    {"client_concurrency": 32, "throughput_tokens_per_sec": 3000.0, "oom": False}
                                ]
                            }
                        },
                        "meta": {"submitted_by": "test", "date": "2026-12-20"},
                    }
                ]
                generate_api(sample_results, tmp_path / "site")

                manifest_path = tmp_path / "site" / "api" / "manifest.json"
                self.assertTrue(manifest_path.exists())
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                self.assertIn("suite_endpoints", manifest)
                self.assertIn("suites/suite_A.json", manifest["suite_endpoints"])
                self.assertIn("suites/suite_I.json", manifest["suite_endpoints"])

                suite_a = json.loads((tmp_path / "site" / "api" / "suites" / "suite_A.json").read_text(encoding="utf-8"))
                self.assertEqual(suite_a["suite_id"], "suite_A")
                self.assertEqual(suite_a["count"], 1)
                self.assertEqual(len(suite_a["rows"]), 1)

                suite_i = json.loads((tmp_path / "site" / "api" / "suites" / "suite_I.json").read_text(encoding="utf-8"))
                self.assertEqual(suite_i["suite_id"], "suite_I")
                self.assertEqual(suite_i["count"], 0)
                self.assertEqual(suite_i["rows"], [])
            finally:
                os.chdir(orig_cwd)

    def test_audit_results_cli_json(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools" / "audit_results.py"), "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        data = json.loads(proc.stdout)
        self.assertIn("totals", data)
        self.assertIn("by_suite", data)
        self.assertIn("readiness_2026", data)
        self.assertIn("complete_result_json", data["totals"])
        self.assertIn("suite_I", data["readiness_2026"])

    def test_validate_runners_audit_results_clean(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "runners" / "validate_runners.py"), "--audit-results"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn("0 error(s), 0 warning(s)", proc.stdout)

    def test_loadgen_no_deprecated_iscoroutinefunction(self) -> None:
        loadgen_src = (REPO_ROOT / "loadgen" / "loadgen.py").read_text(encoding="utf-8")
        self.assertNotIn("asyncio.iscoroutinefunction", loadgen_src)
        self.assertIn("inspect.iscoroutinefunction", loadgen_src)


if __name__ == "__main__":
    unittest.main()

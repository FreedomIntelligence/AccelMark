"""Unit tests for the 2026 deployment-optimization upgrades:
- OpenAI-compatible HTTP SSE endpoint runner (other_openai_endpoint_3ffd8d5b)
- LoadGen Joint SLA Goodput & async multi-turn prefix caching
- leaderboard/generate.py Pareto/topology/multiturn row extraction
- tools/sweep_recipe.py --profile presets & --save-report
- run.py endpoint/disaggregation framework alias resolution
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_numpy_stub() -> None:
    try:
        import numpy as np_mod
        if hasattr(np_mod, "percentile") and hasattr(np_mod, "median"):
            return
    except ImportError:
        np_mod = types.ModuleType("numpy")
        sys.modules["numpy"] = np_mod

    def _percentile(vals, q):
        arr = sorted(float(v) for v in vals)
        if not arr:
            return 0.0
        if len(arr) == 1:
            return arr[0]
        k = (len(arr) - 1) * (float(q) / 100.0)
        lo = int(k)
        hi = min(lo + 1, len(arr) - 1)
        frac = k - lo
        return arr[lo] * (1.0 - frac) + arr[hi] * frac

    def _median(vals):
        return _percentile(vals, 50)

    def _mean(vals):
        arr = [float(v) for v in vals]
        return sum(arr) / len(arr) if arr else 0.0

    def _std(vals):
        arr = [float(v) for v in vals]
        if not arr:
            return 0.0
        m = _mean(arr)
        return (sum((x - m) ** 2 for x in arr) / len(arr)) ** 0.5

    class _MiniArray:
        def __init__(self, data):
            self._data = list(data)

        def __len__(self):
            return len(self._data)

        def __getitem__(self, mask):
            if isinstance(mask, list):
                return _MiniArray([x for x, keep in zip(self._data, mask) if keep])
            return self._data[mask]

        def __iter__(self):
            return iter(self._data)

        def mean(self):
            return _mean(self._data)

        def std(self, ddof=0):
            if len(self._data) <= ddof:
                return 0.0
            m = self.mean()
            return (sum((x - m) ** 2 for x in self._data) / (len(self._data) - ddof)) ** 0.5

        def tolist(self):
            return list(self._data)

    import math
    np_mod.percentile = _percentile  # type: ignore[attr-defined]
    np_mod.median = _median          # type: ignore[attr-defined]
    np_mod.mean = _mean              # type: ignore[attr-defined]
    np_mod.std = _std                # type: ignore[attr-defined]
    np_mod.asarray = lambda v, dtype=float: _MiniArray(dtype(x) for x in v)  # type: ignore[attr-defined]
    np_mod.isfinite = lambda arr: [math.isfinite(x) for x in arr]            # type: ignore[attr-defined]
    sys.modules["numpy"] = np_mod


_ensure_numpy_stub()

from loadgen.loadgen import AccelMarkLoadGen  # noqa: E402
from loadgen.types import InferenceResult     # noqa: E402
from runners.benchmark_runner import InferenceRequest  # noqa: E402
from runners.other_openai_endpoint_1ca16e26.runner import (  # noqa: E402
    OpenAIEndpointRunner,
    _build_messages,
    _parse_sse_event_line,
)
from leaderboard.generate import extract_row  # noqa: E402
from run import resolve_runner_id             # noqa: E402
from runners.validate_submission import (     # noqa: E402
    check_env_info,
    check_hard_failures,
    check_soft_warnings,
    compute_derived,
)
from scripts.prefetch_models import PROFILES as PREFETCH_PROFILES, resolve_models  # noqa: E402
from serve.capacity import format_capacity_log, load_capacity_estimate         # noqa: E402
from tools.advisor import compute_pareto_frontier as advisor_pareto, main as advisor_main  # noqa: E402
from tools.sweep_recipe import build_candidates, main as sweep_main  # noqa: E402


class _MockHTTPResponse:
    def __init__(self, body: bytes | list[bytes]):
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self) -> bytes:
        return b"".join(self._body) if isinstance(self._body, list) else self._body

    def __iter__(self):
        if isinstance(self._body, list):
            return iter(self._body)
        return iter(self._body.splitlines(keepends=True))


class TestDeploymentUpgrades(unittest.TestCase):
    def test_endpoint_aliases(self):
        for alias in ("endpoint", "openai", "http", "ktransformers", "dynamo", "llm-d", "lmcache", "mooncake"):
            rid, _ = resolve_runner_id(alias, suite_id="suite_A")
            self.assertEqual(rid, "other_openai_endpoint_1ca16e26")

    def test_sse_parser_and_multimodal_messages(self):
        done, txt, usage = _parse_sse_event_line('data: {"choices":[{"delta":{"content":"abc"}}]}')
        self.assertFalse(done)
        self.assertEqual(txt, "abc")
        self.assertIsNone(usage)

        done_u, txt_u, usage_u = _parse_sse_event_line('data: {"choices":[],"usage":{"completion_tokens":42}}')
        self.assertFalse(done_u)
        self.assertEqual(txt_u, "")
        self.assertEqual(usage_u, 42)

        self.assertTrue(_parse_sse_event_line("data: [DONE]")[0])

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tf.write(b"\x89PNG\r\n\x1a\n")
            tmp_img = tf.name
        try:
            req = InferenceRequest(prompt="Describe", request_id=1, input_tokens=10, images=[tmp_img])
            msgs = _build_messages(req)
            self.assertEqual(msgs[0]["role"], "user")
            self.assertEqual(msgs[0]["content"][0]["type"], "image_url")
            self.assertTrue(msgs[0]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,"))
            self.assertEqual(msgs[0]["content"][1], {"type": "text", "text": "Describe"})
        finally:
            Path(tmp_img).unlink(missing_ok=True)

    def test_openai_endpoint_runner_live_sse(self):
        received_payloads: list[dict] = []

        def fake_urlopen(req, timeout=None):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if url.endswith("/models"):
                return _MockHTTPResponse(json.dumps({"data": [{"id": "mock-dynamo-qwen3-8b"}]}).encode("utf-8"))
            received_payloads.append(json.loads(req.data.decode("utf-8")))
            return _MockHTTPResponse([
                b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n',
                b'data: {"choices":[{"delta":{"content":" world"}}]}\n',
                b'data: {"choices":[],"usage":{"completion_tokens":12}}\n',
                b"data: [DONE]\n",
            ])

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            runner = OpenAIEndpointRunner()
            runner._endpoint = "http://127.0.0.1:8000/v1"
            runner._framework_label = "NVIDIA Dynamo"
            runner._concurrency = 4
            runner.load_model("Qwen/Qwen3-8B", {"tensor_parallel_size": 1, "pipeline_parallel_size": 1})
            self.assertEqual(runner._served_model, "mock-dynamo-qwen3-8b")

            reqs = [
                InferenceRequest(prompt="Hello 1", request_id=0, input_tokens=12, max_tokens=32),
                InferenceRequest(prompt="Hello 2", request_id=1, input_tokens=14, max_tokens=32),
            ]
            out = runner.inference_fn_offline(reqs)
            self.assertEqual(len(out), 2)
            for res in out:
                self.assertTrue(res.success)
                self.assertEqual(res.output_text, "Hello world")
                self.assertEqual(res.output_tokens, 12)
                self.assertGreater(res.total_time_ms, 0)
            self.assertEqual(received_payloads[0]["model"], "mock-dynamo-qwen3-8b")
            runner.release_resources()

    def test_loadgen_joint_sla_and_async_multiturn(self):
        with tempfile.TemporaryDirectory() as tmp:
            reqs = [
                InferenceRequest(prompt=f"p{i}", request_id=i, input_tokens=100, max_tokens=40)
                for i in range(6)
            ]
            suite = {
                "suite_id": "suite_A",
                "num_runs": 1,
                "online_qps_levels": [200, 400],
                "online_sla_ttft_ms": 100.0,
                "online_sla_tpot_ms": 20.0,
                "online_warmup_requests": 0,
                "online_request_count": 6,
            }
            lg = AccelMarkLoadGen(suite=suite, requests=reqs, scenario="online", output_dir=tmp)

            async def mock_online(req: InferenceRequest) -> InferenceResult:
                # Request succeeds on TTFT (50ms <= 100ms), while TPOT = (450 - 50)/39 ~= 10.26ms <= 20ms
                return InferenceResult(
                    first_token_time_ms=50.0,
                    total_time_ms=450.0,
                    output_tokens=40,
                    success=True,
                    input_tokens=req.input_tokens,
                    output_text="ok",
                )

            online_out = lg.run(mock_online)["online"]
            self.assertEqual(online_out["max_joint_sla_qps"], 400)
            first_qps = online_out["results_by_qps"][0]
            self.assertTrue(first_qps["joint_sla_met"])
            self.assertGreater(first_qps["goodput_tokens_per_sec"], 0)

            # Multiturn dataset verification (load 12 turns = 3 conversations x 4 turns)
            ds_path = REPO_ROOT / "datasets" / "agent_multiturn_v1" / "requests.jsonl"
            mt_lines = [json.loads(ln) for ln in ds_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(mt_lines), 120)
            mt_reqs = [
                InferenceRequest(
                    prompt=r["prompt"],
                    request_id=r["request_id"],
                    input_tokens=r["input_tokens"],
                    max_tokens=r["max_tokens"],
                    extra={"conversation_id": r["conversation_id"], "turn_index": r["turn_index"]},
                )
                for r in mt_lines[:12]
            ]
            mt_lg = AccelMarkLoadGen(
                suite={"suite_id": "suite_A", "multiturn_concurrency": 3},
                requests=mt_reqs,
                scenario="multiturn",
                output_dir=tmp,
            )

            async def mock_multiturn(req: InferenceRequest) -> InferenceResult:
                tidx = req.extra["turn_index"]
                ttft = 120.0 if tidx == 0 else 30.0
                return InferenceResult(
                    first_token_time_ms=ttft,
                    total_time_ms=ttft + 200.0,
                    output_tokens=32,
                    success=True,
                    input_tokens=req.input_tokens,
                    output_text="ok",
                )

            mt_out = mt_lg.run(mock_multiturn)["multiturn"]
            self.assertEqual(mt_out["conversations_total"], 3)
            self.assertEqual(mt_out["turns_total"], 12)
            self.assertAlmostEqual(mt_out["prefix_cache_speedup"], 4.0)

    def test_generate_extract_row_and_sweep_profiles(self):
        fake_res = {
            "suite_id": "suite_A",
            "chip": {"name": "NVIDIA H200 141GB", "vendor": "NVIDIA", "count": 4, "memory_gb": 141},
            "environment": {},
            "software": {"framework": "NVIDIA Dynamo", "framework_version": "0.3.0"},
            "model": {"model_id": "meta-llama/Meta-Llama-3-8B-Instruct", "precision": "BF16"},
            "task": {
                "scenario": "offline",
                "parallelism": {"tensor_parallel_size": 1},
                "deployment_topology": "pd_disaggregated",
                "topology_detail": {"pd_ratio": "2P:2D", "kv_cache_backend": "nixl"},
            },
            "metrics": {
                "offline": {"results_by_concurrency": [{"client_concurrency": 32, "throughput_tokens_per_sec": 12000.0, "oom": False}]},
                "online": {"max_valid_qps": 45, "max_joint_sla_qps": 40, "results_by_qps": [{"target_qps": 40, "joint_sla_met": True, "goodput_tokens_per_sec": 9800.0}]},
                "interactive": {"ttft_ms_p50": 42.0, "ttft_ms_p99": 88.0, "tpot_ms_p50": 20.0},
                "multiturn": {"prefix_cache_speedup": 3.4},
            },
            "accuracy": {"valid": True, "subset_score": 0.66},
            "meta": {"date": "2026-12-07", "submitted_by": "tester"},
        }
        row = extract_row(fake_res)
        self.assertEqual(row["interactivity_tps"], 50.0)
        self.assertEqual(row["joint_sla_max_qps"], 40)
        self.assertEqual(row["online_goodput_tps"], 9800.0)
        self.assertEqual(row["deployment_topology"], "pd_disaggregated")
        self.assertEqual(row["topology_detail"]["pd_ratio"], "2P:2D")
        self.assertEqual(row["multiturn_cache_speedup"], 3.4)

        for profile in ("sla", "throughput", "low-vram", "longctx"):
            cands = build_candidates("nvidia_vllm_47f5d58e", [64], [0.9], [False], profile=profile)
            self.assertGreaterEqual(len(cands), 2)
            self.assertIn("engine_kwargs", cands[0])

        with tempfile.TemporaryDirectory() as tmp:
            rep = Path(tmp) / "report.json"
            rc = sweep_main(["--runner", "vllm", "--suite", "suite_A", "--profile", "sla", "--dry-run", "--save-report", str(rep)])
            self.assertEqual(rc, 0)
            saved = json.loads(rep.read_text(encoding="utf-8"))
            self.assertEqual(saved["profile"], "sla")
            self.assertEqual(saved["scenario"], "online")
            self.assertTrue(saved["dry_run"])

    def test_prefetch_and_a800_pack_dry_run(self):
        core = resolve_models(PREFETCH_PROFILES["a800-core"])
        self.assertEqual(
            [m["model_id"] for m in core],
            ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-8B", "Qwen/Qwen3-VL-8B-Instruct"],
        )
        full = resolve_models(PREFETCH_PROFILES["a800-full"])
        self.assertEqual(
            [m["model_id"] for m in full],
            ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-8B", "Qwen/Qwen3-VL-8B-Instruct", "Qwen/Qwen3-32B"],
        )

        pf = subprocess.run(
            [sys.executable, "scripts/prefetch_models.py", "--profile", "a800-core", "--mirror", "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(pf.returncode, 0, pf.stderr)
        self.assertIn("Qwen/Qwen3-8B", pf.stdout)
        self.assertIn("https://hf-mirror.com", pf.stdout)

        sh_syntax = subprocess.run(
            ["bash", "-n", "scripts/run_a800_pack.sh"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(sh_syntax.returncode, 0, sh_syntax.stderr)

        sh_dry = subprocess.run(
            [
                "bash",
                "scripts/run_a800_pack.sh",
                "--dry-run",
                "--mirror",
                "--with-endpoint-smoke",
                "--with-sweep",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(sh_dry.returncode, 0, sh_dry.stderr)
        self.assertIn("nvidia_vllm_vlm_75a7e4e5", sh_dry.stdout)
        self.assertIn("--scenario multiturn", sh_dry.stdout)
        self.assertIn("--runner endpoint", sh_dry.stdout)
        self.assertIn("sweep_recipe.py", sh_dry.stdout)

    def test_zero_gpu_e2e_submission_validation_and_generate_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            sub_dir = Path(tmp) / "h200x4_dynamo_suiteA"
            sub_dir.mkdir(parents=True)
            (sub_dir / "env_info.json").write_text(json.dumps({"accelerators": [{"name": "NVIDIA H200 141GB", "count": 4}]}))

            ds_path = REPO_ROOT / "datasets" / "agent_multiturn_v1" / "requests.jsonl"
            mt_lines = [json.loads(ln) for ln in ds_path.read_text(encoding="utf-8").splitlines()[:8]]
            mt_reqs = [
                InferenceRequest(
                    prompt=r["prompt"],
                    request_id=r["request_id"],
                    input_tokens=r["input_tokens"],
                    max_tokens=r["max_tokens"],
                    extra={"conversation_id": r["conversation_id"], "turn_index": r["turn_index"]},
                )
                for r in mt_lines
            ]
            mt_lg = AccelMarkLoadGen(
                suite={"suite_id": "suite_A", "multiturn_concurrency": 2},
                requests=mt_reqs,
                scenario="multiturn",
                output_dir=str(sub_dir),
            )

            async def mock_mt(req: InferenceRequest) -> InferenceResult:
                tidx = req.extra["turn_index"]
                ttft = 150.0 if tidx == 0 else 50.0
                return InferenceResult(
                    first_token_time_ms=ttft,
                    total_time_ms=ttft + 250.0,
                    output_tokens=25,
                    success=True,
                    input_tokens=req.input_tokens,
                    output_text="ok",
                )

            mt_metrics = mt_lg.run(mock_mt)["multiturn"]
            result = {
                "schema_version": "1.0",
                "suite_id": "suite_A",
                "implementation_id": "other_openai_endpoint_1ca16e26",
                "chip": {"name": "NVIDIA H200 141GB", "vendor": "NVIDIA", "count": 4, "memory_gb": 141},
                "environment": {},
                "software": {"framework": "NVIDIA Dynamo", "framework_version": "0.3.0"},
                "model": {
                    "model_id": "meta-llama/Meta-Llama-3-8B-Instruct",
                    "model_revision": "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2",
                    "precision": "BF16",
                },
                "task": {
                    "scenarios_run": ["accuracy", "offline", "online", "multiturn"],
                    "parallelism": {"tensor_parallel_size": 1},
                    "num_runs": 3,
                    "deployment_topology": "pd_disaggregated",
                    "topology_detail": {"pd_ratio": "2P:2D", "kv_cache_backend": "nixl"},
                },
                "metrics": {
                    "offline": {
                        "results_by_concurrency": [
                            {"client_concurrency": 32, "throughput_tokens_per_sec": 14000.0, "power_watts_avg": 700.0, "oom": False}
                        ]
                    },
                    "online": {
                        "sla_ttft_ms": 500,
                        "sla_tpot_ms": 50.0,
                        "max_valid_qps": 45,
                        "max_joint_sla_qps": 40,
                        "results_by_qps": [
                            {
                                "target_qps": 40,
                                "achieved_qps": 40.0,
                                "ttft_ms_p50": 40.0,
                                "ttft_ms_p90": 90.0,
                                "ttft_ms_p99": 180.0,
                                "tpot_ms_p50": 20.0,
                                "tpot_ms_p90": 30.0,
                                "tpot_ms_p99": 42.0,
                                "sla_met": True,
                                "joint_sla_met": True,
                                "goodput_tokens_per_sec": 10200.0,
                            }
                        ],
                    },
                    "multiturn": mt_metrics,
                },
                "accuracy": {"subset_score": 0.65, "baseline_delta": -0.01, "valid": True},
                "meta": {
                    "submitted_by": "e2e-test",
                    "date": "2026-12-07",
                    "samples_file": "samples.jsonl",
                    "reproduce_script": "runners/other_openai_endpoint_1ca16e26/runner.py",
                },
            }

            self.assertEqual(check_env_info(sub_dir), [])
            failures, extra_warns = check_hard_failures(result, sub_dir)
            self.assertEqual(failures, [])
            self.assertEqual(extra_warns, [])
            self.assertEqual(check_soft_warnings(result), [])

            enriched = compute_derived(result)
            self.assertEqual(enriched["metrics"]["derived"]["interactivity_tps"], 50.0)
            self.assertEqual(enriched["metrics"]["derived"]["max_joint_sla_qps"], 40)
            self.assertEqual(enriched["metrics"]["derived"]["online_goodput_tokens_per_sec"], 10200.0)

            row = extract_row(enriched)
            self.assertEqual(row["deployment_topology"], "pd_disaggregated")
            self.assertEqual(row["topology_detail"]["pd_ratio"], "2P:2D")
            self.assertAlmostEqual(row["multiturn_cache_speedup"], 3.0)
            self.assertEqual(row["joint_sla_max_qps"], 40)
            self.assertEqual(row["interactivity_tps"], 50.0)

            # Invalid topology triggers hard failure
            bad = json.loads(json.dumps(result))
            bad["task"]["deployment_topology"] = "invalid_topo"
            bad_fail, _ = check_hard_failures(bad, sub_dir)
            self.assertTrue(any("deployment_topology" in msg for msg in bad_fail))

    def test_advisor_pareto_and_serve_capacity(self):
        frontier = advisor_pareto([
            {"chip": "A", "x": 10.0, "y": 500.0},
            {"chip": "B_dom", "x": 12.0, "y": 300.0},
            {"chip": "C", "x": 20.0, "y": 400.0},
            {"chip": "D", "x": 30.0, "y": 200.0},
        ])
        self.assertEqual([p["chip"] for p in frontier], ["A", "C", "D"])

        # Advisor CLI --pareto on live local index/leaderboard data
        rc = advisor_main(["--suite", "suite_A", "--pareto", "--format", "json"])
        self.assertEqual(rc, 0)

        # serve.capacity smoke check with synthetic results root
        with tempfile.TemporaryDirectory() as tmp:
            res_dir = Path(tmp) / "verified" / "test_run"
            res_dir.mkdir(parents=True)
            (res_dir / "result.json").write_text(json.dumps({
                "suite_id": "suite_A",
                "implementation_id": "nvidia_vllm_47f5d58e",
                "chip": {"name": "NVIDIA A100-SXM4-80GB"},
                "meta": {"date": "2026-12-07"},
                "metrics": {
                    "offline": {"results_by_concurrency": [{"concurrency": 32, "throughput_tokens_per_sec": 4200.0, "oom": False}]},
                    "online": {"max_valid_qps": 25.0},
                    "interactive": {"ttft_ms_p99": 72.0},
                },
            }))
            with mock.patch("serve.capacity._RESULTS_DIR", Path(tmp)):
                cap = load_capacity_estimate("nvidia_vllm_47f5d58e")
            self.assertIsNotNone(cap)
            self.assertEqual(cap.online_max_qps, 25.0)
            lines = format_capacity_log(cap)
            self.assertTrue(any("25.0" in ln for ln in lines))


if __name__ == "__main__":
    unittest.main()

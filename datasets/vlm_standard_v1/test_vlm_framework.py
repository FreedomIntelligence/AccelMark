"""Unit tests for the Suite I Multimodal (VLM) framework, dataset, and generator."""

import struct
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Allow tests to run cleanly in a minimal stdlib-only Python environment (no numpy/yaml)
for _opt_mod in ("numpy", "yaml"):
    try:
        __import__(_opt_mod)
    except ImportError:
        sys.modules.setdefault(_opt_mod, types.ModuleType(_opt_mod))

from datasets.vlm_standard_v1.generate_assets import ensure_assets
from leaderboard.generate import _collect_suite_specs, extract_viz
from runners.benchmark_runner import BenchmarkRunner, InferenceRequest
from runners.multimodal import (
    resolve_image_paths,
    to_openai_multimodal_messages,
    to_vllm_multimodal_input,
)
from suites.resolver import list_model_tracks, load_suite


class _DummyTextRunner(BenchmarkRunner):
    SUPPORTS_MULTIMODAL = False

    def load_model(self, model_path: str, config: dict) -> None:
        pass

    def inference_fn_offline(self, requests):
        return []

    async def inference_fn_streaming(self, request):
        return None

    def release_resources(self) -> None:
        pass


class TestSuiteIMultimodal(unittest.TestCase):
    def test_suite_i_and_tracks_resolve(self):
        base = load_suite("suite_I")
        self.assertEqual(base["suite_id"], "suite_I")
        self.assertEqual(base["modality"], "multimodal")
        self.assertEqual(base["accuracy_gate_type"], "vqa_synthetic")
        self.assertEqual(base["model_id"], "Qwen/Qwen3-VL-8B-Instruct")

        gemma = load_suite("suite_I", "gemma3_12b")
        self.assertEqual(gemma["suite_id"], "suite_I_gemma3_12b")
        self.assertEqual(gemma["model_id"], "google/gemma-3-12b-it")
        self.assertEqual(gemma["modality"], "multimodal")

        qwen25 = load_suite("suite_I", "qwen25_vl_7b")
        self.assertEqual(qwen25["suite_id"], "suite_I_qwen25_vl_7b")
        self.assertEqual(qwen25["model_id"], "Qwen/Qwen2.5-VL-7B-Instruct")

        tracks = {t["track_id"]: t for t in list_model_tracks("suite_I")}
        self.assertIn("default", tracks)
        self.assertEqual(tracks["default"]["status"], "current")
        self.assertIn("gemma3_12b", tracks)
        self.assertIn("qwen25_vl_7b", tracks)

    def test_deterministic_png_assets_and_dimensions(self):
        img_dir = ensure_assets()
        # Check exact PNG signature + IHDR dimensions across all 3 buckets
        samples = [
            ("serve_000.png", (512, 512)),
            ("serve_024.png", (1024, 768)),
            ("serve_048.png", (1536, 1024)),
            ("vqa_000.png", (512, 512)),
        ]
        for fname, expected_dim in samples:
            raw = (img_dir / fname).read_bytes()
            self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
            w, h = struct.unpack(">II", raw[16:24])
            self.assertEqual((w, h), expected_dim)

    def test_multimodal_payload_helpers(self):
        ensure_assets()
        req = InferenceRequest(
            prompt="Describe the chart.",
            request_id=0,
            images=["datasets/vlm_standard_v1/images/serve_000.png"],
        )
        paths = resolve_image_paths(req.images, repo_root=REPO_ROOT)
        self.assertEqual(len(paths), 1)
        self.assertTrue(paths[0].exists())

        msgs = to_openai_multimodal_messages(req, repo_root=REPO_ROOT)
        self.assertEqual(msgs[0]["role"], "user")
        content = msgs[0]["content"]
        self.assertEqual(content[0]["type"], "image_url")
        self.assertTrue(content[0]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertEqual(content[1], {"type": "text", "text": "Describe the chart."})

        try:
            import PIL  # noqa: F401
            payload = to_vllm_multimodal_input(req, repo_root=REPO_ROOT)
            self.assertEqual(payload["prompt"], "Describe the chart.")
            self.assertIn("image", payload["multi_modal_data"])
        except ImportError:
            with self.assertRaises(RuntimeError):
                to_vllm_multimodal_input(req, repo_root=REPO_ROOT)

    def test_text_only_runner_guard_and_vqa_gate_load(self):
        runner = _DummyTextRunner()
        with mock.patch.object(sys, "argv", ["runner.py", "--suite", "suite_I"]):
            with self.assertRaises(SystemExit) as ctx:
                runner.main()
            self.assertEqual(ctx.exception.code, 1)

        suite_i = load_suite("suite_I")
        questions = runner._load_accuracy_questions(suite_i)
        self.assertEqual(len(questions), 30)
        self.assertTrue(questions[0]["image"].endswith(".png"))
        self.assertEqual(len(questions[0]["choices"]), 4)
        self.assertIn(questions[0]["answer"], ("A", "B", "C", "D"))

    def test_leaderboard_generator_supports_suite_i(self):
        specs = _collect_suite_specs()
        self.assertIn("suite_I", specs)
        self.assertEqual(specs["suite_I"]["modality"], "multimodal")
        viz = extract_viz(
            {"suite_id": "suite_I"},
            {
                "offline": {
                    "results_by_concurrency": [
                        {
                            "client_concurrency": 4,
                            "throughput_tokens_per_sec": 1200,
                            "peak_memory_gb": 24.5,
                            "image_tokens": 256,
                            "vision_encode_ms": 14.2,
                            "oom": False,
                        }
                    ]
                }
            },
        )
        self.assertEqual(viz["type"], "suite_I")
        self.assertEqual(viz["offline"]["image_tokens"], [256])
        self.assertEqual(viz["offline"]["vision_encode_ms"], [14.2])

    def test_vlm_runners_and_hygon_platform(self):
        import importlib.util

        # Stub GPU frameworks cleanly when running on CPU-only dev machine
        stub_mods = {
            "torch": types.ModuleType("torch"),
            "transformers": types.ModuleType("transformers"),
            "vllm": types.ModuleType("vllm"),
            "vllm.engine": types.ModuleType("vllm.engine"),
            "vllm.engine.arg_utils": types.ModuleType("vllm.engine.arg_utils"),
            "sglang": types.ModuleType("sglang"),
        }
        stub_mods["transformers"].AutoTokenizer = object
        stub_mods["transformers"].AutoProcessor = object
        stub_mods["vllm"].LLM = object
        stub_mods["vllm"].AsyncLLMEngine = object
        stub_mods["vllm"].SamplingParams = object
        stub_mods["vllm.engine.arg_utils"].AsyncEngineArgs = object

        with mock.patch.dict(sys.modules, stub_mods):
            vllm_spec = importlib.util.spec_from_file_location(
                "vllm_vlm_runner_mod",
                REPO_ROOT / "runners" / "nvidia_vllm_vlm_75a7e4e5" / "runner.py",
            )
            vllm_mod = importlib.util.module_from_spec(vllm_spec)
            vllm_spec.loader.exec_module(vllm_mod)
            vllm_runner = vllm_mod.VLLMVLMRunner()
            self.assertTrue(vllm_runner.SUPPORTS_MULTIMODAL)
            self.assertEqual(
                vllm_runner._build_vllm_input(InferenceRequest(prompt="hi", request_id=0)),
                "hi",
            )
            try:
                import PIL  # noqa: F401
                mm_payload = vllm_runner._build_vllm_input(
                    InferenceRequest(
                        prompt="describe",
                        request_id=1,
                        images=["datasets/vlm_standard_v1/images/serve_000.png"],
                    )
                )
                self.assertIn("multi_modal_data", mm_payload)
                self.assertIn("<image>", mm_payload["prompt"])
            except ImportError:
                pass

            sglang_spec = importlib.util.spec_from_file_location(
                "sglang_vlm_runner_mod",
                REPO_ROOT / "runners" / "nvidia_sglang_vlm_b309c2c5" / "runner.py",
            )
            sglang_mod = importlib.util.module_from_spec(sglang_spec)
            sglang_spec.loader.exec_module(sglang_mod)
            sglang_runner = sglang_mod.SGLangVLMRunner()
            self.assertTrue(sglang_runner.SUPPORTS_MULTIMODAL)
            txt_p, txt_im = sglang_runner._prepare_sglang_inputs(
                InferenceRequest(prompt="hi", request_id=0)
            )
            self.assertEqual(txt_p, "hi")
            self.assertIsNone(txt_im)

            ensure_assets()
            vlm_p, vlm_im = sglang_runner._prepare_sglang_inputs(
                InferenceRequest(
                    prompt="describe",
                    request_id=1,
                    images=["datasets/vlm_standard_v1/images/serve_000.png"],
                )
            )
            self.assertIn("<image>", vlm_p)
            self.assertTrue(str(vlm_im).endswith("serve_000.png"))

        from runners.platforms import hygon
        self.assertEqual(hygon.ID, "hygon")
        self.assertLess(hygon.PRIORITY, 20)


if __name__ == "__main__":
    unittest.main()

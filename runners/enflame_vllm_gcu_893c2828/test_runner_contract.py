"""Mock-only interface tests. These do NOT establish GCU correctness."""
import asyncio
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

class TestRunnerContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        benchmark = types.ModuleType("runners.benchmark_runner")
        class Base:
            def _format_prompt(self, prompt):
                return prompt
        benchmark.BenchmarkRunner = Base
        benchmark.InferenceRequest = types.SimpleNamespace
        results = types.ModuleType("loadgen.types")
        results.InferenceResult = types.SimpleNamespace
        with patch.dict(sys.modules, {
            "runners.benchmark_runner": benchmark, "loadgen.types": results
        }):
            spec = importlib.util.spec_from_file_location(
                "enflame_runner_contract", Path(__file__).with_name("runner.py"))
            runner = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(runner)
        cls.runner_cls = runner.EnflameVLLMGCURunner

    def test_no_device_is_not_cpu_fallback(self):
        runner = self.runner_cls()
        with patch.object(runner, "_gcu", return_value=types.SimpleNamespace(
                device_count=lambda: 0)):
            with self.assertRaises(RuntimeError):
                runner._get_chip_count()

    def test_batch_token_accounting(self):
        runner = self.runner_cls()
        fake_result = types.SimpleNamespace(
            prompt_token_ids=[1, 2, 3],
            outputs=[types.SimpleNamespace(token_ids=[4, 5], text="answer")])
        runner.llm = types.SimpleNamespace(generate=lambda *args: [fake_result, fake_result])
        outputs = runner.inference_fn_offline([types.SimpleNamespace(prompt="a")] * 2)
        self.assertEqual([(r.input_tokens, r.output_tokens) for r in outputs], [(3, 2), (3, 2)])
        self.assertEqual(outputs[0].total_time_ms, outputs[1].total_time_ms)
        self.assertEqual(runner._last_accuracy_outputs, ["answer", "answer"])

    def test_stream_counts_and_ttft(self):
        runner = self.runner_cls()
        async def stream(*args):
            yield types.SimpleNamespace(prompt_token_ids=[1, 2], outputs=[])
            yield types.SimpleNamespace(prompt_token_ids=[1, 2], outputs=[
                types.SimpleNamespace(token_ids=[3], text="a")])
            yield types.SimpleNamespace(prompt_token_ids=[1, 2], outputs=[
                types.SimpleNamespace(token_ids=[3, 4], text="ab")])
        runner.engine = types.SimpleNamespace(generate=stream)
        result = asyncio.run(runner.inference_fn_streaming(types.SimpleNamespace(prompt="a")))
        self.assertTrue(result.success)
        self.assertEqual((result.input_tokens, result.output_tokens), (2, 2))
        self.assertIsNotNone(result.first_token_time_ms)
        self.assertEqual(result.output_text, "ab")

if __name__ == "__main__":
    unittest.main()

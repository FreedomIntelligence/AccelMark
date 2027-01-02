"""Unit tests for tools/compute_mfu.py precision inference and hardware lookup."""

from __future__ import annotations

import unittest

from tools.compute_mfu import (
    bytes_per_param,
    infer_effective_precision,
    peak_tflops_for_precision,
    resolve_hw_spec,
)


class ComputeMfuTests(unittest.TestCase):
    def test_infer_effective_precision_from_framework_and_model(self) -> None:
        cases = [
            (
                {"model": {"precision": "BF16", "model_id": "Qwen/Qwen4-35B-A3B-FP8"}, "software": {"framework": "vLLM-0.36-FP8"}},
                "nvidia_h800_pciex1_suite_G_qwen4_35b_a3b_vllm",
                ("FP8", "fp8"),
            ),
            (
                {"model": {"precision": "BF16", "model_id": "Qwen/Qwen3-8B"}, "software": {"framework": "vLLM-0.36-BF16-FP8KV"}},
                "nvidia_h800_pciex1_suite_A_qwen3_8b_vllm_fp8kv",
                ("BF16", None),
            ),
            (
                {"model": {"precision": "BF16", "model_id": "openai/gpt-oss-20b"}, "software": {"framework": "vLLM-0.36-MXFP4"}},
                "nvidia_h800_pciex1_suite_A_gpt_oss_20b_vllm",
                ("W4A16", "q4"),
            ),
            (
                {"model": {"precision": "BF16", "model_id": "Qwen/Qwen4-35B-A3B"}, "software": {"framework": "llama.cpp-SM90-UD-Q4_K_M"}},
                "nvidia_h800_pciex1_suite_G_qwen4_35b_a3b_llamacpp",
                ("W4A16", "q4"),
            ),
            (
                {"model": {"precision": "BF16", "model_id": "Qwen/Qwen3-8B"}, "software": {"framework": "llama.cpp-SM90-Q8_0"}},
                "nvidia_h800_pciex1_suite_A_qwen3_8b_llamacpp",
                ("FP8", "fp8"),
            ),
            (
                {"model": {"precision": "BF16", "quantization_method": "awq", "model_id": "Qwen/Qwen3-8B"}, "software": {"framework": "vLLM"}},
                "explicit_qmethod",
                ("BF16", "awq"),
            ),
            (
                {"model": {"precision": "W8A8", "model_id": "Qwen/Qwen3-8B"}, "software": {"framework": "vLLM-Ascend"}},
                "ascend_w8a8",
                ("W8A8", None),
            ),
        ]
        for result, sub_name, expected in cases:
            with self.subTest(sub_name=sub_name):
                self.assertEqual(infer_effective_precision(result, sub_name), expected)

    def test_h800_pcie_vs_sxm_spec_resolution(self) -> None:
        pcie = resolve_hw_spec("nvidia_h800_pciex1_suite_A", {"chip": {"name": "NVIDIA H800 PCIe"}})
        sxm = resolve_hw_spec("nvidia_h800_sxmx1_suite_A", {"chip": {"name": "NVIDIA H800"}})
        self.assertIsNotNone(pcie)
        self.assertIsNotNone(sxm)
        self.assertEqual(pcie[0], "NVIDIA H800 PCIe (80GB)")
        self.assertEqual(pcie[1], 756.0)
        self.assertEqual(sxm[0], "NVIDIA H800 SXM (80GB)")
        self.assertEqual(sxm[1], 989.0)

    def test_peak_tflops_and_bytes_per_param(self) -> None:
        self.assertEqual(bytes_per_param("FP8", "fp8"), 1.0)
        self.assertEqual(bytes_per_param("W4A16", "q4"), 0.5)
        self.assertEqual(bytes_per_param("W4A8", "w4a8"), 0.5)
        self.assertEqual(bytes_per_param("BF16", None), 2.0)
        self.assertEqual(peak_tflops_for_precision(756.0, 1513.0, "FP8", "fp8"), 1513.0)
        self.assertEqual(peak_tflops_for_precision(756.0, 1513.0, "W4A16", "q4"), 756.0)
        self.assertEqual(peak_tflops_for_precision(756.0, 1513.0, "W4A8", "w4a8"), 1513.0)


if __name__ == "__main__":
    unittest.main()

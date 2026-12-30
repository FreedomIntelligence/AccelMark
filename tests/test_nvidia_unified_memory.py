"""Unit tests for NVIDIA platform plugin unified-memory (GB10 / Tegra) handling."""
from __future__ import annotations

import builtins
import io
import types
import unittest
from unittest.mock import patch

from runners.platforms import nvidia


class TestNvidiaUnifiedMemory(unittest.TestCase):
    def test_discrete_gpu_rtx_5090(self) -> None:
        fake_out = "0, NVIDIA GeForce RTX 5090, 32607, 595.71.05, 12.0\n"
        with patch("runners.platforms.nvidia.subprocess.check_output", return_value=fake_out):
            acc = nvidia.collect()
        self.assertEqual(len(acc), 1)
        self.assertEqual(acc[0]["name"], "NVIDIA GeForce RTX 5090")
        self.assertEqual(acc[0]["memory_gb"], 31.8)
        self.assertEqual(acc[0]["driver_version"], "595.71.05")
        self.assertEqual(acc[0]["compute_capability"], "12.0")
        self.assertTrue(acc[0]["supports_bf16"])

    def test_gb10_na_fallback_to_proc_meminfo(self) -> None:
        fake_out = "0, NVIDIA GB10, [N/A], 580.95.05, 12.1\n"
        real_import = builtins.__import__

        def _no_torch(name, *args, **kwargs):
            if name == "torch":
                raise ImportError("torch not installed")
            return real_import(name, *args, **kwargs)

        meminfo = "MemTotal:       131072000 kB\nMemFree:        120000000 kB\n"
        with (
            patch("runners.platforms.nvidia.subprocess.check_output", return_value=fake_out),
            patch("builtins.__import__", side_effect=_no_torch),
            patch("builtins.open", return_value=io.StringIO(meminfo)),
        ):
            acc = nvidia.collect()

        self.assertEqual(len(acc), 1)
        self.assertEqual(acc[0]["name"], "NVIDIA GB10")
        self.assertEqual(acc[0]["memory_gb"], 125.0)
        self.assertEqual(acc[0]["compute_capability"], "12.1")
        self.assertTrue(acc[0]["supports_bf16"])

    def test_gb10_not_supported_fallback_to_torch_props(self) -> None:
        fake_out = "0, NVIDIA GB10, [Not Supported], 580.95.05, 12.1\n"
        fake_props = types.SimpleNamespace(total_memory=128 * (1024 ** 3))
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                get_device_properties=lambda idx: fake_props,
            )
        )
        with (
            patch("runners.platforms.nvidia.subprocess.check_output", return_value=fake_out),
            patch.dict("sys.modules", {"torch": fake_torch}),
        ):
            acc = nvidia.collect()

        self.assertEqual(len(acc), 1)
        self.assertEqual(acc[0]["name"], "NVIDIA GB10")
        self.assertEqual(acc[0]["memory_gb"], 128.0)
        self.assertEqual(acc[0]["compute_capability"], "12.1")
        self.assertTrue(acc[0]["supports_bf16"])


if __name__ == "__main__":
    unittest.main()

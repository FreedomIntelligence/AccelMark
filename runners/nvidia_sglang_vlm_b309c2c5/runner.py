"""
AccelMark — NVIDIA SGLang Multimodal (VLM) benchmark runner.

Implements BenchmarkRunner for SGLang with Vision-Language Model support
(Suite I `vlm_standard_v1` as well as standard text suites A–H).
All orchestration logic lives in runners/benchmark_runner.py.
"""

import os

os.environ["SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN"] = "1"
import asyncio
import logging
import sys
import time
from pathlib import Path
from typing import Any, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

import torch
from transformers import AutoTokenizer
try:
    from transformers import AutoProcessor
except ImportError:  # pragma: no cover
    AutoProcessor = None

from loadgen.types import InferenceResult
from runners.benchmark_runner import BenchmarkRunner, InferenceRequest
from runners.multimodal import resolve_image_paths

logging.getLogger("sglang").setLevel(logging.WARNING)


class SGLangVLMRunner(BenchmarkRunner):
    """Official AccelMark reference VLM runner using SGLang on NVIDIA GPUs."""

    SUPPORTS_STREAMING = True
    SUPPORTS_BATCHING = True
    SUPPORTS_ONLINE = True
    SUPPORTS_MULTI_CHIP = True
    SUPPORTS_MULTIMODAL = True

    SUPPORTED_PRECISIONS = ["bf16", "fp16", "fp32"]
    SUPPORTED_QUANTIZATION_BACKENDS = ["fp8", "compressed-tensors", "gptq_marlin"]

    def __init__(self):
        self.engine = None
        self.async_engine = None
        self.tokenizer: Any = None
        self.processor: Any = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._sampling_params: dict = {}

    def _get_chip_count(self) -> int:
        try:
            n = torch.cuda.device_count()
            return n if n > 0 else 1
        except Exception:
            return 1

    def _get_framework_name(self) -> str:
        return "SGLang"

    def _get_framework_version(self) -> str:
        try:
            import sglang
            return sglang.__version__
        except Exception:
            return "unknown"

    def _format_multimodal_prompt(self, prompt: str, num_images: int) -> str:
        """Format prompt with VLM processor chat template when images are attached."""
        proc = self.processor
        if proc is not None and hasattr(proc, "apply_chat_template"):
            try:
                content = [{"type": "image"} for _ in range(num_images)]
                content.append({"type": "text", "text": prompt})
                return proc.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                pass
        prefix = "<image>\n" * max(1, num_images)
        return self.format_prompt(prefix + prompt)

    def _prepare_sglang_inputs(self, request: InferenceRequest) -> tuple[str, Any]:
        """Return (formatted_prompt, image_data) suitable for SGLang Engine APIs."""
        image_paths = getattr(request, "images", None) or []
        if not image_paths:
            return self.format_prompt(request.prompt), None

        resolved = resolve_image_paths(image_paths, repo_root=_REPO_ROOT)
        formatted = self._format_multimodal_prompt(request.prompt, len(resolved))
        img_data = str(resolved[0]) if len(resolved) == 1 else [str(p) for p in resolved]
        return formatted, img_data

    def load_model(self, model_path: str, parallelism: dict) -> None:
        """Load VLM/LLM via sglang.Engine."""
        tp_size = parallelism["tensor_parallel_size"]
        ep_size = parallelism.get("expert_parallel_size", 1)
        max_tokens = parallelism["max_tokens"]
        max_model_len = parallelism["max_model_len"]
        use_async = parallelism["use_async"]
        enforce_eager = getattr(self, "_enforce_eager", False)

        cfg = getattr(self, "_runner_config", {})
        mem_fraction_static = getattr(self, "_mem_fraction_static", 0.88)
        extra_kwargs = dict(cfg.get("engine_kwargs") or {})

        effective_precision = getattr(self, "_effective_precision", "BF16").upper()
        precision = getattr(self, "_precision", None) or effective_precision
        dtype_override = getattr(self, "_precision_dtype_override", None)
        prec_eng_kwargs = dict(getattr(self, "_precision_engine_kwargs", None) or {})
        quantization = prec_eng_kwargs.pop("quantization", None)

        dtype = {"BF16": "bfloat16", "FP16": "float16", "FP32": "float32"}.get(precision, "auto")
        self._quantization_method = quantization
        if dtype_override:
            dtype = dtype_override
        if prec_eng_kwargs:
            prec_eng_kwargs.update(extra_kwargs)
            extra_kwargs = prec_eng_kwargs

        speculative_model_path = extra_kwargs.pop("speculative_model", None)
        extra_kwargs.pop("num_speculative_tokens", None)
        extra_kwargs.pop("speculative_draft_tensor_parallel_size", None)
        if speculative_model_path:
            extra_kwargs["speculative_algorithm"] = "EAGLE"
            extra_kwargs["speculative_draft_model_path"] = speculative_model_path
            mem_fraction_static = 0.7

        print(
            f"Loading model (VLM-capable): precision={precision}, dtype={dtype}"
            + (f", quantization_method={quantization}" if quantization else "")
        )

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
        if AutoProcessor is not None:
            try:
                self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=False)
            except Exception:
                self.processor = None

        self._sampling_params = {
            "max_new_tokens": max_tokens,
            "temperature": 0.0,
        }

        engine_kwargs = dict(
            model_path=model_path,
            dtype=dtype,
            tp_size=tp_size,
            trust_remote_code=False,
            disable_cuda_graph=enforce_eager,
            mem_fraction_static=mem_fraction_static,
            **extra_kwargs,
        )
        if ep_size > 1:
            engine_kwargs["ep_size"] = ep_size
        if quantization:
            engine_kwargs["quantization"] = quantization
        if max_model_len:
            engine_kwargs["context_length"] = max_model_len

        import sglang as sgl

        self.engine = sgl.Engine(**engine_kwargs)
        if use_async:
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)

    def get_effective_dtype(self) -> Optional[str]:
        try:
            eng = self.engine or self.async_engine
            if eng is not None:
                return str(eng.server_args.dtype).replace("torch.", "")
        except Exception:
            pass
        return getattr(self, "_effective_dtype", None)

    def inference_fn_offline(self, requests: list[InferenceRequest]) -> list[InferenceResult]:
        """Run synchronous batch VLM/LLM inference via sglang.Engine.generate()."""
        pairs = [self._prepare_sglang_inputs(r) for r in requests]
        prompts = [p for p, _ in pairs]
        images = [im for _, im in pairs]
        gen_kwargs: dict[str, Any] = {
            "prompt": prompts,
            "sampling_params": self._sampling_params,
        }
        if any(im is not None for im in images):
            gen_kwargs["image_data"] = images

        t_start = time.perf_counter()
        outputs = self.engine.generate(**gen_kwargs)
        elapsed_ms = (time.perf_counter() - t_start) * 1000

        results = []
        for req, out in zip(requests, outputs):
            text = out.get("text", "") if isinstance(out, dict) else str(out)
            meta = out.get("meta_info", {}) if isinstance(out, dict) else {}
            output_tokens = meta.get("completion_tokens") or (len(self.tokenizer.encode(text)) if text else 0)
            input_tokens = meta.get("prompt_tokens") or req.input_tokens or 0
            has_images = bool(getattr(req, "images", None))
            results.append(InferenceResult(
                first_token_time_ms=None,
                total_time_ms=elapsed_ms,
                output_tokens=output_tokens,
                input_tokens=input_tokens,
                success=True,
                output_text=text,
                image_tokens=input_tokens if has_images else 0,
            ))
        return results

    async def inference_fn_streaming(self, request: InferenceRequest) -> InferenceResult:
        """Stream a single VLM/LLM request via sglang async_generate for TTFT."""
        formatted, img_data = self._prepare_sglang_inputs(request)
        t_start = time.perf_counter()
        first_token_time_ms = None
        output_text = ""
        prev_length = 0

        sampling_params = self._sampling_params.copy()
        if sampling_params.get("max_new_tokens", 256) > 224:
            sampling_params["max_new_tokens"] = 224
        sampling_params.pop("stream", None)

        gen_kwargs: dict[str, Any] = {
            "prompt": formatted,
            "sampling_params": sampling_params,
            "stream": True,
        }
        if img_data is not None:
            gen_kwargs["image_data"] = img_data

        generator = await self.engine.async_generate(**gen_kwargs)

        if hasattr(generator, "__aiter__"):
            async for chunk in generator:
                current_text = chunk.get("text", "") if isinstance(chunk, dict) else str(chunk)
                delta = current_text[prev_length:]
                if delta and first_token_time_ms is None:
                    first_token_time_ms = (time.perf_counter() - t_start) * 1000
                output_text = current_text
                prev_length = len(current_text)
        else:
            output_text = generator.get("text", "") if isinstance(generator, dict) else str(generator)
            first_token_time_ms = (time.perf_counter() - t_start) * 1000

        total_time_ms = (time.perf_counter() - t_start) * 1000
        output_tokens = len(self.tokenizer.encode(output_text)) if output_text else 0
        input_tokens = getattr(request, "input_tokens", 0) or 0
        has_images = bool(getattr(request, "images", None))
        return InferenceResult(
            first_token_time_ms=first_token_time_ms,
            total_time_ms=total_time_ms,
            output_tokens=output_tokens,
            input_tokens=input_tokens,
            success=True,
            output_text=output_text,
            image_tokens=input_tokens if has_images else 0,
        )

    async def inference_fn_token_stream(self, request: InferenceRequest):
        """Async generator yielding decoded text deltas for serve-layer streaming."""
        formatted, img_data = self._prepare_sglang_inputs(request)
        prev_length = 0
        gen_kwargs: dict[str, Any] = {
            "prompt": formatted,
            "sampling_params": self._sampling_params,
            "stream": True,
        }
        if img_data is not None:
            gen_kwargs["image_data"] = img_data

        generator = await self.engine.async_generate(**gen_kwargs)
        async for chunk in generator:
            current_text = chunk.get("text", "") if isinstance(chunk, dict) else str(chunk)
            delta = current_text[prev_length:]
            if delta:
                yield delta
                prev_length = len(current_text)

    def get_peak_memory_gb(self) -> Optional[float]:
        try:
            return torch.cuda.max_memory_allocated() / (1024 ** 3)
        except Exception:
            return None

    def release_resources(self) -> None:
        if self.engine is not None:
            try:
                self.engine.shutdown()
            except Exception:
                pass
            try:
                del self.engine
            except Exception:
                pass
            self.engine = None

        if self.async_engine is not None:
            try:
                if self._loop and not self._loop.is_closed():
                    self._loop.run_until_complete(self.async_engine.shutdown())
            except Exception:
                pass
            try:
                del self.async_engine
            except Exception:
                pass
            self.async_engine = None

        try:
            if torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()
        except Exception:
            pass

        import gc
        gc.collect()
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

    def parse_args(self):
        args = super().parse_args()
        cfg = self._runner_config

        import argparse
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--tensor-parallel-size", type=int, default=None, dest="tensor_parallel_size")
        parser.add_argument("--expert-parallel-size", type=int, default=None, dest="expert_parallel_size")
        parser.add_argument("--disable-cuda-graph", action="store_true", default=False, dest="disable_cuda_graph")
        extra, _ = parser.parse_known_args()

        tp_size, tp_source = self._resolve_tensor_parallel_size(extra.tensor_parallel_size)
        ep_size = extra.expert_parallel_size if extra.expert_parallel_size is not None else cfg.get("expert_parallel_size", 1)

        self._enforce_eager = extra.disable_cuda_graph or cfg.get("disable_cuda_graph", False)
        self._mem_fraction_static = cfg.get("mem_fraction_static", 0.88)

        print(f"  tensor_parallel_size = {tp_size}  [{tp_source}]")
        if ep_size > 1:
            print(f"  expert_parallel_size = {ep_size}  [cli/yaml]")

        self._parallelism = {
            "tensor_parallel_size": tp_size,
            "pipeline_parallel_size": 1,
            "expert_parallel_size": ep_size,
            "data_parallel_size": 1,
        }
        self._chip_count = tp_size
        return args

    def get_extra_subprocess_args(self, args) -> list[str]:
        extra = [
            "--tensor-parallel-size",
            str(self._parallelism.get("tensor_parallel_size", 1)),
        ]
        if self._parallelism.get("expert_parallel_size", 1) > 1:
            extra += ["--expert-parallel-size", str(self._parallelism["expert_parallel_size"])]
        if self._enforce_eager:
            extra += ["--disable-cuda-graph"]
        return extra


if __name__ == "__main__":
    SGLangVLMRunner().main()

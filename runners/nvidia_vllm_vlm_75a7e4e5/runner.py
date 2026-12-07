"""
AccelMark — NVIDIA vLLM Multimodal (VLM) benchmark runner.

Implements BenchmarkRunner for vLLM with Vision-Language Model support
(Suite I `vlm_standard_v1` as well as standard text suites A–H).
All orchestration logic lives in runners/benchmark_runner.py.
"""

import asyncio
import dataclasses
import logging
import sys
import time
from pathlib import Path
from typing import Any, Optional

# Add repo root to path
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

import torch
from transformers import AutoTokenizer
try:
    from transformers import AutoProcessor
except ImportError:  # pragma: no cover
    AutoProcessor = None

from vllm import LLM, AsyncLLMEngine, SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs

from loadgen.types import InferenceResult
from runners.benchmark_runner import BenchmarkRunner, InferenceRequest
from runners.multimodal import load_pil_images

logging.getLogger("vllm.engine.async_llm_engine").setLevel(logging.WARNING)
logging.getLogger("vllm.engine.llm_engine").setLevel(logging.WARNING)


class VLLMVLMRunner(BenchmarkRunner):
    """Official AccelMark reference VLM runner using vLLM on NVIDIA GPUs."""

    SUPPORTS_STREAMING = True
    SUPPORTS_BATCHING = True
    SUPPORTS_ONLINE = True
    SUPPORTS_MULTI_CHIP = True
    SUPPORTS_MULTIMODAL = True

    SUPPORTED_PRECISIONS = ["bf16", "fp16", "fp32"]
    SUPPORTED_QUANTIZATION_BACKENDS = ["fp8", "compressed-tensors", "gptq_marlin"]

    def __init__(self):
        self.llm: Optional[LLM] = None
        self.engine: Optional[AsyncLLMEngine] = None
        self.tokenizer: Any = None
        self.processor: Any = None
        self.sampling_params: Optional[SamplingParams] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def _get_chip_count(self) -> int:
        """Return the number of available CUDA GPUs."""
        try:
            n = torch.cuda.device_count()
            return n if n > 0 else 1
        except Exception:
            return 1

    def _get_framework_name(self) -> str:
        return "vLLM"

    def _get_framework_version(self) -> str:
        try:
            import vllm
            return vllm.__version__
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

    def _build_vllm_input(self, request: InferenceRequest) -> dict[str, Any] | str:
        """Build vLLM input payload (str for text-only, dict w/ PIL images for VLM)."""
        image_paths = getattr(request, "images", None) or []
        if not image_paths:
            return self.format_prompt(request.prompt)

        imgs = load_pil_images(image_paths, repo_root=_REPO_ROOT)
        formatted = self._format_multimodal_prompt(request.prompt, len(imgs))
        return {
            "prompt": formatted,
            "multi_modal_data": {"image": imgs[0] if len(imgs) == 1 else imgs},
        }

    def load_model(self, model_path: str, parallelism: dict) -> None:
        """Load VLM/LLM — sync LLM for offline/accuracy, async engine for streaming."""
        tp_size = parallelism["tensor_parallel_size"]
        pp_size = parallelism["pipeline_parallel_size"]
        ep_size = parallelism.get("expert_parallel_size", 1)
        assert pp_size <= 1, "Pipeline parallelism is not supported in VLLMVLMRunner"

        max_tokens = parallelism["max_tokens"]
        max_model_len = parallelism["max_model_len"]
        use_async = parallelism["use_async"]
        enforce_eager = getattr(self, "_enforce_eager", False)

        cfg = getattr(self, "_runner_config", {})
        max_num_seqs = cfg.get("max_num_seqs", 256)
        gpu_memory_util = cfg.get("gpu_memory_utilization", 0.90)
        max_images = int(cfg.get("max_images_per_prompt", 4))
        extra_kwargs = dict(cfg.get("engine_kwargs") or {})

        valid_fields: set[str] = set()
        try:
            from vllm.engine.arg_utils import EngineArgs as _EngineArgs
            valid_fields = {f.name for f in dataclasses.fields(_EngineArgs)}
            dropped = {k: v for k, v in extra_kwargs.items() if k not in valid_fields}
            if dropped:
                print(f"  Warning: ignored unsupported engine_kwargs keys: {list(dropped)}")
            extra_kwargs = {k: v for k, v in extra_kwargs.items() if k in valid_fields}
        except Exception:
            pass

        if (not valid_fields or "limit_mm_per_prompt" in valid_fields) and "limit_mm_per_prompt" not in extra_kwargs:
            extra_kwargs["limit_mm_per_prompt"] = {"image": max_images}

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

        self.sampling_params = SamplingParams(max_tokens=max_tokens, temperature=0.0)

        common_kwargs = dict(
            model=model_path,
            dtype=dtype,
            tensor_parallel_size=tp_size,
            trust_remote_code=False,
            enforce_eager=enforce_eager,
            gpu_memory_utilization=gpu_memory_util,
            **extra_kwargs,
        )
        if ep_size > 1:
            common_kwargs["enable_expert_parallel"] = True
        if quantization:
            common_kwargs["quantization"] = quantization
        if max_model_len:
            common_kwargs["max_model_len"] = max_model_len

        if not use_async:
            common_kwargs.setdefault("max_num_seqs", max_num_seqs)
            self.llm = LLM(**common_kwargs)
        else:
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            self.engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(**common_kwargs))

    def get_effective_dtype(self) -> Optional[str]:
        try:
            if self.llm is not None:
                return str(self.llm.llm_engine.model_config.dtype).replace("torch.", "")
            if self.engine is not None:
                return str(self.engine.engine.model_config.dtype).replace("torch.", "")
        except Exception:
            pass
        return getattr(self, "_effective_dtype", None)

    def inference_fn_offline(self, requests: list[InferenceRequest]) -> list[InferenceResult]:
        """Run batched VLM/LLM inference via vLLM LLM.generate()."""
        payloads = [self._build_vllm_input(r) for r in requests]
        t_start = time.perf_counter()
        outputs = self.llm.generate(payloads, self.sampling_params)
        elapsed_ms = (time.perf_counter() - t_start) * 1000

        self._last_accuracy_outputs = [o.outputs[0].text for o in outputs]

        results = []
        for req, output in zip(requests, outputs):
            prompt_tokens = len(getattr(output, "prompt_token_ids", []) or []) or (req.input_tokens or 0)
            has_images = bool(getattr(req, "images", None))
            results.append(InferenceResult(
                first_token_time_ms=None,
                total_time_ms=elapsed_ms,
                output_tokens=len(output.outputs[0].token_ids),
                input_tokens=prompt_tokens,
                success=True,
                output_text=output.outputs[0].text,
                image_tokens=prompt_tokens if has_images else 0,
            ))
        return results

    async def inference_fn_streaming(self, request: InferenceRequest) -> InferenceResult:
        """Stream a single VLM/LLM request, measuring TTFT."""
        from vllm.utils import random_uuid

        payload = self._build_vllm_input(request)
        request_id = random_uuid()
        t_start = time.perf_counter()
        first_token_time_ms = None
        output_tokens = 0
        output_text = ""

        async for output in self.engine.generate(payload, self.sampling_params, request_id):
            if first_token_time_ms is None and len(output.outputs[0].token_ids) > 0:
                first_token_time_ms = (time.perf_counter() - t_start) * 1000
            output_tokens = len(output.outputs[0].token_ids)
            output_text = output.outputs[0].text

        total_time_ms = (time.perf_counter() - t_start) * 1000
        has_images = bool(getattr(request, "images", None))
        return InferenceResult(
            first_token_time_ms=first_token_time_ms,
            total_time_ms=total_time_ms,
            output_tokens=output_tokens,
            input_tokens=getattr(request, "input_tokens", 0) or 0,
            success=True,
            output_text=output_text,
            image_tokens=(getattr(request, "input_tokens", 0) or 0) if has_images else 0,
        )

    async def inference_fn_token_stream(self, request: InferenceRequest):
        """Yield decoded text deltas for serve-layer SSE streaming."""
        from vllm.utils import random_uuid

        payload = self._build_vllm_input(request)
        request_id = random_uuid()
        prev_length = 0

        async for output in self.engine.generate(payload, self.sampling_params, request_id):
            current_text = output.outputs[0].text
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
        if self.llm is not None:
            try:
                del self.llm
            except Exception:
                pass
            self.llm = None

        if self.engine is not None:
            try:
                if self._loop and not self._loop.is_closed():
                    self._loop.run_until_complete(self.engine.shutdown())
            except Exception:
                pass
            try:
                del self.engine
            except Exception:
                pass
            self.engine = None

        try:
            from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
            cleanup_dist_env_and_memory(shutdown_ray=False)
        except Exception:
            try:
                from vllm.distributed.parallel_state import (
                    destroy_distributed_environment,
                    destroy_model_parallel,
                )
                destroy_model_parallel()
                destroy_distributed_environment()
            except Exception:
                pass

        try:
            if torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()
        except Exception:
            pass

    def parse_args(self):
        args = super().parse_args()
        cfg = self._runner_config

        import argparse
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--tensor-parallel-size", type=int, default=None, dest="tensor_parallel_size")
        parser.add_argument("--pipeline-parallel-size", type=int, default=None, dest="pipeline_parallel_size")
        parser.add_argument("--expert-parallel-size", type=int, default=None, dest="expert_parallel_size")
        parser.add_argument("--enforce-eager", action="store_true", default=False, dest="enforce_eager")
        extra, _ = parser.parse_known_args()

        tp_size, tp_source = self._resolve_tensor_parallel_size(extra.tensor_parallel_size)
        pp_size = extra.pipeline_parallel_size if extra.pipeline_parallel_size is not None else cfg.get("pipeline_parallel_size", 1)
        ep_size = extra.expert_parallel_size if extra.expert_parallel_size is not None else cfg.get("expert_parallel_size", 1)
        self._enforce_eager = extra.enforce_eager or cfg.get("enforce_eager", False)

        print(f"  tensor_parallel_size = {tp_size}  [{tp_source}]")
        if ep_size > 1:
            print(f"  expert_parallel_size = {ep_size}  [cli/yaml]")

        self._parallelism = {
            "tensor_parallel_size": tp_size,
            "pipeline_parallel_size": pp_size,
            "expert_parallel_size": ep_size,
            "data_parallel_size": 1,
        }
        self._chip_count = tp_size * pp_size
        self._precision = getattr(args, "precision", None)
        return args

    def get_extra_subprocess_args(self, args) -> list[str]:
        extra = [
            "--tensor-parallel-size",
            str(self._parallelism.get("tensor_parallel_size", 1)),
        ]
        if self._parallelism.get("pipeline_parallel_size", 1) > 1:
            extra += ["--pipeline-parallel-size", str(self._parallelism["pipeline_parallel_size"])]
        if self._parallelism.get("expert_parallel_size", 1) > 1:
            extra += ["--expert-parallel-size", str(self._parallelism["expert_parallel_size"])]
        if self._enforce_eager:
            extra += ["--enforce-eager"]
        return extra


if __name__ == "__main__":
    VLLMVLMRunner().main()

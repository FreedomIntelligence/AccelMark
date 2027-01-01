"""AccelMark reference candidate for Enflame GCU (vLLM 0.11.x + vllm-gcu).

Adapted from AccelMark's Iluvatar runner (Apache-2.0). Uses the vendor's
registered GCU backend, not CUDA. Hardware validation is pending.
"""

import asyncio
import gc
import os
import sys
import time
from pathlib import Path
from typing import Optional

# The vendor GCUPlatform also requests spawn for its worker processes.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

# Add repo root to path
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from runners.benchmark_runner import BenchmarkRunner, InferenceRequest
from loadgen.types import InferenceResult


import logging
logging.getLogger("vllm.engine.async_llm_engine").setLevel(logging.WARNING)
logging.getLogger("vllm.engine.llm_engine").setLevel(logging.WARNING)


class EnflameVLLMGCURunner(BenchmarkRunner):
    """vLLM on Enflame S60 GCU via the vendor vllm-gcu plugin."""

    SUPPORTS_STREAMING  = True
    SUPPORTS_BATCHING   = True
    SUPPORTS_ONLINE     = True
    SUPPORTS_MULTI_CHIP = True  # Vendor ECCL support; TP > 1 remains unvalidated.

    SUPPORTED_PRECISIONS = ["bf16", "fp16"]
    # Only native precision is in the initial bring-up scope. Do not claim
    # Suite C quantization support before hardware validation.
    SUPPORTED_QUANTIZATION_BACKENDS = []

    def __init__(self):
        self.llm             = None  # vllm.LLM (offline / accuracy)
        self.engine          = None  # vllm.AsyncLLMEngine (online / streaming)
        self.tokenizer       = None
        self.sampling_params = None
        self._loop: asyncio.AbstractEventLoop = None

    @staticmethod
    def _gcu():
        import torch
        import torch_gcu  # noqa: F401; registers torch.gcu
        return torch.gcu

    def _get_chip_count(self) -> int:
        count = int(self._gcu().device_count())
        if count < 1:
            raise RuntimeError("No Enflame GCU is visible to torch_gcu")
        return count

    def _get_framework_name(self) -> str:
        return "vllm-gcu"

    def _get_framework_version(self) -> str:
        from importlib.metadata import PackageNotFoundError, version
        try:
            return version("vllm-gcu")
        except PackageNotFoundError:
            import vllm
            return f"vllm {vllm.__version__} (GCU plugin version unavailable)"

    def get_model_format(self) -> str:
        return "HuggingFace original"

    @staticmethod
    def _get_engine_arg_fields() -> set[str]:
        try:
            import dataclasses
            from vllm.engine.arg_utils import EngineArgs
            return {f.name for f in dataclasses.fields(EngineArgs)}
        except Exception:
            return set()

    def load_model(self, model_path: str, parallelism: dict) -> None:
        self._gcu()
        from vllm.platforms import current_platform
        if getattr(current_platform, "device_type", None) != "gcu":
            raise RuntimeError(f"vLLM GCU backend not active: {current_platform!r}")
        from transformers import AutoTokenizer
        from vllm import LLM, AsyncLLMEngine, SamplingParams
        from vllm.engine.arg_utils import AsyncEngineArgs

        tp_size       = parallelism["tensor_parallel_size"]
        if not 1 <= tp_size <= self._get_chip_count():
            raise ValueError(f"TP={tp_size} exceeds available GCU devices")
        pp_size       = parallelism["pipeline_parallel_size"]
        ep_size       = parallelism.get("expert_parallel_size", 1)
        assert pp_size <= 1, (
            "Pipeline parallelism is not supported in this runner. "
            "Use --tensor-parallel-size."
        )

        max_tokens    = parallelism["max_tokens"]
        max_model_len = parallelism["max_model_len"]
        use_async     = parallelism["use_async"]
        enforce_eager = getattr(self, "_enforce_eager", False)

        cfg             = getattr(self, "_runner_config", {})
        max_num_seqs    = cfg.get("max_num_seqs", 512)
        memory_util     = cfg.get("gpu_memory_utilization", 0.90)
        extra_kwargs    = dict(cfg.get("engine_kwargs") or {})

        _valid_engine_fields = self._get_engine_arg_fields()
        if _valid_engine_fields:
            _dropped = {k: v for k, v in extra_kwargs.items()
                        if k not in _valid_engine_fields}
            if _dropped:
                print(f"  Warning: engine_kwargs keys not supported by this "
                      f"vllm-gcu / vLLM version and will be ignored: "
                      f"{list(_dropped)}")
            extra_kwargs = {k: v for k, v in extra_kwargs.items()
                            if k in _valid_engine_fields}

        effective_precision = getattr(self, "_effective_precision", "BF16").upper()
        precision           = (getattr(self, "_precision", None) or effective_precision).upper()
        _dtype_override     = getattr(self, "_precision_dtype_override", None)
        _prec_eng_kwargs    = dict(getattr(self, "_precision_engine_kwargs", None) or {})
        quantization        = _prec_eng_kwargs.pop("quantization", None)

        _NATIVE_DTYPE_MAP = {"BF16": "bfloat16", "FP16": "float16", "FP32": "float32"}
        dtype = _NATIVE_DTYPE_MAP.get(precision, "auto")
        self._quantization_method = quantization

        if _dtype_override:
            dtype = _dtype_override
        if _prec_eng_kwargs:
            _prec_eng_kwargs.update(extra_kwargs)
            extra_kwargs = _prec_eng_kwargs

        if "speculative_model" in extra_kwargs and "speculative_config" not in extra_kwargs:
            extra_kwargs["speculative_config"] = {
                "model": extra_kwargs.pop("speculative_model"),
                "num_speculative_tokens": extra_kwargs.pop("num_speculative_tokens", 4),
                "draft_tensor_parallel_size": extra_kwargs.pop(
                    "speculative_draft_tensor_parallel_size", 1
                ),
            }

        print(
            f"Loading model: precision={precision}, dtype={dtype}"
            + (f", quantization_method={self._quantization_method}"
               if self._quantization_method else "")
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=False
        )
        self.sampling_params = SamplingParams(max_tokens=max_tokens, temperature=0.0)

        base_kwargs = dict(
            model=model_path,
            dtype=dtype,
            tensor_parallel_size=tp_size,
            trust_remote_code=False,
            enforce_eager=enforce_eager,
        )
        if ep_size > 1:
            base_kwargs["enable_expert_parallel"] = True
        if quantization:
            base_kwargs["quantization"] = quantization
        if max_model_len:
            base_kwargs["max_model_len"] = max_model_len

        if not use_async:
            self.llm = LLM(**{
                **base_kwargs,
                "max_num_seqs": max_num_seqs,
                "gpu_memory_utilization": memory_util,
                **extra_kwargs,
            })
        else:
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            engine_args = AsyncEngineArgs(**{
                **base_kwargs,
                "gpu_memory_utilization": memory_util,
                **extra_kwargs,
            })
            self.engine = AsyncLLMEngine.from_engine_args(engine_args)

    def get_effective_dtype(self) -> Optional[str]:
        try:
            if self.llm is not None:
                return str(self.llm.llm_engine.model_config.dtype).replace("torch.", "")
            if self.engine is not None:
                config = getattr(self.engine, "model_config", None)
                if config is None:
                    config = self.engine.engine.model_config
                return str(config.dtype).replace("torch.", "")
        except Exception:
            pass
        return getattr(self, "_effective_dtype", None)

    def inference_fn_offline(self, requests: list[InferenceRequest]) -> list[InferenceResult]:
        formatted = [self._format_prompt(r.prompt) for r in requests]
        t_start = time.perf_counter()
        outputs = self.llm.generate(formatted, self.sampling_params)
        elapsed = time.perf_counter() - t_start

        self._last_accuracy_outputs = [o.outputs[0].text for o in outputs]

        return [
            InferenceResult(
                first_token_time_ms=None,
                total_time_ms=elapsed * 1000,
                output_tokens=len(o.outputs[0].token_ids),
                input_tokens=len(o.prompt_token_ids),
                success=True,
                output_text=o.outputs[0].text,
            )
            for o in outputs
        ]

    async def inference_fn_streaming(self, request: InferenceRequest) -> InferenceResult:
        from uuid import uuid4

        formatted           = self._format_prompt(request.prompt)
        request_id          = uuid4().hex
        t_start             = time.perf_counter()
        first_token_time_ms = None
        output_tokens       = 0
        output_text         = ""
        input_tokens        = 0

        async for output in self.engine.generate(
            formatted, self.sampling_params, request_id
        ):
            if not output.outputs:
                continue
            if first_token_time_ms is None and len(output.outputs[0].token_ids) > 0:
                first_token_time_ms = (time.perf_counter() - t_start) * 1000
            if output.prompt_token_ids is not None:
                input_tokens = len(output.prompt_token_ids)
            output_tokens = len(output.outputs[0].token_ids)
            output_text   = output.outputs[0].text

        return InferenceResult(
            first_token_time_ms=first_token_time_ms,
            total_time_ms=(time.perf_counter() - t_start) * 1000,
            output_tokens=output_tokens,
            input_tokens=input_tokens,
            success=output_tokens > 0,
            output_text=output_text,
        )

    async def inference_fn_token_stream(self, request: InferenceRequest):
        from uuid import uuid4

        formatted   = self._format_prompt(request.prompt)
        request_id  = uuid4().hex
        prev_length = 0

        async for output in self.engine.generate(
            formatted, self.sampling_params, request_id
        ):
            if not output.outputs:
                continue
            current_text = output.outputs[0].text
            delta        = current_text[prev_length:]
            if delta:
                yield delta
                prev_length = len(current_text)

    def get_peak_memory_gb(self) -> Optional[float]:
        # Parent-process allocator stats can be zero when v1 workers own the
        # device. Never report a misleading zero as global device peak.
        try:
            peak = self._gcu().max_memory_allocated()
            return peak / (1024 ** 3) if peak > 0 else None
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
                    import inspect
                    result = self.engine.shutdown()
                    if inspect.isawaitable(result):
                        self._loop.run_until_complete(result)
            except Exception:
                pass
            try:
                del self.engine
            except Exception:
                pass
            self.engine = None
        if self._loop is not None and not self._loop.is_closed():
            try:
                self._loop.close()
            except Exception:
                pass
        self._loop = None

        try:
            from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
            cleanup_dist_env_and_memory(shutdown_ray=False)
        except Exception:
            try:
                from vllm.distributed.parallel_state import (
                    destroy_model_parallel,
                    destroy_distributed_environment,
                )
                destroy_model_parallel()
                destroy_distributed_environment()
            except Exception:
                pass

        try:
            import torch
            if torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()
        except Exception:
            pass

        gc.collect()
        try:
            gcu = self._gcu()
            gcu.empty_cache()
            gcu.reset_peak_memory_stats()
        except Exception:
            pass

    def _release_gpu_memory(self) -> None:
        # Base implementation uses CUDA APIs. Use GCU-only cleanup instead.
        self.release_resources()

    def parse_args(self):
        """Add vendor-specific options, preserving the upstream CLI contract."""
        args = super().parse_args()
        cfg = self._runner_config

        import argparse
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--tensor-parallel-size", type=int, default=None,
                            dest="tensor_parallel_size")
        parser.add_argument("--expert-parallel-size", type=int, default=None,
                            dest="expert_parallel_size")
        parser.add_argument("--enforce-eager", action="store_true", default=False,
                            dest="enforce_eager")
        extra, _ = parser.parse_known_args()

        tp_size, _tp_source = self._resolve_tensor_parallel_size(
            extra.tensor_parallel_size
        )
        ep_size = (extra.expert_parallel_size
                   if extra.expert_parallel_size is not None
                   else cfg.get("expert_parallel_size", 1))
        self._enforce_eager = extra.enforce_eager or cfg.get("enforce_eager", True)

        print(f"  tensor_parallel_size = {tp_size}  [{_tp_source}]")
        if ep_size > 1:
            print(f"  expert_parallel_size = {ep_size}  [cli/yaml]")

        if not self.SUPPORTS_MULTI_CHIP and tp_size > 1:
            print(f"Warning: {self.__class__.__name__} does not support multi-chip. "
                  f"Ignoring tensor_parallel_size={tp_size}, using 1.")
            tp_size = 1
            ep_size = 1

        self._parallelism = {
            "tensor_parallel_size": tp_size,
            "pipeline_parallel_size": 1,
            "expert_parallel_size": ep_size,
            "data_parallel_size": 1,
        }
        self._chip_count = tp_size
        self._precision = getattr(args, "precision", None)
        return args

    def get_extra_subprocess_args(self, args) -> list[str]:
        extra = [
            "--tensor-parallel-size",
            str(self._parallelism.get("tensor_parallel_size", 1)),
        ]
        if self._parallelism.get("expert_parallel_size", 1) > 1:
            extra += ["--expert-parallel-size",
                      str(self._parallelism["expert_parallel_size"])]
        if self._enforce_eager:
            extra += ["--enforce-eager"]
        return extra


if __name__ == "__main__":
    EnflameVLLMGCURunner().main()

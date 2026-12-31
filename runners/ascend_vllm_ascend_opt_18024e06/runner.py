"""
AccelMark — Optimized in-process Huawei Ascend NPU runner (vllm-ascend >= 0.18 / 0.35).

Eliminates HTTP/FastAPI/SSE serialization overhead and httpx 100-connection limits
by dispatching all offline requests in one `vllm.LLM.generate()` call and streaming
online/interactive requests directly via `AsyncLLMEngine`.

Key features over baseline `ascend_vllm_ascend_d4aa9fda`:
  - Sets `VLLM_WORKER_MULTIPROC_METHOD=spawn` prior to torch/vllm imports
  - Full multimodal support (`SUPPORTS_MULTIMODAL = True`) for Suite I (Qwen3-VL, etc.)
  - Configurable `chat_template_kwargs` (e.g. `{"enable_thinking": false}`)
  - Supports `compressed-tensors`, `gptq`, and Huawei ModelSlim `ascend` quantization
  - Passes validated `engine_kwargs` (e.g. `compilation_config`, `additional_config`,
    `speculative_config`, `kv_cache_dtype`, `async_scheduling`, `block_size`, etc.)
  - Supports custom `framework_label` in runner config YAML/JSON
"""

import os

# Must run before any torch / torch_npu / vllm import to prevent NPU fork errors.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

import argparse
import asyncio
import dataclasses
import gc
import inspect
import logging
import sys
import time
from pathlib import Path
from typing import Any, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from loadgen.types import InferenceResult
from runners.benchmark_runner import BenchmarkRunner, InferenceRequest
from runners.multimodal import load_pil_images

logging.getLogger("vllm.engine.async_llm_engine").setLevel(logging.WARNING)
logging.getLogger("vllm.engine.llm_engine").setLevel(logging.WARNING)


class AscendVLLMOptRunner(BenchmarkRunner):
    """Optimized in-process vllm-ascend runner supporting text, MoE, spec-decode, and VLM."""

    SUPPORTS_STREAMING = True
    SUPPORTS_BATCHING = True
    SUPPORTS_ONLINE = True
    SUPPORTS_MULTI_CHIP = True
    SUPPORTS_MULTIMODAL = True

    SUPPORTED_PRECISIONS = ["bf16", "fp16", "fp32"]
    SUPPORTED_QUANTIZATION_BACKENDS = ["compressed-tensors", "gptq", "ascend"]

    def __init__(self):
        self.llm: Any = None
        self.engine: Any = None
        self.tokenizer: Any = None
        self.processor: Any = None
        self.sampling_params: Any = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._is_multimodal: bool = False
        self._chat_template_kwargs: dict[str, Any] = {}

    def _get_chip_count(self) -> int:
        try:
            import torch_npu

            n = torch_npu.npu.device_count()
            if n > 0:
                return n
        except Exception:
            pass
        try:
            import torch

            n = torch.cuda.device_count()
            if n > 0:
                return n
        except Exception:
            pass
        return 1

    def _get_framework_name(self) -> str:
        cfg = getattr(self, "_runner_config", None) or {}
        label = cfg.get("framework_label")
        if label:
            return str(label)
        return "vLLM-Ascend-Native"

    def _get_framework_version(self) -> str:
        try:
            import vllm_ascend

            ver = getattr(vllm_ascend, "__version__", None)
            if ver:
                return str(ver)
        except Exception:
            pass
        try:
            import vllm

            return str(getattr(vllm, "__version__", "unknown"))
        except Exception:
            return "unknown"

    def format_prompt(self, prompt: str) -> str:
        """Apply tokenizer chat template with optional config `chat_template_kwargs`."""
        tokenizer = getattr(self, "tokenizer", None)
        if tokenizer and getattr(tokenizer, "chat_template", None):
            messages = [{"role": "user", "content": prompt}]
            kwargs = dict(self._chat_template_kwargs or {})
            try:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    **kwargs,
                )
            except TypeError:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        return prompt

    def _format_multimodal_prompt(self, prompt: str, num_images: int) -> str:
        """Format prompt with VLM processor chat template when images are attached."""
        proc = self.processor
        kwargs = dict(self._chat_template_kwargs or {})
        if proc is not None and hasattr(proc, "apply_chat_template"):
            content = [{"type": "image"} for _ in range(num_images)]
            content.append({"type": "text", "text": prompt})
            messages = [{"role": "user", "content": content}]
            try:
                return proc.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    **kwargs,
                )
            except TypeError:
                try:
                    return proc.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                except Exception:
                    pass
            except Exception:
                pass
        prefix = "<image>\n" * max(1, num_images)
        return self.format_prompt(prefix + prompt)

    def _build_vllm_input(self, request: InferenceRequest) -> Any:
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
        from transformers import AutoTokenizer
        from vllm import AsyncLLMEngine, LLM, SamplingParams
        from vllm.engine.arg_utils import AsyncEngineArgs, EngineArgs

        try:
            from transformers import AutoProcessor
        except ImportError:
            AutoProcessor = None

        tp_size = parallelism["tensor_parallel_size"]
        pp_size = parallelism["pipeline_parallel_size"]
        ep_size = parallelism.get("expert_parallel_size", 1)
        assert pp_size <= 1, "Pipeline parallelism is not supported in AscendVLLMOptRunner"

        max_tokens = parallelism["max_tokens"]
        max_model_len = parallelism["max_model_len"]
        use_async = parallelism["use_async"]
        enforce_eager = getattr(self, "_enforce_eager", False)

        cfg = dict(getattr(self, "_runner_config", None) or {})
        self._chat_template_kwargs = dict(cfg.get("chat_template_kwargs") or {})
        max_num_seqs = cfg.get("max_num_seqs", 512)
        npu_memory_util = cfg.get("gpu_memory_utilization", 0.90)
        max_images = int(cfg.get("max_images_per_prompt", 1))
        extra_kwargs = dict(cfg.get("engine_kwargs") or {})

        suite_obj = getattr(self, "_current_suite", None) or {}
        suite_id = str(suite_obj.get("suite_id") or getattr(self, "_suite_id", "") or "")
        self._is_multimodal = (
            suite_obj.get("modality") == "multimodal"
            or suite_id.startswith("suite_I")
            or bool(cfg.get("multimodal", False))
        )

        # Filter extra_kwargs against installed EngineArgs / AsyncEngineArgs fields.
        target_cls = AsyncEngineArgs if use_async else EngineArgs
        valid_fields: set[str] = set()
        try:
            valid_fields = {f.name for f in dataclasses.fields(target_cls)}
            # Preserve common engine kwargs accepted by LLM(**kwargs) even if renamed
            valid_fields.update({f.name for f in dataclasses.fields(EngineArgs)})
            dropped = {k: v for k, v in extra_kwargs.items() if k not in valid_fields}
            if dropped:
                print(
                    f"  Warning: engine_kwargs keys not supported by installed "
                    f"vllm-ascend and ignored: {sorted(dropped)}"
                )
            extra_kwargs = {k: v for k, v in extra_kwargs.items() if k in valid_fields}
        except Exception:
            pass

        if self._is_multimodal and (not valid_fields or "limit_mm_per_prompt" in valid_fields):
            extra_kwargs.setdefault("limit_mm_per_prompt", {"image": max_images})

        effective_precision = getattr(self, "_effective_precision", "BF16").upper()
        precision = getattr(self, "_precision", None) or effective_precision
        dtype_override = getattr(self, "_precision_dtype_override", None)
        prec_eng_kwargs = dict(getattr(self, "_precision_engine_kwargs", None) or {})
        quantization = prec_eng_kwargs.pop("quantization", None) or extra_kwargs.get("quantization")

        native_dtype_map = {"BF16": "bfloat16", "FP16": "float16", "FP32": "float32"}
        dtype = native_dtype_map.get(precision, "auto")
        self._quantization_method = quantization

        if dtype_override:
            dtype = dtype_override
        if prec_eng_kwargs:
            prec_eng_kwargs.update(extra_kwargs)
            extra_kwargs = prec_eng_kwargs

        # Normalize flat speculative keys if present
        if "speculative_model" in extra_kwargs and "speculative_config" not in extra_kwargs:
            extra_kwargs["speculative_config"] = {
                "model": extra_kwargs.pop("speculative_model"),
                "num_speculative_tokens": extra_kwargs.pop("num_speculative_tokens", 3),
                "draft_tensor_parallel_size": extra_kwargs.pop(
                    "speculative_draft_tensor_parallel_size", 1
                ),
            }

        # Avoid overriding explicit engine_kwargs dtype (e.g. float16 GPTQ or auto W8A8)
        if "dtype" in extra_kwargs:
            dtype = extra_kwargs.pop("dtype")

        print(
            f"[AscendVLLMOptRunner] mode={'async' if use_async else 'sync'} "
            f"precision={precision} dtype={dtype} quant={self._quantization_method} "
            f"mm={self._is_multimodal} max_num_seqs={max_num_seqs} "
            f"util={npu_memory_util} chat_kwargs={self._chat_template_kwargs}"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
        if self._is_multimodal and AutoProcessor is not None:
            try:
                self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=False)
            except Exception as exc:
                print(f"  Warning: AutoProcessor load skipped ({exc})")
                self.processor = None

        self.sampling_params = SamplingParams(max_tokens=max_tokens, temperature=0.0)

        common_kwargs: dict[str, Any] = dict(
            model=model_path,
            dtype=dtype,
            tensor_parallel_size=tp_size,
            trust_remote_code=False,
            enforce_eager=enforce_eager,
            gpu_memory_utilization=npu_memory_util,
            **extra_kwargs,
        )
        if ep_size > 1:
            common_kwargs["enable_expert_parallel"] = True
        if quantization and "quantization" not in common_kwargs:
            common_kwargs["quantization"] = quantization
        if max_model_len and "max_model_len" not in common_kwargs:
            common_kwargs["max_model_len"] = max_model_len

        common_kwargs.setdefault("max_num_seqs", max_num_seqs)

        if not use_async:
            self.llm = LLM(**common_kwargs)
        else:
            # Filter strictly to AsyncEngineArgs fields to avoid TypeError in newer vLLM.
            try:
                async_valid = {f.name for f in dataclasses.fields(AsyncEngineArgs)}
                common_kwargs = {k: v for k, v in common_kwargs.items() if k in async_valid}
            except Exception:
                pass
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
        payloads = [self._build_vllm_input(r) for r in requests]
        t_start = time.perf_counter()
        outputs = self.llm.generate(payloads, self.sampling_params, use_tqdm=False)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        self._last_accuracy_outputs = [o.outputs[0].text for o in outputs]

        results = []
        for req, output in zip(requests, outputs):
            prompt_tokens = len(getattr(output, "prompt_token_ids", []) or []) or (req.input_tokens or 0)
            has_images = bool(getattr(req, "images", None))
            results.append(
                InferenceResult(
                    first_token_time_ms=None,
                    total_time_ms=elapsed_ms,
                    output_tokens=len(output.outputs[0].token_ids),
                    input_tokens=prompt_tokens,
                    success=True,
                    output_text=output.outputs[0].text,
                    image_tokens=prompt_tokens if has_images else 0,
                )
            )
        return results

    async def inference_fn_streaming(self, request: InferenceRequest) -> InferenceResult:
        try:
            from vllm.utils import random_uuid
        except ImportError:
            import uuid

            def random_uuid() -> str:
                return uuid.uuid4().hex

        payload = self._build_vllm_input(request)
        request_id = random_uuid()
        t_start = time.perf_counter()
        first_token_time_ms = None
        output_tokens = 0
        input_tokens = 0
        output_text = ""

        async for output in self.engine.generate(payload, self.sampling_params, request_id):
            if first_token_time_ms is None and len(output.outputs[0].token_ids) > 0:
                first_token_time_ms = (time.perf_counter() - t_start) * 1000.0
            output_tokens = len(output.outputs[0].token_ids)
            output_text = output.outputs[0].text
            ptids = getattr(output, "prompt_token_ids", None)
            if ptids:
                input_tokens = len(ptids)

        total_time_ms = (time.perf_counter() - t_start) * 1000.0
        has_images = bool(getattr(request, "images", None))
        if not input_tokens:
            input_tokens = getattr(request, "input_tokens", 0) or 0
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
        try:
            from vllm.utils import random_uuid
        except ImportError:
            import uuid

            def random_uuid() -> str:
                return uuid.uuid4().hex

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
            import torch_npu

            return torch_npu.npu.max_memory_allocated() / (1024 ** 3)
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
                res = self.engine.shutdown()
                if inspect.isawaitable(res) and self._loop and not self._loop.is_closed():
                    self._loop.run_until_complete(res)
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

        gc.collect()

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
            import torch

            if torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()
        except Exception:
            pass

        try:
            import torch_npu

            torch_npu.npu.empty_cache()
        except Exception:
            pass

    def parse_args(self):
        args = super().parse_args()
        cfg = self._runner_config or {}
        self._suite_id = str(getattr(args, "suite", "") or "")

        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--tensor-parallel-size", type=int, default=None, dest="tensor_parallel_size")
        parser.add_argument("--pipeline-parallel-size", type=int, default=None, dest="pipeline_parallel_size")
        parser.add_argument("--expert-parallel-size", type=int, default=None, dest="expert_parallel_size")
        parser.add_argument("--enforce-eager", action="store_true", default=False, dest="enforce_eager")
        extra, _ = parser.parse_known_args()

        tp_size, tp_source = self._resolve_tensor_parallel_size(extra.tensor_parallel_size)
        pp_size = extra.pipeline_parallel_size if extra.pipeline_parallel_size is not None else cfg.get("pipeline_parallel_size", 1)
        ep_size = extra.expert_parallel_size if extra.expert_parallel_size is not None else cfg.get("expert_parallel_size", 1)
        self._enforce_eager = extra.enforce_eager or bool(cfg.get("enforce_eager", False))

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
    AscendVLLMOptRunner().main()

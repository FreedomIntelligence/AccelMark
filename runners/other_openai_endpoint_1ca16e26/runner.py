"""
AccelMark — Universal OpenAI-compatible HTTP endpoint runner.

Connects to any deployed OpenAI-compatible serving cluster/endpoint
(NVIDIA Dynamo, llm-d, SGLang Router, KTransformers CPU+GPU Hybrid,
vLLM + LMCache, Mooncake, TensorRT-LLM, TGI, etc.) without tying
AccelMark to a single monolithic inference engine.

All orchestration, SLA/Goodput calculation, and result schemas live in
runners/benchmark_runner.py.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import mimetypes
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

try:
    import httpx
    HAS_HTTPX = True
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore
    HAS_HTTPX = False

from loadgen.types import InferenceResult
from runners.benchmark_runner import BenchmarkRunner, InferenceRequest


def _encode_image_data_url(image_path: str, repo_root: Path = _REPO_ROOT) -> str:
    """Read an image file relative to repo_root (or absolute) and return a base64 data URL."""
    p = Path(image_path)
    if not p.is_absolute():
        p = repo_root / image_path
    mime, _ = mimetypes.guess_type(str(p))
    mime = mime or "image/png"
    raw = p.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _build_messages(request: InferenceRequest, repo_root: Path = _REPO_ROOT) -> list[dict[str, Any]]:
    """Convert an InferenceRequest (text or multimodal) into OpenAI chat messages."""
    image_paths = getattr(request, "images", None) or []
    if not image_paths:
        return [{"role": "user", "content": request.prompt}]

    content: list[dict[str, Any]] = []
    for img in image_paths:
        content.append({
            "type": "image_url",
            "image_url": {"url": _encode_image_data_url(img, repo_root=repo_root)},
        })
    content.append({"type": "text", "text": request.prompt})
    return [{"role": "user", "content": content}]


def _parse_sse_event_line(raw_line: str) -> tuple[bool, str, Optional[int]]:
    """
    Parse one raw SSE line from an OpenAI-compatible /chat/completions stream.

    Returns:
        (is_done, delta_text, completion_tokens_from_usage)
    """
    line = raw_line.strip()
    if not line or not line.startswith("data:"):
        return False, "", None
    payload = line[5:].strip()
    if payload == "[DONE]":
        return True, "", None
    try:
        obj = json.loads(payload)
    except json.JSONDecodeError:
        return False, "", None

    usage = obj.get("usage")
    completion_tokens = None
    if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
        completion_tokens = int(usage["completion_tokens"])

    delta_text = ""
    choices = obj.get("choices") or []
    if choices and isinstance(choices[0], dict):
        delta = choices[0].get("delta") or choices[0].get("message") or {}
        if isinstance(delta, dict):
            delta_text = (
                delta.get("content")
                or delta.get("reasoning_content")
                or choices[0].get("text")
                or ""
            )
    return False, delta_text, completion_tokens


class OpenAIEndpointRunner(BenchmarkRunner):
    """Benchmark any OpenAI-compatible HTTP serving endpoint (`/v1/chat/completions`)."""

    SUPPORTS_STREAMING = True
    SUPPORTS_BATCHING = True
    SUPPORTS_ONLINE = True
    SUPPORTS_MULTI_CHIP = True
    SUPPORTS_MULTIMODAL = True
    DEFAULT_DEPLOYMENT_TOPOLOGY = "external_endpoint"

    SUPPORTED_PRECISIONS = ["bf16", "fp16", "fp32"]

    def __init__(self):
        self._endpoint: str = "http://127.0.0.1:8000/v1"
        self._api_key: str = "EMPTY"
        self._served_model: Optional[str] = None
        self._framework_label: str = "OpenAI Endpoint"
        self._framework_version: str = "http-v1"
        self._concurrency: int = 16
        self._timeout: float = 300.0
        self._http_client: Any = None
        self._client_loop: Optional[asyncio.AbstractEventLoop] = None

    def parse_args(self) -> argparse.Namespace:
        args = super().parse_args()
        ep_parser = argparse.ArgumentParser(add_help=False)
        ep_parser.add_argument("--endpoint", default=None, help="OpenAI-compatible base URL (e.g. http://127.0.0.1:8000/v1)")
        ep_parser.add_argument("--api-key", default=None, help="Bearer API key (or OPENAI_API_KEY env var).")
        ep_parser.add_argument("--served-model", default=None, help="Model name sent to /chat/completions.")
        ep_parser.add_argument("--framework-label", default=None, help="Framework label stored in result.json (e.g. NVIDIA Dynamo, llm-d, KTransformers).")
        ep_parser.add_argument("--concurrency", type=int, default=None, help="Max concurrent requests for offline batching.")
        ep_parser.add_argument("--timeout", type=float, default=None, help="Per-request HTTP timeout in seconds.")
        ep_args, _ = ep_parser.parse_known_args()

        cfg = getattr(self, "_runner_config", None) or {}
        raw_url = (
            ep_args.endpoint
            or cfg.get("endpoint")
            or os.environ.get("ACCELMARK_ENDPOINT")
            or os.environ.get("OPENAI_BASE_URL")
            or "http://127.0.0.1:8000/v1"
        )
        self._endpoint = raw_url.rstrip("/")
        if not self._endpoint.endswith("/v1") and "/v1" not in self._endpoint.split("/")[-1]:
            # Respect explicit paths such as http://host:port/v1 or custom prefix; append /v1 only if bare host:port
            if self._endpoint.count("/") <= 2:
                self._endpoint = self._endpoint + "/v1"

        self._api_key = (
            ep_args.api_key
            or cfg.get("api_key")
            or os.environ.get("OPENAI_API_KEY")
            or "EMPTY"
        )
        self._served_model = ep_args.served_model or cfg.get("served_model")
        self._framework_label = ep_args.framework_label or cfg.get("framework_label") or "OpenAI Endpoint"
        self._concurrency = int(ep_args.concurrency or cfg.get("concurrency") or 16)
        self._timeout = float(ep_args.timeout or cfg.get("timeout") or 300.0)
        return args

    def format_prompt(self, prompt: str) -> str:
        # /chat/completions applies the server's chat template remotely.
        return prompt

    def _get_framework_name(self) -> str:
        return self._framework_label

    def _get_framework_version(self) -> str:
        return self._framework_version

    def _get_chip_count(self) -> int:
        return int(getattr(self, "_chip_count", 1) or 1)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if self._api_key and self._api_key != "EMPTY":
            headers["Authorization"] = f"Bearer {self._api_key}"
        elif self._api_key == "EMPTY":
            headers["Authorization"] = "Bearer EMPTY"
        return headers

    def _probe_models(self) -> list[str]:
        url = f"{self._endpoint}/models"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        with urllib.request.urlopen(req, timeout=min(self._timeout, 15.0)) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [m.get("id") for m in (data.get("data") or []) if isinstance(m, dict) and m.get("id")]
        return models

    def load_model(self, model_path: str, parallelism: dict) -> None:
        self._chip_count = (
            int(parallelism.get("tensor_parallel_size", 1))
            * int(parallelism.get("pipeline_parallel_size", 1))
        )
        if not self._served_model:
            try:
                available = self._probe_models()
                if available:
                    self._served_model = available[0]
            except Exception as exc:
                print(
                    f"[OpenAIEndpointRunner] Warning: GET {self._endpoint}/models failed ({exc}); "
                    f"falling back to model_id='{model_path}'."
                )
        if not self._served_model:
            self._served_model = model_path
        print(
            f"[OpenAIEndpointRunner] Target={self._endpoint}/chat/completions "
            f"model={self._served_model} label={self._framework_label}"
        )

    def _stream_urllib(self, payload: dict[str, Any]) -> InferenceResult:
        url = f"{self._endpoint}/chat/completions"
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=self._headers(), method="POST")

        t0 = time.perf_counter()
        first_token_ms: Optional[float] = None
        chunks: list[str] = []
        usage_tokens: Optional[int] = None

        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", errors="replace")
                    is_done, delta, comp_toks = _parse_sse_event_line(line)
                    if comp_toks is not None:
                        usage_tokens = comp_toks
                    if delta:
                        if first_token_ms is None:
                            first_token_ms = (time.perf_counter() - t0) * 1000.0
                        chunks.append(delta)
                    if is_done:
                        break
        except Exception as exc:
            return self._finish_sse_result([], None, t0, first_token_ms, error=str(exc))

        return self._finish_sse_result(chunks, usage_tokens, t0, first_token_ms)

    def _finish_sse_result(
        self,
        chunks: list[str],
        usage_tokens: Optional[int],
        t0: float,
        first_token_ms: Optional[float],
        error: Optional[str] = None,
    ) -> InferenceResult:
        total_ms = (time.perf_counter() - t0) * 1000.0
        if error is not None:
            return InferenceResult(
                first_token_time_ms=first_token_ms,
                total_time_ms=total_ms,
                output_tokens=0,
                success=False,
                error=error,
                output_text="",
            )
        text = "".join(chunks)
        out_tokens = usage_tokens if usage_tokens is not None else max(len(chunks), len(text.split()))
        return InferenceResult(
            first_token_time_ms=first_token_ms if first_token_ms is not None else total_ms,
            total_time_ms=total_ms,
            output_tokens=int(out_tokens),
            success=True,
            output_text=text,
        )

    async def _stream_httpx(self, payload: dict[str, Any]) -> InferenceResult:
        loop = asyncio.get_running_loop()
        if self._http_client is None or self._client_loop is not loop:
            self._http_client = httpx.AsyncClient(timeout=self._timeout)
            self._client_loop = loop

        url = f"{self._endpoint}/chat/completions"
        t0 = time.perf_counter()
        first_token_ms: Optional[float] = None
        chunks: list[str] = []
        usage_tokens: Optional[int] = None

        try:
            async with self._http_client.stream("POST", url, headers=self._headers(), json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    is_done, delta, comp_toks = _parse_sse_event_line(line)
                    if comp_toks is not None:
                        usage_tokens = comp_toks
                    if delta:
                        if first_token_ms is None:
                            first_token_ms = (time.perf_counter() - t0) * 1000.0
                        chunks.append(delta)
                    if is_done:
                        break
        except Exception as exc:
            return self._finish_sse_result([], None, t0, first_token_ms, error=str(exc))

        return self._finish_sse_result(chunks, usage_tokens, t0, first_token_ms)

    def _build_payload(self, request: InferenceRequest) -> dict[str, Any]:
        return {
            "model": self._served_model or "default",
            "messages": _build_messages(request, repo_root=_REPO_ROOT),
            "max_tokens": int(request.max_tokens or 512),
            "temperature": float(getattr(request, "temperature", 0.0) or 0.0),
            "stream": True,
            "stream_options": {"include_usage": True},
        }

    async def inference_fn_streaming(self, request: InferenceRequest) -> InferenceResult:
        payload = self._build_payload(request)
        if HAS_HTTPX:
            res = await self._stream_httpx(payload)
        else:
            res = await asyncio.to_thread(self._stream_urllib, payload)
        res.input_tokens = request.input_tokens
        return res

    def inference_fn_offline(self, requests: list[InferenceRequest]) -> list[InferenceResult]:
        async def _run_batch() -> list[InferenceResult]:
            sem = asyncio.Semaphore(max(1, self._concurrency))

            async def _one(req: InferenceRequest) -> InferenceResult:
                async with sem:
                    return await self.inference_fn_streaming(req)

            return list(await asyncio.gather(*[_one(r) for r in requests]))

        return asyncio.run(_run_batch())

    def release_resources(self) -> None:
        """Close any cached async HTTP client cleanly."""
        if self._http_client is not None:
            try:
                if self._client_loop and not self._client_loop.is_closed():
                    self._client_loop.run_until_complete(self._http_client.aclose())
            except Exception:
                pass
            self._http_client = None
            self._client_loop = None


if __name__ == "__main__":
    OpenAIEndpointRunner().main()

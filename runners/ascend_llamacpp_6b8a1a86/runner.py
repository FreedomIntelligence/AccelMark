"""
AccelMark — Huawei Ascend llama.cpp (llama-server GGML_CANN) runner.

Launches a local `llama-server` compiled with `-DGGML_CANN=ON`, enables
continuous batching (`--cont-batching --parallel N`) and Flash Attention,
and drives offline/online/interactive scenarios via its native `/completion`
SSE endpoint with an uncapped httpx connection pool (no 100-conn ceiling).
"""

from __future__ import annotations

import argparse
import asyncio
import atexit
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

import httpx
from transformers import AutoTokenizer

from loadgen.types import InferenceResult
from runners.benchmark_runner import BenchmarkRunner, InferenceRequest


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class AscendLlamaCppRunner(BenchmarkRunner):
    """AccelMark runner wrapping pure C++ llama.cpp (-DGGML_CANN=ON)."""

    SUPPORTS_STREAMING = True
    SUPPORTS_BATCHING = True
    SUPPORTS_ONLINE = True
    SUPPORTS_MULTI_CHIP = False

    SUPPORTED_PRECISIONS = ["bf16", "fp16", "int4", "w4a16", "int8", "w8a8", "mixed"]
    SUPPORTED_QUANTIZATION_BACKENDS = []

    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen] = None
        self._stderr_file = None
        self._stderr_path: Optional[Path] = None
        self._base_url: str = ""
        self._max_tokens: int = 512
        self._parallel_slots: int = 32
        self._concurrency: int = 32
        self._timeout: float = 300.0
        self._server_bin: str = "llama-server"
        self._chat_kwargs: dict = {"enable_thinking": False}
        self._framework_label: str = "llama.cpp-CANN"
        self._tokenizer = None
        self._http_client: Optional[httpx.AsyncClient] = None
        self._client_loop: Optional[asyncio.AbstractEventLoop] = None
        atexit.register(self.release_resources)

    def _get_chip_count(self) -> int:
        return 1

    def _get_framework_name(self) -> str:
        return self._framework_label

    def _get_framework_version(self) -> str:
        binary = shutil.which(self._server_bin) or self._server_bin
        env = os.environ.copy()
        bin_dir = str(Path(binary).resolve().parent)
        env["LD_LIBRARY_PATH"] = f"{bin_dir}:{env.get('LD_LIBRARY_PATH', '')}"
        try:
            out = subprocess.check_output([binary, "--version"], stderr=subprocess.STDOUT, text=True, timeout=5, env=env)
            for line in out.splitlines():
                if "version:" in line.lower():
                    return line.split(":", 1)[1].strip().split()[0]
            return out.strip().splitlines()[0][:40] if out.strip() else "unknown"
        except Exception:
            return "unknown"

    def format_prompt(self, prompt: str) -> str:
        tok = self._tokenizer
        if tok and getattr(tok, "chat_template", None):
            try:
                return tok.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    **self._chat_kwargs,
                )
            except TypeError:
                return tok.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
        return prompt

    def load_model(self, model_path: str, config: dict) -> None:
        cfg = getattr(self, "_runner_config", None) or {}
        self._server_bin = str(cfg.get("server_bin") or shutil.which("llama-server") or "llama-server")
        self._framework_label = str(cfg.get("framework_label") or "llama.cpp-CANN")
        self._chat_kwargs = dict(cfg.get("chat_template_kwargs") or {"enable_thinking": False})
        self._parallel_slots = int(cfg.get("parallel") or 32)
        self._concurrency = int(cfg.get("concurrency") or self._parallel_slots)
        self._timeout = float(cfg.get("timeout") or 300.0)
        self._max_tokens = int(config.get("max_new_tokens") or config.get("max_tokens") or 512)
        ctx_size = int(cfg.get("ctx_size") or 32768)
        batch_size = int(cfg.get("batch_size") or 2048)
        ubatch_size = int(cfg.get("ubatch_size") or 512)
        n_gpu_layers = int(cfg.get("n_gpu_layers", 99))
        flash_attn = str(cfg.get("flash_attn", "on"))

        gguf_path = str(cfg.get("gguf_path") or model_path)
        if not Path(gguf_path).is_file():
            raise FileNotFoundError(f"GGUF file not found: {gguf_path}")

        tok_src = str(cfg.get("tokenizer_path") or model_path)
        self._tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=False)

        port = _find_free_port()
        self._base_url = f"http://127.0.0.1:{port}"
        cmd = [
            self._server_bin,
            "-m", gguf_path,
            "--host", "127.0.0.1",
            "--port", str(port),
            "-ngl", str(n_gpu_layers),
            "-c", str(ctx_size),
            "-b", str(batch_size),
            "-ub", str(ubatch_size),
            "--parallel", str(self._parallel_slots),
            "--cont-batching",
            "-fa", flash_attn,
        ]
        if cfg.get("cache_type_k"):
            cmd += ["-ctk", str(cfg["cache_type_k"])]
        if cfg.get("cache_type_v"):
            cmd += ["-ctv", str(cfg["cache_type_v"])]

        env = os.environ.copy()
        bin_dir = str(Path(self._server_bin).resolve().parent)
        env["LD_LIBRARY_PATH"] = f"{bin_dir}:{env.get('LD_LIBRARY_PATH', '')}"
        env["NO_PROXY"] = "127.0.0.1,localhost"
        env["no_proxy"] = "127.0.0.1,localhost"

        fd, path = tempfile.mkstemp(prefix="llama_cann_", suffix=".log")
        self._stderr_path = Path(path)
        self._stderr_file = os.fdopen(fd, "w")
        self._proc = subprocess.Popen(cmd, stdout=self._stderr_file, stderr=subprocess.STDOUT, env=env)

        deadline = time.time() + 180
        ready = False
        while time.time() < deadline:
            if self._proc.poll() is not None:
                tail = self._stderr_path.read_text(errors="replace")[-1200:]
                raise RuntimeError(f"llama-server exited rc={self._proc.returncode}:\n{tail}")
            try:
                r = httpx.get(f"{self._base_url}/health", timeout=2.0, trust_env=False)
                if r.status_code == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.5)
        if not ready:
            tail = self._stderr_path.read_text(errors="replace")[-1200:] if self._stderr_path else ""
            raise RuntimeError(f"llama-server health timeout:\n{tail}")
        print(f"[llama.cpp-CANN] ready at {self._base_url} model={gguf_path} parallel={self._parallel_slots} ctx={ctx_size}")

    async def _get_client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if self._http_client is None or self._client_loop is not loop:
            limits = httpx.Limits(
                max_connections=max(self._concurrency + 64, 512),
                max_keepalive_connections=max(self._concurrency, 128),
            )
            self._http_client = httpx.AsyncClient(timeout=self._timeout, limits=limits, trust_env=False)
            self._client_loop = loop
        return self._http_client

    async def _stream_completion(self, request: InferenceRequest) -> InferenceResult:
        client = await self._get_client()
        payload = {
            "prompt": request.prompt,
            "n_predict": int(getattr(request, "max_tokens", None) or getattr(request, "max_new_tokens", None) or self._max_tokens),
            "temperature": float(getattr(request, "temperature", 0.0) or 0.0),
            "stream": True,
            "cache_prompt": False,
        }
        t0 = time.perf_counter()
        ttft_ms: Optional[float] = None
        chunks: list[str] = []
        out_toks = 0
        in_toks = int(getattr(request, "input_tokens", 0) or 0)

        try:
            async with client.stream("POST", f"{self._base_url}/completion", json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    raw = line[6:].strip()
                    if not raw or raw == "[DONE]":
                        continue
                    obj = json.loads(raw)
                    c = obj.get("content") or ""
                    if c:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        chunks.append(c)
                    if obj.get("stop"):
                        out_toks = int(obj.get("tokens_predicted") or out_toks)
                        in_toks = int(obj.get("tokens_evaluated") or in_toks)
                        break
        except Exception as exc:
            return InferenceResult(
                first_token_time_ms=ttft_ms,
                total_time_ms=(time.perf_counter() - t0) * 1000.0,
                output_tokens=0,
                input_tokens=in_toks,
                success=False,
                error=str(exc),
                output_text="",
            )

        total_ms = (time.perf_counter() - t0) * 1000.0
        text = "".join(chunks)
        if out_toks <= 0:
            out_toks = len(chunks)
        return InferenceResult(
            first_token_time_ms=ttft_ms if ttft_ms is not None else total_ms,
            total_time_ms=total_ms,
            output_tokens=out_toks,
            input_tokens=in_toks,
            success=True,
            output_text=text,
        )

    async def inference_fn_streaming(self, request: InferenceRequest) -> InferenceResult:
        return await self._stream_completion(request)

    def inference_fn_offline(self, requests: list[InferenceRequest]) -> list[InferenceResult]:
        async def _run() -> list[InferenceResult]:
            sem = asyncio.Semaphore(max(1, self._concurrency))

            async def _one(r: InferenceRequest) -> InferenceResult:
                async with sem:
                    return await self._stream_completion(r)

            return list(await asyncio.gather(*[_one(r) for r in requests]))

        res = asyncio.run(_run())
        self._last_accuracy_outputs = [r.output_text for r in res]
        return res

    def release_resources(self) -> None:
        self._http_client = None
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=10)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        if self._stderr_file is not None:
            try:
                self._stderr_file.close()
            except Exception:
                pass
            self._stderr_file = None

    def parse_args(self):
        args = super().parse_args()
        self._precision = getattr(args, "precision", "BF16")
        self._parallelism = {
            "tensor_parallel_size": 1,
            "pipeline_parallel_size": 1,
            "expert_parallel_size": 1,
            "data_parallel_size": 1,
        }
        self._chip_count = 1
        return args


if __name__ == "__main__":
    AscendLlamaCppRunner().main()

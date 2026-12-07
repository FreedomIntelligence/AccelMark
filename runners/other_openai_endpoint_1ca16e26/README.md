# `other_openai_endpoint_1ca16e26` — Universal OpenAI-Compatible Endpoint Runner

Benchmark any deployed OpenAI-compatible HTTP serving stack (text, multi-turn prefix caching, and multimodal VLM suites) without coupling AccelMark to an in-process Python engine.

## Supported Serving Stacks & Topologies

- **NVIDIA Dynamo / llm-d** (`--deployment-topology pd_disaggregated --pd-ratio 2P:4D --kv-cache-backend nixl`)
- **KTransformers / llama.cpp Hybrid** (`--deployment-topology cpu_gpu_hybrid --host-ram-gb 512 --cpu-isa AMX`)
- **vLLM + LMCache / Mooncake** (`--deployment-topology kv_tiered --kv-cache-backend lmcache`)
- **Custom OpenAI `/v1/chat/completions` gateways** (`--deployment-topology external_endpoint`)

## Quick Start

```bash
python3 run.py --framework endpoint --suite suite_A \
  --endpoint http://127.0.0.1:8000/v1 \
  --framework-label "NVIDIA Dynamo" \
  --deployment-topology pd_disaggregated \
  --pd-ratio 2P:4D \
  --scenario default
```

## CLI Flags

- `--endpoint`: Base URL ending in `/v1` (or `ACCELMARK_ENDPOINT` / `OPENAI_BASE_URL`, default `http://127.0.0.1:8000/v1`)
- `--api-key`: Bearer token (or `OPENAI_API_KEY`, default `EMPTY`)
- `--served-model`: Model ID override (defaults to first entry from `GET /v1/models` or suite `model_id`)
- `--framework-label`: Display label recorded into `result.json` (e.g. `NVIDIA Dynamo`, `llm-d`, `KTransformers`, `vLLM + LMCache`, `Mooncake`)
- `--concurrency`: Client concurrency for batched `offline` runs (default `16`)
- `--timeout`: Request timeout in seconds (default `300.0`)

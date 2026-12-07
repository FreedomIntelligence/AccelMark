# External Serving Topologies (PD Disaggregation, Hybrid Offload, KV Tiering)

Modern production inference increasingly departs from single-process colocated engines. Instead, teams deploy distributed **Prefill-Decode (PD) disaggregation** (NVIDIA Dynamo, llm-d, SGLang PD), **CPU+GPU hybrid MoE offload** (KTransformers, llama.cpp hybrid), or **tiered / disaggregated KV caches** (vLLM + LMCache, Mooncake).

AccelMark benchmarks any OpenAI-compatible HTTP serving endpoint uniformly through the content-hashed [`other_openai_endpoint_1ca16e26`](../../runners/other_openai_endpoint_1ca16e26/README.md) runner, while recording serving topology metadata into `result.json` so disaggregated or hybrid recipes appear fairly alongside colocated baselines in **Recipe Finder**, **Compare**, and the **Pareto Frontier**.

---

## Supported Topology Tags

Pass `--deployment-topology` (plus optional topology detail flags) on any runner:

| Topology Flag | Use Case | Optional Detail Flags | Finder / Compare Badge |
|---|---|---|---|
| `colocated` *(default)* | Standard single-engine serving | — | *(omitted)* |
| `pd_disaggregated` | NVIDIA Dynamo, llm-d, SGLang PD | `--pd-ratio 2P:4D --kv-cache-backend nixl` | `PD Disagg (2P:4D · nixl)` |
| `cpu_gpu_hybrid` | KTransformers / hybrid MoE offload | `--host-ram-gb 512 --cpu-isa AMX` | `CPU+GPU Hybrid (AMX · 512GB RAM)` |
| `kv_tiered` | vLLM + LMCache / Mooncake KV tiering | `--kv-cache-backend lmcache` | `KV Tiered (lmcache)` |
| `external_endpoint` | Custom OpenAI-compatible gateway | `--framework-label "MyGateway"` | `External Endpoint` |

---

## Quick Examples

### 1. NVIDIA Dynamo / llm-d PD Disaggregation

Assuming your `2P:4D` disaggregated cluster exposes an OpenAI router on `http://127.0.0.1:8000/v1`:

```bash
python3 run.py \
  --runner endpoint \
  --suite suite_A --model-track qwen3_8b \
  --scenario default \
  --endpoint http://127.0.0.1:8000/v1 \
  --framework-label "NVIDIA Dynamo" \
  --deployment-topology pd_disaggregated \
  --pd-ratio 2P:4D \
  --kv-cache-backend nixl \
  --tensor-parallel-size 6
```

Follow up with multi-turn agent prefix caching & Joint SLA measurement:

```bash
python3 run.py \
  --runner endpoint \
  --suite suite_A --model-track qwen3_8b \
  --scenario multiturn \
  --endpoint http://127.0.0.1:8000/v1 \
  --framework-label "NVIDIA Dynamo" \
  --deployment-topology pd_disaggregated \
  --pd-ratio 2P:4D \
  --kv-cache-backend nixl
```

### 2. KTransformers CPU+GPU Hybrid MoE Offload

```bash
python3 run.py \
  --runner ktransformers \
  --suite suite_G --model-track qwen3_30b_a3b \
  --endpoint http://127.0.0.1:10002/v1 \
  --framework-label "KTransformers" \
  --deployment-topology cpu_gpu_hybrid \
  --host-ram-gb 512 \
  --cpu-isa AMX
```

### 3. vLLM + LMCache / Mooncake KV-Tiered Prefix Caching

```bash
python3 run.py \
  --runner lmcache \
  --suite suite_D --model-track qwen3_32b \
  --scenario multiturn \
  --endpoint http://127.0.0.1:8000/v1 \
  --framework-label "vLLM + LMCache" \
  --deployment-topology kv_tiered \
  --kv-cache-backend lmcache
```

---

## How Metrics Appear on the Leaderboard

- **Joint SLA Goodput (`online`)**: Measures `goodput_tokens_per_sec` over requests satisfying both TTFT p99 SLA and `online_sla_tpot_ms` (`50 ms` default), plus `max_joint_sla_qps`.
- **Pareto Frontier (`#/rankings?view=landscape` -> `Pareto`)**: Plots single-user interactivity (`tok/s/user = 1000 / TPOT_p50`) against per-chip throughput (`tok/s/chip`) with the non-dominated frontier highlighted.
- **Multi-turn Prefix Speedup (`multiturn`)**: Compares Turn-0 cold TTFT vs warm cached turns across 30 × 4-turn coding/tool sessions (`datasets/agent_multiturn_v1`).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-wordmark-dark.svg">
    <img src="docs/assets/logo-wordmark.svg" alt="AccelMark" width="280">
  </picture>
</p>

<h3 align="center">No single fastest chip — only the best serving recipe for your workload.</h3>

<p align="center">
  <strong>Verified LLM &amp; VLM serving recipes</strong> — find the best setup for your hardware on the <a href="https://freedomintelligence.github.io/AccelMark/#/finder"><strong>Recipe Finder</strong></a> or <a href="https://freedomintelligence.github.io/AccelMark"><strong>Live Leaderboard</strong></a>, then deploy with one-command isolated setup and <code>--serve</code>. Powers benchmarking across <strong>NVIDIA, AMD, Huawei Ascend, Apple Silicon, Google TPU, Moore Threads, Iluvatar CoreX &amp; Hygon DCU</strong>.
</p>

<p align="center">
  <a href="https://freedomintelligence.github.io/AccelMark"><img src="https://img.shields.io/badge/Leaderboard-Live-2563EB?style=flat-square" alt="Live Leaderboard"></a>
  <a href="https://freedomintelligence.github.io/AccelMark/docs/"><img src="https://img.shields.io/badge/Docs-Material-18181B?style=flat-square" alt="Documentation"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/Cite-BibTeX-4F46E5?style=flat-square" alt="Cite AccelMark"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-16A34A?style=flat-square" alt="Apache 2.0"></a>
  <a href="https://github.com/FreedomIntelligence/AccelMark/discussions"><img src="https://img.shields.io/badge/Community-Discussions-52525B?style=flat-square" alt="Discussions"></a>
</p>

<p align="center">
  <a href="https://freedomintelligence.github.io/AccelMark/#/finder"><strong>Recipe Finder</strong></a> ·
  <a href="https://freedomintelligence.github.io/AccelMark"><strong>Live Leaderboard</strong></a> ·
  <a href="https://freedomintelligence.github.io/AccelMark/docs/"><strong>Documentation</strong></a> ·
  <a href="https://freedomintelligence.github.io/AccelMark/#/findings"><strong>Key Findings</strong></a> ·
  <a href="https://freedomintelligence.github.io/AccelMark/#/submit"><strong>Submit in 10 min</strong></a> ·
  <a href="README.zh-CN.md"><strong>简体中文</strong></a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/rank-shift-dark.svg">
    <img src="docs/assets/rank-shift-light.svg" alt="Hardware rankings invert across workloads on AccelMark" width="880">
  </picture>
</p>

<p align="center">
  <sub><em>Auto-generated from live verified reference runs (identical vLLM stack). Rankings invert across short chat, 500 ms SLA, 28K prefill, and cost efficiency.</em></sub>
</p>

---

## News

- **2026-12** — Added **2026 Multi-Family Model Tracks** (Qwen3 / Qwen3.5 / DeepSeek-R1-0528 / GLM-4.5-Air / GPT-OSS-20B / Gemma-3), **Suite I (Multimodal VLM)** with official NVIDIA vLLM &amp; SGLang VLM runners, **Hygon DCU**, interactive [**Recipe Finder**](https://freedomintelligence.github.io/AccelMark/#/finder), **Universal OpenAI Endpoint Runner** (`other_openai_endpoint_1ca16e26` for PD disaggregation &amp; hybrid serving), **Pareto Frontier** + Joint SLA Goodput, **`agent_multiturn_v1` prefix caching**, and **`sweep_recipe.py` presets**.
- **2026-11 · v0.2.0** — Added **Iluvatar CoreX** & **Moore Threads** runners, one-command onboarding (`run.py --init` / `--submit`), Closed/Open runner-tier separation, and redesigned leaderboard + MkDocs site.
- **2026-08** — Added **Suite H (Sliding-Window Attention)** and the **Agent Optimization Track** (`#/agent`).
- **2026-05 · v0.1.0** — Initial release with 8 Roofline workload suites, 7 hardware ecosystems, MMLU accuracy gate, and static JSON API.

---

## Why AccelMark?

Vendor datasheets and single-number benchmarks hide the regime reversals that decide real LLM serving cost and latency. AccelMark benchmarks complete, auditable **serving recipes** (`chip × framework × precision × parallelism`) under pinned protocols:

- **Rankings invert across regimes** — On identical vLLM, **RTX 5090** beats **A100-80GB** by **+29%** on short chat (Suite A), then flips and loses by **−23%** on 28K long-context prefill (Suite D).
- **Offline winner ≠ SLA winner** — **H200** leads Suite A offline (**5,731 tok/s**) yet caps at **5 QPS** under the 500 ms p99 TTFT SLA; **H100** sustains **25 QPS (5×)** on the exact same stack.
- **Engine moves more than silicon** — Switching **vLLM → SGLang** on the exact same **H20-3e** lifts throughput by **+89%** (2,298 → 4,342 tok/s).
- **Fastest chip is rarely best value** — On edge Suite F, **Tesla T4** delivers **6.7× more tokens per dollar** than **H100**; in 2× TP scaling (Suite E), **RTX 4090 D** retains **94.5%** efficiency vs **H200**'s **60.2%**.

> Explore all 6 live empirical findings and the workload procurement matrix on [**Key Findings →**](https://freedomintelligence.github.io/AccelMark/#/findings) or [**docs/key-findings.md**](docs/key-findings.md).

---

## Quick Start

### Option A · Deploy a Verified Serving Recipe (~2 min)

Find the best verified recipe for your hardware on the [**Live Recipe Leaderboard →**](https://freedomintelligence.github.io/AccelMark/#/rankings), click **Deploy**, or run directly:

```bash
git clone https://github.com/FreedomIntelligence/AccelMark.git && cd AccelMark

# 1. Create an isolated venv (use nvidia_vllm_vlm_75a7e4e5 for 2026 text + VLM; add --mirror in mainland China)
bash scripts/setup_env.sh nvidia_vllm_vlm_75a7e4e5 --serve
source .venv-nvidia_vllm_vlm_75a7e4e5/bin/activate

# 2. Launch an OpenAI-compatible API server using the exact benchmarked stack
python run.py --runner nvidia_vllm_vlm_75a7e4e5 --model Qwen/Qwen3-8B --serve --port 8000
```

### Option B · Benchmark & Submit a Recipe (~10 min)

> **No SOTA tuning required.** Honest out-of-the-box reference recipes (`Closed` division) on consumer, older, or emerging accelerators are just as valuable as datacenter flagships.

```bash
bash scripts/setup_env.sh nvidia_vllm_vlm_75a7e4e5
source .venv-nvidia_vllm_vlm_75a7e4e5/bin/activate

python run.py --init                                                 # 10s handle setup & pre-flight check (no download)
python run.py --runner auto --suite suite_F --model-track qwen3_06b  # ~10 min on 1 GPU (accuracy gate runs first)
python run.py --submit results/community/<run>                       # validate, preview rank, open PR or pass --zip
```

> Also included: multi-suite 2026 runners (`bash scripts/run_pack.sh`), environment sweep presets (`python tools/sweep_recipe.py --profile sla`), and external OpenAI endpoints (`python run.py --runner endpoint --endpoint http://host:port/v1 --deployment-topology pd_disaggregated`).

Running on **AMD, Huawei Ascend, Hygon DCU, Apple Silicon, Google TPU, Moore Threads, or Iluvatar** — or behind a mainland China mirror? Use the [**interactive command builder →**](https://freedomintelligence.github.io/AccelMark/#/submit), [**External Topologies Guide →**](docs/guides/external-serving-topologies.md), or [**Installation Guide →**](https://freedomintelligence.github.io/AccelMark/docs/getting-started/install/).

---

## Leaderboard Preview

<p align="center">
  <a href="https://freedomintelligence.github.io/AccelMark/#/rankings">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/leaderboard-preview-dark.png">
      <img src="docs/assets/leaderboard-preview-light.png" alt="AccelMark Live Leaderboard Preview" width="880">
    </picture>
  </a>
</p>

Every row is backed by a **content-hashed runner** (`{platform}_{name}_{hash8}`), an automatic **MMLU accuracy gate** on the exact loaded model, deterministic **`run_id` CI verification**, **Closed (reference) vs Open** separation, and optional **±5% independent reproduction** (`community` → `verified`).

---

## 9 Workload Suites at a Glance

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/roofline-suites-dark.svg">
    <img src="docs/assets/roofline-suites-light.svg" alt="AccelMark 8-Suite Roofline Spectrum" width="880">
  </picture>
</p>

| Suite | Workload | Bottleneck Isolated | Primary Metric | Ref Time (A100) |
|---|---|---|---|---|
| [**A** · Short Chat](https://freedomintelligence.github.io/AccelMark/#/rankings?suite=suite_A) | Llama-3-8B (1 chip) | Memory-BW decode & 500 ms SLA | Offline tok/s · Max QPS | ~11 min |
| [**B** · 70B Multi-Chip](https://freedomintelligence.github.io/AccelMark/#/rankings?suite=suite_B) | Llama-3-70B (4–8 chips) | VRAM capacity & multi-chip TP | Offline tok/s | ~20 min |
| [**C** · Quantization](https://freedomintelligence.github.io/AccelMark/#/rankings?suite=suite_C) | Llama-3.1-8B (5 prec.) | Native low-precision vs MMLU | Quality efficiency | ~22 min |
| [**D** · 28K Prefill](https://freedomintelligence.github.io/AccelMark/#/rankings?suite=suite_D) | Llama-3.1-8B (28K ctx) | Compute-bound prefill | Offline tok/s | ~22 min |
| [**E** · TP Scaling](https://freedomintelligence.github.io/AccelMark/#/rankings?suite=suite_E) | Llama-3-8B (1/2/4/8×) | Interconnect Amdahl overhead | 2× / 4× scaling eff. | ~9 min |
| [**F** · Edge & Consumer](https://freedomintelligence.github.io/AccelMark/#/rankings?suite=suite_F) | Qwen2.5-0.5B (1 chip) | Single-die BW & tok/$/hr | Offline tok/s · tok/$ | ~10 min |
| [**G** · Sparse MoE](https://freedomintelligence.github.io/AccelMark/#/rankings?suite=suite_G) | Mixtral-8x7B (≥2 chips) | Sparse routing & aggregate HBM | Sustained / offline tok/s | ~35 min |
| [**H** · Sliding Window](https://freedomintelligence.github.io/AccelMark/#/rankings?suite=suite_H) | Mistral-7B (10K / 4K) | Windowed KV-cache allocation | Offline tok/s | ~14 min |
| [**I** · Multimodal VLM](https://freedomintelligence.github.io/AccelMark/#/rankings?suite=suite_I) | Qwen3-VL-8B (`vlm_standard_v1`) | Vision encode + mixed-res prefill | Offline tok/s · Max QPS | ~15 min |

---

## Supported Ecosystems & Zero-GPU Tools

| Ecosystem | Reference Stacks | Validated Suites |
|---|---|---|
| **NVIDIA GPU** | vLLM, SGLang, TensorRT-LLM | A–H (8/9, Suite I pending) |
| **Iluvatar CoreX GPU** | vllm-ixuca | A–H (8/9) |
| **AMD ROCm GPU** | vLLM-ROCm | A–G (7/9) |
| **Huawei Ascend NPU** | vllm-ascend | A–E (5/9) |
| **Moore Threads GPU** | vllm-musa | A, B, E, F (4/9) |
| **Google Cloud TPU** | vllm-tpu | A, D, F (3/9) |
| **Hygon DCU** | vLLM-DCU (ROCm DTK) | F (community) |
| **Apple Silicon** | mlx-lm | A, D, F (community) |
| **External Endpoint / Cluster** | OpenAI Endpoint (`other_openai_endpoint_1ca16e26`) | Open protocol (Dynamo / llm-d / KTransformers / LMCache) |

<details>
<summary>Full auto-generated runner matrix (reference, optimized &amp; experimental)</summary>

<!-- platforms-matrix:start -->
| Hardware | Runner folder | Framework | A | B | C | D | E | F | G | H | I |
|---|---|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| NVIDIA GPU | `nvidia_llamacpp_7c50deed` | llama.cpp | ✓ | ⋯ | ⋯ | ⋯ | ⋯ | ✓ | ⋯ | ⋯ | ? |
| NVIDIA GPU | `nvidia_lmdeploy_turbomind_31f11557` | LMDeploy | ⋯ | ⋯ | ⋯ | ⋯ | ⋯ | ✓ | ⋯ | ⋯ | ? |
| NVIDIA GPU | `nvidia_sglang_c43a8309` | SGLang | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ? |
| NVIDIA GPU | `nvidia_sglang_vlm_b309c2c5` | SGLang | ⋯ | ⋯ | ⋯ | ⋯ | ⋯ | ⋯ | ⋯ | ⋯ | ⋯ |
| NVIDIA GPU | `nvidia_tensorrt_llm_21323970` | TensorRT-LLM | ✓ | ⋯ | ✓ | — | ⋯ | ✓ | ⋯ | ✓ | ? |
| NVIDIA GPU | `nvidia_vllm_47f5d58e` | vLLM | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ? |
| NVIDIA GPU | `nvidia_vllm_vlm_75a7e4e5` | vLLM | ⋯ | ⋯ | ⋯ | ⋯ | ⋯ | ⋯ | ⋯ | ⋯ | ⋯ |
| AMD GPU | `amd_vllm_rocm_6c18cd8f` | vLLM-ROCm | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ? | ? |
| Huawei Ascend 910B | `ascend_llamacpp_6b8a1a86` | llama.cpp | ✓ | ⋯ | ⋯ | ⋯ | ⋯ | ✓ | ⋯ | ⋯ | ⋯ |
| Huawei Ascend 910B | `ascend_nano_df7c5074` | ascend-nano-engine | ✓ | ⋯ | ⋯ | ⋯ | ⋯ | ✓ | ⋯ | ⋯ | ⋯ |
| Huawei Ascend 910C (Dual-Die DP) | `ascend_vllm_ascend_b1957851` | vllm-ascend | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ? | ? |
| Huawei Ascend NPU | `ascend_vllm_ascend_d4aa9fda` | vllm-ascend | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ? | ? |
| Apple Silicon | `apple_mlx_lm_9546b8b5` | mlx-lm | ⋯ | — | — | ⋯ | — | ✓ | — | ? | ? |
| Google TPU | `google_vllm_tpu_68cc9ffa` | vllm-tpu | ✓ | — | — | ✓ | — | ✓ | — | ? | ? |
| Moore Threads GPU | `moorethreads_vllm_musa_6607740b` | vllm-musa | ✓ | ✓ | ⋯ | ⋯ | ✓ | ✓ | — | ? | ? |
| Iluvatar CoreX GPU | `iluvatar_vllm_ixuca_4d3befc9` | vllm-ixuca | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ? |
| Hygon DCU | `hygon_vllm_dcu_8fd8047e` | vLLM-DCU (ROCm) | ⋯ | ⋯ | ⋯ | ⋯ | ⋯ | ✓ | ⋯ | ⋯ | ⋯ |
| External Cluster / Endpoint | `other_openai_endpoint_1ca16e26` | OpenAI Endpoint | ✓ | ⋯ | ⋯ | ⋯ | ⋯ | ✓ | ✓ | ⋯ | ✓ |

<details><summary>Optimized &amp; experimental runners (5)</summary>

| Hardware | Runner folder | Framework | A | B | C | D | E | F | G | H | I |
|---|---|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| NVIDIA A100-SXM4-80GB | `nvidia_sglang_inference_opt_4fd1e59e` | SGLang | ⋯ | ⋯ | ⋯ | ⋯ | ⋯ | ✓ | ⋯ | ? | ? |
| NVIDIA A100-SXM4-80GB | `nvidia_sglang_inference_opt_5fe06410` | SGLang | ⋯ | ⋯ | ⋯ | ⋯ | ⋯ | ✓ | ⋯ | ? | ? |
| NVIDIA GPU | `nvidia_vllm020_0f6c56e4` | vLLM | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ? |
| NVIDIA V100 (SM70) | `nvidia_onecat_vllm_12a253c2` | 1Cat-vLLM | ✓ | ⋯ | ⋯ | ⋯ | ⋯ | ✓ | ⋯ | ? | ? |
| Huawei Ascend 910B | `ascend_vllm_ascend_opt_18024e06` | vllm-ascend | ✓ | ⋯ | ⋯ | ⋯ | ⋯ | ✓ | ✓ | ⋯ | ✓ |

</details>

_Legend: ✓ validated · ⋯ author-declared (not smoke-tested in this repo yet) · — unsupported · ? not declared._
<!-- platforms-matrix:end -->

</details>

**No GPU right now?** Query cost-efficiency & engine comparisons locally, or hit the auth-free static JSON API (`api/manifest.json`, `api/index.json`, `api/chips.json`, `api/rank.json`):

```bash
python tools/advisor.py --suite suite_A --budget 2.0 --tier reference
python tools/advisor.py --engine-compare "A100"
```

---

## Contributing & Community

1. **Submit a baseline (~10 min)** — Especially for [**Wanted Hardware**](https://freedomintelligence.github.io/AccelMark/#/wanted) (supports no-git `--zip` upload).
2. **Verify a result** — Reproduce a `community` entry within ±5% on [**Reproduction Quests**](https://freedomintelligence.github.io/AccelMark/#/reproduce).
3. **Add a runner or read docs** — See [**Documentation**](https://freedomintelligence.github.io/AccelMark/docs/), [**CONTRIBUTING.md**](CONTRIBUTING.md), [**FAQ**](docs/faq.md), and the [**Agent Track**](https://freedomintelligence.github.io/AccelMark/#/agent).

---

## Citation & License

```bibtex
@misc{accelmark2026,
  title  = {Beyond NVIDIA! A Multi-Regime Framework for Benchmarking Heterogeneous AI Accelerators},
  author = {Liang, Juhao and Zhang, Zhiyuan and Li, Siyu and Lin, Zhihang and Yu, Minchen and Zeng, Li and Chen, Zizhong and Sun, Ruoyu and Wang, Benyou},
  year   = {2026},
  url    = {https://github.com/FreedomIntelligence/AccelMark}
}
```

Per-run and snapshot-level citations are generated on the [**Cite page**](https://freedomintelligence.github.io/AccelMark/#/citation) and in [CITATION.cff](CITATION.cff).
Code is licensed under **Apache 2.0** ([LICENSE](LICENSE)); benchmark results under **CC BY 4.0**; bundled third-party datasets retain their upstream licenses ([NOTICE](NOTICE)).

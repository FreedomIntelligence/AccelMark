# Workload Suites Reference (A–I)

AccelMark uses **spectrum sampling** across the Roofline model (plus multimodal vision-language prefill in Suite I) so no single opaque composite score hides real-world hardware reversals.

![AccelMark 8-Suite Roofline Spectrum](../assets/roofline-suites-light.svg#only-light)
![AccelMark 8-Suite Roofline Spectrum](../assets/roofline-suites-dark.svg#only-dark)

## Suite Overview

Each suite keeps a fixed workload contract and supports **2026 multi-family `model_tracks`** alongside its classic baseline (e.g. `qwen3_8b`, `qwen3_32b`, `deepseek_r1_0528`, `qwen3_30b_a3b`, `qwen3_06b`, `gemma3_12b`, `gpt_oss_20b`).

| Suite | Model (Classic) | 2026 Tracks | Chips | Input → Output | Default Scenarios | Primary Metric | Ref Time |
|---|---|---|---|---|---|---|---|
| **A** · Single-Chip Chat | `Meta-Llama-3-8B` | `qwen3_8b`, `qwen38_27b`, `gpt_oss_20b` | 1 | ~280 → ~310 | accuracy, offline, online | Offline tok/s & Max QPS | ~11 min |
| **B** · 70B Multi-Chip TP | `Meta-Llama-3-70B` | `deepseek_r1_0528`, `glm45_air` | 4 / 8 | ~280 → ~310 | accuracy, offline, online | Offline tok/s | ~20 min |
| **C** · Quantization | `Llama-3.1-8B` | `gpt_oss_20b` | 1 | ~280 → ~310 | accuracy, offline (×5) | Quality efficiency | ~22 min |
| **D** · 28K Long Context | `Llama-3.1-8B` | `qwen3_32b`, `gemma3_12b` | 1 | ~28K → ≤256 | accuracy, offline | Offline tok/s | ~22 min |
| **E** · Multi-Chip Scaling | `Meta-Llama-3-8B` | `glm45_air`, `qwen3_32b` | 1 / 2 / 4 / 8 | ~280 → ~310 | accuracy, offline sweep | 2× / 4× scaling eff. | ~9 min |
| **F** · Edge / Consumer | `Qwen2.5-0.5B` | `qwen3_06b`, `qwen35_08b`, `gemma3_1b` | 1 | ~95 → ~150 | accuracy, offline, online, interactive | Offline tok/s & tok/$/hr | ~10 min |
| **G** · Sparse MoE | `Mixtral-8x7B` | `qwen3_30b_a3b`, `gpt_oss_20b` | ≥2 | ~280 → ~310 | accuracy, offline, online | Sustained / offline tok/s | ~35 min |
| **H** · Sliding Window | `Mistral-7B` | `gemma3_12b` | 1 | ~10K (4K win) → 256 | accuracy, offline, online | Offline tok/s | ~14 min |
| **I** · Multimodal VLM | `Qwen3-VL-8B` | `gemma3_12b`, `qwen25_vl_7b` | 1 | 512/1024/1536 px + ~860 tok | accuracy (VQA), offline, online | Offline tok/s & Max QPS | ~15 min |

## Eight Evaluation Scenarios

- **`accuracy` (mandatory gate)**: 100-question MMLU subset (`Δ ≤ 0.03`) or deterministic VQA gate (`vqa_synthetic` in Suite I) on the exact loaded model instance.
- **`offline`**: Unbounded batch arrival measuring peak throughput (`tokens/sec`).
- **`online`**: Poisson arrival sweep reporting `max_valid_qps` (`p99 TTFT ≤ 500 ms`), `max_joint_sla_qps` (joint TTFT + TPOT SLA), and `goodput_tokens_per_sec`.
- **`interactive`**: Single-stream concurrency=1 TTFT latency (`ms`) and `interactivity_tps` (`tok/s/user` for Pareto Frontier analysis).
- **`sustained`** _(extra)_: 15–30 min constant load measuring thermal/fragmentation throttle ratio.
- **`burst`** _(extra)_: Alternating 5× arrival pulses measuring KV admission resilience.
- **`speculative`** _(extra)_: Draft-assisted decoding speedup & acceptance rate.
- **`multiturn`** _(extra in Suites A & D)_: 30 × 4-turn coding/tool sessions (`agent_multiturn_v1`) measuring prefix-cache TTFT speedup (`cold_ttft_ms_p50` vs `warm_ttft_ms_p50`).

Full JSON definitions live in [`suites/suite_*/suite.json`](https://github.com/FreedomIntelligence/AccelMark/tree/main/suites).

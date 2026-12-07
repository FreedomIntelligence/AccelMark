# Changelog

All notable changes to AccelMark are documented in this file.

## [Unreleased]

### Added
- **2026 Multi-Family Model Tracks (`suites/resolver.py`)**: Added current-generation model tracks (`qwen3_06b`, `qwen35_08b`, `qwen3_8b`, `qwen38_27b`, `qwen3_32b`, `qwen3_30b_a3b`, `deepseek_r1_0528`, `glm45_air`, `gpt_oss_20b`, `gemma3_1b`, `gemma3_12b`) under fixed workload contracts via `--model-track`.
- **Suite I — Multimodal VLM (`suites/suite_I/`)**: Added deterministic `datasets/vlm_standard_v1/` image+text workload, `vqa_synthetic` gate, and official multimodal runners (`nvidia_vllm_vlm_75a7e4e5`, `nvidia_sglang_vlm_b309c2c5`).
- **Hygon DCU platform support**: Added `runners/platforms/hygon.py` and `hygon_vllm_dcu_8fd8047e` (`hygon` / `dcu` CLI aliases).
- **Universal OpenAI-Compatible Endpoint Runner (`other_openai_endpoint_1ca16e26`)**: Benchmarks any external HTTP SSE serving stack (NVIDIA Dynamo, llm-d PD disaggregation, KTransformers CPU+GPU hybrid, vLLM + LMCache, Mooncake) via `--endpoint`, plus structured `--deployment-topology`, `--pd-ratio`, `--kv-cache-backend`, `--host-ram-gb`, and `--cpu-isa` metadata.
- **Multi-turn Agent Prefix-Caching (`multiturn`)**: Added deterministic `datasets/agent_multiturn_v1/` (30 sessions × 4 turns) enabled in Suites A & D with async concurrent-session execution in `loadgen/loadgen.py`.
- **Joint SLA Goodput & Pareto Frontier**: Recorded `joint_sla_met`, `goodput_tokens_per_sec`, `max_joint_sla_qps`, and `interactivity_tps` (`tok/s/user`), visualized in a new `Pareto` scatter + frontier view (`leaderboard/site/assets/js/components/landscape.js`) and wired across `#/finder`, `#/compare`, and modal details.
- **Interactive Recipe Finder (`#/finder`) & Runner Productivity Tools**: Added hardware × workload × goal recommender (`finder-engine.js`), `scripts/run_pack.sh`, `scripts/prefetch_models.py`, `scripts/run_a800_pack.sh`, and `tools/sweep_recipe.py` (`--profile custom|sla|throughput|low-vram|longctx`, `--save-report`).
- **Packaged CLI entrypoint**: Registered `accelmark = "run:main"` in `pyproject.toml`.

### Fixed
- Narrow `<1024px` and `<860px` responsive topbar layout in `layout.css` and full EN/ZH header/footer translations in `index.html` & `i18n.js`.
- `runners/validate_submission.py` topology, Suite I, and `multiturn` checks plus `compute_derived()` extensions and graceful fallback when `jsonschema` is absent.

## [0.2.0] - 2026-11-26

### Added
- **Unified onboarding & submission CLI (`run.py`)**: `--init` one-time setup, `--check-env` pre-flight check (with `HF_TOKEN`/`HF_ENDPOINT` hints), `--runner auto` and short aliases (`vllm`, `sglang`, `trtllm`, `rocm`, `ascend`, `mlx`, `tpu`, `musa`, `iluvatar`), and `--submit [dir] [--zip]` with local validation + projected rank preview.
- **Zero-GPU Advisor (`tools/advisor.py`)**: `--budget`, `--tier`, `--engine-compare`, `--compare`, `--wanted`, and `--format table|markdown|json` output modes with automatic index generation on fresh clones.
- **New hardware & community results**: Iluvatar CoreX MR-V100 platform & runner (Suites A–H), Moore Threads MTT S4000 multi-GPU scaling (Suites B & E), NVIDIA RTX 4090 D 48GB, and A100 SGLang v6 optimized runner.
- **Agent Track (`#/agent`)**: AccelMark-Agent 50-cell A100 matrix, cross-accelerator portability tracks, and protocol audit cases.
- **Protocol integrity & runner governance**: `runner_tier` (`reference` / `optimized` / `experimental`) separation in README, CLI, and Rankings filters; `check_protocol_integrity()` in `validate_submission.py`; FP16→BF16 accuracy baseline fallback; CI guard against committing `.vendor/` trees; OpenGraph/Twitter social preview metadata.
- **GitHub Issue templates**: `result_submission.md` (no-git upload), `challenge_result.md`, and `hardware_request.md`.

### Fixed
- Fork PR CI no longer fails with `403 Resource not accessible by integration` when posting validation comments (writes to `$GITHUB_STEP_SUMMARY` and degrades comment posting gracefully).
- `validate_submission.py` now includes `dies_per_card` in `run_id` verification (with backward-compatible legacy fallback) and accepts both `--dir` and positional paths.
- `runners/platforms/moorethreads.py` no longer claims non-MTT `torch.cuda` shim devices (such as Iluvatar GPUs).

## [0.1.0] - 2026-05-19

- Initial public release with Suites A–G, reference runners (NVIDIA, AMD, Huawei Ascend, Apple Silicon, Google TPU, Moore Threads), shared LoadGen, accuracy gate, and GitHub Pages leaderboard.

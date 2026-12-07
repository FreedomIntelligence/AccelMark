# CLI Reference

After `pip install -e .`, all `python run.py ...` commands below can also be invoked directly as `accelmark ...`.

## `run.py` / `accelmark` — Unified Benchmark Launcher

| Command | Purpose |
|---|---|
| `python run.py --init` | Interactive one-time submitter handle setup & 10-second pre-flight hardware/runner check (no model download) |
| `python run.py --list-runners` | List all installed runners with tier (`reference` / `optimized` / `experimental`) and supported suites |
| `python run.py --runner auto --suite suite_F` | Auto-detect hardware and run the default reference runner on Suite F |
| `python run.py --runner vllm --suite suite_A --model-track qwen3_8b` | Run a 2026 model track under a suite's fixed workload contract |
| `python run.py --runner <alias_or_id> --suite <suite_id>` | Run a specific runner (aliases: `vllm`, `sglang`, `vllm-vlm`, `sglang-vlm`, `trtllm`, `rocm`, `ascend`, `hygon`, `iluvatar`, `musa`, `tpu`, `mlx`, `endpoint`, `dynamo`, `llm-d`, `ktransformers`, `lmcache`, `mooncake`) |
| `python run.py --runner vllm --suite suite_A --scenario multiturn` | Benchmark multi-turn agent/tool prefix caching (`datasets/agent_multiturn_v1`) |
| `python run.py --runner endpoint --suite suite_A --endpoint http://127.0.0.1:8000/v1 --framework-label "NVIDIA Dynamo" --deployment-topology pd_disaggregated --pd-ratio 2P:4D --kv-cache-backend nixl` | Benchmark an external OpenAI-compatible serving cluster with topology metadata |
| `python run.py --runner auto --suite suite_B --tensor-parallel-size 4` | Pass multi-GPU tensor parallelism flags through to the runner |
| `python run.py --submit results/community/<dir>` | Validate schema & protocol integrity, preview projected rank, and print exact PR commands |
| `python run.py --submit results/community/<dir> --zip` | Same validation + package a self-contained `.zip` for no-git GitHub Issue upload |

## Pack Runners, Model Prefetch & Hyperparameter Sweep

| Command | Purpose |
|---|---|
| `bash scripts/setup_env.sh <runner_id> [--serve] [--mirror]` | Create an isolated `.venv-<runner_id>` with pinned engine + optional serve deps |
| `bash scripts/run_pack.sh --profile <starter\|2026-core\|vlm\|all> [--mirror]` | Run 2026 text and/or multimodal workload packs sequentially |
| `python scripts/prefetch_models.py --profile <a800-core\|a800-full> [--mirror] [--cache-dir /data/hf_cache]` | Pre-download exact HuggingFace model revisions cleanly before benchmarking |
| `bash scripts/run_a800_pack.sh --profile a800-core [--mirror] [--with-endpoint-smoke] [--with-sweep]` | One-command A800-80GB validation pack (setup, prefetch, F/A+multiturn/I) |
| `python tools/sweep_recipe.py --runner vllm --suite suite_A --model-track qwen3_8b --profile sla --apply --save-report results/sweep.json` | Search engine hyperparameters (`custom`, `sla`, `throughput`, `low-vram`, `longctx`) into `runner_<id>.yaml` without modifying `runner.py` |

## `tools/advisor.py` — Zero-GPU Procurement & Engine Query Tool

| Command | Purpose |
|---|---|
| `python tools/advisor.py --suite suite_A --budget 2.0 --tier reference` | Rank Closed reference recipes under \$2.00/hr by tokens per dollar |
| `python tools/advisor.py --engine-compare "A100"` | Compare all inference engines (`vLLM`, `SGLang`, `TensorRT-LLM`, etc.) on the same accelerator |
| `python tools/advisor.py --compare "5090" "A100" "H100" --format markdown` | Export a Markdown or JSON comparison table |

## Validation & Maintenance Scripts

| Command | Purpose |
|---|---|
| `python runners/validate_submission.py results/community/<dir>` | Run exact PR CI checks locally (schema, `run_id` integrity, sanity bounds) |
| `python runners/validate_runners.py` | Verify all runner SHA-256 folder suffixes & `meta.json` schemas |
| `python tools/generate_platforms_matrix.py --check` | Check that the README platforms matrix matches `runners/*/meta.json` |
| `python tools/generate_visuals.py` | Regenerate `rank-shift-*.svg`, `roofline-suites-*.svg`, and `og-image.png` from live leaderboard data |

# NVIDIA SGLang Multimodal (VLM) Runner (`nvidia_sglang_vlm_b309c2c5`)

Official AccelMark reference runner for Vision-Language Models (`suite_I` + text suites `suite_A`–`suite_H`) built on `sglang >= 0.5.6`.

## Setup

```bash
bash scripts/setup_env.sh nvidia_sglang_vlm_b309c2c5
source .venv-nvidia_sglang_vlm_b309c2c5/bin/activate
```

## Quick Run (Suite I — Multimodal VLM)

```bash
python3 runners/nvidia_sglang_vlm_b309c2c5/runner.py --suite suite_I --scenario default
# Or 2026 Gemma-3 track:
python3 runners/nvidia_sglang_vlm_b309c2c5/runner.py --suite suite_I --model-track gemma3_12b --scenario default
```

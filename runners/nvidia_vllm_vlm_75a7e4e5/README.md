# NVIDIA vLLM Multimodal (VLM) Runner (`nvidia_vllm_vlm_75a7e4e5`)

Official AccelMark reference runner for Vision-Language Models (`suite_I` + text suites `suite_A`–`suite_H`) built on `vllm >= 0.8.5`.

## Setup

```bash
bash scripts/setup_env.sh nvidia_vllm_vlm_75a7e4e5
source .venv-nvidia_vllm_vlm_75a7e4e5/bin/activate
```

## Quick Run (Suite I — Multimodal VLM)

```bash
python3 runners/nvidia_vllm_vlm_75a7e4e5/runner.py --suite suite_I --scenario default
# Or 2026 Gemma-3 track:
python3 runners/nvidia_vllm_vlm_75a7e4e5/runner.py --suite suite_I --model-track gemma3_12b --scenario default
```

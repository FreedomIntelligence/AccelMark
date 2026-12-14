# Enflame S60 / vLLM-GCU (experimental)

This runner was derived from AccelMark's Iluvatar implementation (Apache-2.0)
and uses Enflame's registered GCU backend. The immutable runner hash is
`893c2828`; the results below were obtained with this exact source.

## Validated hardware and software

One Enflame S60, 41.97 GiB visible memory, EFSMI 1.7.0.14, driver 1.9.29,
firmware 33.6.5, Python 3.12.3, torch-gcu 2.8.0+3.6.0.23,
vLLM 0.11.0 and vllm-gcu 0.11.0+3.6.20251223 (eager mode).
The `torch 2.8.0+cpu` base package is extended by torch-gcu; the runner
explicitly rejects a non-GCU vLLM platform. Do not replace these vendor
packages with NVIDIA CUDA or generic PyPI wheels.

## Reproduction

From the AccelMark root in a compatible vendor image:

```bash
python runners/validate_runners.py --dir enflame_vllm_gcu_893c2828
python -m unittest discover -s runners/enflame_vllm_gcu_893c2828 -p 'test_*.py'
python runners/enflame_vllm_gcu_893c2828/smoke_gcu.py --model /mnt/moark-models/Qwen3-0.6B
python run.py --runner enflame_vllm_gcu_893c2828 --suite suite_F --model-track qwen3_06b --model-path /mnt/moark-models/Qwen3-0.6B --scenario default
python run.py --runner enflame_vllm_gcu_893c2828 --suite suite_A --model-track qwen3_8b --model-path /mnt/moark-models/Qwen3-8B --scenario default
python run.py --runner enflame_vllm_gcu_893c2828 --suite suite_D --model-path /data/models/Llama-3.1-8B-Instruct --scenario default
```

Model paths are examples from the test host. The two Qwen3 checkpoints were
preinstalled by the provider; their precise weight revisions were not
independently fingerprinted. The Llama checkpoint was downloaded at the
suite-pinned revision. All five native-precision runs retained the accuracy
check, and A/D/F passed the submission validator. These are community
results, not independently reproduced verified-tier results.

## Coverage and limitations

- A (Qwen3-8B): accuracy/offline/online completed; no tested QPS met TTFT SLA.
- D (Llama-3.1-8B-Instruct): default long-context accuracy/offline completed.
- F (Qwen3-0.6B): accuracy/offline/online/interactive completed.
- Suite C BF16 and FP16 native baselines completed separately; not a complete
  quantization benchmark. Quantized formats and multi-chip TP are unvalidated.
- The upstream offline LoadGen sends the full request list in every reported
  concurrency bucket; do not infer controlled client-concurrency scaling.
- Parent allocator stats are not worker-global peak memory; missing peaks are
  reported as null. Async teardown and IPC resource warnings occurred after
  successful tests. The next runner revision will address cleanup separately.
- Results were attributed to the submitting handle after testing, with run IDs
  recomputed using the repository's validator rule. The original runs and raw
  logs are retained in a private archive; no measured values were altered.

Vendor references: [vLLM-GCU](https://github.com/EnflameTechnology/vllm-gcu),
[Moark deployment guide](https://moark.com/docs/compute/deploy/text_model).

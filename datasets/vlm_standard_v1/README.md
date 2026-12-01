# vlm_standard_v1

Deterministic mixed-resolution Vision-Language Model (VLM) benchmark dataset for **Suite I** (`suite_I`).

- `requests.jsonl`: 60 image+text serving prompts (`40% 512x512`, `40% 1024x768`, `20% 1536x1024`).
- `vqa_gate.jsonl`: 30 4-choice visual QA sanity checks (`accuracy` scenario gate).
- `generate_assets.py`: Materializes all 90 PNG files into `images/` (gitignored) on demand with zero external dependencies beyond Python's standard library (`zlib` + `struct`). `BenchmarkRunner._resolve_requests_path()` invokes `ensure_assets()` automatically whenever `suite_I` runs.

```bash
# Optional: materialize images manually before an offline run
python3 datasets/vlm_standard_v1/generate_assets.py
```

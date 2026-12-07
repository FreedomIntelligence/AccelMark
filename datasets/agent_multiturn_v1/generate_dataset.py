#!/usr/bin/env python3
"""
Deterministic generator for AccelMark's multi-turn agent & tool-use prefix-caching dataset.

Produces `requests.jsonl` with 30 coding/tool conversations × 4 turns = 120 requests.
Turn 0 initializes a shared ~1,200-token repository + tool-schema system context;
Turns 1..3 extend the conversation with accumulated context so prefix-caching engines
(RadixAttention, APC, LMCache, Mooncake, Dynamo) can reuse KV blocks across turns.
"""

from __future__ import annotations

import json
import random
from pathlib import Path


NUM_CONVERSATIONS = 30
TURNS_PER_CONVERSATION = 4
OUTPUT_MAX_TOKENS = 256
SEED = 42

_TOOL_SCHEMAS = """Available Tools:
1. read_file(path: str, start_line: int, end_line: int) -> str
2. search_code(pattern: str, root: str, file_glob: str) -> list[dict]
3. run_tests(target: str, flags: list[str]) -> dict
4. apply_patch(path: str, unified_diff: str) -> bool
5. inspect_metrics(service: str, window_minutes: int) -> dict
"""

_BASE_MODULES = [
    ("scheduler/batch_queue.py", "continuous batching request queue and preemption watermarks"),
    ("kv_cache/block_allocator.py", "paged KV block table, prefix hash index, and LRU eviction"),
    ("router/pd_coordinator.py", "prefill-decode disaggregation router and KV transfer handshake"),
    ("serving/openai_gateway.py", "SSE streaming gateway, request cancellation, and SLA watchdog"),
    ("kernels/attention_dispatch.py", "FlashAttention / PagedAttention kernel dispatch and CUDA graphs"),
    ("quantization/fp8_scales.py", "per-tensor and block-wise FP8 dynamic activation scaling"),
]

_TURN_TEMPLATES = [
    (
        "Locate the primary bottleneck and invariant risks in `{module}` ({role}) for high-concurrency serving. "
        "Provide concrete file sections to inspect first and summarize the root cause hypotheses.",
        "I inspected `{module}` via `search_code` and `read_file`. The hot path acquires a global lock while scanning pending KV block hashes under burst arrivals, causing tail TTFT spikes beyond the SLA threshold.",
    ),
    (
        "Now inspect how preemption interacts with prefix-cache reference counts when `{module}` evicts blocks under 92% KV utilization. "
        "Check if partial prefix blocks can be leaked or double-freed.",
        "Found that `evict_lru_blocks` decrements refcounts before async KV transfer completion on disaggregated decode workers, which risks premature slot reuse when PD transfer latency exceeds 12ms.",
    ),
    (
        "Draft a minimal surgical fix for `{module}` with thread-safe reference pinning and zero-copy fallback metrics. "
        "State exact edge cases covered and what unit tests should run via `run_tests`.",
        "Prepared patch pinning block IDs until KV-transfer ack arrives, plus lock-free prefix trie lookup and unit tests covering concurrent eviction, preemption rollback, and timeout recovery.",
    ),
    (
        "Finally, write the production rollout checklist, telemetry alert rules, and A/B validation thresholds for deploying `{module}` across colocated and PD-disaggregated topologies.",
        "Rollout plan: canary 5% traffic, monitor TTFT p99 (<500ms), TPOT p99 (<50ms), prefix cache hit rate (>65%), and goodput tokens/sec delta before promoting to 100%.",
    ),
]


def _approx_tokens(text: str) -> int:
    # Deterministic ~1.33x word count heuristic close to BPE tokenizers.
    return max(1, int(round(len(text.split()) * 1.33)))


def _build_shared_system_prompt(conv_idx: int, module: str, role: str) -> str:
    code_excerpt_lines = []
    for i in range(42):
        code_excerpt_lines.append(
            f"  step_{i:02d}: validate_kv_slot(req_bucket={conv_idx % 6}, block_hash='h{conv_idx:02d}_{i:02d}', "
            f"watermark={(75 + (i % 20)) / 100:.2f}, pin_during_transfer=True) # {role}"
        )
    repo_context = "\n".join(code_excerpt_lines)
    return (
        f"[System Context — Agent Session #{conv_idx:02d}]\n"
        f"You are a senior distributed inference systems engineer debugging `{module}` ({role}).\n"
        f"Enforce strict correctness, lock safety, SLA compliance (TTFT < 500ms, TPOT < 50ms), and minimal diffs.\n\n"
        f"{_TOOL_SCHEMAS}\n"
        f"[Repository Context Snapshot for `{module}`]\n"
        f"def process_pipeline_state(state, batch_meta, kv_registry, slo_budget_ms=500):\n"
        f"{repo_context}\n"
        f"  return state.commit(kv_registry, enforce_sla=True)\n"
    )


def generate_requests(seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    records: list[dict] = []
    req_id = 0

    for conv_idx in range(NUM_CONVERSATIONS):
        module, role = _BASE_MODULES[conv_idx % len(_BASE_MODULES)]
        conv_id = f"agent_conv_{conv_idx:02d}"
        shared_sys = _build_shared_system_prompt(conv_idx, module, role)
        history_parts = [shared_sys]

        # Deterministic slight jitter in extra domain note per conversation
        focus_tag = rng.choice(["prefix-cache", "pd-handoff", "tail-latency", "hybrid-offload", "kv-tiering"])

        for turn_idx in range(TURNS_PER_CONVERSATION):
            user_tpl, assistant_stub = _TURN_TEMPLATES[turn_idx]
            user_msg = f"[Turn {turn_idx} | Focus: {focus_tag}] " + user_tpl.format(module=module, role=role)
            shared_prefix_text = "\n\n".join(history_parts)
            shared_prefix_tokens = _approx_tokens(shared_prefix_text) if turn_idx > 0 else 0
            full_prompt = shared_prefix_text + f"\n\nUser: {user_msg}\nAssistant:"
            input_tokens = _approx_tokens(full_prompt)

            records.append({
                "request_id": req_id,
                "conversation_id": conv_id,
                "turn_index": turn_idx,
                "shared_prefix_tokens": shared_prefix_tokens,
                "input_tokens": input_tokens,
                "max_tokens": OUTPUT_MAX_TOKENS,
                "prompt": full_prompt,
                "prompt_type": "agent_multiturn",
            })
            req_id += 1

            # Append completed turn to shared history for next turn
            history_parts.append(f"User: {user_msg}\nAssistant: {assistant_stub}")

    return records


def main() -> int:
    out_dir = Path(__file__).resolve().parent
    out_path = out_dir / "requests.jsonl"
    records = generate_requests()
    with open(out_path, "w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Generated {len(records)} multi-turn requests ({NUM_CONVERSATIONS} conversations x {TURNS_PER_CONVERSATION} turns) -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

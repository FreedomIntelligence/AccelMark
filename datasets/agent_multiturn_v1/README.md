# `agent_multiturn_v1`

Deterministic multi-turn coding/tool-use conversation dataset designed to benchmark **prefix caching** and **KV-cache reuse** in AccelMark's `multiturn` scenario.

## Structure

- **Conversations**: 30 (`agent_conv_00` .. `agent_conv_29`)
- **Turns per conversation**: 4 (`turn_index` 0..3)
- **Total requests**: 120 lines in `requests.jsonl`
- **Prefix layout**:
  - Turn 0 initializes a deterministic ~1,200-token system + repository + tool-schema prefix.
  - Turns 1..3 extend the accumulated conversation history (`shared_prefix_tokens > 0`), allowing prefix-caching engines (vLLM APC, SGLang RadixAttention, LMCache, Mooncake, NVIDIA Dynamo) to skip redundant KV prefill work and improve warm-turn TTFT.

## Regenerating

```bash
python3 datasets/agent_multiturn_v1/generate_dataset.py
```

"""
Ascend-NanoEngine — From-scratch native Huawei Ascend NPU inference engine
for Qwen3ForCausalLM (zero vLLM, zero Transformers forward, zero HTTP/IPC).

Key optimizations:
  1. Direct safetensors loading to NPU BF16 (respects tie_word_embeddings).
  2. Fused QKV (q+k+v) and GateUp (gate+up) linear projections; optional
     ACL_FORMAT_FRACTAL_NZ weight layout cast (format=29).
  3. Native AscendC ops: npu_add_rms_norm, npu_rms_norm (QK-norm),
     npu_rotary_mul, npu_swiglu, npu_prompt_flash_attention (prefill),
     npu_fused_infer_attention_score (decode, static BNSD KV cache).
  4. Full-model torch.npu.NPUGraph decode capture per batch bucket with
     in-place static KV update, on-device greedy argmax, and position advance.
  5. Multi-step async graph replay (sync_every=K) for offline/accuracy,
     plus zero-overhead single-step replay for interactive/online latency.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from loadgen.types import InferenceResult
from runners.benchmark_runner import BenchmarkRunner, InferenceRequest

ACL_FORMAT_FRACTAL_NZ = 29


class _Qwen3NanoModel:
    """Minimal, self-contained Qwen3ForCausalLM execution engine on Ascend NPU."""

    def __init__(
        self,
        model_path: str,
        device: str = "npu:0",
        max_seq_len: int = 2048,
        use_nz: bool = False,
        use_npugraph: bool = True,
        decode_buckets: tuple[int, ...] = (1, 8, 32, 64, 128),
        sync_every: int = 8,
    ) -> None:
        import torch
        import torch_npu
        from safetensors import safe_open

        self.torch = torch
        self.torch_npu = torch_npu
        self.device = torch.device(device)
        self.dtype = torch.bfloat16
        self.max_seq_len = int(max_seq_len)
        self.use_nz = bool(use_nz)
        self.use_npugraph = bool(use_npugraph)
        self.decode_buckets = tuple(sorted(set(int(b) for b in decode_buckets)))
        self.sync_every = max(1, int(sync_every))
        if self.use_nz:
            try:
                torch_npu.npu.config.allow_internal_format = True
            except Exception:
                pass

        cfg_path = Path(model_path) / "config.json"
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)

        self.num_layers = int(cfg["num_hidden_layers"])
        self.hidden_size = int(cfg["hidden_size"])
        self.num_q_heads = int(cfg["num_attention_heads"])
        self.num_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg.get("head_dim", self.hidden_size // self.num_q_heads))
        self.inter_size = int(cfg["intermediate_size"])
        self.vocab_size = int(cfg["vocab_size"])
        self.rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.rope_theta = float(cfg.get("rope_theta", 1000000.0))
        self.tie_word_embeddings = bool(cfg.get("tie_word_embeddings", False))
        self.q_dim = self.num_q_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.num_groups = self.num_q_heads // self.num_kv_heads

        # Load safetensors directly onto CPU dict first, then fuse & move to NPU.
        model_dir = Path(model_path)
        st_files = sorted(model_dir.glob("*.safetensors"))
        if not st_files:
            raise FileNotFoundError(f"No .safetensors files in {model_path}")

        raw: dict[str, Any] = {}
        for sf in st_files:
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in f.keys():
                    raw[k] = f.get_tensor(k)

        def _to_npu(t, cast_nz: bool = False):
            x = t.to(device=self.device, dtype=self.dtype).contiguous()
            if cast_nz and self.use_nz:
                try:
                    x = torch_npu.npu_format_cast(x, ACL_FORMAT_FRACTAL_NZ)
                except Exception:
                    pass
            return x

        self.embed_tokens = _to_npu(raw.pop("model.embed_tokens.weight"), cast_nz=False)
        self.norm_w = _to_npu(raw.pop("model.norm.weight"), cast_nz=False)
        if self.tie_word_embeddings or "lm_head.weight" not in raw:
            self.lm_head_w = _to_npu(self.embed_tokens, cast_nz=True) if self.use_nz else self.embed_tokens
        else:
            self.lm_head_w = _to_npu(raw.pop("lm_head.weight"), cast_nz=True)

        self.layers: list[dict[str, Any]] = []
        for i in range(self.num_layers):
            p = f"model.layers.{i}."
            q_w = raw.pop(p + "self_attn.q_proj.weight")
            k_w = raw.pop(p + "self_attn.k_proj.weight")
            v_w = raw.pop(p + "self_attn.v_proj.weight")
            o_w = raw.pop(p + "self_attn.o_proj.weight")
            gate_w = raw.pop(p + "mlp.gate_proj.weight")
            up_w = raw.pop(p + "mlp.up_proj.weight")
            down_w = raw.pop(p + "mlp.down_proj.weight")

            qkv_w = torch.cat([q_w, k_w, v_w], dim=0)
            gate_up_w = torch.cat([gate_w, up_w], dim=0)

            self.layers.append(
                {
                    "in_norm": _to_npu(raw.pop(p + "input_layernorm.weight")),
                    "post_norm": _to_npu(raw.pop(p + "post_attention_layernorm.weight")),
                    "q_norm": _to_npu(raw.pop(p + "self_attn.q_norm.weight")),
                    "k_norm": _to_npu(raw.pop(p + "self_attn.k_norm.weight")),
                    "qkv_w": _to_npu(qkv_w, cast_nz=True),
                    "o_w": _to_npu(o_w, cast_nz=True),
                    "gate_up_w": _to_npu(gate_up_w, cast_nz=True),
                    "down_w": _to_npu(down_w, cast_nz=True),
                }
            )
        raw.clear()
        gc.collect()

        # Precompute full RoPE cos/sin table: [max_seq_len, head_dim] and [1, max_seq_len, 1, head_dim]
        half = self.head_dim // 2
        inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, half, dtype=torch.float32) / half)
        )
        pos = torch.arange(self.max_seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)  # [S, half]
        emb = torch.cat([freqs, freqs], dim=-1)  # [S, D]
        self.cos_2d = emb.cos().to(device=self.device, dtype=self.dtype).contiguous()
        self.sin_2d = emb.sin().to(device=self.device, dtype=self.dtype).contiguous()
        self.cos_cache = self.cos_2d.view(1, self.max_seq_len, 1, self.head_dim)
        self.sin_cache = self.sin_2d.view(1, self.max_seq_len, 1, self.head_dim)

        # Pre-allocate reusable static causal mask (bool upper-triangular, True = mask)
        self.causal_mask = torch.triu(
            torch.ones(self.max_seq_len, self.max_seq_len, device=self.device, dtype=torch.bool),
            diagonal=1,
        )

        # Static graph slots keyed by batch size B
        self._decode_slots: dict[int, dict[str, Any]] = {}
        self._decode_attn_mode: str = "fia"  # auto-probed: "fia" | "ifa" | "eager"
        self._rope_mode: str = "npu"         # auto-probed: "npu" | "torch"
        self._kv_update_mode: str = "index_copy"  # auto-probed: "scatter_update" | "index_copy"
        self._probe_ops()

    def _apply_rope(self, q, k, cos, sin):
        # q, k: [B, S, H, D], cos, sin: [B or 1, S, 1, D]
        if self._rope_mode == "npu":
            q = self.torch_npu.npu_rotary_mul(q, cos, sin)
            k = self.torch_npu.npu_rotary_mul(k, cos, sin)
            return q, k
        # Exact fallback rotate_half
        def _rot(x):
            h = x.shape[-1] // 2
            return self.torch.cat((-x[..., h:], x[..., :h]), dim=-1)
        return q * cos + _rot(q) * sin, k * cos + _rot(k) * sin

    def _probe_ops(self) -> None:
        torch = self.torch
        torch_npu = self.torch_npu
        # 1. Verify npu_rotary_mul matches analytical rotate_half
        q = torch.randn(1, 4, 2, self.head_dim, device=self.device, dtype=self.dtype)
        cos = self.cos_cache[:, :4]
        sin = self.sin_cache[:, :4]
        def _rot(x):
            h = x.shape[-1] // 2
            return torch.cat((-x[..., h:], x[..., :h]), dim=-1)
        ref = q * cos + _rot(q) * sin
        try:
            got = torch_npu.npu_rotary_mul(q, cos, sin)
            if (got.float() - ref.float()).abs().max().item() < 0.05:
                self._rope_mode = "npu"
            else:
                self._rope_mode = "torch"
        except Exception:
            self._rope_mode = "torch"

        # 2. Verify decode attention op (FIA BNSD preferred on 910B)
        q_d = torch.randn(1, self.num_q_heads, 1, self.head_dim, device=self.device, dtype=self.dtype)
        k_c = torch.randn(1, self.num_kv_heads, 64, self.head_dim, device=self.device, dtype=self.dtype)
        v_c = torch.randn(1, self.num_kv_heads, 64, self.head_dim, device=self.device, dtype=self.dtype)
        try:
            out, _ = torch_npu.npu_fused_infer_attention_score(
                q_d, k_c, v_c,
                num_heads=self.num_q_heads,
                num_key_value_heads=self.num_kv_heads,
                input_layout="BNSD",
                scale=self.scale,
                actual_seq_lengths_kv=[16],
            )
            if out.shape == q_d.shape:
                self._decode_attn_mode = "fia"
        except Exception:
            try:
                out = torch_npu.npu_incre_flash_attention(
                    q_d, k_c, v_c,
                    num_heads=self.num_q_heads,
                    num_key_value_heads=self.num_kv_heads,
                    input_layout="BNSD",
                    scale_value=self.scale,
                    actual_seq_lengths=[16],
                )
                if out.shape == q_d.shape:
                    self._decode_attn_mode = "ifa"
            except Exception:
                self._decode_attn_mode = "eager"

        # 3. Verify fast in-place KV cache update (scatter_update_ is ~28x faster than index_copy_ on 910B)
        try:
            if hasattr(torch_npu, "scatter_update_"):
                k_ref = k_c.clone()
                k_new = torch.randn(1, self.num_kv_heads, 1, self.head_dim, device=self.device, dtype=self.dtype)
                p1 = torch.tensor([5], device=self.device, dtype=torch.long)
                k_ref.index_copy_(2, p1, k_new)
                torch_npu.scatter_update_(k_c, p1, k_new, 2)
                if (k_ref.float() - k_c.float()).abs().max().item() == 0.0:
                    self._kv_update_mode = "scatter_update"
        except Exception:
            self._kv_update_mode = "index_copy"

    def _get_or_alloc_kv(self, B: int, kv_cap: int) -> tuple[list[Any], list[Any]]:
        torch = self.torch
        k_caches = [
            torch.zeros(B, self.num_kv_heads, kv_cap, self.head_dim, device=self.device, dtype=self.dtype)
            for _ in range(self.num_layers)
        ]
        v_caches = [
            torch.zeros(B, self.num_kv_heads, kv_cap, self.head_dim, device=self.device, dtype=self.dtype)
            for _ in range(self.num_layers)
        ]
        return k_caches, v_caches

    def _linear(self, x, w):
        return self.torch.matmul(x, w.t())

    def _prefill_step(
        self,
        input_ids,
        k_caches: list[Any],
        v_caches: list[Any],
        prompt_len: int,
        attn_mask_2d=None,
        position_ids=None,
    ):
        """
        Prefill batch B x S (left-padded supported via exact per-row position_ids
        and attn_mask_2d bool [B, 1, S, S] where True = mask out).
        Stores K, V in k_caches/v_caches[:, :, :S, :].
        Returns next_token_ids [B] using last real position (prompt_len - 1).
        """
        torch = self.torch
        torch_npu = self.torch_npu
        F = torch.nn.functional

        B, S = input_ids.shape
        x = F.embedding(input_ids, self.embed_tokens)  # [B, S, H]
        if position_ids is None:
            cos = self.cos_cache[:, :S]  # [1, S, 1, D]
            sin = self.sin_cache[:, :S]
        else:
            # position_ids: [B, S] int64 -> [B, S, 1, D]
            cos = F.embedding(position_ids, self.cos_2d).unsqueeze(2)
            sin = F.embedding(position_ids, self.sin_2d).unsqueeze(2)
        residual = None

        if attn_mask_2d is None:
            mask = self.causal_mask[:S, :S]
        else:
            mask = attn_mask_2d

        for i, layer in enumerate(self.layers):
            if residual is None:
                h, _ = torch_npu.npu_rms_norm(x, layer["in_norm"], epsilon=self.rms_eps)
                residual = x
            else:
                h, _, residual = torch_npu.npu_add_rms_norm(x, residual, layer["in_norm"], epsilon=self.rms_eps)

            qkv = self._linear(h, layer["qkv_w"])
            q, k, v = torch.split(qkv, [self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
            q = q.view(B, S, self.num_q_heads, self.head_dim)
            k = k.view(B, S, self.num_kv_heads, self.head_dim)
            v = v.view(B, S, self.num_kv_heads, self.head_dim)

            # QK-Norm per head
            q, _ = torch_npu.npu_rms_norm(q, layer["q_norm"], epsilon=self.rms_eps)
            k, _ = torch_npu.npu_rms_norm(k, layer["k_norm"], epsilon=self.rms_eps)

            # RoPE
            q, k = self._apply_rope(q, k, cos, sin)

            # Store KV cache in BNSD layout: [B, H_kv, S, D]
            k_bnsd = k.transpose(1, 2).contiguous()
            v_bnsd = v.transpose(1, 2).contiguous()
            k_caches[i][:, :, :S, :].copy_(k_bnsd)
            v_caches[i][:, :, :S, :].copy_(v_bnsd)

            q_bnsd = q.transpose(1, 2).contiguous()
            attn_out = torch_npu.npu_prompt_flash_attention(
                q_bnsd,
                k_bnsd,
                v_bnsd,
                num_heads=self.num_q_heads,
                num_key_value_heads=self.num_kv_heads,
                input_layout="BNSD",
                scale_value=self.scale,
                atten_mask=mask,
                sparse_mode=0,
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, self.q_dim)
            x = self._linear(attn_out, layer["o_w"])

            # Post-attention residual + RMSNorm -> MLP
            h, _, residual = torch_npu.npu_add_rms_norm(x, residual, layer["post_norm"], epsilon=self.rms_eps)
            gate_up = self._linear(h, layer["gate_up_w"])
            act = torch_npu.npu_swiglu(gate_up, dim=-1)
            x = self._linear(act, layer["down_w"])

        # Final RMSNorm on last token position only!
        h, _, _ = torch_npu.npu_add_rms_norm(x, residual, self.norm_w, epsilon=self.rms_eps)
        last_h = h[:, prompt_len - 1, :]  # [B, H]
        logits = self._linear(last_h, self.lm_head_w)  # [B, V]
        return torch.argmax(logits, dim=-1)  # [B]

    def _decode_one_graph_body(
        self,
        tok_buf,         # [B, 1] int64
        pos_b_buf,       # [B] int64 (aligned KV write slot per row, identical value across batch)
        row_pos_buf,     # [B, 1] int64 (exact per-row RoPE position ID!)
        k_caches: list[Any],
        v_caches: list[Any],
        next_tok_buf,    # [B] int64 (output written in-place)
        attn_mask_buf,   # [B, 1, 1, kv_cap] bool (True = masked)
    ):
        torch = self.torch
        torch_npu = self.torch_npu
        F = torch.nn.functional

        B = tok_buf.shape[0]
        x = F.embedding(tok_buf, self.embed_tokens)  # [B, 1, H]
        cos = F.embedding(row_pos_buf, self.cos_2d).unsqueeze(2)  # [B, 1, 1, D]
        sin = F.embedding(row_pos_buf, self.sin_2d).unsqueeze(2)  # [B, 1, 1, D]
        residual = None

        for i, layer in enumerate(self.layers):
            if residual is None:
                h, _ = torch_npu.npu_rms_norm(x, layer["in_norm"], epsilon=self.rms_eps)
                residual = x
            else:
                h, _, residual = torch_npu.npu_add_rms_norm(x, residual, layer["in_norm"], epsilon=self.rms_eps)

            qkv = self._linear(h, layer["qkv_w"])
            q, k, v = torch.split(qkv, [self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
            q = q.view(B, 1, self.num_q_heads, self.head_dim)
            k = k.view(B, 1, self.num_kv_heads, self.head_dim)
            v = v.view(B, 1, self.num_kv_heads, self.head_dim)

            q, _ = torch_npu.npu_rms_norm(q, layer["q_norm"], epsilon=self.rms_eps)
            k, _ = torch_npu.npu_rms_norm(k, layer["k_norm"], epsilon=self.rms_eps)
            q, k = self._apply_rope(q, k, cos, sin)

            k_bnsd = k.transpose(1, 2)  # [B, H_kv, 1, D]
            v_bnsd = v.transpose(1, 2)
            # In-place static KV write at position pos_b_buf (scatter_update_ is ~28x faster on 910B)
            if self._kv_update_mode == "scatter_update":
                torch_npu.scatter_update_(k_caches[i], pos_b_buf, k_bnsd, 2)
                torch_npu.scatter_update_(v_caches[i], pos_b_buf, v_bnsd, 2)
            else:
                k_caches[i].index_copy_(2, pos_b_buf[:1], k_bnsd)
                v_caches[i].index_copy_(2, pos_b_buf[:1], v_bnsd)

            q_bnsd = q.transpose(1, 2)  # [B, H_q, 1, D]
            if self._decode_attn_mode == "fia":
                attn_out, _ = torch_npu.npu_fused_infer_attention_score(
                    q_bnsd,
                    k_caches[i],
                    v_caches[i],
                    num_heads=self.num_q_heads,
                    num_key_value_heads=self.num_kv_heads,
                    input_layout="BNSD",
                    scale=self.scale,
                    atten_mask=attn_mask_buf,
                )
            elif self._decode_attn_mode == "ifa":
                attn_out = torch_npu.npu_incre_flash_attention(
                    q_bnsd,
                    k_caches[i],
                    v_caches[i],
                    num_heads=self.num_q_heads,
                    num_key_value_heads=self.num_kv_heads,
                    input_layout="BNSD",
                    scale_value=self.scale,
                    atten_mask=attn_mask_buf,
                )
            else:
                k_rep = k_caches[i].repeat_interleave(self.num_groups, dim=1)
                v_rep = v_caches[i].repeat_interleave(self.num_groups, dim=1)
                scores = torch.matmul(q_bnsd, k_rep.transpose(-1, -2)) * self.scale
                scores = scores.masked_fill(attn_mask_buf, -1e4)
                probs = torch.softmax(scores.float(), dim=-1).to(self.dtype)
                attn_out = torch.matmul(probs, v_rep)

            attn_out = attn_out.transpose(1, 2).contiguous().view(B, 1, self.q_dim)
            x = self._linear(attn_out, layer["o_w"])

            h, _, residual = torch_npu.npu_add_rms_norm(x, residual, layer["post_norm"], epsilon=self.rms_eps)
            gate_up = self._linear(h, layer["gate_up_w"])
            act = torch_npu.npu_swiglu(gate_up, dim=-1)
            x = self._linear(act, layer["down_w"])

        h, _, _ = torch_npu.npu_add_rms_norm(x, residual, self.norm_w, epsilon=self.rms_eps)
        logits = self._linear(h[:, 0, :], self.lm_head_w)
        pred = torch.argmax(logits, dim=-1)
        next_tok_buf.copy_(pred)
        tok_buf.copy_(pred.view(B, 1))
        # Advance pos_b_buf and row_pos_buf for next step.
        pos_b_buf.add_(1)
        row_pos_buf.add_(1)

    def _get_or_capture_slot(self, B: int, kv_cap: int | None = None) -> dict[str, Any]:
        # Key strictly by B with fixed kv_cap=max_seq_len to avoid duplicate KV
        # buffer allocations and HBM OOM across variable-length ShareGPT batches.
        kv_cap = int(self.max_seq_len) if kv_cap is None else int(kv_cap)
        if B in self._decode_slots:
            old = self._decode_slots[B]
            if old["kv_cap"] == kv_cap:
                return old
            del self._decode_slots[B]
            gc.collect()
            try:
                self.torch.npu.empty_cache()
            except Exception:
                pass

        torch = self.torch
        k_caches, v_caches = self._get_or_alloc_kv(B, kv_cap)
        tok_buf = torch.zeros(B, 1, device=self.device, dtype=torch.long)
        pos_b_buf = torch.zeros(B, device=self.device, dtype=torch.long)
        row_pos_buf = torch.zeros(B, 1, device=self.device, dtype=torch.long)
        next_tok_buf = torch.zeros(B, device=self.device, dtype=torch.long)
        attn_mask_buf = torch.ones(B, 1, 1, kv_cap, device=self.device, dtype=torch.bool)
        # Keep index 0 unmasked for warmup
        attn_mask_buf[:, :, :, 0] = False

        slot: dict[str, Any] = {
            "k_caches": k_caches,
            "v_caches": v_caches,
            "tok_buf": tok_buf,
            "pos_b_buf": pos_b_buf,
            "row_pos_buf": row_pos_buf,
            "next_tok_buf": next_tok_buf,
            "attn_mask_buf": attn_mask_buf,
            "graph": None,
            "kv_cap": kv_cap,
            "aranged": torch.arange(kv_cap, device=self.device, dtype=torch.long).view(1, kv_cap),
        }

        if self.use_npugraph:
            # Warmup run before capture
            pos_b_buf.fill_(1)
            row_pos_buf.fill_(1)
            attn_mask_buf[:, :, :, :2] = False
            self._decode_one_graph_body(
                tok_buf, pos_b_buf, row_pos_buf,
                k_caches, v_caches, next_tok_buf, attn_mask_buf,
            )
            torch.npu.synchronize()
            pos_b_buf.fill_(1)
            row_pos_buf.fill_(1)
            g = torch.npu.NPUGraph()
            try:
                with torch.npu.graph(g):
                    self._decode_one_graph_body(
                        tok_buf, pos_b_buf, row_pos_buf,
                        k_caches, v_caches, next_tok_buf, attn_mask_buf,
                    )
                torch.npu.synchronize()
                slot["graph"] = g
            except Exception as exc:
                print(f"[Ascend-NanoEngine] NPUGraph capture failed for B={B}, kv={kv_cap}: {exc}; falling back to eager.")
                slot["graph"] = None

        self._decode_slots[B] = slot
        return slot

    def generate_batch_greedy(
        self,
        token_id_lists: list[list[int]],
        max_new_tokens: int,
        eos_token_ids: set[int],
        pad_token_id: int,
    ) -> list[list[int]]:
        """
        Left-padded batched greedy generation with static KV cache + NPUGraph replay.
        Returns generated token IDs (truncated at first EOS) for each prompt.
        """
        torch = self.torch
        if not token_id_lists or max_new_tokens <= 0:
            return [[] for _ in token_id_lists]

        real_b = len(token_id_lists)
        max_allowed_prompt = max(1, self.max_seq_len - max_new_tokens - 2)
        safe_lists = []
        trunc_count = 0
        for tids in token_id_lists:
            if len(tids) > max_allowed_prompt:
                safe_lists.append(tids[-max_allowed_prompt:])
                trunc_count += 1
            else:
                safe_lists.append(tids)
        if trunc_count:
            print(f"[Ascend-NanoEngine] WARNING: truncated {trunc_count} prompt(s) to {max_allowed_prompt} tokens (max_seq_len={self.max_seq_len})")
        token_id_lists = safe_lists

        max_prompt = max(len(t) for t in token_id_lists)
        # Exact batch size (no padding to a larger bucket) avoids wasting slots in offline batching;
        # evict prior slot for same B if kv_cap changes so HBM stays bounded.
        B = real_b
        need_len = max_prompt + max_new_tokens + 2
        kv_cap = min(self.max_seq_len, max(256, ((need_len + 255) // 256) * 256))
        slot = self._get_or_capture_slot(B, kv_cap)

        # Build left-padded input_ids [B, max_prompt]
        input_ids = torch.full((B, max_prompt), pad_token_id, dtype=torch.long)
        left_pads = []
        for idx, tids in enumerate(token_id_lists):
            pad_n = max_prompt - len(tids)
            left_pads.append(pad_n)
            input_ids[idx, pad_n:] = torch.tensor(tids, dtype=torch.long)
        for idx in range(real_b, B):
            left_pads.append(max_prompt - 1)
        input_ids_dev = input_ids.to(self.device)

        # Build prefill causal + left-pad mask [B, 1, max_prompt, max_prompt] (True = masked)
        c_mask = self.causal_mask[:max_prompt, :max_prompt].view(1, 1, max_prompt, max_prompt)
        pad_vec = torch.zeros((B, max_prompt), dtype=torch.bool)
        for idx, pn in enumerate(left_pads):
            if pn > 0:
                pad_vec[idx, :pn] = True
        k_pad = pad_vec.to(self.device).view(B, 1, 1, max_prompt)
        prefill_mask = c_mask | k_pad

        # Exact per-row position IDs for left-padded prefill + decode RoPE
        pos_ids = torch.zeros((B, max_prompt), dtype=torch.long)
        row_lens = []
        for idx, pn in enumerate(left_pads):
            real_len = max_prompt - pn
            row_lens.append(real_len)
            pos_ids[idx, pn:] = torch.arange(real_len, dtype=torch.long)
        pos_ids_dev = pos_ids.to(self.device)

        with torch.no_grad():
            first_tok = self._prefill_step(
                input_ids_dev,
                slot["k_caches"],
                slot["v_caches"],
                max_prompt,
                attn_mask_2d=prefill_mask,
                position_ids=pos_ids_dev,
            )
            out_buf = torch.empty((B, max_new_tokens), device=self.device, dtype=torch.long)
            out_buf[:, 0].copy_(first_tok)
            slot["tok_buf"].copy_(first_tok.view(B, 1))
            slot["pos_b_buf"].fill_(max_prompt)
            slot["row_pos_buf"].copy_(torch.tensor(row_lens, device=self.device, dtype=torch.long).view(B, 1))

            # Initialize decode attention mask: unmasked for [left_pad, max_prompt + max_new_tokens]
            ar = slot["aranged"]  # [1, kv_cap]
            lp_dev = torch.tensor(left_pads, device=self.device, dtype=torch.long).view(B, 1)
            # Initially mask < left_pad OR >= max_prompt
            mask_init = (ar < lp_dev) | (ar >= max_prompt)
            slot["attn_mask_buf"].copy_(mask_init.view(B, 1, 1, kv_cap))

            eos_tensor = torch.tensor(sorted(eos_token_ids), device=self.device, dtype=torch.long) if eos_token_ids else None
            done = torch.zeros(B, device=self.device, dtype=torch.bool)
            if eos_tensor is not None:
                done |= torch.isin(first_tok, eos_tensor)

            g = slot["graph"]
            step = 1
            filled = 1
            while step < max_new_tokens:
                # Decode up to sync_every steps before checking EOS on CPU
                k_end = min(max_new_tokens, step + self.sync_every)
                for s in range(step, k_end):
                    # Unmask the slot about to be written at position s_pos = max_prompt + (s - 1)
                    s_pos = max_prompt + (s - 1)
                    slot["attn_mask_buf"][:, :, :, s_pos] = False
                    if g is not None:
                        g.replay()
                    else:
                        self._decode_one_graph_body(
                            slot["tok_buf"], slot["pos_b_buf"], slot["row_pos_buf"],
                            slot["k_caches"], slot["v_caches"], slot["next_tok_buf"], slot["attn_mask_buf"],
                        )
                    out_buf[:, s].copy_(slot["next_tok_buf"])
                filled = k_end
                if eos_tensor is not None:
                    chunk = out_buf[:real_b, step:k_end]
                    done[:real_b] |= torch.isin(chunk, eos_tensor).any(dim=1)
                    if done[:real_b].all().item():
                        break
                step = k_end

        out_cpu = out_buf[:real_b, :filled].tolist()
        results: list[list[int]] = []
        for seq in out_cpu:
            trimmed = []
            for tid in seq:
                trimmed.append(int(tid))
                if tid in eos_token_ids:
                    break
            results.append(trimmed)
        return results

    def generate_stream_b1(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        eos_token_ids: set[int],
        pad_token_id: int,
    ):
        """Yields (token_id, is_first) with zero-padding single-stream NPUGraph replay."""
        torch = self.torch
        max_allowed_prompt = max(1, self.max_seq_len - max_new_tokens - 2)
        if len(prompt_ids) > max_allowed_prompt:
            print(f"[Ascend-NanoEngine] WARNING: truncated b1 prompt {len(prompt_ids)} -> {max_allowed_prompt} tokens")
            prompt_ids = prompt_ids[-max_allowed_prompt:]
        prompt_len = len(prompt_ids)
        need_len = prompt_len + max_new_tokens + 2
        # Grow-only kv_cap tiers for B=1 prevent graph recapture thrashing across variable lengths.
        existing = self._decode_slots.get(1)
        if existing is not None and existing["kv_cap"] >= need_len:
            kv_cap = existing["kv_cap"]
        else:
            tier = 768 if need_len <= 768 else (1536 if need_len <= 1536 else self.max_seq_len)
            kv_cap = min(self.max_seq_len, max(tier, ((need_len + 255) // 256) * 256))
        slot = self._get_or_capture_slot(1, kv_cap)
        input_ids_dev = torch.tensor([prompt_ids], device=self.device, dtype=torch.long)

        with torch.no_grad():
            first_tok = self._prefill_step(input_ids_dev, slot["k_caches"], slot["v_caches"], prompt_len, attn_mask_2d=None)
            tid = int(first_tok.item())
            yield tid, True
            if tid in eos_token_ids or max_new_tokens <= 1:
                return

            slot["tok_buf"].fill_(tid)
            slot["pos_b_buf"].fill_(prompt_len)
            slot["row_pos_buf"].fill_(prompt_len)
            slot["attn_mask_buf"].fill_(True)
            slot["attn_mask_buf"][:, :, :, :prompt_len] = False
            g = slot["graph"]
            for s in range(1, max_new_tokens):
                slot["attn_mask_buf"][:, :, :, prompt_len + s - 1] = False
                if g is not None:
                    g.replay()
                else:
                    self._decode_one_graph_body(
                        slot["tok_buf"], slot["pos_b_buf"], slot["row_pos_buf"],
                        slot["k_caches"], slot["v_caches"], slot["next_tok_buf"], slot["attn_mask_buf"],
                    )
                tid = int(slot["next_tok_buf"].item())
                yield tid, False
                if tid in eos_token_ids:
                    return


class AscendNanoEngineRunner(BenchmarkRunner):
    """AccelMark runner wrapping the from-scratch Ascend-NanoEngine."""

    SUPPORTS_STREAMING = True
    SUPPORTS_BATCHING = True
    SUPPORTS_ONLINE = True
    SUPPORTS_MULTI_CHIP = False
    SUPPORTS_MULTIMODAL = False

    SUPPORTED_PRECISIONS = ["bf16"]
    SUPPORTED_QUANTIZATION_BACKENDS = []

    def __init__(self) -> None:
        self.engine: Optional[_Qwen3NanoModel] = None
        self.tokenizer: Any = None
        self._eos_ids: set[int] = set()
        self._pad_id: int = 0
        self._max_tokens: int = 256
        self._chat_kwargs: dict[str, Any] = {"enable_thinking": False}
        self._stream_lock: Optional[asyncio.Lock] = None
        self._stream_lock_loop: Optional[asyncio.AbstractEventLoop] = None

    def _get_stream_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._stream_lock is None or self._stream_lock_loop is not loop:
            self._stream_lock = asyncio.Lock()
            self._stream_lock_loop = loop
        return self._stream_lock

    def _get_chip_count(self) -> int:
        return 1

    def _get_framework_name(self) -> str:
        cfg = getattr(self, "_runner_config", None) or {}
        return str(cfg.get("framework_label") or "Ascend-NanoEngine")

    def _get_framework_version(self) -> str:
        try:
            import torch_npu
            return f"0.1-npu{torch_npu.__version__.split('+')[0]}"
        except Exception:
            return "0.1"

    def format_prompt(self, prompt: str) -> str:
        tok = self.tokenizer
        if tok and getattr(tok, "chat_template", None):
            try:
                return tok.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    **self._chat_kwargs,
                )
            except TypeError:
                return tok.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
        return prompt

    def load_model(self, model_path: str, config: dict) -> None:
        import torch_npu  # noqa: F401
        from transformers import AutoTokenizer

        rcfg = getattr(self, "_runner_config", None) or {}
        self._chat_kwargs = dict(rcfg.get("chat_template_kwargs") or {"enable_thinking": False})
        self._max_tokens = int(config.get("max_new_tokens") or config.get("max_tokens") or 256)
        max_seq_len = int(rcfg.get("max_model_len") or 2048)
        use_nz = bool(rcfg.get("use_nz", False))
        use_npugraph = bool(rcfg.get("use_npugraph", True))
        decode_buckets = tuple(rcfg.get("decode_buckets") or [1, 8, 32, 64, 128])
        sync_every = int(rcfg.get("sync_every") or 8)

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
        self._eos_ids = set()
        if self.tokenizer.eos_token_id is not None:
            self._eos_ids.add(int(self.tokenizer.eos_token_id))
        gen_cfg_path = Path(model_path) / "generation_config.json"
        if gen_cfg_path.exists():
            try:
                gc_d = json.loads(gen_cfg_path.read_text(encoding="utf-8"))
                eid = gc_d.get("eos_token_id")
                if isinstance(eid, list):
                    self._eos_ids.update(int(x) for x in eid)
                elif isinstance(eid, int):
                    self._eos_ids.add(eid)
            except Exception:
                pass
        self._pad_id = int(self.tokenizer.pad_token_id or self.tokenizer.eos_token_id or 0)

        self.engine = _Qwen3NanoModel(
            model_path=model_path,
            device="npu:0",
            max_seq_len=max_seq_len,
            use_nz=use_nz,
            use_npugraph=use_npugraph,
            decode_buckets=decode_buckets,
            sync_every=sync_every,
        )
        print(
            f"[Ascend-NanoEngine] loaded {model_path} attn={self.engine._decode_attn_mode} "
            f"kv_upd={self.engine._kv_update_mode} rope={self.engine._rope_mode} "
            f"nz={use_nz} npugraph={use_npugraph} buckets={decode_buckets} sync_every={sync_every}"
        )

    def _effective_batch_size(self, req_count: int) -> int:
        rcfg = getattr(self, "_runner_config", None) or {}
        max_bs = int(rcfg.get("max_batch_size") or 64)
        return max(1, min(req_count, max_bs))

    def inference_fn_offline(self, requests: list[InferenceRequest]) -> list[InferenceResult]:
        assert self.engine is not None and self.tokenizer is not None
        t_start = time.perf_counter()

        # Tokenize all prompts
        tokenized = [
            self.tokenizer.encode(r.prompt, add_special_tokens=False)
            for r in requests
        ]
        max_new = max(
            int(getattr(r, "max_tokens", None) or getattr(r, "max_new_tokens", None) or self._max_tokens)
            for r in requests
        )

        # Sort by length to eliminate cross-length padding waste!
        order = sorted(range(len(requests)), key=lambda i: len(tokenized[i]))
        bs = self._effective_batch_size(len(requests))
        gen_by_idx: list[list[int]] = [[] for _ in requests]

        for off in range(0, len(order), bs):
            chunk_idxs = order[off : off + bs]
            chunk_ids = [tokenized[i] for i in chunk_idxs]
            # Only group sequences with exact same prompt length or small pad window
            outs = self.engine.generate_batch_greedy(chunk_ids, max_new, self._eos_ids, self._pad_id)
            for orig_i, out_ids in zip(chunk_idxs, outs):
                gen_by_idx[orig_i] = out_ids

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in gen_by_idx]
        self._last_accuracy_outputs = texts

        results = []
        for req, ptids, otids, txt in zip(requests, tokenized, gen_by_idx, texts):
            results.append(
                InferenceResult(
                    first_token_time_ms=None,
                    total_time_ms=elapsed_ms,
                    output_tokens=len(otids),
                    input_tokens=len(ptids),
                    success=True,
                    output_text=txt,
                )
            )
        return results

    async def inference_fn_streaming(self, request: InferenceRequest) -> InferenceResult:
        assert self.engine is not None and self.tokenizer is not None
        prompt_ids = self.tokenizer.encode(request.prompt, add_special_tokens=False)
        max_new = int(getattr(request, "max_tokens", None) or getattr(request, "max_new_tokens", None) or self._max_tokens)

        t_start = time.perf_counter()
        ttft_ms = None
        out_ids: list[int] = []
        # Serialize B=1 slot access across concurrent online coroutines so static KV/pos buffers cannot race.
        async with self._get_stream_lock():
            for tid, is_first in self.engine.generate_stream_b1(prompt_ids, max_new, self._eos_ids, self._pad_id):
                if is_first and ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t_start) * 1000.0
                out_ids.append(tid)
                await asyncio.sleep(0)

        total_ms = (time.perf_counter() - t_start) * 1000.0
        return InferenceResult(
            first_token_time_ms=ttft_ms or total_ms,
            total_time_ms=total_ms,
            output_tokens=len(out_ids),
            input_tokens=len(prompt_ids),
            success=True,
            output_text=self.tokenizer.decode(out_ids, skip_special_tokens=True),
        )

    async def inference_fn_token_stream(self, request: InferenceRequest):
        assert self.engine is not None and self.tokenizer is not None
        prompt_ids = self.tokenizer.encode(request.prompt, add_special_tokens=False)
        max_new = int(getattr(request, "max_tokens", None) or getattr(request, "max_new_tokens", None) or self._max_tokens)
        out_ids: list[int] = []
        prev_len = 0
        async with self._get_stream_lock():
            for tid, _ in self.engine.generate_stream_b1(prompt_ids, max_new, self._eos_ids, self._pad_id):
                out_ids.append(tid)
                txt = self.tokenizer.decode(out_ids, skip_special_tokens=True)
                if len(txt) > prev_len:
                    yield txt[prev_len:]
                    prev_len = len(txt)
                await asyncio.sleep(0)

    def get_peak_memory_gb(self) -> Optional[float]:
        try:
            import torch_npu
            return torch_npu.npu.max_memory_allocated() / (1024 ** 3)
        except Exception:
            return None

    def release_resources(self) -> None:
        self.engine = None
        gc.collect()
        try:
            import torch_npu
            torch_npu.npu.empty_cache()
        except Exception:
            pass

    def parse_args(self):
        args = super().parse_args()
        self._precision = getattr(args, "precision", "BF16")
        self._parallelism = {
            "tensor_parallel_size": 1,
            "pipeline_parallel_size": 1,
            "expert_parallel_size": 1,
            "data_parallel_size": 1,
        }
        self._chip_count = 1
        return args


if __name__ == "__main__":
    AscendNanoEngineRunner().main()

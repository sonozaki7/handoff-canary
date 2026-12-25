"""A small, explicit decoder-only forward pass that exposes the KV cache as plain tensors.

Why not use the model's own cache object?  A handoff study has to edit the cache between two
models: quantize it, drop layers, drop tokens, swap it for another message's cache, or hand it
to a model with different weights.  Doing that through a framework's cache class is fragile, so
this file re-implements the forward pass of Llama/Qwen-style decoders (RMSNorm, rotary position
embeddings, grouped-query attention, SwiGLU MLP) in ~100 lines on top of the model's own
weights.  `experiments/validate_engine.py` checks that it reproduces the framework's logits.

A cache is a list with one (K, V) pair per layer.  K and V have shape
(1, n_kv_heads, n_tokens, head_dim).  K is stored after the rotary rotation, exactly as
Hugging Face Transformers stores it, so positions travel with the cache.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

Cache = list  # list[tuple[Tensor, Tensor]]


def case_forms(answer: str) -> list:
    """The same answer written with other capital letters: "amber" -> "AMBER", "Amber".
    Leading spaces are kept, so a fill-in answer such as " amber" works too."""
    word = answer.lstrip()
    lead = answer[: len(answer) - len(word)]
    forms = []
    for f in (word.lower(), word.upper(), word[:1].upper() + word[1:], word[:1].upper() + word[1:].lower()):
        if f != word and f not in forms:
            forms.append(f)
    return [lead + f for f in forms]


class Engine:
    def __init__(self, model, tokenizer):
        self.model = model.eval()
        self.tok = tokenizer
        cfg = model.config
        base = model.model
        self.layers = base.layers
        self.embed = base.embed_tokens
        self.norm = base.norm
        self.head = model.lm_head
        self.n_layers = len(self.layers)
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        rot = getattr(base, "rotary_emb", None)
        if rot is not None and hasattr(rot, "inv_freq"):
            self.inv_freq = rot.inv_freq.detach().float().cpu()  # the model's own frequencies
        else:
            theta = getattr(cfg, "rope_theta", None) or (getattr(cfg, "rope_parameters", None) or {}).get("rope_theta") or 10000.0
            self.inv_freq = 1.0 / (float(theta) ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        self.device = self.embed.weight.device
        self.dtype = self.embed.weight.dtype
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    # ------------------------------------------------------------------ core
    def _rope(self, start: int, n: int):
        pos = torch.arange(start, start + n, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(self.device, self.dtype), emb.sin().to(self.device, self.dtype)

    @staticmethod
    def _rotate(x, cos, sin):
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        return x * cos + torch.cat([-x2, x1], dim=-1) * sin

    @torch.no_grad()
    def forward(self, ids, past: Cache | None = None, start_pos: int = 0, visible=None):
        """Run tokens `ids` (B, T) after an optional relayed cache.

        past      relayed cache (batch 1, broadcast to B) or None
        start_pos position of the first new token (the declared length of the relayed prefix)
        visible   optional list[bool], one per layer: may this layer attend to the relayed cache?
                  False models a layer-sparse relay in which that layer's K/V were not sent.
        Returns (hidden_states (B, T, H) after the final norm, new_cache for the T tokens).
        """
        B, T = ids.shape
        x = self.embed(ids)
        cos, sin = self._rope(start_pos, T)
        tri = torch.tril(torch.ones(T, T, dtype=torch.bool, device=self.device))
        rep = self.n_heads // self.n_kv
        new: Cache = []
        for li, layer in enumerate(self.layers):
            attn = layer.self_attn
            h = layer.input_layernorm(x)
            q = attn.q_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            k = attn.k_proj(h).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
            v = attn.v_proj(h).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
            if hasattr(attn, "q_norm"):  # Qwen3-style per-head norms
                q, k = attn.q_norm(q), attn.k_norm(k)
            q, k = self._rotate(q, cos, sin), self._rotate(k, cos, sin)
            new.append((k, v))
            use_past = past is not None and (visible is None or visible[li]) and past[li][0].shape[2] > 0
            if use_past:
                pk, pv = past[li]
                P = pk.shape[2]
                kk = torch.cat([pk.expand(B, -1, -1, -1), k], dim=2)
                vv = torch.cat([pv.expand(B, -1, -1, -1), v], dim=2)
                mask = torch.cat([torch.ones(T, P, dtype=torch.bool, device=self.device), tri], dim=1)
            else:
                kk, vv, mask = k, v, tri
            kk = kk.repeat_interleave(rep, dim=1)
            vv = vv.repeat_interleave(rep, dim=1)
            o = F.scaled_dot_product_attention(q, kk, vv, attn_mask=mask)
            o = o.transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim)
            x = x + attn.o_proj(o)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.norm(x), new

    # --------------------------------------------------------------- helpers
    def prefill(self, ids: list[int]) -> Cache:
        """Sender side: read a prefix and return its cache."""
        t = torch.tensor([ids], dtype=torch.long, device=self.device)
        _, cache = self.forward(t)
        return cache

    def score(self, cache: Cache | None, start_pos: int, items, visible=None, fold_case: bool = False):
        """Receiver side: score known continuations after a relayed cache in ONE batched pass.

        items: list of (prompt_ids, answer_ids).  For each item the answer is teacher-forced and we
        report whether every answer token is the model's top choice (identical to greedy exact
        match), the log-probability of the answer, the smallest logit margin, and the model's own
        confidence in whatever it would have said first.

        fold_case  larger models like to write a one-word answer with a capital letter ("Amber" for
                   "amber").  With fold_case the result also carries "okc": true when the answer, or the
                   same answer in another capitalisation, is exactly what the model would write.  "ok"
                   stays the strict match.  Only answers that missed are looked at again, in one more
                   pass, and only in a form that starts with the token the model chose first.
        """
        out = self._score(cache, start_pos, items, visible)
        for r in out:
            r["okc"] = r["ok"]
        if fold_case:
            again, owner = [], []
            for b, ((p, a), r) in enumerate(zip(items, out)):
                if r["ok"]:
                    continue
                for form in case_forms(self.tok.decode(list(a))):
                    ids = self.tok.encode(form, add_special_tokens=False)
                    if ids and ids[0] == r["top0"]:
                        again.append((p, ids))
                        owner.append(b)
            if again:
                for b, r2 in zip(owner, self._score(cache, start_pos, again, visible)):
                    if r2["ok"]:
                        out[b]["okc"] = True
        return out

    @torch.no_grad()
    def _score(self, cache: Cache | None, start_pos: int, items, visible=None):
        B = len(items)
        if any(len(p) < 1 or len(a) < 1 for p, a in items):
            raise ValueError("every item needs a non-empty prompt and a non-empty answer")
        seqs = [list(p) + list(a) for p, a in items]
        T = max(len(s) for s in seqs)
        ids = torch.full((B, T), self.pad_id, dtype=torch.long)
        for b, s in enumerate(seqs):
            ids[b, : len(s)] = torch.tensor(s, dtype=torch.long)
        hidden, _ = self.forward(ids.to(self.device), cache, start_pos, visible)
        out = []
        for b, (p, a) in enumerate(items):
            m = len(a)
            pos = torch.arange(len(p) - 1, len(p) + m, device=self.device)
            logits = self.head(hidden[b, pos]).float()  # (m + 1, vocab); row j predicts answer[j]
            exp = torch.tensor(list(a), dtype=torch.long, device=self.device)
            logp = torch.log_softmax(logits[:m], dim=-1)
            lp = logp.gather(1, exp[:, None])[:, 0]
            top = logits[:m].argmax(dim=-1)
            el = logits[:m].gather(1, exp[:, None])[:, 0]
            others = logits[:m].clone()
            others.scatter_(1, exp[:, None], float("-inf"))
            margin = el - others.max(dim=-1).values
            p0 = torch.softmax(logits[0], dim=-1)
            ent0 = float(-(p0 * torch.log(p0.clamp_min(1e-12))).sum())
            out.append(
                {
                    "ok": bool((top == exp).all()),
                    "n_ok": int((top == exp).sum()),
                    "n": m,
                    "lp": float(lp.sum()),
                    "lp_mean": float(lp.mean()),
                    "margin_min": float(margin.min()),
                    "pmax0": float(p0.max()),
                    "ent0": ent0,
                    "top0": int(top[0]),
                    "next": int(logits[m].argmax()),
                }
            )
        return out

    @torch.no_grad()
    def greedy(self, cache: Cache | None, start_pos: int, prompt_ids, max_new: int = 16, stop_ids=()):
        """Plain greedy decoding after a relayed cache (used by the demo)."""
        ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=self.device)
        hidden, new = self.forward(ids, cache, start_pos)
        full = [(torch.cat([pk, nk], 2), torch.cat([pv, nv], 2)) for (pk, pv), (nk, nv) in zip(cache, new)] if cache else new
        pos = start_pos + ids.shape[1]
        out = []
        nxt = int(self.head(hidden[0, -1:]).argmax(-1))
        while len(out) < max_new and nxt not in stop_ids:
            out.append(nxt)
            hidden, new = self.forward(torch.tensor([[nxt]], device=self.device), full, pos)
            full = [(torch.cat([pk, nk], 2), torch.cat([pv, nv], 2)) for (pk, pv), (nk, nv) in zip(full, new)]
            pos += 1
            nxt = int(self.head(hidden[0, -1:]).argmax(-1))
        return out


def cache_bytes(cache: Cache, bits: int = 16) -> int:
    """Bytes needed to send this cache at `bits` per number (payload only, no header)."""
    n = sum(k.numel() + v.numel() for k, v in cache)
    return n * bits // 8


def load(name: str, device: str | None = None, dtype: str = "float16", quant: str | None = None):
    """Load a model and wrap it in an Engine.

    quant="4bit" loads the weights in 4 bits (bitsandbytes NF4, needs a CUDA GPU).  This is how a
    7- or 14-billion-parameter model fits on a 16 GB card.  Sender and receiver then share the
    same 4-bit weights; the cache itself stays in `dtype`.
    """
    import os
    from transformers import AutoModelForCausalLM, AutoTokenizer

    root = os.environ.get("HANDOFF_CANARY_MODELS")  # optional folder of already-downloaded models
    src = os.path.join(root, name) if root and os.path.isdir(os.path.join(root, name)) else name
    tok = AutoTokenizer.from_pretrained(src)
    kw = {}
    if quant == "4bit":
        from transformers import BitsAndBytesConfig

        kw = {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                         bnb_4bit_compute_dtype=getattr(torch, dtype)),
              "device_map": {"": 0}}
    elif quant:
        raise ValueError(f"unknown quant {quant!r}; use '4bit' or leave it empty")
    try:
        model = AutoModelForCausalLM.from_pretrained(src, dtype=getattr(torch, dtype), **kw)
    except TypeError:  # older transformers call the argument torch_dtype
        model = AutoModelForCausalLM.from_pretrained(src, torch_dtype=getattr(torch, dtype), **kw)
    if not kw:
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
    return Engine(model, tok)

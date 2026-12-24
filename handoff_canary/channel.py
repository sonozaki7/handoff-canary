"""Things that can happen to a cache between the sender and the receiver.

Every function takes a cache (list of (K, V), each (1, heads, tokens, dim)) and returns a new
cache plus the information the receiver needs to use it.
"""
from __future__ import annotations

import torch


def _map(cache, fn):
    return [(fn(k), fn(v)) for k, v in cache]


def quantize(cache, bits: int, scale: str = "token"):
    """Uniform symmetric rounding to `bits` bits per number.

    scale="token": one scale per token vector (per layer, tensor, head and token), the usual
                   careful choice; the scales themselves cost 16 bits per 128 numbers.
    scale="head":  one scale per layer, tensor and head.  Simpler, and fragile: a handful of
                   very large entries (the first tokens) set the scale for everything else.
    """
    levels = float(2 ** (bits - 1) - 1)
    dims = (3,) if scale == "token" else (2, 3)

    def q(t):
        x = t.float()
        sc = x.abs().amax(dim=dims, keepdim=True).clamp_min(1e-8) / levels
        return ((x / sc).round().clamp(-levels, levels) * sc).to(t.dtype)

    return _map(cache, q)


def quantize_kivi(cache, bits: int):
    """Asymmetric rounding in the style of KIVI (Liu et al., 2024): keys get one range per
    channel (across tokens), values get one range per token (across channels)."""
    levels = float(2 ** bits - 1)

    def q(t, dim):
        x = t.float()
        lo = x.amin(dim=dim, keepdim=True)
        hi = x.amax(dim=dim, keepdim=True)
        sc = ((hi - lo) / levels).clamp_min(1e-8)
        return (((x - lo) / sc).round().clamp(0, levels) * sc + lo).to(t.dtype)

    return [(q(k, 2), q(v, 3)) for k, v in cache]


def noise(cache, sigma: float, seed: int):
    """Additive Gaussian noise, sigma given as a multiple of each tensor's standard deviation."""
    g = torch.Generator().manual_seed(seed)

    def n(t):
        x = t.float()
        eps = torch.randn(x.shape, generator=g).to(x.device)
        return (x + sigma * x.std() * eps).to(t.dtype)

    return _map(cache, n)


def keep_layers(n_layers: int, policy: str, k):
    """Which layers of the cache are sent in a layer-sparse relay.

    drop_top / drop_bottom: the k highest / lowest layers are not sent.
    even: a fraction k of the layers, evenly spaced, is sent.
    """
    if policy == "drop_top":
        keep = set(range(n_layers - int(k)))
    elif policy == "drop_bottom":
        keep = set(range(int(k), n_layers))
    elif policy == "even":
        m = max(1, round(n_layers * k))
        keep = {round(i * (n_layers - 1) / max(1, m - 1)) for i in range(m)} if m > 1 else {n_layers // 2}
    else:
        raise ValueError(policy)
    return [i in keep for i in range(n_layers)]


def truncate_tail(cache, fraction: float):
    P = cache[0][0].shape[2]
    keep = P - int(round(P * fraction))
    return _map(cache, lambda t: t[:, :, :keep])


def truncate_head(cache, amount: float):
    """Lose the start of the message: a fraction (amount < 1) or a number of tokens (amount >= 1)."""
    P = cache[0][0].shape[2]
    drop = int(round(P * amount)) if amount < 1 else int(amount)
    return _map(cache, lambda t: t[:, :, drop:])


def drop_tokens(cache, fraction: float, seed: int):
    """Token-sparse relay: a random subset of token positions is not sent."""
    P = cache[0][0].shape[2]
    g = torch.Generator().manual_seed(seed)
    keep = (torch.rand(P, generator=g) >= fraction).nonzero()[:, 0].to(cache[0][0].device)
    return _map(cache, lambda t: t.index_select(2, keep))


def cosine(a, b) -> float:
    """Mean cosine similarity between two caches of the same shape (numeric fidelity)."""
    sims = []
    for (ka, va), (kb, vb) in zip(a, b):
        for x, y in ((ka, kb), (va, vb)):
            if x.shape != y.shape:
                return float("nan")
            sims.append(torch.nn.functional.cosine_similarity(x.float().flatten(), y.float().flatten(), dim=0))
    return float(torch.stack(sims).mean())


@torch.no_grad()
def quantize_weights_(model, bits: int, group: int = 64):
    """Turn a model into a simulated low-precision twin (in place).

    Round-to-nearest affine quantization of every Linear weight inside the transformer blocks,
    with one scale and offset per group of `group` input weights (the scheme used by common
    on-device formats).  Embeddings and the output head are left untouched.
    """
    levels = float(2 ** bits - 1)
    for layer in model.model.layers:
        for mod in layer.modules():
            if isinstance(mod, torch.nn.Linear):
                w = mod.weight.data.float()
                o, i = w.shape
                g = group if i % group == 0 else i
                x = w.view(o, i // g, g)
                lo = x.amin(dim=-1, keepdim=True)
                hi = x.amax(dim=-1, keepdim=True)
                scale = ((hi - lo) / levels).clamp_min(1e-12)
                xq = ((x - lo) / scale).round().clamp(0, levels) * scale + lo
                mod.weight.data = xq.view(o, i).to(mod.weight.dtype)
    return model

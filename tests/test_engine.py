"""The explicit engine must reproduce the framework's own forward pass.

These tests build tiny models with random weights, so they run offline in a few seconds.
"""
import pytest
import torch

from handoff_canary.engine import Engine, cache_bytes
from handoff_canary import channel as C


class Tok:
    pad_token_id = 0


def tiny(kind):
    torch.manual_seed(0)
    if kind == "qwen2":
        from transformers import Qwen2Config, Qwen2ForCausalLM
        cfg = Qwen2Config(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
        return Qwen2ForCausalLM(cfg)
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=128, rope_theta=130000)
    return LlamaForCausalLM(cfg)


@pytest.fixture(params=["qwen2", "llama"])
def eng(request):
    return Engine(tiny(request.param).float(), Tok())


def test_matches_framework(eng):
    ids = torch.randint(1, 97, (2, 23))
    ref = eng.model(ids).logits
    mine = eng.head(eng.forward(ids)[0])
    assert torch.allclose(ref, mine, atol=1e-4)


def test_relay_equals_single_pass(eng):
    ids = torch.randint(1, 97, (1, 30))
    full = eng.head(eng.forward(ids)[0])
    cache = eng.prefill(ids[0, :18].tolist())
    assert cache[0][0].shape == (1, eng.n_kv, 18, eng.head_dim)
    tail = eng.head(eng.forward(ids[:, 18:], cache, 18)[0])
    assert torch.allclose(full[:, 18:], tail, atol=1e-4)


def test_hidden_layers_equal_no_cache(eng):
    ids = torch.randint(1, 97, (1, 12))
    cache = eng.prefill(torch.randint(1, 97, (9,)).tolist())
    a = eng.forward(ids, cache, 9, visible=[False] * eng.n_layers)[0]
    b = eng.forward(ids, None, 9)[0]
    assert torch.allclose(a, b, atol=1e-6)
    c = eng.forward(ids, cache, 9)[0]
    assert not torch.allclose(a, c, atol=1e-3)      # and a visible cache does change the result


def test_score_agrees_with_greedy(eng):
    cache = eng.prefill(torch.randint(1, 97, (10,)).tolist())
    prompt = torch.randint(1, 97, (5,)).tolist()
    said = eng.greedy(cache, 10, prompt, max_new=4)
    assert eng.score(cache, 10, [(prompt, said)])[0]["ok"]
    wrong = [(said[0] + 1) % 97 or 1] + said[1:]
    assert not eng.score(cache, 10, [(prompt, wrong)])[0]["ok"]
    # batching with items of different length gives the same verdicts
    both = eng.score(cache, 10, [(prompt, said), (prompt[:3], said[:2]), (prompt, wrong)])
    assert both[0]["ok"] and not both[2]["ok"]
    assert both[0]["okc"] and not both[2]["okc"]        # without fold_case, okc is the strict verdict too


def test_channel_shapes(eng):
    cache = eng.prefill(torch.randint(1, 97, (20,)).tolist())
    assert C.cosine(cache, cache) == pytest.approx(1.0, abs=1e-5)
    for other in (C.quantize(cache, 8), C.quantize(cache, 4, "head"), C.quantize_kivi(cache, 4), C.noise(cache, 0.01, 1)):
        assert other[0][0].shape == cache[0][0].shape
        assert 0.5 < C.cosine(cache, other) <= 1.0
    assert C.cosine(cache, C.quantize(cache, 8)) > C.cosine(cache, C.quantize(cache, 3))
    assert C.truncate_tail(cache, 0.25)[0][0].shape[2] == 15
    assert C.truncate_head(cache, 1)[0][0].shape[2] == 19
    assert C.truncate_head(cache, 0.5)[0][0].shape[2] == 10
    assert 0 < C.drop_tokens(cache, 0.5, 3)[0][0].shape[2] < 20
    assert C.keep_layers(6, "drop_top", 2) == [True] * 4 + [False] * 2
    assert C.keep_layers(6, "drop_bottom", 1) == [False] + [True] * 5
    assert cache_bytes(cache, 16) == 2 * sum(k.numel() + v.numel() for k, v in cache)

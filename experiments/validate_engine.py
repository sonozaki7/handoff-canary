"""Check that the explicit engine reproduces the framework's own forward pass, and that
continuing from a relayed cache equals reading the whole text in one go."""
import os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from handoff_canary.engine import load
from handoff_canary import messages as M

name = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-0.5B-Instruct"
dtype = sys.argv[2] if len(sys.argv) > 2 else "float16"
quant = sys.argv[3] if len(sys.argv) > 3 else None   # "4bit" on a CUDA GPU
E = load(name, dtype=dtype, quant=quant)
msg = M.make(0)
pre, suf = M.render(E.tok, msg.notes, msg.payload[0][1])
p, s = M.encode(E.tok, pre), M.encode(E.tok, suf)
ids = torch.tensor([p + s], device=E.device)

ref = E.model(ids).logits[0].float()
hid, _ = E.forward(ids)
mine = E.head(hid)[0].float()
d1 = (ref - mine).abs().max().item()
agree = (ref.argmax(-1) == mine.argmax(-1)).float().mean().item()
print(f"{name} [{dtype}{', ' + quant + ' weights' if quant else ''}] tokens={ids.shape[1]} layers={E.n_layers} kv_heads={E.n_kv} head_dim={E.head_dim}")
print(f"engine vs framework: max |logit diff| = {d1:.4f}, top-1 agreement = {agree:.4f}")

cache = E.prefill(p)
hid2, _ = E.forward(torch.tensor([s], device=E.device), cache, len(p))
d2 = (E.head(hid2)[0].float() - mine[len(p):]).abs().max().item()
print(f"relay vs single pass: max |logit diff| on the suffix = {d2:.4f}")

hid3, _ = E.forward(torch.tensor([s], device=E.device), cache, len(p), visible=[False] * E.n_layers)
hid4, _ = E.forward(torch.tensor([s], device=E.device), None, len(p))
d3 = (hid3 - hid4).abs().max().item()
print(f"all layers hidden vs no cache: max |diff| = {d3:.6f}")

a = M.encode(E.tok, msg.payload[0][2])
r = E.score(cache, len(p), [(s, a)])[0]
g = E.tok.decode(E.greedy(cache, len(p), s, max_new=8, stop_ids=(E.tok.eos_token_id, E.tok.convert_tokens_to_ids("<|im_end|>"))))
print("expected", msg.payload[0][2], "| greedy:", repr(g), "| teacher-forced ok:", r["ok"], "| pmax0 %.3f" % r["pmax0"])
ok = agree > 0.98 and d2 < 0.5 and d3 < 1e-3 and (r["ok"] == (g.strip() == msg.payload[0][2]))
# how does this model write a one-word answer?  (larger models tend to say "Amber" where the notes say "amber")
stop = (E.tok.eos_token_id, E.tok.convert_tokens_to_ids("<|im_end|>"))
for kind, q, ans in msg.payload:
    if kind != "status":
        continue
    sq = M.encode(E.tok, M.render(E.tok, msg.notes, q)[1])
    rs = E.score(cache, len(p), [(sq, M.encode(E.tok, ans))], fold_case=True)[0]
    said = E.tok.decode(E.greedy(cache, len(p), sq, max_new=8, stop_ids=stop))
    print("status question: expected", repr(ans), "| greedy:", repr(said), "| exact match:", rs["ok"], "| ignoring capitals:", rs["okc"])
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)

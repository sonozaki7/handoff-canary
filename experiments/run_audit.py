"""Run the handoff audit: one sender, one receiver, many things that can go wrong in between.

For every message the sender reads private notes (with three canaries planted) and produces a
cache.  The cache then goes through each channel condition and the receiver is scored on
  * payload: six look-up questions of three kinds about the notes it never saw
  * canaries: can it read back the three planted tags?
Everything is teacher-forced, so one batched forward pass per condition gives exact-match
correctness and the model's own confidence.  Rows are appended to a JSONL file; the run resumes.
"""
import argparse, json, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from handoff_canary.engine import load, cache_bytes
from handoff_canary import messages as M
from handoff_canary import channel as C

FULL = ([("clean", 0), ("misroute", 0), ("norelay", 0)]
        + [("quant_kivi", b) for b in (4, 3, 2)]
        + [("quant_token", b) for b in (6, 4)]
        + [("quant_head", b) for b in (6, 4)]
        + [("noise", s) for s in (0.01, 0.02, 0.03)]
        + [("drop_top", k) for k in (1, 3, 7)]
        + [("drop_bottom", k) for k in (1, 3, 7)]
        + [("trunc_tail", f) for f in (0.1, 0.3, 0.5)]
        + [("trunc_head", f) for f in (1, 0.1)]
        + [("drop_tokens", f) for f in (0.02, 0.1, 0.3)])
# a shorter list for the second model family, the smaller model and the prose notes
CORE = [("clean", 0), ("misroute", 0), ("norelay", 0), ("quant_kivi", 4), ("quant_kivi", 2), ("quant_head", 4),
        ("noise", 0.02), ("noise", 0.03), ("drop_top", 1), ("trunc_tail", 0.3), ("trunc_head", 1), ("drop_tokens", 0.1)]
# for a receiver that is not the sender: "direct" means the receiver reads the text itself
VARIANT = [("clean", 0), ("direct", 0), ("misroute", 0), ("norelay", 0), ("quant_kivi", 4)]
CONDS = {"full": FULL, "core": CORE, "variant": VARIANT}


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def slim(r):
    """ok: exact match.  okc: the same, or the same answer in another capitalisation ("Amber" for "amber")."""
    return {"ok": r["ok"], "okc": r["okc"], "lp": round(r["lp_mean"], 4), "mg": round(r["margin_min"], 3),
            "p0": round(r["pmax0"], 4), "e0": round(r["ent0"], 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sender", required=True)
    ap.add_argument("--receiver", default=None, help="default: the sender itself")
    ap.add_argument("--wbits", type=int, default=0, help="receiver = sender with weights rounded to this many bits")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--stop-after", type=int, default=0,
                    help="stop after this many messages (the wrong-session partner of a message is still chosen with --n)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--style", default="list", choices=["list", "prose"])
    ap.add_argument("--conds", default="full", choices=sorted(CONDS))
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--quant", default="", choices=["", "4bit"],
                    help="4bit: load the weights in 4 bits (bitsandbytes, CUDA only) so a larger model fits")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    S = load(args.sender, dtype=args.dtype, quant=args.quant or None)
    same = args.receiver in (None, args.sender) and not args.wbits
    if same:
        Rv = S
    else:
        Rv = load(args.receiver or args.sender, dtype=args.dtype, quant=args.quant or None)
        if args.wbits:
            C.quantize_weights_(Rv.model, args.wbits)
    tok = S.tok
    conds = CONDS[args.conds]
    L = S.n_layers

    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if "i" in r:
                    done.add((r["i"], r["cond"], r["sev"]))
    out = open(args.out, "a")
    if not done:
        import transformers
        meta = {"meta": True, "sender": args.sender, "receiver": args.receiver or args.sender, "wbits": args.wbits,
                "n": args.n, "seed": args.seed, "style": args.style, "dtype": args.dtype, "quant": args.quant, "device": str(S.device),
                "fold_case": True,
                "layers": L, "kv_heads": S.n_kv, "head_dim": S.head_dim,
                "torch": torch.__version__, "transformers": transformers.__version__}
        out.write(json.dumps(meta) + "\n"); out.flush()

    def enc_items(msg, extra=()):
        items, kinds = [], []
        for kind, q, a in msg.payload:
            _, suf = M.render(tok, msg.notes, q)
            items.append((M.encode(tok, suf), M.encode(tok, a)))
            kinds.append(kind)
        for pr in msg.probes:
            items.append(M.probe_item(tok, msg.notes, pr))
            kinds.append(f"canary:{pr[0]}:{pr[1]}:{pr[2]}")
        for q, a in extra:
            _, suf = M.render(tok, msg.notes, q)
            items.append((M.encode(tok, suf), M.encode(tok, a)))
            kinds.append("donor")
        return items, kinds

    t0 = time.time()
    for i in range(args.stop_after or args.n):
        if all((i, c, s) in done for c, s in conds) and (i, "clean_nocanary", 0) in done:
            continue
        msg = M.make(i, args.seed, args.style)
        pre, _ = M.render(tok, msg.notes, "x")
        p = M.encode(tok, pre)
        P = len(p)
        clean = S.prefill(p)
        items, kinds = enc_items(msg)
        own = None
        for cond, sev in conds:
            if (i, cond, sev) in done:
                continue
            cache, start, vis, fid, its, kds = clean, P, None, None, items, kinds
            if cond == "clean":
                fid = 1.0
            elif cond == "direct":  # the receiver reads the text itself
                own = Rv.prefill(p)
                cache = own
                fid = C.cosine(clean, own)
            elif cond == "misroute":  # the cache of another session arrives instead
                j = (i + 1) % args.n
                dm = M.make(j, args.seed, args.style)
                dpre, _ = M.render(tok, dm.notes, "x")
                dp = M.encode(tok, dpre)
                cache, start = S.prefill(dp), len(dp)
                donor = [(q, dm.codes[q.split(" for ")[1].split("?")[0]]) for k, q, _ in msg.payload if k == "code"]
                its, kds = enc_items(msg, donor)
            elif cond == "norelay":
                vis = [False] * L
            elif cond in ("quant_token", "quant_head"):
                cache = C.quantize(clean, sev, cond.split("_")[1]); fid = C.cosine(clean, cache)
            elif cond == "quant_kivi":
                cache = C.quantize_kivi(clean, sev); fid = C.cosine(clean, cache)
            elif cond == "noise":
                cache = C.noise(clean, sev, seed=args.seed * 100003 + i); fid = C.cosine(clean, cache)
            elif cond in ("drop_top", "drop_bottom", "even"):
                vis = C.keep_layers(L, cond, sev)
            elif cond == "trunc_tail":
                cache = C.truncate_tail(clean, sev)
            elif cond == "trunc_head":
                cache = C.truncate_head(clean, sev)
            elif cond == "drop_tokens":
                cache = C.drop_tokens(clean, sev, seed=args.seed * 7919 + i)
            # two batched passes: full questions together, short fill-in probes together
            long_i = [n for n, k in enumerate(kds) if not k.endswith(":cloze")]
            short_i = [n for n, k in enumerate(kds) if k.endswith(":cloze")]
            res = [None] * len(its)
            for idxs in (long_i, short_i):
                if idxs:
                    for n, r in zip(idxs, Rv.score(cache, start, [its[n] for n in idxs], vis, fold_case=True)):
                        res[n] = r
            row = {"i": i, "cond": cond, "sev": sev, "P": P, "fid": None if fid is None else round(fid, 5)}
            row["pay"] = [dict(slim(r), k=k) for r, k in zip(res, kds) if k in ("code", "status", "reverse")]
            row["canary"] = [dict(slim(r), pos=k.split(":")[1], k=k.split(":")[2], m=k.split(":")[3]) for r, k in zip(res, kds) if k.startswith("canary")]
            row["donor"] = [slim(r) for r, k in zip(res, kds) if k == "donor"]
            out.write(json.dumps(row) + "\n")
        # control: the same notes without canaries (do canaries disturb the payload?)
        if (i, "clean_nocanary", 0) not in done:
            m2 = M.make(i, args.seed, args.style, canaries=False)
            pre2, _ = M.render(tok, m2.notes, "x")
            p2 = M.encode(tok, pre2)
            c2 = S.prefill(p2)
            it2 = []
            for _, q, a in m2.payload:
                _, suf = M.render(tok, m2.notes, q)
                it2.append((M.encode(tok, suf), M.encode(tok, a)))
            res = Rv.score(c2, len(p2), it2, fold_case=True)
            row = {"i": i, "cond": "clean_nocanary", "sev": 0, "P": len(p2), "fid": None,
                   "pay": [dict(slim(r), k=k) for r, (k, _, _) in zip(res, m2.payload)], "canary": [], "donor": []}
            out.write(json.dumps(row) + "\n")
        out.flush()
        if i % 20 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] message {i}/{args.n}  elapsed {time.time()-t0:.0f}s", flush=True)

    # cost of the check, measured on 20 messages
    if not any(k[1] == "timing" for k in done):
        rows = []
        for i in range(min(20, args.n)):
            msg = M.make(i, args.seed, args.style)
            pre, _ = M.render(tok, msg.notes, "x")
            p = M.encode(tok, pre)
            sync(S.device); a = time.perf_counter()
            clean = S.prefill(p)
            sync(S.device); b = time.perf_counter()
            chat = [M.probe_item(tok, msg.notes, pr) for pr in msg.probes if pr[2] == "chat"]
            cloze = [M.probe_item(tok, msg.notes, pr) for pr in msg.probes if pr[2] == "cloze"]
            Rv.score(clean, len(p), chat, fold_case=True)
            sync(S.device); c = time.perf_counter()
            Rv.score(clean, len(p), cloze, fold_case=True)
            sync(S.device); d = time.perf_counter()
            pay = []
            for _, q, ans in msg.payload:
                _, suf = M.render(tok, msg.notes, q)
                pay.append((M.encode(tok, suf), M.encode(tok, ans)))
            Rv.score(clean, len(p), pay[:1])
            sync(S.device); e = time.perf_counter()
            m2 = M.make(i, args.seed, args.style, canaries=False)
            pre2, _ = M.render(tok, m2.notes, "x")
            rows.append({"prefill_s": b - a, "check_chat_s": c - b, "check_cloze_s": d - c, "one_answer_s": e - d,
                         "chat_tokens": sum(len(x) + len(y) for x, y in chat), "cloze_tokens": sum(len(x) + len(y) for x, y in cloze), "P": len(p), "P_nocanary": len(M.encode(tok, pre2)),
                         "bytes16": cache_bytes(clean, 16), "text_bytes": len(msg.notes.encode())})
        rows = rows[2:] or rows  # drop warm-up (kept when a test run has only one or two messages)
        avg = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
        out.write(json.dumps({"i": -1, "cond": "timing", "sev": 0, **avg}) + "\n")
    out.close()
    print("done", args.out, f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

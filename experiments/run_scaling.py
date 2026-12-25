"""Longer notes: does the check still work, and what does it cost next to re-reading the text?

The check has a fixed size (nine short questions); re-reading grows with the notes.  For notes of
12, 48, 96 and 192 records this script measures, on the same machine in the same process:
  * the time for the receiver to read the text itself (what the check must beat)
  * the time of the canary check, question probes and fill-in probes
  * the accuracy on real questions and the canary result, for a clean handoff and four failures
"""
import argparse, json, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from handoff_canary.engine import load, cache_bytes
from handoff_canary import messages as M
from handoff_canary import channel as C


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--quant", default="", choices=["", "4bit"],
                    help="4bit: load the weights in 4 bits (bitsandbytes, CUDA only) so a larger model fits")
    ap.add_argument("--sizes", default="12,48,96,192", help="records per note, at most 256")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", required=True)
    ap.add_argument("--append", action="store_true", help="add these sizes to an existing result file")
    args = ap.parse_args()
    E = load(args.model, quant=args.quant or None)
    tok = E.tok
    fresh = not (args.append and os.path.exists(args.out) and os.path.getsize(args.out))
    out = open(args.out, "w" if fresh else "a")
    import transformers
    if fresh:
        out.write(json.dumps({"meta": True, "model": args.model, "quant": args.quant, "n": args.n, "seed": args.seed, "fold_case": True,
                              "device": str(E.device), "layers": E.n_layers, "kv_heads": E.n_kv, "head_dim": E.head_dim,
                              "torch": torch.__version__, "transformers": transformers.__version__}) + "\n")
    oom = getattr(torch, "OutOfMemoryError", RuntimeError)

    def items(msg):
        pay = [(M.encode(tok, M.render(tok, msg.notes, q)[1]), M.encode(tok, a)) for _, q, a in msg.payload]
        chat = [M.probe_item(tok, msg.notes, p) for p in msg.probes if p[2] == "chat"]
        cloze = [M.probe_item(tok, msg.notes, p) for p in msg.probes if p[2] == "cloze"]
        return pay, chat, cloze

    def one(size, i):
        """one message: times on the clean handoff, then the clean handoff and four failures (one cache alive at a time)"""
        msg = M.make_long(max(i, 0), size, args.seed)
        p = M.encode(tok, M.render(tok, msg.notes, "x")[0])
        pay, chat, cloze = items(msg)
        sync(E.device); t0 = time.perf_counter()
        clean = E.prefill(p)
        sync(E.device); t1 = time.perf_counter()
        E.score(clean, len(p), chat, fold_case=True)
        sync(E.device); t2 = time.perf_counter()
        E.score(clean, len(p), cloze, fold_case=True)
        sync(E.device); t3 = time.perf_counter()
        E.score(clean, len(p), pay[:1])
        sync(E.device); t4 = time.perf_counter()
        if i < 0:                                        # warm-up, not written
            return len(p)

        def other():
            o = M.make_long((i + 1) % args.n, size, args.seed)
            op = M.encode(tok, M.render(tok, o.notes, "x")[0])
            return E.prefill(op), len(op)

        conds = {"clean": lambda: (clean, len(p)), "misroute": other,
                 "quant_head4": lambda: (C.quantize(clean, 4, "head"), len(p)),
                 "trunc_head1": lambda: (C.truncate_head(clean, 1), len(p)),
                 "trunc_tail10": lambda: (C.truncate_tail(clean, 0.1), len(p))}
        for cond, build in conds.items():
            cache, start = build()
            r = E.score(cache, start, pay, fold_case=True) + E.score(cache, start, chat, fold_case=True)
            rc = E.score(cache, start, cloze, fold_case=True)
            del cache
            # pay/chat/cloze: exact match.  payc/chatc/clozec: also right in another capitalisation ("Amber" for "amber")
            row = {"size": size, "i": i, "cond": cond, "P": len(p), "pay": [int(x["ok"]) for x in r[:6]],
                   "chat": sum(x["ok"] for x in r[6:]), "cloze": sum(x["ok"] for x in rc),
                   "payc": [int(x["okc"]) for x in r[:6]], "chatc": sum(x["okc"] for x in r[6:]), "clozec": sum(x["okc"] for x in rc)}
            if cond == "clean":
                row.update({"t_read": t1 - t0, "t_chat": t2 - t1, "t_cloze": t3 - t2, "t_answer": t4 - t3,
                            "chat_tokens": sum(len(a) + len(b) for a, b in chat), "cloze_tokens": sum(len(a) + len(b) for a, b in cloze),
                            "bytes16": cache_bytes(clean, 16), "text_bytes": len(msg.notes.encode())})
            out.write(json.dumps(row) + "\n")
        out.flush()
        return len(p)

    for size in [int(x) for x in args.sizes.split(",")]:
        try:
            for i in range(-1, args.n):                  # i = -1 is a warm-up that is not written
                P = one(size, i)
                if E.device.type == "cuda":
                    torch.cuda.empty_cache()
        except oom:                                      # notes too long for this card: say so and stop growing
            print(f"[{time.strftime('%H:%M:%S')}] size {size}: out of GPU memory, this size and larger ones are skipped", flush=True)
            if E.device.type == "cuda":
                torch.cuda.empty_cache()
            break
        print(f"[{time.strftime('%H:%M:%S')}] size {size} done, {P} tokens", flush=True)
    out.close()


if __name__ == "__main__":
    main()

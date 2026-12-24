"""Two agents, one handoff, four things that can go wrong.

    python demo.py                                   # Qwen2.5-1.5B-Instruct on both sides (about 3 GB)
    python demo.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct
    python demo.py --receiver Qwen/Qwen2.5-Coder-1.5B-Instruct

The sender reads private notes and hands its working memory (the KV cache) to the receiver.
The receiver never sees the notes.  Before trusting the cache it runs the canary check; if the
check fails it asks for the text instead.
"""
import argparse

from handoff_canary import load, check, record_canary, cache_bytes
from handoff_canary import messages as M
from handoff_canary import channel as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--receiver", default=None, help="a different receiver model with the same architecture")
    ap.add_argument("--message", type=int, default=7)
    args = ap.parse_args()

    sender = load(args.model)
    receiver = sender if args.receiver in (None, args.model) else load(args.receiver)
    tok = sender.tok
    stop = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}

    msg = M.make(args.message)                       # this session's private notes, canaries planted
    other = M.make(args.message + 1)                 # another session's notes
    canaries = [record_canary(n, c, s) for n, c, s, _ in msg.canaries]
    ask = lambda q: M.encode(tok, M.render(tok, msg.notes, q)[1])   # the receiver's side of the prompt

    def prefix(m):
        return M.encode(tok, M.render(tok, m.notes, "x")[0])

    p = prefix(msg)
    cache = sender.prefill(p)                        # the sender reads the notes once
    kind, question, truth = msg.payload[0]

    def answer(cch, start):
        ids = receiver.greedy(cch, start, ask(question), max_new=8, stop_ids=stop)
        conf = receiver.score(cch, start, [(ask(question), M.encode(tok, truth))])[0]["pmax0"]
        return tok.decode(ids).strip(), conf

    def from_text():
        own = receiver.prefill(p)                    # fallback: the receiver reads the text itself
        return answer(own, len(p))[0]

    print(f"\nsender   : {args.model}\nreceiver : {args.receiver or args.model}")
    print(f"the sender read {len(msg.codes)} private records plus {len(canaries)} canaries: "
          f"{len(p)} tokens, cache {cache_bytes(cache) / 1e6:.1f} MB at 16 bits")
    print(f"real question : {question}\ntrue answer   : {truth}\n")

    op = prefix(other)
    cases = [
        ("1. clean handoff", cache, len(p), None),
        ("2. the cache of another session arrives by mistake", sender.prefill(op), len(op), None),
        ("3. the cache was squeezed to 4 bits with one scale per head", C.quantize(cache, 4, "head"), len(p),
         C.cosine(cache, C.quantize(cache, 4, "head"))),
        ("4. the first token of the cache was lost on the way", C.truncate_head(cache, 1), len(p), None),
    ]
    for title, cch, start, cos in cases:
        print(title)
        if cos is not None:
            print(f"   numeric similarity to the original cache: {cos:.3f} (looks fine)")
        blind, conf = answer(cch, start)
        mark = "right" if blind == truth else "WRONG"
        print(f"   without a check the receiver answers: {blind!r} with confidence {conf:.2f} -> {mark}")
        res = check(receiver, cch, start, canaries, ask)
        print(f"   canary check: {res}")
        if res.passed:
            print(f"   -> trust the cache. answer: {blind!r}\n")
        else:
            print(f"   -> do not trust the cache, read the text instead. answer: {from_text()!r}\n")


if __name__ == "__main__":
    main()

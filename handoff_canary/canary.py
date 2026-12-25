"""The handoff canary: a known-answer check the receiver runs before it trusts a relayed cache.

Sender side    plant a few records whose content the receiver already knows (the canaries) among
               the private content the sender is about to read.  A canary looks exactly like a
               real record.
Receiver side  before using the cache, ask about the canaries in the same way real questions will
               be asked.  Right answers mean the cache is usable by THIS receiver, as it arrived.
               Wrong answers mean: do not trust it, ask for the text instead.

The check needs no reference copy of the cache, no access to the sender, and no trained part.
It is a reliability check for honest but faulty channels; it is not a defence against a sender
who wants to deceive (such a sender can make the canaries read correctly and lie elsewhere).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence


@dataclass(frozen=True)
class Probe:
    kind: str        # the kind of real question this probe stands for, e.g. "code"
    question: str    # asked exactly like a real question
    answer: str      # known to the receiver in advance


@dataclass(frozen=True)
class Canary:
    name: str
    line: str                    # the text the sender plants among its private content
    probes: tuple = ()           # tuple[Probe, ...]


@dataclass
class CheckResult:
    passed: bool
    n_pass: int
    n: int
    min_pass: int
    by_kind: dict = field(default_factory=dict)   # kind -> share of probes of that kind answered correctly
    details: list = field(default_factory=list)   # one dict per probe: canary, kind, ok, logprob

    def __str__(self):
        kinds = ", ".join(f"{k} {v:.0%}" for k, v in self.by_kind.items())
        return f"{'PASS' if self.passed else 'FAIL'}: {self.n_pass}/{self.n} probes right (need {self.min_pass}); {kinds}"


def record_canary(name: str, code: str, status: str) -> Canary:
    """A canary in the record format used in the experiments of this repository."""
    from .messages import questions
    return Canary(name, f"- {name}: access code {code}, status {status}.",
                  tuple(Probe(k, q, a) for k, q, a in questions(name, code, status)))


def plant(lines: Sequence[str], canaries: Sequence[Canary]) -> list:
    """Spread the canaries over the content: one at the start, one at the end, the rest evenly
    in between.  A canary at each end is what makes a cut-off cache visible."""
    lines = list(lines)
    n = len(canaries)
    if n == 0:
        return lines
    if n == 1:
        return [canaries[0].line] + lines
    cuts = [round(i * len(lines) / (n - 1)) for i in range(n)]
    out, prev = [], 0
    for c, cut in zip(canaries, cuts):
        out += lines[prev:cut] + [c.line]
        prev = cut
    return out + lines[prev:]


def default_min_pass(n: int) -> int:
    """All probes but one.  In the experiments (9 probes, small models) this let 95% or more of
    clean handoffs through; calibrate on your own clean handoffs with `calibrate_min_pass`."""
    return max(1, n - 1)


def calibrate_min_pass(clean_pass_counts: Sequence[int], n: int, target: float = 0.95) -> int:
    """The strictest "at least k probes right" rule that still lets `target` of clean handoffs
    through.  Only clean handoffs are needed: no example of a failure is used.  Raises ValueError when
    no rule with k >= 1 reaches the target (the check is then of no use for this receiver)."""
    counts = list(clean_pass_counts)
    if not counts:
        raise ValueError("calibration needs the probe counts of at least one clean handoff")
    for k in range(n, 0, -1):
        if sum(c >= k for c in counts) / len(counts) >= target:
            return k
    # a pass mark of 0 would trust every cache, so there is no usable rule: say so instead of returning one
    raise ValueError(f"fewer than {target:.0%} of the clean handoffs pass even one probe: "
                     "this receiver cannot read the canaries on healthy handoffs, so the check cannot be used as it is")


def check(engine, cache, start_pos: int, canaries: Sequence[Canary], ask: Callable[[str], list],
          min_pass: int | None = None, visible=None, fold_case: bool = True) -> CheckResult:
    """Run the known-answer check on a relayed cache.

    engine     the RECEIVER (handoff_canary.Engine); the check tests this model, not the sender
    cache      the cache as it arrived
    start_pos  the declared length (in tokens) of the prefix the cache stands for
    ask        question -> token ids of the receiver-side prompt, built exactly the way a real
               question will be built (same template, same wording style).  This matters: a
               shorter probe in another style passes on caches that cannot answer real questions.
    min_pass   how many probes must be right; default: all but one
    fold_case  count an answer as right when it differs from the known answer only in capital letters
               ("Amber" for "amber"), which is how larger models tend to write one-word answers
    All probes are scored in one batched forward pass (plus one more, for the answers that missed, when
    fold_case is on).
    """
    probes = [(c, p) for c in canaries for p in c.probes]
    enc = lambda s: engine.tok.encode(s, add_special_tokens=False)
    scores = engine.score(cache, start_pos, [(ask(p.question), enc(p.answer)) for _, p in probes], visible, fold_case=fold_case)
    details = [{"canary": c.name, "kind": p.kind, "ok": s.get("okc", s["ok"]) if fold_case else s["ok"], "logprob": s["lp"]}
               for (c, p), s in zip(probes, scores)]
    kinds = {}
    for d in details:
        kinds.setdefault(d["kind"], []).append(d["ok"])
    n, n_pass = len(details), sum(d["ok"] for d in details)
    k = default_min_pass(n) if min_pass is None else min_pass
    return CheckResult(n_pass >= k, n_pass, n, k, {a: sum(b) / len(b) for a, b in kinds.items()}, details)

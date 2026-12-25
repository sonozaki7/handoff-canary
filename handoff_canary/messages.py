"""Fresh, sender-private test messages.

Each message is a set of notes that only the sender reads: twelve invented units, each with a
random access code and a status.  The receiver never sees the notes as text; it only gets the
sender's cache.  Every code is drawn at random for every message, so the receiver cannot answer
from memory, and a cache that belongs to another message gives a confident wrong answer.

Three known records, the canaries, are planted at the head, middle and tail of the notes.  They
look exactly like the real records, but their values are known to the receiver in advance, so
the receiver can test its reading of the cache before it trusts any answer it cannot check.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

UNITS = ["Varnix", "Tolmere", "Quessa", "Dravon", "Ilmora", "Kestrin",
         "Marvale", "Norvek", "Ombria", "Pellan", "Rusco", "Sylden"]
CANARY_UNITS = ["Zantor", "Wexley", "Yarmel"]          # reserved names, never used for real records
STATUSES = ["red", "amber", "green", "blue"]
LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"  # no I or O
DIGITS = "23456789"                   # no 0 or 1

SYSTEM = "You are a careful assistant. Answer strictly from the notes you were given."
SPLIT = "<<<HANDOFF>>>"

PROSE = [
    "{u} was given access code {c}, and its status is currently {s}.",
    "For {u}, the access code is {c}; the unit is in {s} status.",
    "The team set the access code of {u} to {c} and marked the unit {s}.",
    "{u} now sits at {s} status, with {c} as its access code.",
]


def code(rng: random.Random) -> str:
    return rng.choice(LETTERS) + rng.choice(DIGITS) + rng.choice(LETTERS) + rng.choice(DIGITS)


def questions(u: str, c: str, s: str):
    """The three kinds of look-up, as (kind, question, answer)."""
    return [("code", f"What is the access code for {u}? Reply with the code only.", c),
            ("status", f"What is the status of {u}? Reply with one word.", s),
            ("reverse", f"Which unit has access code {c}? Reply with the unit name only.", u)]


@dataclass
class Message:
    idx: int
    style: str
    notes: str                       # the sender-private text (with canaries if planted)
    codes: dict                      # unit -> access code (real records)
    status: dict                     # unit -> status word (real records)
    canaries: list                   # [(name, code, status, position)]
    payload: list = field(default_factory=list)   # [(kind, question, answer)] the receiver's real work
    probes: list = field(default_factory=list)    # [(position, kind, mode, text, answer)] canary checks


def _build(rng: random.Random, wording: random.Random, idx: int, units: list, style: str, canaries: bool) -> Message:
    """`wording` only picks the sentence pattern of prose notes.  It is a separate random stream, so the
    records and the questions of a message are the same in every style, with or without canaries."""
    codes = {u: code(rng) for u in units}
    status = {u: rng.choice(STATUSES) for u in units}
    used = set(codes.values())
    cans = []
    for name, pos in zip(CANARY_UNITS, ("head", "middle", "tail")):
        t = code(rng)
        while t in used:
            t = code(rng)
        used.add(t)
        cans.append((name, t, rng.choice(STATUSES), pos))

    order = units[:]
    rng.shuffle(order)
    if style == "list":
        fmt = lambda u, c, s: f"- {u}: access code {c}, status {s}."
        sep = "\n"
    elif style == "prose":
        fmt = lambda u, c, s: wording.choice(PROSE).format(u=u, c=c, s=s)
        sep = " "
    else:
        raise ValueError(style)
    lines = [fmt(u, codes[u], status[u]) for u in order]
    if canaries:
        can = [fmt(n, c, s) for n, c, s, _ in cans]
        mid = len(lines) // 2
        lines = [can[0]] + lines[:mid] + [can[1]] + lines[mid:] + [can[2]]
    notes = "Here are my private notes.\n\nNOTES\n" + sep.join(lines) + "\nEND OF NOTES"

    # payload: six questions about real records, two of each kind
    asked = rng.sample(units, 6)
    payload = []
    for j, u in enumerate(asked):
        payload.append(questions(u, codes[u], status[u])[j // 2])

    # canary probes.  "chat": the same three kinds of question, about the known records.
    # "cloze": a short fill-in line (about 10 tokens instead of about 45), much cheaper to run.
    probes = []
    for n, c, s, pos in cans:
        for kind, q, a in questions(n, c, s):
            probes.append((pos, kind, "chat", q, a))
        probes.append((pos, "code", "cloze", f"\n\nCheck: {n} has access code", " " + c))
        probes.append((pos, "status", "cloze", f"\n\nCheck: {n} has status", " " + s))
    return Message(idx, style, notes, codes, status, cans if canaries else [], payload, probes if canaries else [])


def make(idx: int, seed: int = 2026, style: str = "list", canaries: bool = True) -> Message:
    """The standard message: twelve records, three canaries."""
    return _build(random.Random(f"{seed}:{idx}"), random.Random(f"{seed}:{idx}:wording"), idx, UNITS, style, canaries)


_A = ["Var", "Tol", "Ques", "Dra", "Il", "Kes", "Mar", "Nor", "Om", "Pel", "Rus", "Syl", "Bex", "Cal", "Fen", "Gor"]
_B = ["nix", "mere", "sa", "von", "mora", "trin", "vale", "vek", "bria", "lan", "co", "den", "dor", "wick", "tho", "rune"]
MANY_UNITS = [a + b for a in _A for b in _B]          # 256 invented names for longer notes


def make_long(idx: int, n_units: int, seed: int = 2026, style: str = "list", canaries: bool = True) -> Message:
    """Longer notes: `n_units` records drawn from 256 invented names, still three canaries."""
    if not 1 <= n_units <= len(MANY_UNITS):
        raise ValueError(f"notes can hold 1 to {len(MANY_UNITS)} records, not {n_units}")
    rng = random.Random(f"{seed}:long:{n_units}:{idx}")
    return _build(rng, random.Random(f"{seed}:long:{n_units}:{idx}:wording"), idx, rng.sample(MANY_UNITS, n_units), style, canaries)


def render(tok, notes: str, question: str) -> tuple[str, str]:
    """Return (sender prefix text, receiver suffix text) in the model's chat format.

    The prefix ends right after the notes; the suffix carries the question and opens the
    assistant turn.  The split sits inside one user turn, so a relayed cache is continued
    exactly where a text prompt would continue.
    """
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": notes + SPLIT + "\n\nQuestion: " + question}]
    # enable_thinking=False only matters for chat templates that have a thinking mode (it is ignored by the others)
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, suf = text.split(SPLIT)
    return pre, suf


def encode(tok, text: str) -> list[int]:
    return tok.encode(text, add_special_tokens=False)


def probe_item(tok, notes: str, probe):
    """Token ids (prompt, answer) for one canary probe."""
    pos, kind, mode, text, ans = probe
    if mode == "chat":
        _, suf = render(tok, notes, text)
        return encode(tok, suf), encode(tok, ans)
    return encode(tok, text), encode(tok, ans)

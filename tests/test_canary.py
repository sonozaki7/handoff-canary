"""The check itself and the message generator (no model needed)."""
from handoff_canary import plant, check, record_canary, calibrate_min_pass, default_min_pass
from handoff_canary import messages as M


class FakeTok:
    def encode(self, s, add_special_tokens=False):
        return [ord(c) for c in s]

    def decode(self, ids):
        return "".join(map(chr, ids))


class FakeEngine:
    """Answers correctly unless the probe's kind is listed as broken."""
    tok = FakeTok()

    def __init__(self, broken=(), capitalises=()):
        self.broken, self.capitalises = broken, capitalises

    def score(self, cache, start_pos, items, visible=None, fold_case=False):
        out = []
        for prompt, _ in items:
            text = "".join(map(chr, prompt))
            bad = any(word in text for word in self.broken)
            cap = any(word in text for word in self.capitalises)      # says "Red" where the known answer is "red"
            out.append({"ok": not bad and not cap, "okc": not bad, "lp": -9.0 if bad else -0.01})
        return out


CANS = [record_canary("Zantor", "A2B3", "red"), record_canary("Wexley", "C4D5", "blue"), record_canary("Yarmel", "E6F7", "green")]


def test_plant_puts_canaries_at_both_ends():
    lines = [f"line {i}" for i in range(12)]
    out = plant(lines, CANS)
    assert len(out) == 15
    assert out[0] == CANS[0].line and out[-1] == CANS[2].line and out[7] == CANS[1].line
    assert [x for x in out if x.startswith("line")] == lines          # real content untouched, in order
    assert plant(lines, []) == lines
    assert plant(lines, CANS[:1])[0] == CANS[0].line


def test_check_passes_and_fails():
    ask = lambda q: [ord(c) for c in q]
    good = check(FakeEngine(), None, 0, CANS, ask)
    assert good.passed and good.n_pass == good.n == 9 and good.min_pass == 8
    assert good.by_kind == {"code": 1.0, "status": 1.0, "reverse": 1.0}
    # every status probe fails: 6 of 9 right, below the default of 8
    bad = check(FakeEngine(broken=("status of",)), None, 0, CANS, ask)
    assert not bad.passed and bad.n_pass == 6 and bad.by_kind["status"] == 0.0 and bad.by_kind["code"] == 1.0
    assert check(FakeEngine(broken=("status of",)), None, 0, CANS, ask, min_pass=6).passed
    assert "FAIL" in str(bad) and "PASS" in str(good)


def test_check_ignores_capital_letters_unless_told_not_to():
    ask = lambda q: [ord(c) for c in q]
    shouty = FakeEngine(capitalises=("status of",))                  # a model that answers "Red" for "red"
    assert check(shouty, None, 0, CANS, ask).n_pass == 9
    strict = check(shouty, None, 0, CANS, ask, fold_case=False)
    assert strict.n_pass == 6 and not strict.passed
    # a real miss stays a miss
    assert check(FakeEngine(broken=("status of",)), None, 0, CANS, ask).n_pass == 6


def test_case_forms():
    from handoff_canary import case_forms
    assert case_forms("amber") == ["AMBER", "Amber"]
    assert case_forms(" amber") == [" AMBER", " Amber"]            # a fill-in answer keeps its leading space
    assert case_forms("K7M2") == ["k7m2", "K7m2"]
    assert "Varnix" not in case_forms("Varnix") and "varnix" in case_forms("Varnix")


def test_calibration_uses_clean_handoffs_only():
    assert default_min_pass(9) == 8
    assert calibrate_min_pass([9] * 100, 9) == 9
    assert calibrate_min_pass([9] * 90 + [8] * 8 + [7] * 2, 9) == 8
    assert calibrate_min_pass([9] * 90 + [8] * 4 + [7] * 6, 9) == 7
    assert calibrate_min_pass([9] * 5 + [1] * 5, 9) == 1
    for bad in ([0] * 10, []):                     # no usable rule: an error, never a rule that trusts everything
        try:
            calibrate_min_pass(bad, 9)
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_messages_are_reproducible_and_private():
    a, b, c = M.make(3), M.make(3), M.make(4)
    assert a.notes == b.notes and a.payload == b.payload
    assert a.codes != c.codes                                      # fresh codes for every message
    assert len(a.payload) == 6 and [k for k, _, _ in a.payload] == ["code", "code", "status", "status", "reverse", "reverse"]
    assert len(a.probes) == 15 and sum(p[2] == "chat" for p in a.probes) == 9
    names = [n for n, _, _, _ in a.canaries]
    assert names == M.CANARY_UNITS and not set(names) & set(M.UNITS)
    for n, code, status, _ in a.canaries:
        assert f"- {n}: access code {code}, status {status}." in a.notes
        assert code not in a.codes.values()
    lines = a.notes.split("\n")
    assert lines[3].startswith("- Zantor") and lines[-2].startswith("- Yarmel")     # head and tail
    plain = M.make(3, canaries=False)
    assert not any(n in plain.notes for n in names) and plain.codes == a.codes and plain.payload == a.payload
    for kind, q, ans in a.payload:                                  # every answer is in the notes
        assert ans in a.notes
    prose = M.make(3, style="prose")
    assert prose.codes == a.codes and "\n- " not in prose.notes
    # the same records and the same questions in every style, with or without canaries
    assert prose.payload == a.payload and M.make(3, style="prose", canaries=False).payload == a.payload
    long_a, long_b = M.make_long(2, 48, style="prose"), M.make_long(2, 48, style="prose", canaries=False)
    assert long_a.payload == long_b.payload and long_a.codes == long_b.codes

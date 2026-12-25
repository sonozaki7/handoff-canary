"""Turn the raw result rows into the numbers, tables and figures of the README and the report.

    python experiments/analyze.py

reads   results/*.jsonl
writes  results/summary.json      every number quoted anywhere
        results/tables.md         the tables, as Markdown
        paper/numbers.tex         the same numbers as LaTeX macros
        paper/tab_*.tex           the tables, as LaTeX
        paper/figs/*.pdf|png      the figures

Rules of the analysis:
  * only messages for which every condition finished are used
  * the first 40 messages of the main run are the calibration split; thresholds are set there, on
    clean handoffs only (no failure is ever used to tune a threshold); everything else is test
  * a shorter run sets its own pass mark on the first third of its messages, in the same way
  * intervals are 95% percentile bootstrap intervals, resampling whole messages
  * an answer is right when the model's first choice at every step is the expected answer (exact match).  Runs made
    from version 0.2.0 on also record a second verdict that ignores capital letters ("Amber" for "amber"); where a
    run has it, the analysis uses it and reports the exact-match numbers next to it
"""
import copy, json, os, sys, glob
from itertools import permutations
import numpy as np
from scipy.stats import rankdata, spearmanr, pearsonr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, PAPER = os.path.join(ROOT, "results"), os.path.join(ROOT, "paper")
FIGS = os.path.join(PAPER, "figs")
KINDS = ["code", "status", "reverse"]
B = 2000
TARGET = 0.95          # share of clean calibration handoffs the check must let through
N_CAL = 40             # calibration split of the main run: its first 40 messages
RNG = np.random.default_rng(2026)
# the shorter list of conditions used by the runs on other models (the same list as CORE in run_audit.py)
CORE = [("clean", 0), ("misroute", 0), ("norelay", 0), ("quant_kivi", 4), ("quant_kivi", 2), ("quant_head", 4),
        ("noise", 0.02), ("noise", 0.03), ("drop_top", 1), ("trunc_tail", 0.3), ("trunc_head", 1), ("drop_tokens", 0.1)]

LABEL = {
    "clean": lambda s: "clean relay",
    "direct": lambda s: "receiver reads the text itself",
    "misroute": lambda s: "cache of another session",
    "norelay": lambda s: "no cache arrives",
    "quant_kivi": lambda s: f"{s}-bit, per-channel keys (KIVI-style)",
    "quant_token": lambda s: f"{s}-bit, one scale per token",
    "quant_head": lambda s: f"{s}-bit, one scale per head",
    "noise": lambda s: f"noise, {s:g} x std",
    "drop_top": lambda s: f"top {s} layer{'s' if s > 1 else ''} missing",
    "drop_bottom": lambda s: f"bottom {s} layer{'s' if s > 1 else ''} missing",
    "trunc_tail": lambda s: f"last {round(s * 100)}% of tokens lost",
    "trunc_head": lambda s: "first token lost" if s == 1 else f"first {round(s * 100)}% of tokens lost",
    "drop_tokens": lambda s: f"{round(s * 100)}% of tokens lost at random",
}


def label(cs):
    return LABEL[cs[0]](cs[1])


# ---------------------------------------------------------------- loading
class Run:
    def __init__(self, path):
        self.name = os.path.basename(path)[:-6]
        meta, timing, rows = None, None, {}
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue                      # a line cut short when a run was stopped
                if r.get("meta"):
                    meta = r
                elif r.get("cond") == "timing":
                    timing = r
                else:
                    rows[(r["i"], r["cond"], r["sev"])] = r
        self.meta, self.timing = meta, timing
        conds = []
        for _, c, s in rows:
            if (c, s) not in conds:
                conds.append((c, s))
        ids = sorted({i for i, _, _ in rows})
        self.ids = [i for i in ids if all((i, c, s) in rows for c, s in conds)]
        self.N = len(self.ids)
        self.conds = [cs for cs in conds if cs[0] != "clean_nocanary"]
        if not self.N:
            return
        r0 = rows[(self.ids[0], "clean", 0)]
        self.pay_kind = np.array([x["k"] for x in r0["pay"]])
        self.can_pos = np.array([x["pos"] for x in r0["canary"]])
        self.can_kind = np.array([x["k"] for x in r0["canary"]])
        self.can_mode = np.array([x["m"] for x in r0["canary"]])
        self.chat, self.cloze = self.can_mode == "chat", self.can_mode == "cloze"

        def arr(cs, part, key):
            return np.array([[x[key] for x in rows[(i,) + cs][part]] for i in self.ids], dtype=float)

        # two verdicts per answer: "ok" is an exact match, "okc" also accepts the same answer written with other
        # capital letters.  Older runs have only "ok".  ok / cok hold the verdict the analysis uses, ok_x / cok_x
        # always the exact match.
        has = ["okc" in x for r in rows.values() for part in ("pay", "canary", "donor") for x in r.get(part, [])]
        if any(has) and not all(has):
            raise ValueError(f"{path}: some answers carry the second verdict (okc) and some do not; run this file again "
                             "with one version of the code")
        self.fold_case = all(has)
        key = "okc" if self.fold_case else "ok"
        self.ok = {cs: arr(cs, "pay", key) for cs in self.conds}
        self.ok_x = {cs: arr(cs, "pay", "ok") for cs in self.conds}
        self.p0 = {cs: arr(cs, "pay", "p0") for cs in self.conds}
        self.e0 = {cs: arr(cs, "pay", "e0") for cs in self.conds}
        self.cok = {cs: arr(cs, "canary", key) for cs in self.conds}
        self.cok_x = {cs: arr(cs, "canary", "ok") for cs in self.conds}
        self.clp = {cs: arr(cs, "canary", "lp") for cs in self.conds}
        self.fid = {cs: np.array([np.nan if rows[(i,) + cs]["fid"] is None else rows[(i,) + cs]["fid"] for i in self.ids])
                    for cs in self.conds}
        self.P = int(round(np.mean([rows[(i, "clean", 0)]["P"] for i in self.ids])))
        mr = ("misroute", 0)
        self.donor = arr(mr, "donor", key) if mr in self.conds else None
        self.donor_x = arr(mr, "donor", "ok") if mr in self.conds else None
        nc = ("clean_nocanary", 0)
        self.noc = arr(nc, "pay", key) if nc in conds else None
        self.noc_x = arr(nc, "pay", "ok") if nc in conds else None
        # what the receiver would answer if it read the text itself.  Where the receiver is the sender itself this
        # was not run separately: the same model reading the same text builds the same cache, so the clean relay
        # stands in for it.  Any other receiver needs the "direct" condition.
        if ("direct", 0) in self.conds:
            self.text = self.ok[("direct", 0)]
        else:
            m = meta or {}
            assert m.get("sender") == m.get("receiver") and not m.get("wbits"), f"{self.name}: no 'direct' condition"
            self.text = self.ok[("clean", 0)]

    def exact(self):
        """the same run scored by exact match only"""
        r = copy.copy(self)
        r.ok, r.cok, r.donor, r.noc, r.fold_case = self.ok_x, self.cok_x, self.donor_x, self.noc_x, False
        r.text = r.ok[("direct", 0)] if ("direct", 0) in self.conds else r.ok[("clean", 0)]
        return r


def boot(fn, N, b=B):
    """point estimate and 95% interval of fn(message index array), resampling messages"""
    pt = fn(np.arange(N))
    vals = np.array([fn(RNG.integers(0, N, N)) for _ in range(b)], dtype=float)
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return [float(pt), float(lo), float(hi)]


def auroc(score, good):
    """probability that a right answer gets a higher score than a wrong one (ties count half)"""
    score, good = np.asarray(score, float).ravel(), np.asarray(good, bool).ravel()
    keep = ~np.isnan(score)
    score, good = score[keep], good[keep]
    npos, nneg = int(good.sum()), int((~good).sum())
    if not npos or not nneg:
        return float("nan")
    r = rankdata(score)
    return float((r[good].sum() - npos * (npos + 1) / 2) / (npos * nneg))


# ---------------------------------------------------------------- the checks, as accept / reject rules
def count(run, cs, mask):
    return run.cok[cs][:, mask].sum(1)


def pick_k(counts, top, target=TARGET):
    """the strictest 'at least k right' rule that still lets `target` of clean handoffs through"""
    for k in range(top, -1, -1):
        if (counts >= k).mean() >= target:
            return k
    return 0


def gate_metrics(run, idx, conds, accept):
    """accept[cs] is (N,) for a per-handoff rule or (N, 6) for a per-answer rule"""
    ok = np.concatenate([run.ok[cs][idx] for cs in conds]).astype(bool)
    txt = np.concatenate([run.text[idx] for _ in conds]).astype(bool)
    acc = np.concatenate([np.broadcast_to(accept[cs][idx].reshape(len(idx), -1), run.ok[cs][idx].shape) for cs in conds]).astype(bool)
    n_acc = acc.sum()
    wrong = (~ok).sum()
    return {
        "coverage": float(acc.mean()),
        "blind_acc": float(ok.mean()),
        "trusted_acc": float((ok & acc).sum() / n_acc) if n_acc else float("nan"),
        "silent_err": float((~ok & acc).mean()),
        "caught": float((~ok & ~acc).sum() / wrong) if wrong else float("nan"),
        "e2e_acc": float(np.where(acc, ok, txt).mean()),
        "text_acc": float(txt.mean()),
    }


def analyse_main(run, n_cal):
    N = run.N
    cal, test = np.arange(0, n_cal), np.arange(n_cal, N)
    clean = ("clean", 0)
    out = {"run": run.name, "meta": run.meta, "messages": N, "calibration": n_cal, "test": len(test), "prefix_tokens": run.P}
    kmask = {k: run.pay_kind == k for k in KINDS}

    # ---- per condition
    per = []
    for cs in run.conds:
        d = {"cond": cs[0], "sev": cs[1], "label": label(cs)}
        d["acc"] = boot(lambda ix: run.ok[cs][ix].mean(), N)
        d["chat"] = boot(lambda ix: run.cok[cs][ix][:, run.chat].mean(), N)
        d["cloze"] = boot(lambda ix: run.cok[cs][ix][:, run.cloze].mean(), N)
        for k in KINDS:
            d["acc_" + k] = float(run.ok[cs][:, kmask[k]].mean())
            d["chat_" + k] = float(run.cok[cs][:, run.chat & (run.can_kind == k)].mean())
            if k != "reverse":
                d["cloze_" + k] = float(run.cok[cs][:, run.cloze & (run.can_kind == k)].mean())
        for pos in ("head", "middle", "tail"):
            d["chat_" + pos] = float(run.cok[cs][:, run.chat & (run.can_pos == pos)].mean())
        d["conf"] = float(run.p0[cs].mean())
        d["fid"] = None if np.isnan(run.fid[cs]).all() else float(np.nanmean(run.fid[cs]))
        per.append(d)
    out["conditions"] = per

    # ---- the rules, calibrated on clean calibration handoffs only
    k9 = pick_k(count(run, clean, run.chat)[cal], 9)
    k6 = pick_k(count(run, clean, run.cloze)[cal], 6)
    rate = float((count(run, clean, run.chat)[cal] >= k9).mean())
    conf_h = {cs: run.p0[cs].mean(1) for cs in run.conds}
    tau_h = float(np.quantile(conf_h[clean][cal], 1 - rate))
    tau_a = float(np.quantile(run.p0[clean][cal].ravel(), 1 - rate))
    rules = {
        "canary_chat": {cs: count(run, cs, run.chat) >= k9 for cs in run.conds},
        "canary_cloze": {cs: count(run, cs, run.cloze) >= k6 for cs in run.conds},
        "selfconf_handoff": {cs: conf_h[cs] >= tau_h for cs in run.conds},
        "selfconf_answer": {cs: run.p0[cs] >= tau_a for cs in run.conds},
        "cosine_0.5": {cs: np.where(np.isnan(run.fid[cs]), False, run.fid[cs] >= 0.5) for cs in run.conds},
        "blind": {cs: np.ones(N, bool) for cs in run.conds},
    }
    out["rules"] = {"k_chat": k9, "k_cloze": k6, "clean_calibration_pass_rate": rate, "tau_handoff": tau_h, "tau_answer": tau_a}

    fail = [cs for cs in run.conds if cs != clean]
    hasfid = [cs for cs in fail if not np.isnan(run.fid[cs]).all()]
    # conditions that really hurt: accuracy at least 10 points under clean, on the calibration split
    base = run.ok[clean][cal].mean()
    hurt = [cs for cs in fail if run.ok[cs][cal].mean() < base - 0.10]
    mild = [cs for cs in fail if cs not in hurt]
    out["hurt"] = [label(cs) for cs in hurt]
    out["with_fidelity"] = [label(cs) for cs in hasfid]
    out["min_fidelity"] = float(min(np.nanmin(run.fid[cs]) for cs in hasfid)) if hasfid else None
    out["mild"] = [label(cs) for cs in mild]

    gates = {}
    for name, acc in rules.items():
        g = {"clean": gate_metrics(run, test, [clean], acc), "failures": gate_metrics(run, test, fail, acc),
             "hurt": gate_metrics(run, test, hurt, acc) if hurt else None,
             "mild": gate_metrics(run, test, mild, acc) if mild else None,
             "with_fidelity": gate_metrics(run, test, hasfid, acc) if hasfid else None,
             "misroute": gate_metrics(run, test, [("misroute", 0)], acc),
             "per_condition": {f"{cs[0]}:{cs[1]}": gate_metrics(run, test, [cs], acc) for cs in run.conds}}
        for key in ("e2e_acc", "silent_err", "coverage", "trusted_acc", "caught"):
            g["failures"][key + "_ci"] = boot(lambda ix: gate_metrics(run, test[ix], fail, acc)[key], len(test), 1000)[1:]
            if hurt:
                g["hurt"][key + "_ci"] = boot(lambda ix: gate_metrics(run, test[ix], hurt, acc)[key], len(test), 1000)[1:]
        gates[name] = g
    out["gates"] = gates

    # ---- the main run restricted to the shorter list of conditions, to set next to the runs on other models
    core = [cs for cs in run.conds if cs in CORE]
    if len(core) == len(CORE):
        cf = [cs for cs in core if cs != clean]
        x = np.array([run.cok[cs][:, run.chat].mean() for cs in core])
        y = np.array([run.ok[cs].mean() for cs in core])
        out["core_subset"] = {"failures": gate_metrics(run, test, cf, rules["canary_chat"]),
                              "failures_blind": gate_metrics(run, test, cf, rules["blind"]),
                              "tracking_chat_mean_abs_gap": float(np.abs(x - y).mean()),
                              "hurt": [label(cs) for cs in cf if cs in hurt]}

    # ---- how much does the pass mark matter?  every "at least k of 9" rule on the test split
    sweep = {}
    for k in range(5, 10):
        acc = {cs: count(run, cs, run.chat) >= k for cs in run.conds}
        f = gate_metrics(run, test, fail, acc)
        sweep[str(k)] = {"clean_trusted": gate_metrics(run, test, [clean], acc)["coverage"], "failed_trusted": f["coverage"],
                         "silent_err": f["silent_err"], "e2e_acc": f["e2e_acc"]}
    out["k_sweep"] = sweep

    # ---- the same question for the strongest baseline, with an advantage the canary rule does not get:
    #      the confidence threshold is chosen afterwards, on the test split, as the strictest one that still
    #      trusts as many clean test handoffs as the canary rule with pass mark k does
    matched = {}
    for k in (k9, 9):
        target = sweep[str(k)]["clean_trusted"] if str(k) in sweep else None
        if target is None:
            continue
        cand = np.sort(np.unique(conf_h[clean][test]))[::-1]
        tau = next((t for t in cand if (conf_h[clean][test] >= t).mean() >= target), cand[-1])
        acc = {cs: conf_h[cs] >= tau for cs in run.conds}
        f = gate_metrics(run, test, fail, acc)
        matched[str(k)] = {"tau": float(tau), "clean_trusted": gate_metrics(run, test, [clean], acc)["coverage"],
                           "failed_trusted": f["coverage"], "silent_err": f["silent_err"], "e2e_acc": f["e2e_acc"],
                           "canary_silent_err": sweep[str(k)]["silent_err"], "canary_clean_trusted": target}
    out["confidence_matched_on_test"] = matched

    # ---- threshold-free: how well does each signal rank right answers above wrong ones (test split)
    def stack(idx, conds, fn):
        return np.concatenate([fn(cs)[idx] for cs in conds])

    sig = {
        "canary_chat_count": lambda cs: np.repeat(count(run, cs, run.chat)[:, None], 6, 1),
        "canary_chat_logprob": lambda cs: np.repeat(run.clp[cs][:, run.chat].mean(1)[:, None], 6, 1),
        "canary_cloze_count": lambda cs: np.repeat(count(run, cs, run.cloze)[:, None], 6, 1),
        "selfconf_answer": lambda cs: run.p0[cs],
        "selfconf_entropy": lambda cs: -run.e0[cs],
        "selfconf_handoff": lambda cs: np.repeat(conf_h[cs][:, None], 6, 1),
        "cosine": lambda cs: np.repeat(run.fid[cs][:, None], 6, 1),
    }
    pools = {"all": run.conds, "clean_vs_misroute": [clean, ("misroute", 0)], "with_fidelity": [clean] + hasfid}
    au = {}
    for pname, conds in pools.items():
        au[pname] = {}
        for sname, fn in sig.items():
            if sname == "cosine" and pname != "with_fidelity":
                continue
            au[pname][sname] = boot(lambda ix: auroc(stack(test[ix], conds, fn), stack(test[ix], conds, lambda cs: run.ok[cs])), len(test), 500)
    out["auroc"] = au

    # ---- does the canary pass rate track the payload accuracy, condition by condition?
    def track(ix, cmask, pmask=None):
        x = np.array([run.cok[cs][ix][:, cmask].mean() for cs in run.conds])
        y = np.array([(run.ok[cs][ix] if pmask is None else run.ok[cs][ix][:, pmask]).mean() for cs in run.conds])
        return x, y

    tr = {}
    for mode, m in (("chat", run.chat), ("cloze", run.cloze)):
        tr[mode] = {
            "pearson": boot(lambda ix: pearsonr(*track(ix, m))[0], N, 1000),
            "spearman": boot(lambda ix: spearmanr(*track(ix, m))[0], N, 1000),
            "mean_abs_gap": boot(lambda ix: np.abs(np.subtract(*track(ix, m))).mean(), N, 1000),
            "max_overestimate": boot(lambda ix: np.subtract(*track(ix, m)).max(), N, 1000),
        }
    out["tracking"] = tr
    # kind by kind: canaries of kind a (rows) against real questions of kind b (columns)
    mat_gap, mat_auc = {}, {}
    for a in KINDS:
        ca = run.chat & (run.can_kind == a)
        for b in KINDS:
            x, y = track(np.arange(N), ca, kmask[b])
            mat_gap[f"{a}>{b}"] = float(np.abs(x - y).mean())
            mat_auc[f"{a}>{b}"] = auroc(
                stack(test, run.conds, lambda cs: np.repeat(count(run, cs, ca)[:, None], 2, 1)),
                stack(test, run.conds, lambda cs: run.ok[cs][:, kmask[b]]))
    out["kind_gap"], out["kind_auroc"] = mat_gap, mat_auc

    # ---- one canary or three?  position by position
    pos = {}
    for p in ("head", "middle", "tail"):
        m = run.chat & (run.can_pos == p)
        kp = pick_k(count(run, clean, m)[cal], 3)
        acc = {cs: count(run, cs, m) >= kp for cs in run.conds}
        pos[p] = {"k": kp, "clean_pass": float(acc[clean][test].mean()),
                  "failures": gate_metrics(run, test, fail, acc), "hurt": gate_metrics(run, test, hurt, acc) if hurt else None,
                  "auroc": auroc(stack(test, run.conds, lambda cs: np.repeat(count(run, cs, m)[:, None], 6, 1)),
                                 stack(test, run.conds, lambda cs: run.ok[cs]))}
    out["positions"] = pos

    # ---- a cheaper check: three probes, one per canary and one per kind (all six ways of pairing them)
    three = []
    for perm in permutations(KINDS):
        m = np.zeros(len(run.can_kind), bool)
        for p, kind in zip(("head", "middle", "tail"), perm):
            m |= run.chat & (run.can_pos == p) & (run.can_kind == kind)
        k3 = pick_k(count(run, clean, m)[cal], 3)
        acc = {cs: count(run, cs, m) >= k3 for cs in run.conds}
        three.append({"assignment": [f"{p}:{kind}" for p, kind in zip(("head", "middle", "tail"), perm)], "k": k3,
                      "clean": gate_metrics(run, test, [clean], acc), "failures": gate_metrics(run, test, fail, acc),
                      "misroute": gate_metrics(run, test, [("misroute", 0)], acc)})
    out["three_probes"] = three

    # ---- misroute in detail
    mr = ("misroute", 0)
    if run.donor is not None:
        code = kmask["code"]
        out["misroute"] = {
            "acc": boot(lambda ix: run.ok[mr][ix].mean(), N),
            "acc_code": boot(lambda ix: run.ok[mr][ix][:, code].mean(), N),
            "other_session_answer_code": boot(lambda ix: run.donor[ix].mean(), N),
            "conf": boot(lambda ix: run.p0[mr][ix].mean(), N),
            "conf_code": boot(lambda ix: run.p0[mr][ix][:, code].mean(), N),
            "clean_conf": boot(lambda ix: run.p0[clean][ix].mean(), N),
            "clean_conf_code": boot(lambda ix: run.p0[clean][ix][:, code].mean(), N),
            "chat_pass": boot(lambda ix: run.cok[mr][ix][:, run.chat].mean(), N),
            "handoffs_accepted_canary": float(rules["canary_chat"][mr][test].mean()),
            "handoffs_accepted_selfconf": float(rules["selfconf_handoff"][mr][test].mean()),
            "answers_accepted_selfconf": float(rules["selfconf_answer"][mr][test].mean()),
        }
        # can the receiver's confidence tell the two sessions apart when only code look-ups are asked?
        out["misroute"]["auroc_conf_code_only"] = auroc(
            np.concatenate([run.p0[clean][test][:, code], run.p0[mr][test][:, code]]),
            np.concatenate([run.ok[clean][test][:, code], run.ok[mr][test][:, code]]))
    # ---- do the canaries disturb the real work?
    if run.noc is not None:
        out["canary_side_effect"] = {
            "with": boot(lambda ix: run.ok[clean][ix].mean(), N),
            "without": boot(lambda ix: run.noc[ix].mean(), N),
            "difference": boot(lambda ix: run.ok[clean][ix].mean() - run.noc[ix].mean(), N),
        }
    out["timing"] = run.timing
    return out, rules, (cal, test, hurt, mild)


def analyse_small(run, k9):
    """secondary runs.  The pass mark is set per receiver, on the first third of its own healthy handoffs
    (the receiver reading the text itself where that was run, else the clean relay); the rest is the test part.
    The pass mark carried over from the main run is reported next to it."""
    N = run.N
    clean = ("clean", 0)
    ref = ("direct", 0) if ("direct", 0) in run.conds else clean
    n_cal = max(5, N // 3)
    cal, test = np.arange(n_cal), np.arange(n_cal, N)
    k_own = pick_k(count(run, ref, run.chat)[cal], 9)
    own = {cs: count(run, cs, run.chat) >= k_own for cs in run.conds}
    carried = {cs: count(run, cs, run.chat) >= k9 for cs in run.conds}
    blind = {cs: np.ones(N, bool) for cs in run.conds}
    out = {"run": run.name, "meta": run.meta, "messages": N, "calibration": n_cal, "test": len(test), "prefix_tokens": run.P,
           "k_own": k_own, "k_carried": k9, "reference": ref[0]}
    per = []
    for cs in run.conds:
        g = gate_metrics(run, test, [cs], own)
        per.append({"cond": cs[0], "sev": cs[1], "label": label(cs),
                    "acc": boot(lambda ix: run.ok[cs][ix].mean(), N),
                    "chat": boot(lambda ix: run.cok[cs][ix][:, run.chat].mean(), N),
                    "cloze": boot(lambda ix: run.cok[cs][ix][:, run.cloze].mean(), N),
                    "conf": float(run.p0[cs].mean()),
                    "fid": None if np.isnan(run.fid[cs]).all() else float(np.nanmean(run.fid[cs])),
                    "accepted": g["coverage"], "trusted_acc": g["trusted_acc"], "e2e_acc": g["e2e_acc"], "silent_err": g["silent_err"],
                    "accepted_carried": float(carried[cs].mean())})
    out["conditions"] = per
    fail = [cs for cs in run.conds if cs not in (clean, ("direct", 0))]
    out["failures"] = gate_metrics(run, test, fail, own)
    out["failures_blind"] = gate_metrics(run, test, fail, blind)
    out["failures_carried"] = gate_metrics(run, test, fail, carried)
    out["hurt"] = [label(cs) for cs in fail if run.ok[cs][cal].mean() < run.ok[clean][cal].mean() - 0.10]
    out["clean"] = gate_metrics(run, test, [clean], own)
    out["clean_carried"] = gate_metrics(run, test, [clean], carried)
    x = np.array([run.cok[cs][:, run.chat].mean() for cs in run.conds])
    y = np.array([run.ok[cs].mean() for cs in run.conds])
    out["tracking_chat_mean_abs_gap"] = float(np.abs(x - y).mean())
    out["tracking_chat_pearson"] = float(pearsonr(x, y)[0]) if len(x) > 2 else float("nan")
    xc = np.array([run.cok[cs][:, run.cloze].mean() for cs in run.conds])
    out["tracking_cloze_mean_abs_gap"] = float(np.abs(xc - y).mean())
    out["auroc_canary_chat"] = auroc(np.concatenate([np.repeat(count(run, cs, run.chat)[:, None], 6, 1) for cs in run.conds]),
                                     np.concatenate([run.ok[cs] for cs in run.conds]))
    out["auroc_selfconf"] = auroc(np.concatenate([run.p0[cs] for cs in run.conds]), np.concatenate([run.ok[cs] for cs in run.conds]))
    if run.donor is not None:
        out["misroute_other_session_answer_code"] = float(run.donor.mean())
    if run.noc is not None:
        out["clean_without_canaries"] = float(run.noc.mean())
    out["clean_by_kind"] = {k: float(run.ok[clean][:, run.pay_kind == k].mean()) for k in KINDS}
    out["clean_chat_by_kind"] = {k: float(run.cok[clean][:, run.chat & (run.can_kind == k)].mean()) for k in KINDS}
    out["scoring"] = "ignoring capital letters" if getattr(run, "fold_case", False) else "exact match"
    out["timing"] = run.timing
    return out


def analyse_case(run):
    """how often do the two verdicts differ?  (exact match, and the same ignoring capital letters)"""
    out = {"run": run.name, "meta": run.meta, "messages": run.N, "conditions": len(run.conds)}
    pay = np.concatenate([run.ok[cs] != run.ok_x[cs] for cs in run.conds])
    can = np.concatenate([run.cok[cs] != run.cok_x[cs] for cs in run.conds])
    out["answers"], out["answers_differ"] = int(pay.size), int(pay.sum())
    out["probes"], out["probes_differ"] = int(can.size), int(can.sum())
    clean = ("clean", 0)
    out["clean_acc"] = float(run.ok[clean].mean()); out["clean_acc_exact"] = float(run.ok_x[clean].mean())
    out["clean_by_kind"] = {k: float(run.ok[clean][:, run.pay_kind == k].mean()) for k in KINDS}
    out["clean_by_kind_exact"] = {k: float(run.ok_x[clean][:, run.pay_kind == k].mean()) for k in KINDS}
    out["differ_by_kind"] = {k: int(sum((run.ok[cs] != run.ok_x[cs])[:, run.pay_kind == k].sum() for cs in run.conds)) for k in KINDS}
    return out


def analyse_scaling(path, k9):
    """longer notes: accuracy, the check, and the time of the check next to re-reading"""
    if not os.path.exists(path):
        return None
    rows, meta = [], None
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("meta"):
                meta = r
            else:
                rows.append(r)
    out = {"meta": meta, "sizes": []}
    for size in sorted({r["size"] for r in rows}):
        d = {"records": size}
        for cond in ("clean", "misroute", "quant_head4", "trunc_head1", "trunc_tail10"):
            rs = [r for r in rows if r["size"] == size and r["cond"] == cond]
            if not rs:
                continue
            # rows written from version 0.2.0 on carry a second verdict that ignores capital letters (payc, chatc, clozec)
            both = all("payc" in r for r in rs)
            pay, chat, cloze = ("payc", "chatc", "clozec") if both else ("pay", "chat", "cloze")
            d[cond] = {"acc": float(np.mean([np.mean(r[pay]) for r in rs])), "chat": float(np.mean([r[chat] / 9 for r in rs])),
                       "cloze": float(np.mean([r[cloze] / 6 for r in rs])), "trusted": float(np.mean([r[chat] >= k9 for r in rs]))}
            # share of all answers that are wrong although the handoff was trusted
            d[cond]["silent"] = float(np.mean([(r[chat] >= k9) * (1 - np.mean(r[pay])) for r in rs]))
            if both:
                d[cond].update({"acc_exact": float(np.mean([np.mean(r["pay"]) for r in rs])),
                                "chat_exact": float(np.mean([r["chat"] / 9 for r in rs])),
                                "trusted_exact": float(np.mean([r["chat"] >= k9 for r in rs]))})
            if cond == "clean":
                d["n"] = len(rs)
                d["tokens"] = int(round(np.mean([r["P"] for r in rs])))
                for key in ("t_read", "t_chat", "t_cloze", "t_answer"):
                    d[key] = float(np.median([r[key] for r in rs]))
                d["check_over_read"] = float(np.median([r["t_chat"] / r["t_read"] for r in rs]))
                d["cloze_over_read"] = float(np.median([r["t_cloze"] / r["t_read"] for r in rs]))
                d["chat_tokens"] = float(np.mean([r["chat_tokens"] for r in rs]))
                d["cache_mb"] = float(np.mean([r["bytes16"] for r in rs]) / 1e6)
                d["text_kb"] = float(np.mean([r["text_bytes"] for r in rs]) / 1e3)
        fails = [c for c in ("misroute", "quant_head4", "trunc_head1", "trunc_tail10") if c in d]
        if fails and len({len([r for r in rows if r["size"] == size and r["cond"] == c]) for c in fails}) == 1:
            # the failures pooled (the same number of messages each): wrong and trusted with the check, and wrong when
            # every handoff is trusted
            d["failures_silent"] = float(np.mean([d[c]["silent"] for c in fails]))
            d["failures_blind"] = float(np.mean([1 - d[c]["acc"] for c in fails]))
            d["failures_e2e"] = None    # needs the receiver reading the text itself, which these runs do not measure
        out["sizes"].append(d)
    return out


# ---------------------------------------------------------------- output helpers
def pct(x, d=0):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{d}f}"


def ci(v, d=0):
    return f"{pct(v[0], d)} ({pct(v[1], d)}-{pct(v[2], d)})"


def main():
    os.makedirs(FIGS, exist_ok=True)
    runs = {}
    case = {}
    for p in sorted(glob.glob(os.path.join(RES, "*.jsonl"))):
        base = os.path.basename(p)
        if base.startswith("scaling"):
            continue
        r = Run(p)
        if r.N < 6:
            continue
        if base.startswith("case_check"):          # a re-run made only to compare the two ways of scoring
            case[r.name] = r
        else:
            runs[r.name] = r
    if "qwen15_full" not in runs:
        sys.exit("main run results/qwen15_full.jsonl not found or too short")
    main_run = runs["qwen15_full"]
    n_cal = N_CAL
    if main_run.N < 2 * N_CAL:      # an unfinished run: numbers are provisional and must not be published
        n_cal = main_run.N // 3
        print(f"PROVISIONAL: only {main_run.N} complete messages, calibration split shortened to {n_cal}")
    S, rules, (cal, test, hurt, mild) = analyse_main(main_run, n_cal)
    summary = {"main": S, "others": {}}
    summary["others_exact"], summary["case_check"] = {}, {}
    # the runs of version 0.1.0 first, in their old order, and the newer ones (those with the second verdict) after
    # them: the intervals come from one stream of random draws, and this keeps the published ones unchanged
    names = [n for n in runs if n != "qwen15_full"]
    for name in [n for n in names if not runs[n].fold_case] + [n for n in names if runs[n].fold_case]:
        r = runs[name]
        summary["others"][name] = analyse_small(r, S["rules"]["k_chat"])
        if r.fold_case:                              # the same run by exact match, to set next to it
            summary["others_exact"][name] = analyse_small(r.exact(), S["rules"]["k_chat"])
    for name, r in case.items():
        summary["case_check"][name] = dict(analyse_case(r), ignoring_capitals=analyse_small(r, S["rules"]["k_chat"]),
                                           exact=analyse_small(r.exact(), S["rules"]["k_chat"]))
    summary["scaling"] = analyse_scaling(os.path.join(RES, "scaling.jsonl"), S["rules"]["k_chat"])
    # the same measurement on larger models (experiments/run_larger.sh), one file per model: scaling_<tag>.jsonl
    summary["scaling_larger"] = {os.path.basename(p)[len("scaling_"):-len(".jsonl")]: analyse_scaling(p, S["rules"]["k_chat"])
                                 for p in sorted(glob.glob(os.path.join(RES, "scaling_*.jsonl")))}
    with open(os.path.join(RES, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)

    import report
    report.write_all(summary, main_run, runs, rules, test)
    print(f"main run: {main_run.N} messages ({n_cal} calibration, {len(test)} test), rule: at least {S['rules']['k_chat']} of 9 chat probes")
    print("wrote results/summary.json, results/tables.md, paper/numbers.tex, paper/tab_*.tex, paper/figs/")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()

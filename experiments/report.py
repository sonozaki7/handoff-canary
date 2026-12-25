"""Tables, figures and LaTeX numbers, made from results/summary.json by analyze.py."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, PAPER = os.path.join(ROOT, "results"), os.path.join(ROOT, "paper")
FIGS = os.path.join(PAPER, "figs")
TEAL, ORANGE, GREY, LIGHT, RED, INK = "#0f766e", "#ea580c", "#6b7280", "#d1d5db", "#b91c1c", "#1f2937"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
                     "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42})

RULE_NAME = {
    "blind": "no check (trust every handoff)",
    "cosine_0.5": "numeric similarity to the original, at least 0.5",
    "selfconf_answer": "receiver's confidence, answer by answer",
    "selfconf_handoff": "receiver's confidence, averaged over the handoff",
    "canary_cloze": "canaries, fill-in probes",
    "canary_chat": "canaries, question probes (this work)",
}
RUN_NAME = {
    "smol17_core": "SmolLM2-1.7B-Instruct, same model both sides",
    "qwen3_core": "Qwen3-1.7B, same model both sides",
    "qwen05_core": "Qwen2.5-0.5B-Instruct, same model both sides",
    "qwen15_prose_core": "Qwen2.5-1.5B-Instruct, notes written as prose",
    "qwen15_to_coder": "to Qwen2.5-Coder-1.5B-Instruct (fine-tuned sibling)",
    "qwen15_to_base": "to Qwen2.5-1.5B (the base model it was tuned from)",
    "qwen15_to_w8": "to itself with 8-bit weights",
    "qwen15_to_w4": "to itself with 4-bit weights",
}


TAG = {"qwen15_to_coder": "Coder", "qwen15_to_base": "Base", "qwen15_to_w8": "WEight", "qwen15_to_w4": "WFour",
       "qwen15_to_w3": "WThree", "smol17_core": "Smol", "qwen05_core": "Half", "qwen15_prose_core": "Prose", "qwen3_core": "QThree"}


def pct(x, d=0):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{100 * x:.{d}f}"


def ci(v, d=0):
    return f"{pct(v[0], d)} ({pct(v[1], d)}-{pct(v[2], d)})"


def cosf(x):
    """a cosine similarity with four decimals; a value just under 1 is never shown as 1"""
    if x is None:
        return "n/a"
    t = f"{x:.4f}"
    return "0.9999" if t == "1.0000" and x < 1 else t


def tex(s):
    return s.replace("%", r"\%").replace("_", r"\_").replace("&", r"\&")


def save(fig, name):
    # no creation date in the files: the figures are then byte-for-byte reproducible
    fig.savefig(os.path.join(FIGS, name + ".pdf"), metadata={"CreationDate": None})
    fig.savefig(os.path.join(FIGS, name + ".png"), dpi=200, metadata={"Software": None})
    plt.close(fig)


# ---------------------------------------------------------------- figures
def fig_track(S):
    c = S["conditions"]
    x = np.array([d["acc"][0] for d in c]) * 100
    chat = np.array([d["chat"][0] for d in c]) * 100
    cloze = np.array([d["cloze"][0] for d in c]) * 100
    fig, ax = plt.subplots(figsize=(4.6, 4.3))
    ax.plot([0, 100], [0, 100], color=LIGHT, lw=1, zorder=1)
    ax.scatter(x, cloze, marker="^", s=34, facecolor="none", edgecolor=ORANGE, lw=1.3, label="fill-in probes", zorder=2)
    ax.scatter(x, chat, marker="o", s=34, color=TEAL, label="question probes", zorder=3)
    note = {("quant_head", 4): "4-bit, per-head scale", ("trunc_head", 1): "first token lost", ("noise", 0.03): "noise 0.03",
            ("quant_token", 4): "4-bit, per-token scale"}
    for d, yv in zip(c, cloze):
        key = (d["cond"], d["sev"])
        if key in note:
            ax.annotate(note[key], (d["acc"][0] * 100, yv), xytext=(6, -3), textcoords="offset points", fontsize=7, color=ORANGE)
    ax.set_xlabel("real questions answered correctly (%)")
    ax.set_ylabel("canary probes passed (%)")
    ax.set_xlim(-3, 103); ax.set_ylim(-3, 103); ax.set_aspect("equal")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    save(fig, "fig_track")


def fig_gate(S):
    c = [d for d in S["conditions"]]
    per = S["gates"]["canary_chat"]["per_condition"]
    rows = [(d["label"], per[f"{d['cond']}:{d['sev']}"]) for d in c]
    rows.sort(key=lambda r: r[1]["blind_acc"])
    fig, ax = plt.subplots(figsize=(6.6, 0.27 * len(rows) + 0.9))
    for y, (lab, g) in enumerate(rows):
        a, b = g["blind_acc"] * 100, g["e2e_acc"] * 100
        ax.plot([a, b], [y, y], color=LIGHT, lw=2, zorder=1)
        ax.scatter([a], [y], color=GREY, s=26, zorder=2)
        ax.scatter([b], [y], color=TEAL, s=26, zorder=3)
        ax.text(108, y, f"{g['coverage'] * 100:.0f}%", va="center", ha="right", fontsize=7, color=GREY)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=7.5)
    ax.set_xlim(-3, 109); ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel("real questions answered correctly (%), test split")
    ax.scatter([], [], color=GREY, s=26, label="no check")
    ax.scatter([], [], color=TEAL, s=26, label="canary check, text fallback")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=8)
    ax.text(108, len(rows) - 0.25, "handoffs\ntrusted", va="bottom", ha="right", fontsize=7, color=GREY)
    save(fig, "fig_gate")


def fig_misroute(S):
    m = S.get("misroute")
    if not m:
        return
    clean = next(d for d in S["conditions"] if d["cond"] == "clean")
    labels = ["right answer\n(access codes)", "answer from the\nother session", "receiver's own\nconfidence", "canary probes\npassed"]
    cl = [clean["acc_code"], 0.0, m["clean_conf_code"][0], clean["chat"][0]]
    mr = [m["acc_code"][0], m["other_session_answer_code"][0], m["conf_code"][0], m["chat_pass"][0]]
    x = np.arange(4); w = 0.36
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    b1 = ax.bar(x - w / 2, np.array(cl) * 100, w, color=TEAL, label="correct cache")
    b2 = ax.bar(x + w / 2, np.array(mr) * 100, w, color=ORANGE, label="cache of another session")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.0f}", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0, 114); ax.set_ylabel("%")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2)
    save(fig, "fig_misroute")


def fig_rules(S):
    order = ["blind", "cosine_0.5", "selfconf_answer", "selfconf_handoff", "canary_cloze", "canary_chat"]
    g = S["gates"]
    vals = [g[r]["failures"]["silent_err"] * 100 for r in order]
    lo = [g[r]["failures"]["silent_err_ci"][0] * 100 for r in order]
    hi = [g[r]["failures"]["silent_err_ci"][1] * 100 for r in order]
    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    y = np.arange(len(order))
    cols = [GREY, GREY, GREY, GREY, ORANGE, TEAL]
    ax.barh(y, vals, color=cols, height=0.62)
    ax.errorbar(vals, y, xerr=[np.array(vals) - lo, np.array(hi) - vals], fmt="none", ecolor=INK, lw=0.8, capsize=2)
    for yi, v in zip(y, hi):
        ax.text(v + 0.8, yi, f"{vals[yi]:.1f}", va="center", fontsize=7.5)
    ax.set_yticks(y); ax.set_yticklabels([RULE_NAME[r] for r in order], fontsize=7.5)
    ax.set_xlabel("wrong answers that were trusted (% of all answers, failure conditions, test split)")
    ax.set_xlim(0, max(hi) * 1.12)
    save(fig, "fig_rules")


# ---------------------------------------------------------------- tables
def table_conditions(S):
    per = S["gates"]["canary_chat"]["per_condition"]
    head = ["what happens to the cache", "real questions right", "question probes passed", "fill-in probes passed",
            "similarity", "confidence", "handoffs trusted", "right, with check + fallback"]
    rows = []
    for d in S["conditions"]:
        g = per[f"{d['cond']}:{d['sev']}"]
        rows.append([d["label"], ci(d["acc"]), ci(d["chat"]), pct(d["cloze"][0]),
                     cosf(d["fid"]), f"{d['conf']:.2f}", pct(g["coverage"]), pct(g["e2e_acc"])])
    return head, rows


def table_rules(S):
    order = ["blind", "cosine_0.5", "selfconf_answer", "selfconf_handoff", "canary_cloze", "canary_chat"]
    head = ["check", "clean handoffs trusted", "failed handoffs trusted", "wrong answers trusted (of all answers)",
            "wrong answers caught", "right, with text fallback", "ranking quality (AUROC)", "same, clean vs wrong session"]
    au = {"blind": None, "cosine_0.5": None, "selfconf_answer": "selfconf_answer", "selfconf_handoff": "selfconf_handoff",
          "canary_cloze": "canary_cloze_count", "canary_chat": "canary_chat_count"}
    rows = []
    for r in order:
        g = S["gates"][r]
        f = g["failures"]
        a = S["auroc"]["all"].get(au[r]) if au[r] else None
        m = S["auroc"]["clean_vs_misroute"].get(au[r]) if au[r] else None
        rows.append([RULE_NAME[r], pct(g["clean"]["coverage"]), pct(f["coverage"]),
                     f"{pct(f['silent_err'], 1)} ({pct(f['silent_err_ci'][0], 1)}-{pct(f['silent_err_ci'][1], 1)})",
                     pct(f["caught"]), f"{pct(f['e2e_acc'], 1)} ({pct(f['e2e_acc_ci'][0], 1)}-{pct(f['e2e_acc_ci'][1], 1)})",
                     "n/a" if a is None else f"{a[0]:.2f} ({a[1]:.2f}-{a[2]:.2f})",
                     "n/a" if m is None else f"{m[0]:.2f} ({m[1]:.2f}-{m[2]:.2f})"])
    return head, rows


def table_others(summary):
    head = ["run", "messages", "condition", "real questions right", "question probes passed", "handoffs trusted", "right, with check + fallback"]
    rows = []
    for name in RUN_NAME:
        o = summary["others"].get(name)
        if not o:
            continue
        for d in o["conditions"]:
            rows.append([RUN_NAME[name] + f" (pass mark {o['k_own']} of 9)", str(o["messages"]), d["label"], ci(d["acc"]), ci(d["chat"]),
                         pct(d["accepted"]), pct(d["e2e_acc"])])
    return head, rows


# the base model is left out of this table: it cannot do the task even from the text (see Table 3c and the report)
RECEIVERS = ["qwen15_to_coder", "qwen15_to_w8", "qwen15_to_w4"]
MODELS = ["qwen3_core", "smol17_core", "qwen05_core", "qwen15_prose_core"]
SHORT = {"qwen15_to_coder": "Qwen2.5-Coder-1.5B-Instruct (fine-tuned sibling)", "qwen15_to_base": "Qwen2.5-1.5B (base model)",
         "qwen15_to_w8": "the sender with 8-bit weights", "qwen15_to_w4": "the sender with 4-bit weights",
         "qwen3_core": "Qwen3-1.7B", "smol17_core": "SmolLM2-1.7B-Instruct", "qwen05_core": "Qwen2.5-0.5B-Instruct",
         "qwen15_prose_core": "Qwen2.5-1.5B-Instruct, prose notes"}


# larger models of the same family (experiments/run_larger.sh, one 16 GB GPU): the same twelve conditions, 30 messages
LARGER = ["qwen3b_core", "qwen3b_w4_core", "qwen7b_core", "qwen14b_core"]
SHORT.update({"qwen3b_core": "Qwen2.5-3B-Instruct", "qwen3b_w4_core": "Qwen2.5-3B-Instruct, 4-bit weights",
              "qwen7b_core": "Qwen2.5-7B-Instruct, 4-bit weights", "qwen14b_core": "Qwen2.5-14B-Instruct, 4-bit weights"})
TAG.update({"qwen3b_core": "BThree", "qwen3b_w4_core": "BThreeQ", "qwen7b_core": "BSeven", "qwen14b_core": "BFourteen"})
SCALE = [("3b", "Qwen2.5-3B-Instruct", "ScThree"), ("7b", "Qwen2.5-7B-Instruct, 4-bit weights", "ScSeven"),
         ("14b", "Qwen2.5-14B-Instruct, 4-bit weights", "ScFourteen")]


def table_larger(summary):
    """larger models, same model on both sides: one row per run, next to the main run on the same conditions"""
    head = ["model", "messages", "pass mark (of 9)", "clean: real questions right", "clean: question probes passed", "clean handoffs trusted",
            "failures: wrong and trusted, no check", "failures: wrong and trusted, with check", "failures: right, with check + fallback",
            "main run's pass mark instead: clean handoffs trusted", "main run's pass mark instead: wrong and trusted", "mean gap, probes vs real (points)"]
    rows = []
    S = summary["main"]
    k = S["rules"]["k_chat"]
    if S.get("core_subset"):
        c0 = next(d for d in S["conditions"] if d["cond"] == "clean")
        cs = S["core_subset"]
        rows.append(["Qwen2.5-1.5B-Instruct (main run, same conditions)", str(S["messages"]), str(k), ci(c0["acc"]), ci(c0["chat"]),
                     pct(S["gates"]["canary_chat"]["clean"]["coverage"]), pct(cs["failures_blind"]["silent_err"], 1),
                     pct(cs["failures"]["silent_err"], 1), pct(cs["failures"]["e2e_acc"], 1),
                     pct(S["gates"]["canary_chat"]["clean"]["coverage"]), pct(cs["failures"]["silent_err"], 1),
                     pct(cs["tracking_chat_mean_abs_gap"], 1)])
    for name in LARGER:
        o = summary["others"].get(name)
        if not o:
            continue
        cl = next(d for d in o["conditions"] if d["cond"] == "clean")
        rows.append([SHORT[name], str(o["messages"]), str(o["k_own"]), ci(cl["acc"]), ci(cl["chat"]), pct(o["clean"]["coverage"]),
                     pct(o["failures_blind"]["silent_err"], 1), pct(o["failures"]["silent_err"], 1), pct(o["failures"]["e2e_acc"], 1),
                     pct(o["clean_carried"]["coverage"]), pct(o["failures_carried"]["silent_err"], 1),
                     pct(o["tracking_chat_mean_abs_gap"], 1)])
    return head, rows if len(rows) > 1 else []


def table_scoring(summary):
    """two ways of scoring an answer: exact match, and the same ignoring capital letters"""
    head = ["run", "status questions right: exact match", "status questions right: ignoring capitals", "all real questions right: exact match",
            "all real questions right: ignoring capitals", "pass mark: exact match", "pass mark: ignoring capitals",
            "wrong and trusted with check: exact match", "wrong and trusted with check: ignoring capitals"]
    rows = []
    pairs = [("Qwen2.5-1.5B-Instruct (second run of the twelve conditions)", c["exact"], c["ignoring_capitals"])
             for c in summary.get("case_check", {}).values()]
    pairs += [(SHORT[n], summary["others_exact"][n], summary["others"][n]) for n in LARGER if n in summary.get("others_exact", {})]
    for name, x, f in pairs:
        cx = next(d for d in x["conditions"] if d["cond"] == "clean")
        cf = next(d for d in f["conditions"] if d["cond"] == "clean")
        rows.append([name, pct(x["clean_by_kind"]["status"]), pct(f["clean_by_kind"]["status"]), pct(cx["acc"][0]), pct(cf["acc"][0]),
                     str(x["k_own"]), str(f["k_own"]), pct(x["failures"]["silent_err"], 1), pct(f["failures"]["silent_err"], 1)])
    return head, rows


def validated(name):
    """False when the validation file written next to a run ends in FAIL"""
    p = os.path.join(RES, name + "_engine_check.txt")
    if not os.path.exists(p):
        return True
    lines = [x.strip() for x in open(p).read().splitlines() if x.strip()]
    return not (lines and lines[-1] == "FAIL")


SCALE_FAILS = [("misroute", "wrong session"), ("quant_head4", "naive 4-bit"), ("trunc_head1", "first token lost"),
               ("trunc_tail10", "last 10% lost")]


def table_scaling_larger(summary, tex=False):
    """longer notes on the larger models: one row per model and length.  For each failure, how many real questions the
    receiver still gets right from that cache, and how many of those handoffs the check trusts."""
    head = ["model", "records", "tokens", "clean: real right", "clean: trusted"]
    for _, label in SCALE_FAILS:
        head += [label + ": right / trusted"] if tex else [label + ": real right", label + ": trusted"]
    head += ["the four failures: wrong and trusted, no check", "the four failures: wrong and trusted, with check", "check / read"]
    rows = []
    for key, name, _ in SCALE:
        sc = (summary.get("scaling_larger") or {}).get(key)
        for d in (sc or {}).get("sizes", []):
            if "clean" not in d:
                continue
            g = lambda c, k: pct(d[c][k]) if c in d else "n/a"
            row = [name.replace("Qwen2.5-", "").replace("-Instruct", "") if tex else name, str(d["records"]), str(d["tokens"]),
                   g("clean", "acc"), g("clean", "trusted")]
            for c, _ in SCALE_FAILS:
                row += [g(c, "acc") + " / " + g(c, "trusted")] if tex else [g(c, "acc"), g(c, "trusted")]
            row += [pct(d["failures_blind"], 1) if "failures_blind" in d else "n/a",
                    pct(d["failures_silent"], 1) if "failures_silent" in d else "n/a", f"{d['check_over_read']:.2f}"]
            rows.append(row)
    return head, rows


def table_receivers(summary):
    """a different receiver reads the main model's cache: one row per receiver"""
    head = ["receiver", "messages", "pass mark (of 9)", "reads the text itself: real questions right", "from the sender's cache: real questions right",
            "from the sender's cache: question probes passed", "handoffs trusted", "right, with check + fallback"]
    rows = []
    for name in RECEIVERS:
        o = summary["others"].get(name)
        if not o:
            continue
        cc = {(d["cond"], d["sev"]): d for d in o["conditions"]}
        if ("direct", 0) not in cc:
            continue
        cl = cc[("clean", 0)]
        rows.append([SHORT[name], str(o["messages"]), str(o["k_own"]), ci(cc[("direct", 0)]["acc"]), ci(cl["acc"]), ci(cl["chat"]),
                     pct(cl["accepted"]), pct(cl["e2e_acc"])])
    return head, rows


def table_models(summary):
    """the same model on both sides, other models and another style of notes: one row per run"""
    head = ["run", "messages", "pass mark (of 9)", "clean: real questions right", "clean: question probes passed", "clean handoffs trusted",
            "failures: wrong and trusted, no check", "failures: wrong and trusted, with check", "failures: right, with check + fallback",
            "mean gap, probes vs real (points)"]
    rows = []
    S = summary["main"]
    if S.get("core_subset"):                      # the main run on the same conditions, for comparison
        c0 = next(d for d in S["conditions"] if d["cond"] == "clean")
        cs = S["core_subset"]
        rows.append(["Qwen2.5-1.5B-Instruct (main run, same conditions)", str(S["messages"]), str(S["rules"]["k_chat"]), ci(c0["acc"]),
                     ci(c0["chat"]), pct(S["gates"]["canary_chat"]["clean"]["coverage"]), pct(cs["failures_blind"]["silent_err"], 1),
                     pct(cs["failures"]["silent_err"], 1), pct(cs["failures"]["e2e_acc"], 1), pct(cs["tracking_chat_mean_abs_gap"], 1)])
    for name in MODELS:
        o = summary["others"].get(name)
        if not o:
            continue
        cc = {(d["cond"], d["sev"]): d for d in o["conditions"]}
        cl = cc[("clean", 0)]
        rows.append([SHORT[name], str(o["messages"]), str(o["k_own"]), ci(cl["acc"]), ci(cl["chat"]), pct(o["clean"]["coverage"]),
                     pct(o["failures_blind"]["silent_err"], 1), pct(o["failures"]["silent_err"], 1), pct(o["failures"]["e2e_acc"], 1),
                     pct(o["tracking_chat_mean_abs_gap"], 1)])
    return head, rows


def table_kinds(S):
    kinds = ["code", "status", "reverse"]
    names = {"code": "code of a unit", "status": "status of a unit", "reverse": "unit with a code"}
    head = ["canary probes about"] + ["real: " + names[k] for k in kinds]
    rows = [[names[a]] + [pct(S["kind_gap"][f"{a}>{b}"], 1) for b in kinds] for a in kinds]
    return head, rows


def table_positions(S):
    want = [("clean", 0), ("trunc_tail", 0.1), ("trunc_tail", 0.3), ("trunc_tail", 0.5), ("trunc_head", 1), ("trunc_head", 0.1),
            ("drop_tokens", 0.1), ("drop_tokens", 0.3)]
    c = {(d["cond"], d["sev"]): d for d in S["conditions"]}
    head = ["cache condition", "canary at the start", "canary in the middle", "canary at the end", "real questions right"]
    rows = [[c[k]["label"], pct(c[k]["chat_head"]), pct(c[k]["chat_middle"]), pct(c[k]["chat_tail"]), pct(c[k]["acc"][0])] for k in want if k in c]
    return head, rows


def table_scaling(sc):
    head = ["records", "tokens", "clean: real right", "clean: probes passed", "clean: trusted", "wrong session: trusted", "naive 4-bit: trusted",
            "first token lost: trusted", "last 10% lost: trusted", "read (ms)", "check (ms)", "check / read"]
    rows = []
    for d in (sc or {}).get("sizes", []):
        g = lambda c, k: pct(d[c][k]) if c in d else "n/a"
        rows.append([str(d["records"]), str(d["tokens"]), g("clean", "acc"), g("clean", "chat"), g("clean", "trusted"), g("misroute", "trusted"),
                     g("quant_head4", "trusted"), g("trunc_head1", "trusted"), g("trunc_tail10", "trusted"),
                     f"{1000 * d['t_read']:.0f}", f"{1000 * d['t_chat']:.0f}", f"{d['check_over_read']:.2f}"])
    return head, rows


def st(*parts):
    """a header cell on two lines, for the LaTeX tables"""
    return r"\shortstack{" + r"\\".join(parts) + "}"


RULE_SHORT = {"blind": "no check", "cosine_0.5": "cosine similarity, at least 0.5", "selfconf_answer": "confidence, answer by answer",
              "selfconf_handoff": "confidence, averaged over a handoff", "canary_cloze": "canaries, fill-in probes",
              "canary_chat": "canaries, question probes (this work)"}


def md(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def latex(head, rows, spec):
    out = [r"\begin{tabular}{" + spec + "}", r"\toprule", " & ".join(tex(h) for h in head) + r" \\", r"\midrule"]
    out += [" & ".join(tex(c) for c in r) + r" \\" for r in rows]
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def readme_block(summary, N, t2):
    """the results section of the README, written from the numbers"""
    S = summary["main"]
    L = ["## What the experiments show", "",
         "![Wrong answers that were trusted, by check](paper/figs/fig_rules.png)", "",
         f"{N['Messages']} fresh messages x {N['Conds']} cache conditions on Qwen2.5-1.5B-Instruct, on one laptop. Thresholds were set on "
         f"clean handoffs only ({N['Cal']} messages); numbers that depend on a threshold come from the other {N['Test']} messages.", ""]
    L.append(f"- **The check tracks what the receiver can really do.** Across all {N['Conds']} conditions, the share of canary questions "
             f"answered correctly stays within {N['TrackChatGap']} points, on average, of the share of real questions answered correctly "
             f"(correlation {N['TrackChatR']}).")
    L.append(f"- **It stops most silent errors.** After a failed handoff, {N['BlindSilent']}% of all answers are wrong if the memory is simply "
             f"trusted. With the check and a fallback to text, {N['CanarySilent']}% are wrong and trusted, and {N['CanaryEtoE']}% of answers are "
             f"right instead of {N['BlindAcc']}%. {N['CleanTrusted']}% of clean handoffs still pass.")
    if "MisOther" in N:
        L.append(f"- **A memory from the wrong session gives confident wrong answers.** The receiver returns the *other* session's access code in "
                 f"{N['MisOther']}% of look-ups, with confidence {N['MisConfCode']} (with the right memory: {N['CleanConfCode']}). "
                 f"The check lets {N['CanaryMisrouteTrusted']}% of such handoffs through.")
    L.append(f"- **How the check asks matters.** A cheaper fill-in style of check passes {N['QHeadCloze']}% of the time on a memory that answers "
             f"{N['QHeadAcc']}% of real questions (naive 4-bit compression), and {N['FirstTokCloze']}% of the time when the first token was lost "
             f"and {N['FirstTokAcc']}% of real questions are answered.")
    L.append(f"- **\"Numerically close\" is not enough.** A memory with cosine similarity {N['NoiseCos']} to the original answers "
             f"{N['NoiseAcc']}% of real questions (noise); one at {N['KiviFourCos']} answers {N['KiviFourAcc']}% (careful 4-bit compression).")
    if "CoderClean" in N:
        L.append(f"- **An intact memory can still be unreadable.** A fine-tuned sibling of the sender (Qwen2.5-Coder) answers {N['CoderClean']}% "
                 f"of real questions from the sender's memory and {N['CoderDirect']}% from the text. A checksum would accept that handoff; "
                 f"the canaries reject it.")
    if "QThreeClean" in N:
        L.append(f"- **It carries over to a newer model.** Qwen3-1.7B, over eleven kinds of failure: wrong and trusted answers fall from "
                 f"{N['QThreeBlindSilent']}% to {N['QThreeSilent']}%.")
    if all(k in N for k in ("BThreeSilentCarried", "BSevenSilentCarried", "BFourteenSilentCarried")):
        L.append(f"- **It also held on three larger models, in short runs.** Qwen2.5-Instruct with 3, 7 and 14 billion parameters, "
                 f"{N['LargerMessages']} messages each, one model family, over the same eleven kinds of failure (run on a free Colab GPU; "
                 f"the 7B and 14B models only with 4-bit weights). With the pass mark of the small model ({N['K']} of 9) used as it is, wrong "
                 f"and trusted answers fall from {N['BThreeBlindSilent']}% to {N['BThreeSilentCarried']}% (3B), from "
                 f"{N['BSevenBlindSilent']}% to {N['BSevenSilentCarried']}% (7B) and from {N['BFourteenBlindSilent']}% to "
                 f"{N['BFourteenSilentCarried']}% (14B)"
                 + (", and every clean handoff passes" if N["LargerCleanTrustedCarriedLo"] == "100"
                    else f", and at least {N['LargerCleanTrustedCarriedLo']}% of clean handoffs pass")
                 + (f"; the small model on the same eleven kinds: {N['CoreBlindSilent']}% to {N['CoreSilent']}%. " if "CoreSilent" in N else ". ")
                 + f"A pass mark set again on {N['LargerCal']} messages of each model gives {N['BThreeSilent']}%, {N['BSevenSilent']}% and "
                 f"{N['BFourteenSilent']}%, but for the 3B model it comes out as {N['BThreeK']} of 9 and only {N['BThreeCleanTrusted']}% of its "
                 f"clean handoffs then pass. Larger models shrug off some kinds of damage that ruin the small one, and the check then "
                 f"simply lets those handoffs through. A memory from the wrong session still fools every size: the 7B and 14B models return "
                 f"the other session's code in {N['BSevenMisOther']}% and {N['BFourteenMisOther']}% of look-ups.")
    if "BSevenCleanStatusExact" in N:
        L.append(f"- **How answers are compared matters too.** The 7B and 14B models write one-word answers with a capital letter (\"Amber\" "
                 f"for \"amber\"). Scored by exact match, the 7B model seemed to get {N['BSevenCleanStatusExact']}% of status questions right; "
                 f"ignoring capital letters it gets {N['BSevenCleanStatus']}%. Since version 0.2.0 the check ignores capital letters, and "
                 f"every answer is recorded both ways. The results for the small models are exact-match, as first published"
                 + (f"; a second run of the small model, scored both ways, changes little (wrong and trusted with the check: "
                    f"{N['CaseSilentExact']}% by exact match, {N['CaseSilentFold']}% ignoring capital letters)." if "CaseSilentExact" in N else "."))
    if all(k in N for k in ("SmolClean", "HalfClean", "ProseClean")):
        L.append(f"- **It is only as sharp as the receiver is reliable.** Where the receiver struggles with the task even on a perfect handoff "
                 f"(the same model with notes written as prose: {N['ProseClean']}% right; Qwen2.5-0.5B: {N['HalfClean']}%; SmolLM2-1.7B: "
                 f"{N['SmolClean']}%), the pass mark has to be lower and more errors get through: {N['ProseSilent']}%, {N['HalfSilent']}% and "
                 f"{N['SmolSilent']}% of answers are wrong and trusted, against {N['ProseBlindSilent']}%, {N['HalfBlindSilent']}% and "
                 f"{N['SmolBlindSilent']}% with no check.")
    price = ""
    if "WithCanary" in N:
        price = (f"Three canaries among twelve records change the accuracy of a clean handoff from {N['WithoutCanary']}% to {N['WithCanary']}% "
                 f"for this small model ({N['CanaryCost']} points, 95% interval {N['CanaryCostLo']} to {N['CanaryCostHi']}). ")
    if "ScaleBigRatio" in N:
        price += (f"The check is nine short questions: for {N['ScaleSmallTok']}-token notes it takes {N['ScaleSmallRatio']} times as long "
                  f"as reading the notes again, for {N['ScaleBigTok']}-token notes {N['ScaleBigRatio']} times. But at that length this small "
                  f"model answers only {N['ScaleBigAcc']}% of real questions even from a perfect handoff, so for the small model the check "
                  f"is never both cheap and useful.")
    if price:
        L.append("- **The price.** " + price)
    if "ScCommonTok" in N:
        t = (f"- **On long notes, with larger models, the check is cheap and still works.** For notes of {N['ScCommonTok']} tokens the nine "
             f"questions take {N['ScThreeCRatio']} (3B), {N['ScSevenCRatio']} (7B) and {N['ScFourteenCRatio']} (14B) of the time of "
             f"reading the notes again. The three models still read notes of that length ({N['ScThreeCAcc']}%, {N['ScSevenCAcc']}% and "
             f"{N['ScFourteenCAcc']}% of real questions right from a clean handoff; the small model: {N['ScaleBigAcc']}% already at "
             f"{N['ScaleBigTok']} tokens), "
             + ("every clean handoff passes" if N["ScCleanAll"] == "yes" else "most clean handoffs pass")
             + f", and over four kinds of failure wrong and trusted answers fall from {N['ScThreeCBlind']}% to {N['ScThreeCSilent']}% "
             f"(3B), from {N['ScSevenCBlind']}% to {N['ScSevenCSilent']}% (7B) and from {N['ScFourteenCBlind']}% to "
             f"{N['ScFourteenCSilent']}% (14B). This is a small run: {N['ScFourteenN']} messages per length, on a shared cloud GPU.")
        if "ScFourteenQHeadSilentHi" in N and float(N["ScFourteenQHeadSilentHi"]) >= 5:
            passes = ("passes every check" if N["ScFourteenQHeadTrLo"] == "100" else
                      f"passes {N['ScFourteenQHeadTrLo']}-{N['ScFourteenQHeadTrHi']}% of checks")
            t += (f" It also shows a gap: one kind of mild damage (naive 4-bit compression of the memory) {passes} on the 14B "
                  f"model, and up to {N['ScFourteenQHeadSilentHi']}% of the answers from it are wrong and trusted. Three planted records "
                  f"are too few for long notes.")
        L.append(t)
    L += ["", "The checks compared. Where a check has a threshold, it is set so that each trusts the same share of clean calibration "
          "handoffs. The similarity check is counted as rejecting a handoff whenever similarity cannot be computed, which flatters it.", ""]
    head = ["check", "clean handoffs trusted", "wrong answers trusted (% of all answers)", "right, with text fallback (%)"]
    L.append(md(head, [[r[0], r[1], r[3], r[5]] for r in t2[1]]))
    L += ["", "![What the check does, one row per thing that can go wrong](paper/figs/fig_gate.png)", "",
          "Each row is one thing that can happen to the memory on the way. Grey: real questions answered correctly when the memory is "
          "simply trusted. Green: the same with the check and a fallback to text. The column on the right is the share of handoffs "
          "the check trusted."]
    L += ["", "![Canary pass rate against real accuracy, one point per condition](paper/figs/fig_track.png)", "",
          "Each point is one cache condition. Filled circles (the check as designed) lie near the diagonal. Triangles (the cheaper fill-in "
          "style) pass on several memories that cannot answer questions.", ""]
    L += ["### 日本語の要約", "",
          "AIエージェント同士は、文章の代わりに「作業メモリ」（KVキャッシュ）をそのまま渡して仕事を引き継ぐことができます。"
          "ところが、別のセッションのメモリが届いたり、圧縮しすぎたりしても、受け取った側のモデルは普段どおり自信を持って答えてしまい、"
          "間違いに誰も気づけません。", "",
          "handoff-canary は、そのための小さな確認の仕組みです。送り手は、受け手があらかじめ答えを知っている記録（カナリア）を数件まぜてから読みます。"
          "受け手は本番の質問をする前に、本番と同じ聞き方でカナリアについて質問します。正しく答えられればメモリを使い、答えられなければ文章を読み直します。"
          "追加の学習も、モデルの変更も、元のメモリとの比較も要りません。", "",
          f"Qwen2.5-1.5B-Instruct での実験（{N['Messages']}メッセージ × {N['Conds']}条件）では、引き継ぎに失敗したときに気づかれないまま信用される誤答が、"
          f"全回答の {N['BlindSilent']}% から {N['CanarySilent']}% に減りました。"
          "受け手のモデル自体がこの課題を苦手とする場合は、効果が小さくなります。"]
    if all(k in N for k in ("BThreeSilentCarried", "BSevenSilentCarried", "BFourteenSilentCarried")):
        L[-1] += (f"より大きなモデル（Qwen2.5-Instruct の 3B・7B・14B、各{N['LargerMessages']}メッセージ）でも同じ傾向で、"
                  f"{N['LargerBlindLo']}〜{N['LargerBlindHi']}% から {N['LargerSilentCarriedLo']}〜{N['LargerSilentCarriedHi']}% に減りました。")
    L[-1] += "単純な検索課題での結果であり、限界は下の「Limits」と報告書にまとめています。"
    L.append("")
    return "\n".join(L)


def write_all(summary, main_run, runs, rules, test):
    S = summary["main"]
    os.makedirs(FIGS, exist_ok=True)
    fig_track(S); fig_gate(S); fig_misroute(S); fig_rules(S)

    t1, t2, t3 = table_conditions(S), table_rules(S), table_others(summary)
    t4, t5, t6 = table_kinds(S), table_positions(S), table_scaling(summary.get("scaling"))
    t7, t8 = table_receivers(summary), table_models(summary)
    t9, t10, t11 = table_larger(summary), table_scoring(summary), table_scaling_larger(summary)
    with open(os.path.join(RES, "tables.md"), "w") as f:
        f.write("<!-- made by experiments/analyze.py; do not edit by hand -->\n\n")
        f.write(f"### Table 1. Every condition, main run ({S['messages']} messages; percentages, with 95% intervals in brackets where given; "
                f"the last two columns are for the {S['test']} test messages)\n\n")
        f.write(md(*t1) + "\n\n")
        f.write(f"### Table 2. The checks compared (test split: {S['test']} messages x {len(S['conditions']) - 1} failure conditions)\n\n")
        f.write(md(*t2) + "\n\n")
        note = ("Each run sets its own pass mark on the first third of its messages (healthy handoffs only). The columns about "
                "trust and fallback are for the remaining two thirds; accuracy and probe columns are for all messages.")
        if t7[1]:
            f.write("### Table 3a. Another receiver reads the cache of Qwen2.5-1.5B-Instruct\n\n" + note + "\n\n" + md(*t7) + "\n\n")
        if t8[1]:
            f.write("### Table 3b. Other models and another style of notes, same model on both sides\n\n" + note + "\n\n" + md(*t8) + "\n\n")
        if t3[1]:
            f.write("### Table 3c. The shorter runs, condition by condition\n\n" + note + "\n\n" + md(*t3) + "\n\n")
        f.write("### Table 4. Kinds of question: mean gap (points) between canary probes of one kind (rows) and real questions of one kind (columns)\n\n" + md(*t4) + "\n\n")
        f.write("### Table 5. Where the canaries sit: share of question probes passed, by position of the canary\n\n" + md(*t5) + "\n\n")
        if t6[1]:
            f.write("### Table 6. Longer notes: does the check still work, and what does it cost next to re-reading?\n\n" + md(*t6) + "\n\n")
        if t9[1]:
            f.write("### Table 7. Larger models of the same family, same model on both sides (twelve conditions; answers scored ignoring "
                    "capital letters, except the main run, which is exact match)\n\n" + note + "\n\n" + md(*t9) + "\n\n")
        if t10[1]:
            f.write("### Table 8. Two ways of scoring an answer (clean handoffs for the first four columns; the pass mark is set again "
                    "under each way of scoring)\n\n" + md(*t10) + "\n\n")
        if t11[1]:
            f.write("### Table 9. Longer notes on the larger models (pass mark of the main run; answers scored ignoring capital letters)"
                    "\n\nFor each failure: the share of real questions the receiver still gets right from that cache, and the share of "
                    "those handoffs the check trusts. *wrong and trusted* is the share of all answers over the four failures. "
                    "*check / read*: time of the nine question probes divided by the time for the receiver to read the notes itself."
                    "\n\n" + md(*t11) + "\n")
    tp = os.path.join(RES, "tables.md")
    text = open(tp).read().rstrip("\n") + "\n"          # one newline at the end, whichever table was the last
    open(tp, "w").write(text)
    with open(os.path.join(PAPER, "tab_kinds.tex"), "w") as f:
        f.write(latex(["canary probes about", "real: code", "real: status", "real: unit with a code"], t4[1], "lrrr"))
    with open(os.path.join(PAPER, "tab_positions.tex"), "w") as f:
        f.write(latex(["cache condition", "start", "middle", "end", "real right"], t5[1], "lrrrr"))
    with open(os.path.join(PAPER, "tab_scaling.tex"), "w") as f:
        body = latex(["records", "tokens", st("real", "right"), st("probes", "passed"), "trusted", st("wrong", "session"),
                      st("naive", "4-bit"), st("first token", "lost"), st("last 10%", "lost"), st("read", "(ms)"), st("check", "(ms)"),
                      st("check /", "read")], t6[1], "rrrrrrrrrrrr")
        group = (r"\toprule" + "\n" + r" & & \multicolumn{3}{c}{clean handoff} & \multicolumn{4}{c}{failed handoff: trusted} & "
                 r"\multicolumn{3}{c}{time} \\" + "\n" + r"\cmidrule(lr){3-5}\cmidrule(lr){6-9}\cmidrule(lr){10-12}")
        f.write(body.replace(r"\toprule", group, 1))
    short1 = ["cache condition", "real right", "probes passed", "fill-in", "cosine", "conf.", "trusted", "checked"]
    with open(os.path.join(PAPER, "tab_conditions.tex"), "w") as f:
        f.write(latex(short1, t1[1], "lrrrrrrr"))
    short2 = ["check", st("clean", "trusted"), st("failed", "trusted"), st("wrong and", "trusted"), st("right with", "fallback"),
              st("AUROC,", "all"), st("AUROC,", "wrong session")]
    order = ["blind", "cosine_0.5", "selfconf_answer", "selfconf_handoff", "canary_cloze", "canary_chat"]
    with open(os.path.join(PAPER, "tab_rules.tex"), "w") as f:
        f.write(latex(short2, [[RULE_SHORT[o]] + r[1:4] + r[5:] for o, r in zip(order, t2[1])], "lrrrrrr"))
    with open(os.path.join(PAPER, "tab_receivers.tex"), "w") as f:
        f.write(latex(["receiver", "$n$", st("pass", "mark"), st("from text:", "right"), st("from cache:", "right"),
                       st("from cache:", "probes passed"), "trusted", "checked"], t7[1], "lrrrrrrr"))
    with open(os.path.join(PAPER, "tab_models.tex"), "w") as f:
        body = latex(["run", "$n$", st("pass", "mark"), st("real", "right"), st("probes", "passed"), "trusted", st("no", "check"),
                      st("with", "check"), st("right with", "fallback"), "gap"], t8[1], "lrrrrrrrrr")
        group = (r"\toprule" + "\n" + r" & & & \multicolumn{3}{c}{clean handoff} & \multicolumn{2}{c}{wrong and trusted} & & \\" + "\n"
                 + r"\cmidrule(lr){4-6}\cmidrule(lr){7-8}")
        f.write(body.replace(r"\toprule", group, 1))

    with open(os.path.join(PAPER, "tab_larger.tex"), "w") as f:
        body = latex(["model", "$n$", st("pass", "mark"), st("real", "right"), st("probes", "passed"), "trusted", st("no", "check"),
                      st("with", "check"), st("right with", "fallback"), st("clean", "trusted"), st("wrong and", "trusted"), "gap"],
                     t9[1], "lrrrrrrrrrrr")
        group = (r"\toprule" + "\n" + r" & & & \multicolumn{3}{c}{clean handoff} & \multicolumn{2}{c}{wrong and trusted} & & "
                 r"\multicolumn{2}{c}{pass mark of the main run} & \\" + "\n" + r"\cmidrule(lr){4-6}\cmidrule(lr){7-8}\cmidrule(lr){10-11}")
        f.write(body.replace(r"\toprule", group, 1))
    with open(os.path.join(PAPER, "tab_scoring.tex"), "w") as f:
        body = latex(["run", "exact", st("ignoring", "capitals"), "exact", st("ignoring", "capitals"), "exact", st("ignoring", "capitals"),
                      "exact", st("ignoring", "capitals")], t10[1], "lrrrrrrrr")
        group = (r"\toprule" + "\n" + r" & \multicolumn{2}{c}{status questions right} & \multicolumn{2}{c}{all real questions right} & "
                 r"\multicolumn{2}{c}{pass mark} & \multicolumn{2}{c}{wrong and trusted} \\" + "\n"
                 + r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}")
        f.write(body.replace(r"\toprule", group, 1))
    with open(os.path.join(PAPER, "tab_scaling_larger.tex"), "w") as f:
        body = latex(["model", "records", "tokens", st("real", "right"), "trusted"] + [st(*lab.rsplit(" ", 1)) for _, lab in SCALE_FAILS]
                     + [st("no", "check"), st("with", "check"), st("check /", "read")], table_scaling_larger(summary, tex=True)[1],
                     "lrrrrrrrrrrr")
        group = (r"\toprule" + "\n" + r" & & & \multicolumn{2}{c}{clean handoff} & \multicolumn{4}{c}{failed handoff: real right / trusted} & "
                 r"\multicolumn{2}{c}{wrong and trusted} & \\" + "\n" + r"\cmidrule(lr){4-5}\cmidrule(lr){6-9}\cmidrule(lr){10-11}")
        f.write(body.replace(r"\toprule", group, 1))

    # ---- numbers quoted in the text
    N = {}
    c = {(d["cond"], d["sev"]): d for d in S["conditions"]}
    g = S["gates"]
    N["Messages"], N["Cal"], N["Test"] = S["messages"], S["calibration"], S["test"]
    N["Conds"] = len(S["conditions"]); N["FailConds"] = len(S["conditions"]) - 1
    N["Prefix"] = S["prefix_tokens"]
    N["K"] = S["rules"]["k_chat"]
    N["CleanAcc"] = pct(c[("clean", 0)]["acc"][0]); N["CleanChat"] = pct(c[("clean", 0)]["chat"][0])
    N["CleanTrusted"] = pct(g["canary_chat"]["clean"]["coverage"])
    for rule, tag in (("blind", "Blind"), ("canary_chat", "Canary"), ("canary_cloze", "Cloze"), ("selfconf_handoff", "ConfH"),
                      ("selfconf_answer", "ConfA"), ("cosine_0.5", "Cos")):
        f = g[rule]["failures"]
        N[tag + "Silent"] = pct(f["silent_err"], 1); N[tag + "Caught"] = pct(f["caught"]); N[tag + "EtoE"] = pct(f["e2e_acc"], 1)
        N[tag + "Trusted"] = pct(f["coverage"]); N[tag + "TrustedAcc"] = pct(f["trusted_acc"])
        N[tag + "MisrouteTrusted"] = pct(g[rule]["misroute"]["coverage"])
        if g[rule].get("hurt"):
            N[tag + "HurtSilent"] = pct(g[rule]["hurt"]["silent_err"], 1); N[tag + "HurtEtoE"] = pct(g[rule]["hurt"]["e2e_acc"], 1)
    N["BlindAcc"] = pct(g["blind"]["failures"]["blind_acc"], 1)
    N["TextAcc"] = pct(g["blind"]["failures"]["text_acc"], 1)
    tr = S["tracking"]
    N["TrackChatR"] = f"{tr['chat']['pearson'][0]:.2f}"; N["TrackClozeR"] = f"{tr['cloze']['pearson'][0]:.2f}"
    N["TrackChatGap"] = pct(tr["chat"]["mean_abs_gap"][0], 1); N["TrackClozeGap"] = pct(tr["cloze"]["mean_abs_gap"][0], 1)
    N["TrackChatOver"] = pct(tr["chat"]["max_overestimate"][0]); N["TrackClozeOver"] = pct(tr["cloze"]["max_overestimate"][0])
    for sig, tag in (("canary_chat_count", "Canary"), ("canary_cloze_count", "Cloze"), ("selfconf_answer", "ConfA"), ("selfconf_handoff", "ConfH")):
        N["Auc" + tag] = f"{S['auroc']['all'][sig][0]:.2f}"
        N["AucMis" + tag] = f"{S['auroc']['clean_vs_misroute'][sig][0]:.2f}"
    N["AucFidCos"] = f"{S['auroc']['with_fidelity']['cosine'][0]:.2f}"; N["AucFidCanary"] = f"{S['auroc']['with_fidelity']['canary_chat_count'][0]:.2f}"
    if "misroute" in S:
        m = S["misroute"]
        N["MisAccCode"] = pct(m["acc_code"][0]); N["MisOther"] = pct(m["other_session_answer_code"][0])
        N["MisConfCode"] = f"{m['conf_code'][0]:.3f}"; N["CleanConfCode"] = f"{m['clean_conf_code'][0]:.3f}"
        N["MisChat"] = pct(m["chat_pass"][0]); N["MisAcc"] = pct(m["acc"][0])
    if "canary_side_effect" in S:
        e = S["canary_side_effect"]
        N["WithCanary"] = pct(e["with"][0], 1); N["WithoutCanary"] = pct(e["without"][0], 1)
        N["CanaryCost"] = f"{100 * e['difference'][0]:+.1f}"; N["CanaryCostLo"] = f"{100 * e['difference'][1]:+.1f}"; N["CanaryCostHi"] = f"{100 * e['difference'][2]:+.1f}"
    for key, tag in ((("quant_head", 4), "QHead"), (("trunc_head", 1), "FirstTok"), (("noise", 0.03), "Noise"), (("quant_kivi", 4), "KiviFour"),
                     (("quant_kivi", 2), "KiviTwo"), (("drop_top", 1), "TopOne"), (("quant_token", 4), "QTok"), (("norelay", 0), "NoRelay")):
        if key in c:
            d = c[key]
            N[tag + "Acc"] = pct(d["acc"][0]); N[tag + "Chat"] = pct(d["chat"][0]); N[tag + "Cloze"] = pct(d["cloze"][0])
            N[tag + "Cos"] = cosf(d["fid"])
            N[tag + "StatusAcc"] = pct(d["acc_status"]); N[tag + "StatusChat"] = pct(d["chat_status"])
            N[tag + "CodeAcc"] = pct(d["acc_code"]); N[tag + "CodeChat"] = pct(d["chat_code"])
    t = S.get("timing")
    if t:
        N["TPrefill"] = f"{1000 * t['prefill_s']:.0f}"; N["TChat"] = f"{1000 * t['check_chat_s']:.0f}"
        N["TCloze"] = f"{1000 * t['check_cloze_s']:.0f}"; N["TAnswer"] = f"{1000 * t['one_answer_s']:.0f}"
        N["ChatTokens"] = f"{t['chat_tokens']:.0f}"; N["ClozeTokens"] = f"{t['cloze_tokens']:.0f}"
        N["CacheMB"] = f"{t['bytes16'] / 1e6:.1f}"; N["TextBytes"] = f"{t['text_bytes']:.0f}"
        N["PNoCanary"] = f"{t['P_nocanary']:.0f}"
    for name, o in summary["others"].items():
        tag = TAG.get(name)
        if not tag:
            continue
        cc = {(d["cond"], d["sev"]): d for d in o["conditions"]}
        N[tag + "N"] = o["messages"]; N[tag + "K"] = o["k_own"]; N[tag + "Test"] = o["test"]
        N[tag + "Clean"] = pct(cc[("clean", 0)]["acc"][0]); N[tag + "CleanChat"] = pct(cc[("clean", 0)]["chat"][0])
        if ("direct", 0) in cc:
            N[tag + "Direct"] = pct(cc[("direct", 0)]["acc"][0]); N[tag + "DirectChat"] = pct(cc[("direct", 0)]["chat"][0])
            N[tag + "DirectTrusted"] = pct(cc[("direct", 0)]["accepted"])
        N[tag + "CleanTrusted"] = pct(o["clean"]["coverage"]); N[tag + "CleanTrustedCarried"] = pct(o["clean_carried"]["coverage"])
        N[tag + "Silent"] = pct(o["failures"]["silent_err"], 1); N[tag + "BlindSilent"] = pct(o["failures_blind"]["silent_err"], 1)
        N[tag + "EtoE"] = pct(o["failures"]["e2e_acc"], 1); N[tag + "BlindAcc"] = pct(o["failures"]["blind_acc"], 1)
        N[tag + "Gap"] = pct(o["tracking_chat_mean_abs_gap"], 1); N[tag + "R"] = f"{o['tracking_chat_pearson']:.2f}"
        if "hurt" in o:
            N[tag + "HurtN"] = len(o["hurt"])
        if ("misroute", 0) in cc:
            N[tag + "MisTrusted"] = pct(cc[("misroute", 0)]["accepted"]); N[tag + "MisAcc"] = pct(cc[("misroute", 0)]["acc"][0])
        if ("noise", 0.03) in cc:
            N[tag + "NoiseAcc"] = pct(cc[("noise", 0.03)]["acc"][0])
        if ("quant_kivi", 4) in cc:
            N[tag + "KiviFourAcc"] = pct(cc[("quant_kivi", 4)]["acc"][0])
        if name in LARGER:
            N[tag + "SilentCarried"] = pct(o["failures_carried"]["silent_err"], 1); N[tag + "EtoECarried"] = pct(o["failures_carried"]["e2e_acc"], 1)
            N[tag + "Caught"] = pct(o["failures"]["caught"]); N[tag + "CaughtCarried"] = pct(o["failures_carried"]["caught"])
            N[tag + "CleanStatus"] = pct(o["clean_by_kind"]["status"])
            if "misroute_other_session_answer_code" in o:
                N[tag + "MisOther"] = pct(o["misroute_other_session_answer_code"])
            if ("misroute", 0) in cc:
                N[tag + "MisConf"] = f"{cc[('misroute', 0)]['conf']:.3f}"; N[tag + "CleanConf"] = f"{cc[('clean', 0)]['conf']:.3f}"
                N[tag + "MisTrustedCarried"] = pct(cc[("misroute", 0)]["accepted_carried"])
            for key, t2g in ((("trunc_head", 1), "FirstTok"), (("quant_head", 4), "QHead"), (("quant_kivi", 4), "KiviFour"),
                             (("quant_kivi", 2), "KiviTwo"), (("drop_tokens", 0.1), "Drop"), (("trunc_tail", 0.3), "Tail"),
                             (("noise", 0.03), "Noise"), (("drop_top", 1), "TopOne")):
                if key in cc:
                    N[tag + t2g + "Acc"] = pct(cc[key]["acc"][0]); N[tag + t2g + "Chat"] = pct(cc[key]["chat"][0])
                    N[tag + t2g + "Cloze"] = pct(cc[key]["cloze"][0])
                    N[tag + t2g + "Trusted"] = pct(cc[key]["accepted"]); N[tag + t2g + "Silent"] = pct(cc[key]["silent_err"], 1)
            x = summary.get("others_exact", {}).get(name)
            if x:
                cx = next(d for d in x["conditions"] if d["cond"] == "clean")
                N[tag + "CleanExact"] = pct(cx["acc"][0]); N[tag + "CleanStatusExact"] = pct(x["clean_by_kind"]["status"])
                N[tag + "KExact"] = x["k_own"]; N[tag + "SilentExact"] = pct(x["failures"]["silent_err"], 1)
                N[tag + "CleanChatExact"] = pct(cx["chat"][0])
    allbig = [summary["others"][n] for n in LARGER if n in summary["others"]]
    # ranges quoted in the text are over the runs whose validation passed; the others are in the tables and named in the text
    big = [summary["others"][n] for n in LARGER if n in summary["others"] and validated(n)]
    if big:
        N["LargerTorch"] = big[0]["meta"]["torch"].split("+")[0]; N["LargerTransformers"] = big[0]["meta"]["transformers"]
        cl = [next(d for d in o["conditions"] if d["cond"] == "clean")["acc"][0] for o in big]
        N["LargerN"] = len(allbig); N["LargerPooledN"] = len(big)
        N["LargerMessages"] = min(o["messages"] for o in allbig); N["LargerTest"] = min(o["test"] for o in allbig)
        N["LargerCal"] = min(o["calibration"] for o in allbig)
        N["LargerCleanLo"], N["LargerCleanHi"] = pct(min(cl)), pct(max(cl))
        for key, tg in (("failures_blind", "LargerBlind"), ("failures", "LargerSilent"), ("failures_carried", "LargerSilentCarried")):
            N[tg + "Lo"], N[tg + "Hi"] = pct(min(o[key]["silent_err"] for o in big), 1), pct(max(o[key]["silent_err"] for o in big), 1)
        N["LargerCleanTrustedCarriedLo"] = pct(min(o["clean_carried"]["coverage"] for o in big))
        N["LargerCleanTrustedLo"] = pct(min(o["clean"]["coverage"] for o in big))
        # a ready phrase, so the text never says "at least 100%"
        N["LargerCleanCarriedPhrase"] = ("every clean handoff passes" if N["LargerCleanTrustedCarriedLo"] == "100"
                                         else f"at least {N['LargerCleanTrustedCarriedLo']}\\% of clean handoffs pass")
    for cname, c in summary.get("case_check", {}).items():
        N["CaseN"] = c["messages"]; N["CaseAnswers"] = c["answers"]; N["CaseAnswersDiffer"] = c["answers_differ"]
        N["CaseProbes"] = c["probes"]; N["CaseProbesDiffer"] = c["probes_differ"]
        N["CaseSilentExact"] = pct(c["exact"]["failures"]["silent_err"], 1); N["CaseSilentFold"] = pct(c["ignoring_capitals"]["failures"]["silent_err"], 1)
        N["CaseBlindExact"] = pct(c["exact"]["failures_blind"]["silent_err"], 1); N["CaseBlindFold"] = pct(c["ignoring_capitals"]["failures_blind"]["silent_err"], 1)
        N["CaseCleanExact"] = pct(c["clean_acc_exact"], 1); N["CaseCleanFold"] = pct(c["clean_acc"], 1)
    lst = lambda xs, unit: xs[0] + unit if len(xs) == 1 else ", ".join(x + unit for x in xs[:-1]) + " and " + xs[-1] + unit
    for key, _, tg in SCALE:
        sc = (summary.get("scaling_larger") or {}).get(key)
        sizes = [d for d in (sc or {}).get("sizes", []) if "clean" in d]
        if not sizes:
            continue
        a, b = sizes[0], sizes[-1]
        N[tg + "N"] = min(d["n"] for d in sizes); N[tg + "Sizes"] = len(sizes)
        N[tg + "SmallTok"], N[tg + "BigTok"], N[tg + "BigRecords"] = a["tokens"], b["tokens"], b["records"]
        N[tg + "SmallRatio"], N[tg + "BigRatio"] = f"{a['check_over_read']:.2f}", f"{b['check_over_read']:.2f}"
        N[tg + "SmallAcc"], N[tg + "BigAcc"] = pct(a["clean"]["acc"]), pct(b["clean"]["acc"])
        N[tg + "BigChat"], N[tg + "BigTrusted"] = pct(b["clean"]["chat"]), pct(b["clean"]["trusted"])
        N[tg + "BigReadMs"], N[tg + "BigCheckMs"] = f"{1000 * b['t_read']:.0f}", f"{1000 * b['t_chat']:.0f}"
        N[tg + "AccList"] = lst([pct(d["clean"]["acc"]) for d in sizes], r"\%")
        N[tg + "TrustedList"] = lst([pct(d["clean"]["trusted"]) for d in sizes], r"\%")
        N[tg + "TokList"] = lst([str(d["tokens"]) for d in sizes], "")
        N[tg + "RatioList"] = lst([f"{d['check_over_read']:.2f}" for d in sizes], "")
        if all("misroute" in d for d in sizes):
            N[tg + "MisTrustedHi"] = pct(max(d["misroute"]["trusted"] for d in sizes))
        N[tg + "AccLo"], N[tg + "AccHi"] = pct(min(d["clean"]["acc"] for d in sizes)), pct(max(d["clean"]["acc"] for d in sizes))
        N[tg + "TrustedLo"] = pct(min(d["clean"]["trusted"] for d in sizes))
        if all("failures_silent" in d for d in sizes):
            N[tg + "SilentHi"] = pct(max(d["failures_silent"] for d in sizes), 1)
            N[tg + "BlindLo"], N[tg + "BlindHi"] = pct(min(d["failures_blind"] for d in sizes), 1), pct(max(d["failures_blind"] for d in sizes), 1)
            N[tg + "BigSilent"], N[tg + "BigBlind"] = pct(b["failures_silent"], 1), pct(b["failures_blind"], 1)
        for c, word in (("misroute", "Mis"), ("quant_head4", "QHead"), ("trunc_head1", "FirstTok"), ("trunc_tail10", "Tail")):
            if all(c in d for d in sizes):
                N[tg + word + "AccLo"], N[tg + word + "AccHi"] = pct(min(d[c]["acc"] for d in sizes)), pct(max(d[c]["acc"] for d in sizes))
                N[tg + word + "TrLo"], N[tg + word + "TrHi"] = pct(min(d[c]["trusted"] for d in sizes)), pct(max(d[c]["trusted"] for d in sizes))
                N[tg + word + "SilentHi"] = pct(max(d[c]["silent"] for d in sizes), 1)
    scl = {key: {d["records"]: d for d in ((summary.get("scaling_larger") or {}).get(key) or {}).get("sizes", []) if "clean" in d}
           for key, _, _ in SCALE}
    if all(scl.values()):
        common = max(set.intersection(*[set(v) for v in scl.values()]))      # the longest notes every larger model ran
        at = [(tg, short, scl[key][common]) for (key, _, tg), short in zip(SCALE, ("3B", "7B", "14B"))]
        N["ScCommonRecords"], N["ScCommonTok"] = common, at[0][2]["tokens"]
        N["ScModels"] = len(at)
        for tg, _, d in at:
            N[tg + "CAcc"], N[tg + "CRatio"] = pct(d["clean"]["acc"]), f"{d['check_over_read']:.2f}"
            N[tg + "CBlind"], N[tg + "CSilent"] = pct(d["failures_blind"], 1), pct(d["failures_silent"], 1)
            N[tg + "CTrusted"] = pct(d["clean"]["trusted"])
        rng = lambda f: (min(f(d) for _, _, d in at), max(f(d) for _, _, d in at))
        lo, hi = rng(lambda d: d["check_over_read"]); N["ScCRatioLo"], N["ScCRatioHi"] = f"{lo:.2f}", f"{hi:.2f}"
        lo, hi = rng(lambda d: d["failures_blind"]); N["ScCBlindLo"], N["ScCBlindHi"] = pct(lo, 1), pct(hi, 1)
        lo, hi = rng(lambda d: d["failures_silent"]); N["ScCSilentLo"], N["ScCSilentHi"] = pct(lo, 1), pct(hi, 1)
        lo, hi = rng(lambda d: d["clean"]["acc"]); N["ScCAccLo"], N["ScCAccHi"] = pct(lo), pct(hi)
        every = all(d["clean"]["trusted"] == 1 for v in scl.values() for d in v.values())
        N["ScCleanAll"] = "yes" if every else "no"
        N["ScCleanPhrase"] = ("the check trusts every clean handoff of all three models at every length" if every else
                              "the check trusts at least " + ", ".join(f"{N[tg + 'TrustedLo']}\\% ({short})" for tg, short, _ in at)
                              + " of their clean handoffs")
        N["ScCostPhrase"] = (f"At {N['ScCommonTok']} tokens the nine probes take " + ", ".join(f"{N[tg + 'CRatio']} ({short})" for tg, short, _ in at[:-1])
                             + f" and {N[at[-1][0] + 'CRatio']} ({at[-1][1]}) of the time of reading the notes")
        N["ScFallPhrase"] = (", ".join(f"from {N[tg + 'CBlind']}\\% to {N[tg + 'CSilent']}\\% ({short})" for tg, short, _ in at[:-1])
                             + f" and from {N[at[-1][0] + 'CBlind']}\\% to {N[at[-1][0] + 'CSilent']}\\% ({at[-1][1]})")
    oth = [summary["others"][n] for n in MODELS if n in summary["others"]]
    if oth:
        cl = [next(d for d in o["conditions"] if d["cond"] == "clean")["acc"][0] for o in oth]
        N["OthersN"] = len(oth)
        N["OthersCleanLo"], N["OthersCleanHi"] = pct(min(cl)), pct(max(cl))
        N["OthersBlindLo"], N["OthersBlindHi"] = pct(min(o["failures_blind"]["silent_err"] for o in oth)), pct(max(o["failures_blind"]["silent_err"] for o in oth))
        N["OthersSilentLo"], N["OthersSilentHi"] = pct(min(o["failures"]["silent_err"] for o in oth)), pct(max(o["failures"]["silent_err"] for o in oth))
    if S.get("core_subset"):
        N["CoreSilent"] = pct(S["core_subset"]["failures"]["silent_err"], 1); N["CoreBlindSilent"] = pct(S["core_subset"]["failures_blind"]["silent_err"], 1)
        if "hurt" in S["core_subset"]:
            N["CoreHurtN"] = len(S["core_subset"]["hurt"])
    for k, word in (("7", "Seven"), ("9", "Nine")):
        sw = S.get("k_sweep", {}).get(k)
        if sw:
            N["K" + word + "Clean"] = pct(sw["clean_trusted"]); N["K" + word + "Silent"] = pct(sw["silent_err"], 1)
            N["K" + word + "EtoE"] = pct(sw["e2e_acc"], 1)
    # the similarity rule on the conditions where similarity is defined
    N["FidConds"] = len(S.get("with_fidelity", []))
    if g["cosine_0.5"].get("with_fidelity"):
        N["CosFidTrusted"] = pct(g["cosine_0.5"]["with_fidelity"]["coverage"])
        N["CosFidSilent"] = pct(g["cosine_0.5"]["with_fidelity"]["silent_err"], 1)
        N["CanaryFidSilent"] = pct(g["canary_chat"]["with_fidelity"]["silent_err"], 1)
        N["MinFid"] = f"{S['min_fidelity']:.2f}"
    # the confidence rule with its threshold tuned on the test split
    cm = S.get("confidence_matched_on_test", {})
    if str(N["K"]) in cm:
        N["ConfMatchedSilent"] = pct(cm[str(N["K"])]["silent_err"], 1); N["ConfMatchedClean"] = pct(cm[str(N["K"])]["clean_trusted"])
    if "9" in cm:
        N["ConfMatchedNineSilent"] = pct(cm["9"]["silent_err"], 1); N["ConfMatchedNineClean"] = pct(cm["9"]["clean_trusted"])
    if "misroute" in S and "auroc_conf_code_only" in S["misroute"]:
        N["AucMisCodeConf"] = f"{S['misroute']['auroc_conf_code_only']:.2f}"
    t3p = S.get("three_probes") or []
    if t3p:
        sil = [x["failures"]["silent_err"] for x in t3p]; cl = [x["clean"]["coverage"] for x in t3p]
        N["ThreeSilentLo"], N["ThreeSilentHi"] = pct(min(sil), 1), pct(max(sil), 1)
        N["ThreeCleanLo"], N["ThreeCleanHi"] = pct(min(cl)), pct(max(cl))
        N["ThreeEtoELo"], N["ThreeEtoEHi"] = pct(min(x["failures"]["e2e_acc"] for x in t3p), 1), pct(max(x["failures"]["e2e_acc"] for x in t3p), 1)
    N["Torch"] = S["meta"]["torch"]; N["Transformers"] = S["meta"]["transformers"]
    for key in ("TPrefill", "TChat", "TCloze", "TAnswer", "ChatTokens", "ClozeTokens", "CacheMB", "TextBytes", "PNoCanary"):
        N.setdefault(key, "n/a")              # the timing row is written when the main run finishes
    sc = summary.get("scaling")
    if sc and sc["sizes"]:
        a, b = sc["sizes"][0], sc["sizes"][-1]
        N["ScaleSmallTok"], N["ScaleBigTok"] = a["tokens"], b["tokens"]
        N["ScaleSmallRatio"], N["ScaleBigRatio"] = f"{a['check_over_read']:.2f}", f"{b['check_over_read']:.2f}"
        N["ScaleBigAcc"], N["ScaleBigTrusted"] = pct(b["clean"]["acc"]), pct(b["clean"]["trusted"])
        N["ScaleBigRecords"] = b["records"]; N["ScaleN"] = min(d["n"] for d in sc["sizes"])
        N["ScaleSmallTrusted"] = pct(a["clean"]["trusted"]); N["ScaleSmallAcc"] = pct(a["clean"]["acc"])
        N["ScaleSmallChat"], N["ScaleBigChat"] = pct(a["clean"]["chat"]), pct(b["clean"]["chat"])
        lst = lambda xs, unit: ", ".join(x + unit for x in xs[:-1]) + " and " + xs[-1] + unit
        N["ScaleAccList"] = lst([pct(d["clean"]["acc"]) for d in sc["sizes"]], r"\%")
        N["ScaleChatList"] = lst([pct(d["clean"]["chat"]) for d in sc["sizes"]], r"\%")
        N["ScaleTrustedList"] = lst([pct(d["clean"]["trusted"]) for d in sc["sizes"]], r"\%")
        N["ScaleSmallCheckMs"], N["ScaleBigCheckMs"] = f"{1000 * a['t_chat']:.0f}", f"{1000 * b['t_chat']:.0f}"
    with open(os.path.join(PAPER, "numbers.tex"), "w") as f:
        f.write("% made by experiments/analyze.py; do not edit by hand\n")
        for k, v in N.items():
            f.write(f"\\newcommand{{\\n{k}}}{{{v}}}\n")
    summary["quoted"] = N
    rp = os.path.join(ROOT, "README.md")
    if os.path.exists(rp):
        text = open(rp).read()
        a, b = "<!-- results:start -->", "<!-- results:end -->"
        if a in text and b in text:
            text = text[:text.index(a) + len(a)] + "\n" + readme_block(summary, N, t2) + text[text.index(b):]
            open(rp, "w").write(text)
    import json
    with open(os.path.join(RES, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)

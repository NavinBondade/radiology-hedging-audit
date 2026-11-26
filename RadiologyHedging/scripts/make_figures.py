"""Regenerate the result figures from the committed reports in results/.

No patient data is needed: every plotted number is parsed from the text
reports in results/ and printed so it can be checked against them.
Requires matplotlib and numpy.
"""
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)

RED, BLUE, GREY, LGREY, DARK = "#c0504d", "#4a6fa5", "#8c8c8c", "#c8c8c8", "#4d4d4d"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 10,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": DARK, "axes.labelcolor": "#222222",
    "xtick.color": DARK, "ytick.color": DARK,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "grid.color": "#e6e6e6", "grid.linewidth": 0.7,
})
FINDINGS = ["pneumonia", "effusion", "pneumothorax", "edema"]
NUM = r"([-+]?\d*\.\d+|[-+]?\d+)"


def read(name):
    return (RES / name).read_text(encoding="utf-8", errors="replace")


def save(fig, name):
    fig.savefig(FIG / name, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"  -> wrote figures/{name}")


def blocks(text, pattern):
    """Split text into {key: body} at lines matching pattern (group 1 = key)."""
    out, cur = {}, None
    for line in text.splitlines():
        m = re.match(pattern, line)
        if m:
            cur = m.group(1)
            out[cur] = []
        elif cur:
            out[cur].append(line)
    return {k: "\n".join(v) for k, v in out.items()}


def grid(ax, axis="y"):
    ax.grid(True, axis=axis)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ fig 1
def fig1():
    print("\n[fig1] rq1_report.txt: confirmation rate by state (lexicon v1)")
    t = read("rq1_report.txt").split("RQ1b")[0]
    bl = blocks(t, r"^(\w+): n=")
    states = ["negated", "affirmed", "hedged-probable", "hedged-possible"]
    data = {}
    for f in FINDINGS:
        data[f] = {}
        for g in re.finditer(r"^\s+(\S+)\s+n=\s*(\d+)\s+confirmed " + NUM + r" \[" + NUM + ", " + NUM + r"\]", bl[f], re.M):
            data[f][g.group(1)] = (int(g.group(2)), float(g.group(3)), float(g.group(4)), float(g.group(5)))
        for s in states:
            print(f"  {f:13s} {s:16s} n={data[f][s][0]:6d} rate {data[f][s][1]:.3f} [{data[f][s][2]:.3f}, {data[f][s][3]:.3f}]")
    labels = ["negated", "affirmed", "probable", "possible"]
    cols = [GREY, DARK, RED, RED]
    fig, axs = plt.subplots(1, 4, figsize=(10, 3.6), sharey=False)
    for ax, f in zip(axs, FINDINGS):
        x = np.arange(4)
        v = np.array([data[f][s][1] for s in states])
        lo = np.array([data[f][s][2] for s in states])
        hi = np.array([data[f][s][3] for s in states])
        ns = [data[f][s][0] for s in states]
        for i in range(4):
            small = ns[i] < 500
            ax.bar(x[i], v[i], 0.7, color="white" if small else cols[i], edgecolor=cols[i],
                   hatch="///" if small else None, lw=1.2)
        ax.errorbar(x, v, yerr=[v - lo, hi - v], fmt="none", ecolor="#222222", capsize=3, lw=1)
        top = hi.max() * (1.45 if min(ns) < 500 else 1.2)
        ax.set_ylim(0, top)
        for i in range(4):
            ax.text(x[i], hi[i] + top * 0.02, f"{v[i]:.3f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_xlabel(f, fontsize=10, fontweight="bold", labelpad=4)
        grid(ax)
        if ns[2] < 500 or ns[3] < 500:
            ax.text(0.03, 0.98, f"hatched: small cells\nn = {ns[2]}, {ns[3]}", transform=ax.transAxes,
                    ha="left", va="top", fontsize=9, color=DARK)
    axs[0].set_ylabel("Confirmation rate (ICD-9 code)")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig1_confirmation.png")


# ------------------------------------------------------------------ fig 2
def fig2():
    print("\n[fig2] analysis_final.txt section D (+ conformal_sd.txt set A for SD across splits, n_conf)")
    t = read("analysis_final.txt").split("=== D.")[1]
    bl = blocks(t, r"^(\w+): critical")
    miss = {}
    for f in FINDINGS:
        miss[f] = {}
        for rule in ("global", "hedge-level"):
            line = re.search(r"^\s+" + rule + r"\s+miss by state: (.+?) \|", bl[f], re.M).group(1)
            miss[f][rule] = {k: float(v) for k, v in re.findall(r"(\S+) " + NUM, line)}
        print(f"  {f:13s} global {miss[f]['global']}")
        print(f"  {f:13s} hedge  {miss[f]['hedge-level']}")
    sd = {}
    for g in re.finditer(r"^(\w+)\s+set A (\w+)\s+n_conf=\s*(\d+)(?:\s+G " + NUM + r" \[" + NUM + r" \| " + NUM +
                         r"\]\s+H " + NUM + r" \[" + NUM + r" \| " + NUM + r"\])?", read("conformal_sd.txt"), re.M):
        f, s, n = g.group(1), g.group(2), int(g.group(3))
        vals = None if g.group(4) is None else [float(g.group(i)) for i in range(4, 10)]
        sd[(f, s)] = (n, vals)
        print(f"  conformal_sd {f:13s} {s:9s} n_conf={n:5d} {vals}")
    states = ["absent", "negated", "affirmed", "probable", "possible"]
    key = {"absent": "absent", "negated": "negated", "affirmed": "affirmed",
           "probable": "hedged-probable", "possible": "hedged-possible"}
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.4), sharey=True)
    w = 0.38
    for ax, f in zip(axs.flat, FINDINGS):
        for i, s in enumerate(states):
            n, vals = sd[(f, s)]
            if key[s] not in miss[f]["global"]:
                ax.text(i, 0.006, f"n/e\n({n} conf.)", ha="center", va="bottom", fontsize=9, color=DARK)
                continue
            g, h = miss[f]["global"][key[s]], miss[f]["hedge-level"][key[s]]
            small = n < 80
            if vals is None:  # reported in analysis_final but no SD row (n_conf tiny)
                vals = [g, 0, 0, h, 0, 0]
                ax.text(i, max(g, h) + 0.008, f"only {n}\nconfirmed", ha="center", va="bottom", fontsize=9, color=DARK)
            assert abs(g - vals[0]) < 1e-9 and abs(h - vals[3]) < 1e-9, (f, s)
            ax.bar(i - w / 2, g, w, color="white" if small else RED, edgecolor=RED, hatch="///" if small else None, lw=1.1)
            ax.bar(i + w / 2, h, w, color="white" if small else BLUE, edgecolor=BLUE, hatch="///" if small else None, lw=1.1)
            ax.errorbar([i - w / 2, i + w / 2], [g, h], yerr=[vals[2], vals[5]], fmt="none", ecolor="#222222", capsize=2.5, lw=0.9)
        ax.axhline(0.05, color="#222222", ls="--", lw=1)
        ax.set_xticks(range(5))
        ax.set_xticklabels([f"{s}\n({sd[(f, s)][0]})" for s in states], fontsize=9)
        ax.text(0.02, 0.96, f, transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")
        ax.set_ylim(0, 0.26)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        grid(ax)
    for ax in axs[:, 0]:
        ax.set_ylabel("Miss rate among confirmed cases")
    handles = [Patch(fc=RED, ec=RED, label="global threshold"),
               Patch(fc=BLUE, ec=BLUE, label="hedge-level (Mondrian) thresholds"),
               Patch(fc="white", ec=DARK, hatch="///", label="< 80 confirmed cases pooled (often falls back to global)"),
               Line2D([], [], color="#222222", ls="--", label="target α = 0.05")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.03))
    fig.text(0.99, 0.005, "x labels: state (confirmed cases, pooled cal+test); bars: mean over 3 seeds; "
             "whiskers: SD across 200 splits; n/e = not evaluated", ha="right", va="bottom", fontsize=9, color=DARK)
    fig.tight_layout(rect=(0, 0.13, 1, 1), h_pad=1.5)
    save(fig, "fig2_conformal.png")


# ------------------------------------------------------------------ analysis_v2 parsers
def parse_v2():
    t = read("analysis_v2.txt")
    auc = {}
    for g in re.finditer(r"^(\w+)\s+base: " + NUM + r" \S+ " + NUM + r"\s+aug: " + NUM + r" \S+ " + NUM +
                         r"\s+augh: " + NUM + r" \S+ " + NUM, t, re.M):
        auc[g.group(1)] = {m: (float(g.group(2 + 2 * k)), float(g.group(3 + 2 * k))) for k, m in enumerate(["base", "aug", "augh"])}
    sec = t.split("=== C.")[1].split("=== D.")[0]
    bl = blocks(sec, r"^(\w+): data-implied")
    probes, implied = {}, {}
    for f in FINDINGS:
        head = re.search(r"^" + f + r": data-implied\s+probable " + NUM + r"\s+possible " + NUM, sec, re.M)
        implied[f] = {"probable": float(head.group(1)), "possible": float(head.group(2))}
        probes[f] = {}
        for m in ("base", "aug", "augh"):
            line = re.search(r"^\s+" + m + r"\s+(.+?) \|", bl[f], re.M).group(1)
            probes[f][m] = {k: float(v) for k, v in re.findall(r"(\w+) " + NUM, line)}
    return auc, probes, implied


# ------------------------------------------------------------------ fig 3
def fig3(probes, implied):
    print("\n[fig3] analysis_v2.txt section C: baseline probes")
    cues = [("possible", "possible"), ("probable", "probable"), ("likely", "likely"), ("suspected", "suspected"),
            ("cannot_exclude", "cannot exclude"), ("negated", "no"), ("ctrl_visible", "'visible' (control)")]
    for f in FINDINGS:
        print(f"  {f:13s} implied {implied[f]}  base " + " ".join(f"{k}={probes[f]['base'][k]:+.2f}" for k, _ in cues))
    fig, axs = plt.subplots(1, 4, figsize=(10, 4.3), sharey=True)
    y = np.arange(len(cues))[::-1]
    for ax, f in zip(axs, FINDINGS):
        v = [probes[f]["base"][k] for k, _ in cues]
        cols = [LGREY if k == "ctrl_visible" else (DARK if k == "negated" else BLUE) for k, _ in cues]
        ax.barh(y, v, 0.65, color=cols)
        ip = implied[f]["possible"]
        ax.axvline(ip, color=RED, ls="--", lw=1.4)
        ax.axvline(0, color="#222222", lw=0.8)
        lo = min(min(v), ip) - 0.15
        ax.set_xlim(lo, 0.25)
        ax.text(ip + 0.02 * (0.25 - lo), y[0] + 0.75, f"{ip:+.2f}", color=RED, fontsize=9, ha="left", va="bottom")
        ax.set_ylim(y[-1] - 0.6, y[0] + 1.4)
        ax.set_yticks(y)
        ax.set_yticklabels([lab for _, lab in cues])
        ax.set_title(f, fontsize=10, fontweight="bold")  # panel label, not a chart title
        ax.set_xlabel("Mean logit change")
        grid(ax, "x")
    fig.legend(handles=[Patch(fc=BLUE, label="hedge cue inserted"), Patch(fc=DARK, label="negation inserted"),
                        Patch(fc=LGREY, label="neutral control"),
                        Line2D([], [], color=RED, ls="--", label="data-implied change, affirmed → possible")],
               loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=0.8)
    save(fig, "fig3_probes.png")


# ------------------------------------------------------------------ fig 4
def fig4(auc, probes, implied):
    print("\n[fig4] analysis_v2.txt sections A and C: 'possible' insertion by model; natural-report AUROC")
    models = [("base", "baseline", GREY), ("aug", "hedge-aware augmentation", RED), ("augh", "held-out-cue augmentation", BLUE)]
    for f in FINDINGS:
        print(f"  {f:13s} possible: " + " ".join(f"{m}={probes[f][m]['possible']:+.2f}" for m, _, _ in models)
              + f"  implied={implied[f]['possible']:+.2f} | AUROC " + " ".join(f"{m}={auc[f][m][0]:.3f}+-{auc[f][m][1]:.3f}" for m, _, _ in models))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    x = np.arange(4)
    w = 0.24
    for k, (m, lab, c) in enumerate(models):
        v = [probes[f][m]["possible"] for f in FINDINGS]
        a1.bar(x + (k - 1) * w, v, w, color=c, label=lab)
    a1.scatter(x, [implied[f]["possible"] for f in FINDINGS], marker="D", s=46, color="#222222", zorder=5,
               label="data-implied (affirmed → possible)")
    a1.axhline(0, color="#222222", lw=0.8)
    a1.set_xticks(x)
    a1.set_xticklabels(FINDINGS)
    a1.set_ylabel("Logit change when 'possible' is inserted")
    a1.set_ylim(-1.35, 0.1)
    grid(a1)
    a1.legend(loc="lower left", frameon=False, fontsize=9)
    for k, (m, lab, c) in enumerate(models):
        v = [auc[f][m][0] for f in FINDINGS]
        e = [auc[f][m][1] for f in FINDINGS]
        a2.errorbar(x + (k - 1) * 0.2, v, yerr=e, fmt="o", color=c, ms=5, capsize=2.5, lw=1)
    a2.set_xticks(x)
    a2.set_xticklabels(["pneu-\nmonia", "effusion", "pneumo-\nthorax", "edema"])
    a2.set_ylim(0.76, 0.87)
    a2.set_ylabel("Test AUROC, natural reports (mean ± SD, 3 seeds)")
    grid(a2)
    fig.tight_layout(w_pad=2)
    save(fig, "fig4_augmentation.png")


# ------------------------------------------------------------------ fig cues
def fig_cues():
    print("\n[fig_cues] cue_level.txt pooled ratios")
    t = read("cue_level.txt").split("POOLED")[1]
    rows = {}
    for g in re.finditer(r"^\s+(.+?)\s+confirmation ratio " + NUM + r" \(" + NUM + "-" + NUM + r"; (\d+) confirmed\)\s+resolved-negative ratio "
                         + NUM + r" \(" + NUM + "-" + NUM + r"; (\d+) negated\)", t, re.M):
        rows[g.group(1).strip()] = [float(g.group(i)) for i in (2, 3, 4)] + [float(g.group(i)) for i in (6, 7, 8)]
    cues = [("cannot exclude / not excluded", "cannot exclude"), ("possible", "possible"),
            ("may / might / could", "may / might / could"), ("suggest(ive)", "suggestive"),
            ("likely", "likely"), ("consistent with", "consistent with")]
    for k, lab in cues:
        print(f"  {lab:20s} conf {rows[k][0]:.2f} ({rows[k][1]:.2f}-{rows[k][2]:.2f})  resneg {rows[k][3]:.2f} ({rows[k][4]:.2f}-{rows[k][5]:.2f})")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    y = np.arange(len(cues))[::-1]
    for ax, off, c, xl in [(axs[0], 0, RED, "Confirmation ratio, observed / plain"),
                           (axs[1], 3, BLUE, "Next-report negation ratio, cue / plain")]:
        v = np.array([rows[k][off] for k, _ in cues])
        lo = np.array([rows[k][off + 1] for k, _ in cues])
        hi = np.array([rows[k][off + 2] for k, _ in cues])
        ax.errorbar(v, y, xerr=[v - lo, hi - v], fmt="o", color=c, ms=6, capsize=3, lw=1.2)
        for yi, vi in zip(y, v):
            ax.text(vi, yi + 0.22, f"{vi:.2f}", ha="center", va="bottom", fontsize=9, color=c)
        ax.axvline(1, color="#222222", ls="--", lw=1)
        ax.set_xlabel(xl)
        ax.set_ylim(-0.6, len(cues) - 0.3)
        grid(ax, "x")
    axs[0].set_xlim(0.35, 1.25)
    axs[1].set_xlim(0.55, 1.95)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels([lab for _, lab in cues])
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_cues.png")


# ------------------------------------------------------------------ fig replication
def fig_replication():
    print("\n[fig_replication] lexicon v2: followup_outcome.txt, m4_followup.txt, rq1_robust.txt (any code), m4_rq1.txt")
    gap = {}
    for ds, name in (("III", "followup_outcome.txt"), ("IV", "m4_followup.txt")):
        bl = blocks(read(name), r"^--- (\w+, lexicon v\d)")
        for f in FINDINGS:
            g = re.search(r"gap vs plain: possible " + NUM + r" \[" + NUM + ", " + NUM + r"\]; probable " + NUM + r" \[" + NUM + ", " + NUM + r"\]",
                          bl[f + ", lexicon v2"])
            v = [float(g.group(i)) for i in range(1, 7)]
            gap[(ds, f, "possible")], gap[(ds, f, "probable")] = v[:3], v[3:]
    orr = {}
    for f in FINDINGS:
        g = re.search(r"^" + f + r"\s+lexicon v2\s+outcome any code.+?hedged-probable OR " + NUM + r" \[" + NUM + ", " + NUM +
                      r"\]; hedged-possible OR " + NUM + r" \[" + NUM + ", " + NUM + r"\]", read("rq1_robust.txt"), re.M)
        v = [float(g.group(i)) for i in range(1, 7)]
        orr[("III", f, "probable")], orr[("III", f, "possible")] = v[:3], v[3:]
        g = re.search(r"^\s+" + f + r"\s+lexicon v2 \|.+?hedged-probable OR " + NUM + r" \[" + NUM + ", " + NUM +
                      r"\]; hedged-possible OR " + NUM + r" \[" + NUM + ", " + NUM + r"\]", read("m4_rq1.txt"), re.M)
        v = [float(g.group(i)) for i in range(1, 7)]
        orr[("IV", f, "probable")], orr[("IV", f, "possible")] = v[:3], v[3:]
    for k in sorted(gap):
        print(f"  gap {k}: {gap[k]}   OR: {orr[k]}")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.3))
    series = [("III", "possible", BLUE, None), ("IV", "possible", RED, None),
              ("III", "probable", BLUE, "///"), ("IV", "probable", RED, "///")]
    x = np.arange(4)
    w = 0.2
    for ax, d, scale in ((a1, gap, 100), (a2, orr, 1)):
        for k, (ds, cls, c, h) in enumerate(series):
            v = np.array([d[(ds, f, cls)] for f in FINDINGS]) * scale
            pos = x + (k - 1.5) * w
            if ax is a1:
                ax.bar(pos, v[:, 0], w, color="white" if h else c, edgecolor=c, hatch=h, lw=1)
                ax.errorbar(pos, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor="#222222", capsize=2, lw=0.8)
            else:
                ax.errorbar(pos, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="s" if h else "o",
                            mfc="white" if h else c, color=c, ms=5.5, capsize=2, lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels(FINDINGS)
        grid(ax)
    a1.axhline(0, color="#222222", lw=0.8)
    a1.set_ylabel("Next-report negation, gap vs plain (points)")
    a2.set_yscale("log")
    a2.axhline(1, color="#222222", ls="--", lw=1)
    a2.set_yticks([0.25, 0.5, 1, 2, 4, 8])
    a2.set_yticklabels(["0.25", "0.5", "1", "2", "4", "8"])
    a2.minorticks_off()
    a2.set_ylabel("Adjusted odds ratio vs affirmed (ICD)")
    handles = [Patch(fc=BLUE, ec=BLUE, label="MIMIC-III, possible"), Patch(fc=RED, ec=RED, label="MIMIC-IV-Note, possible"),
               Patch(fc="white", ec=BLUE, hatch="///", label="MIMIC-III, probable"),
               Patch(fc="white", ec=RED, hatch="///", label="MIMIC-IV-Note, probable")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.045))
    fig.text(0.5, 0.005, "lexicon v2; whiskers: 95% CI; right panel: filled = possible, open = probable",
             ha="center", va="bottom", fontsize=9, color=DARK)
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=2)
    save(fig, "fig_replication.png")


if __name__ == "__main__":
    fig1()
    fig2()
    auc, probes, implied = parse_v2()
    fig3(probes, implied)
    fig4(auc, probes, implied)
    fig_cues()
    fig_replication()

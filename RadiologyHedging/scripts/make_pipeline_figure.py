"""Pipeline figure: reports -> assertion states -> patient split -> models -> analyses, with external checks."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})

INK, MUTED, EDGE, FILL = "#222222", "#555555", "#9A9A9A", "#F3F3F3"
ACC, ACC_FILL = "#c0504d", "#FBEAEA"
AUD, AUD_FILL = "#4a6fa5", "#EAF0F8"
SPLIT = ["#D9D9D9", "#BDBDBD", "#8C8C8C"]

fig = plt.figure(figsize=(10, 5.8), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 58); ax.axis("off")


def box(x, y, w, h, fc=FILL, ec=EDGE, lw=1.0, r=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))


def text(x, y, s, size=9, weight="normal", color=INK, ha="center", va="center", **kw):
    ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va, linespacing=1.3, **kw)


def arrow(x0, y0, x1, y1, color=MUTED):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, mutation_scale=13, shrinkA=0, shrinkB=0))


W, GAP, X0 = 22.6, 2.6, 1.0
xs = [X0 + i * (W + GAP) for i in range(4)]
TOP, BOT = 56.5, 29.0
HEAD = ["1  Data", "2  Assertion states", "3  Patient split", "4  Models"]
for i, x in enumerate(xs):
    m = i == 1
    box(x, BOT, W, TOP - BOT, fc=ACC_FILL if m else "white", ec=ACC if m else EDGE, lw=1.8 if m else 1.0)
    text(x + W / 2, TOP - 2.0, HEAD[i], size=10, weight="bold", color=ACC if m else INK)
    if i < 3:
        arrow(x + W + 0.15, 42.5, x + W + GAP - 0.15, 42.5)
cx = [x + W / 2 for x in xs]

# 1 data
box(xs[0] + 1.5, 45.5, W - 3, 5.5); text(cx[0], 48.25, "MIMIC-III\nchest radiology reports")
arrow(cx[0], 45.4, cx[0], 43.4)
box(xs[0] + 1.5, 37.0, W - 3, 6.2); text(cx[0], 40.1, "227,106 reports\n39,360 admissions", weight="bold")
text(cx[0], 32.6, "pneumonia, effusion,\npneumothorax, edema", color=MUTED)

# 2 assertion states (accent)
text(cx[1], 50.4, "regex lexicon per finding\n(v1; stricter clause-scoped v2)", size=9)
st = ["absent", "negated", "affirmed", "probable", "possible"]
cw, ch = 9.6, 2.5
pos = [(0, 0), (1, 0), (0, 1), (1, 1), (0.5, 2)]
for s, (c, r) in zip(st, pos):
    bx = xs[1] + 1.4 + c * (cw + 1.0)
    by = 44.6 - r * (ch + 0.7)
    hedged = s in ("probable", "possible")
    ax.add_patch(FancyBboxPatch((bx, by), cw, ch, boxstyle="round,pad=0,rounding_size=0.5",
                                fc=ACC if hedged else "white", ec=ACC, lw=1.0))
    text(bx + cw / 2, by + ch / 2, s, size=9, color="white" if hedged else INK)
text(cx[1], 34.4, "outcome = ICD-9 code for the\nfinding, same admission", size=9, color=MUTED)

# 3 split
text(cx[2], 49.8, "by hash of patient ID", color=MUTED)
segs = [("Train", "folds 0-5", 6), ("Calib.", "6-7", 2), ("Test", "8-9", 2)]
x = xs[2] + 1
for k, (lab, fl, n) in enumerate(segs):
    bw = (W - 2) * n / 10
    ax.add_patch(Rectangle((x, 42.0), bw, 4.0, fc=SPLIT[k], ec="white", lw=1.5))
    text(x + bw / 2, 40.0, lab, size=9)
    text(x + bw / 2, 37.8, fl, size=9, color=MUTED)
    x += bw

# 4 models
box(xs[3] + 1.5, 44.0, W - 3, 7.0, fc=FILL)
text(cx[3], 47.5, "Bio_ClinicalBERT\nmulti-label, 3 seeds", weight="bold")
text(cx[3], 41.4, "vs baselines", size=9, weight="bold")
text(cx[3], 35.2, "demographics\nhedge lexicon\nTF-IDF", size=9, color=MUTED)

# 5 analyses
AY1, AY0 = 25.5, 9.5
box(X0, AY0, xs[3] + W - X0, AY1 - AY0, fc="white", ec=EDGE, lw=1.0)
text(X0 + 1.2, AY1 - 1.8, "5  Analyses", size=10, weight="bold", ha="left")
arrow(cx[3], BOT - 0.1, cx[3], AY1 + 0.1)
an = [("Calibration by\nhedge state", False), ("Hedge-edit probes", False),
      ("Conformal deferral\nglobal vs hedge-level\nthresholds", False), ("Hedge-aware\naugmentation", False)]
aw, ag = 22.0, 2.4
tot = xs[3] + W - X0
a0 = X0 + (tot - (4 * aw + 3 * ag)) / 2
for k, (h, m) in enumerate(an):
    bx = a0 + k * (aw + ag)
    box(bx, 10.6, aw, 11.0, fc=ACC_FILL if m else FILL, ec=ACC if m else EDGE, lw=1.4 if m else 0.9)
    text(bx + aw / 2, 16.1, h, size=9.5, weight="bold", color=ACC if m else INK)

# external checks band
box(X0, 1.0, tot, 6.6, fc=AUD_FILL, ec=AUD, lw=1.1)
text(X0 + 1.2, 4.3, "EXTERNAL CHECKS", size=9.5, weight="bold", color=AUD, ha="left")
for k, s in enumerate(["BioScope", "medSpaCy ConText", "MIMIC-IV-Note replication"]):
    text(36 + k * 22, 4.3, s, size=9.5, color=AUD)

FIG.mkdir(exist_ok=True)
fig.savefig(FIG / "fig_pipeline.png", dpi=150, facecolor="white")
print("wrote figures/fig_pipeline.png")

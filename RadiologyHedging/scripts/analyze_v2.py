"""Compare baseline vs hedge-augmented training (CPU). AUROC, calibration inside natural hedge states, clean hedge probes vs data-implied effect, conformal.
env: HR_SEEDS="0,1,2", HR_SUFFIX="" (e.g. "_smoke" with HR_SEEDS=9)."""
import os, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; O = ROOT / "outputs"; F = ["pneumonia", "effusion", "pneumothorax", "edema"]; ALPHA = 0.05
SEEDS = [int(s) for s in os.environ.get("HR_SEEDS", "0,1,2").split(",")]; SUF = os.environ.get("HR_SUFFIX", "")
te = pd.read_csv(O / "test_meta.csv.gz"); cal = pd.read_csv(O / "cal_meta.csv.gz")
Z = {t: {s: np.load(O / f"v2_{t}_s{s}{SUF}.npz") for s in SEEDS if (O / f"v2_{t}_s{s}{SUF}.npz").exists()} for t in ("base", "aug", "augh")}
TAGS = [t for t in Z if Z[t]]; ST = {0: "absent", 1: "negated", 2: "affirmed", 3: "hedged-probable", 4: "hedged-possible"}
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
ms = lambda v: f"{np.mean(v):.3f}" + (f" ± {np.std(v, ddof=1):.3f}" if len(v) > 1 else "")
out = [f"seeds per model: { {t: sorted(Z[t]) for t in TAGS} }\n", "=== A. Test AUROC (natural reports), mean ± sd over seeds"]
for k, f in enumerate(F):
    out.append(f"{f:13s} " + "   ".join(f"{t}: {ms([roc_auc_score(te[f'y_{f}'], Z[t][s]['P_test'][:, k]) for s in Z[t]])}" for t in TAGS))
out.append("\n=== B. Calibration inside natural hedge states on test: mean predicted vs observed; 'gap' = |pred-obs| weighted over the 4 stated states (negated, affirmed, probable, possible)")
for k, f in enumerate(F):
    for t in TAGS:
        rows, gaps = [], []
        for s in Z[t]:
            g = []
            for c in (1, 2, 3, 4):
                m = (te[f"st_{f}"] == c).to_numpy(); g.append((m.sum(), Z[t][s]["P_test"][m, k].mean(), te.loc[m, f"y_{f}"].mean()))
            gaps.append(sum(n * abs(p - o) for n, p, o in g) / sum(n for n, _, _ in g)); rows.append(g)
        mean = np.mean(rows, axis=0)
        out.append(f"{f:13s} {t:5s} gap {ms(gaps)} | " + "; ".join(f"{ST[c]} pred {mean[i][1]:.3f} obs {mean[i][2]:.3f} (n={int(mean[i][0])})" for i, c in enumerate((1, 2, 3, 4))))
# data-implied logit gap from the ADMISSION-level rates in test+cal (affirmed -> hedged)
pool = pd.concat([cal, te], ignore_index=True); imp = {}
for f in F:
    a = pool.loc[pool[f"st_{f}"] == 2, f"y_{f}"].mean(); imp[f] = {c: float(lg(pool.loc[pool[f"st_{f}"] == c, f"y_{f}"].mean()) - lg(a)) for c in (3, 4)}
out.append("\n=== C. Clean clause-scoped hedge probes on affirmed reports (every mention edited); mean change in logit vs original. Data-implied change (cal+test natural rates, affirmed -> state) shown for comparison")
for k, f in enumerate(F):
    out.append(f"{f}: data-implied  probable {imp[f][3]:+.2f}  possible {imp[f][4]:+.2f}  |  n={len(Z[TAGS[0]][SEEDS[0]][f'pv2_{f}_rows'])}")
    for t in TAGS:
        d = {v: np.mean([np.mean(lg(Z[t][s][f"pv2_{f}_{v}"]) - lg(Z[t][s][f"pv2_{f}_orig"])) for s in Z[t]]) for v in ("possible", "cannot_exclude", "questionable", "probable", "likely", "suspected", "negated", "ctrl_right", "ctrl_visible") if all(f"pv2_{f}_{v}" in Z[t][s] for s in Z[t])}
        order = np.mean([np.mean((Z[t][s][f"pv2_{f}_possible"] <= Z[t][s][f"pv2_{f}_orig"]) & (Z[t][s][f"pv2_{f}_negated"] <= Z[t][s][f"pv2_{f}_possible"])) for s in Z[t]])
        h = [np.mean(Z[t][s][f"ph2_{f}_stripped"] > Z[t][s][f"ph2_{f}_orig"]) for s in Z[t]]
        out.append(f"   {t:5s} " + " ".join(f"{k2} {v:+.2f}" for k2, v in d.items()) + f" | negated<=possible<=orig in {order:.2f} | removing clause cues from hedged reports raises score in {np.mean(h):.2f}")
# ---------- conformal: global vs hedge-level thresholds, patient-level halves, both models
def kth(m, a): m = np.sort(m); k = int(np.floor(a * (len(m) + 1))); return -np.inf if k < 1 else m[k - 1]
rng = np.random.default_rng(0); subj, nsub = pd.factorize(pool.SUBJECT_ID); halves = [(rng.random(len(nsub)) < .5)[subj] for _ in range(200)]; N = len(pool)
out.append("\n=== D. Conformal (alpha .05; 200 patient-level half/half splits; cells <40 confirmed cases fall back to global). Miss by natural hedge state; 'spread' = max-min miss across the four stated states (negated, affirmed, probable, possible) under the GLOBAL threshold")
for k, f in enumerate(F):
    y = pool[f"y_{f}"].to_numpy(); st = pool[f"st_{f}"].to_numpy()
    for t in TAGS:
        res = {nm: {s: [] for s in list(ST) + ["rel"]} for nm in ("global", "hedge-level")}; spread = []
        for sd in Z[t]:
            sc = np.r_[Z[t][sd]["P_cal"][:, k], Z[t][sd]["P_test"][:, k]]
            for h in halves:
                lam = kth(sc[h & (y == 1)], ALPHA); lgm = {s: (kth(sc[h & (y == 1) & (st == s)], ALPHA) if (h & (y == 1) & (st == s)).sum() >= 40 else lam) for s in ST}
                for nm, thr in (("global", np.full(N, lam)), ("hedge-level", np.array([lgm[s] for s in range(5)])[st])):
                    rel = sc <= thr
                    for s in ST:
                        e = ~h & (y == 1) & (st == s)
                        if e.sum(): res[nm][s].append(rel[e].mean())
                    res[nm]["rel"].append(rel[~h & (y == 0)].mean())
        g = {s: np.mean(res["global"][s]) for s in (1, 2, 3, 4) if res["global"][s]}
        out.append(f"{f:13s} {t:5s} global spread {max(g.values()) - min(g.values()):.3f} | " + "; ".join(f"{ST[s]} {np.mean(res['global'][s]):.3f}" for s in ST if res["global"][s]) + f" | released non-crit {np.mean(res['global']['rel']):.3f}   [hedge-level released {np.mean(res['hedge-level']['rel']):.3f}]")
s = "\n".join(out); print(s); (O / f"analysis_v2{SUF}.txt").write_text(s)

"""Seed and split variability of the conformal cell miss rates (CPU). Two independently trained sets of baseline models:
set A = outputs/report_scores_s{0,1,2}.npz (first set), set B = outputs/v2_base_s{0,1,2}.npz. Patient-level halves, 200 splits, alpha 0.05, fallback <40 confirmed cases.
Per cell: mean miss over seeds and splits, SD ACROSS SEEDS (each seed averaged over splits), SD ACROSS SPLITS (each split averaged over seeds)."""
import warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; O = ROOT / "outputs"; F = ["pneumonia", "effusion", "pneumothorax", "edema"]; ST = {0: "absent", 1: "negated", 2: "affirmed", 3: "probable", 4: "possible"}
te = pd.read_csv(O / "test_meta.csv.gz"); cal = pd.read_csv(O / "cal_meta.csv.gz"); pool = pd.concat([cal, te], ignore_index=True); N = len(pool)
SETS = {"A": [np.load(O / f"report_scores_s{s}.npz") for s in (0, 1, 2)], "B": [np.load(O / f"v2_base_s{s}.npz") for s in (0, 1, 2)]}
def kth(m, a=0.05):
    m = np.sort(m); k = int(np.floor(a * (len(m) + 1))); return -np.inf if k < 1 else m[k - 1]
rng = np.random.default_rng(0); subj, nsub = pd.factorize(pool.SUBJECT_ID); halves = [(rng.random(len(nsub)) < .5)[subj] for _ in range(200)]
out = ["Conformal cell miss rates (alpha 0.05): mean [SD across 3 seeds | SD across 200 splits]; G = global threshold, H = hedge-level (fallback to global if <40 confirmed cases). n_conf = confirmed cases in pooled cal+test."]
for k, f in enumerate(F):
    y = pool[f"y_{f}"].to_numpy(); st = pool[f"st_{f}"].to_numpy()
    for nm, Z in SETS.items():
        M = {(m, s): np.full((3, len(halves)), np.nan) for m in "GH" for s in ST}
        for si, z in enumerate(Z):
            sc = np.r_[z["P_cal"][:, k], z["P_test"][:, k]]
            for hi, h in enumerate(halves):
                lam = kth(sc[h & (y == 1)]); lgm = {s: (kth(sc[h & (y == 1) & (st == s)]) if (h & (y == 1) & (st == s)).sum() >= 40 else lam) for s in ST}
                thr = {"G": np.full(N, lam), "H": np.array([lgm[s] for s in range(5)])[st]}
                for m in "GH":
                    rel = sc <= thr[m]
                    for s in ST:
                        e = ~h & (y == 1) & (st == s)
                        if e.sum() >= 5: M[(m, s)][si, hi] = rel[e].mean()
        for s in ST:
            nconf = int(((y == 1) & (st == s)).sum())
            cells = []
            for m in "GH":
                a = M[(m, s)]
                if np.isnan(a).all(): continue
                cells.append(f"{m} {np.nanmean(a):.3f} [{np.nanstd(np.nanmean(a, axis=1), ddof=1):.3f} | {np.nanstd(np.nanmean(a, axis=0), ddof=1):.3f}]")
            out.append(f"{f:13s} set {nm} {ST[s]:9s} n_conf={nconf:5d}  " + "   ".join(cells))
s = "\n".join(out); print(s); (O / "conformal_sd.txt").write_text(s)

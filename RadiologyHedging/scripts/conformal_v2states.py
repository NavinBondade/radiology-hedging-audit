"""Conformal deferral by assertion state using the STRICTER lexicon (v2) states (CPU). Same procedure as conformal_sd.py (set A models, patient-level halves, 200 splits, alpha .05, fallback <40)."""
import warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; O = ROOT / "outputs"; F = ["pneumonia", "effusion", "pneumothorax", "edema"]; ST = {0: "absent", 1: "negated", 2: "affirmed", 3: "probable", 4: "possible"}
te = pd.read_csv(O / "test_meta.csv.gz"); cal = pd.read_csv(O / "cal_meta.csv.gz"); pool = pd.concat([cal, te], ignore_index=True); N = len(pool)
c = pd.read_parquet(ROOT / "data/chest.parquet", columns=["ROW_ID"]).reset_index(drop=True); v2 = pd.read_parquet(ROOT / "data/chest_v2_states.parquet").drop(columns="HADM_ID").reset_index(drop=True)
m = pd.concat([c, v2], axis=1); pool = pool.merge(m, on="ROW_ID", how="left"); assert len(pool) == N and pool["st2_pneumonia"].notna().all()
Z = [np.load(O / f"report_scores_s{s}.npz") for s in (0, 1, 2)]
def kth(a, al=0.05):
    a = np.sort(a); k = int(np.floor(al * (len(a) + 1))); return -np.inf if k < 1 else a[k - 1]
rng = np.random.default_rng(0); subj, nsub = pd.factorize(pool.SUBJECT_ID); halves = [(rng.random(len(nsub)) < .5)[subj] for _ in range(200)]
out = ["Conformal miss rates (alpha .05) with v2-lexicon states, set A. mean [SD across 3 seeds | SD across splits]; G global, H hedge-level (fallback <40 confirmed cases in calibration half). n_conf = confirmed cases in pooled data."]
for k, f in enumerate(F):
    y = pool[f"y_{f}"].to_numpy(); st = pool[f"st2_{f}"].to_numpy().astype(int); M = {(mm, s): np.full((3, len(halves)), np.nan) for mm in "GH" for s in ST}; rel_g, rel_h = [], []
    for si, z in enumerate(Z):
        sc = np.r_[z["P_cal"][:, k], z["P_test"][:, k]]
        for hi, h in enumerate(halves):
            lam = kth(sc[h & (y == 1)]); lgm = {s: (kth(sc[h & (y == 1) & (st == s)]) if (h & (y == 1) & (st == s)).sum() >= 40 else lam) for s in ST}
            thr = {"G": np.full(N, lam), "H": np.array([lgm[s] for s in range(5)])[st]}
            for mm in "GH":
                rel = sc <= thr[mm]
                for s in ST:
                    e = ~h & (y == 1) & (st == s)
                    if e.sum() >= 5: M[(mm, s)][si, hi] = rel[e].mean()
                (rel_g if mm == "G" else rel_h).append(rel[~h & (y == 0)].mean())
    for s in ST:
        nconf = int(((y == 1) & (st == s)).sum()); cells = []
        for mm in "GH":
            a = M[(mm, s)]
            if np.isnan(a).all(): continue
            cells.append(f"{mm} {np.nanmean(a):.3f} [{np.nanstd(np.nanmean(a, axis=1), ddof=1):.3f} | {np.nanstd(np.nanmean(a, axis=0), ddof=1):.3f}]")
        out.append(f"{f:13s} {ST[s]:9s} n_conf={nconf:5d}  " + "   ".join(cells))
    out.append(f"{f:13s} released non-confirmed: global {np.mean(rel_g):.3f}, hedge-level {np.mean(rel_h):.3f}\n")
s = "\n".join(out); print(s); (O / "conformal_v2states.txt").write_text(s)

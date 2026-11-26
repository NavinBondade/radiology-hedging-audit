"""Untouched-test conformal check (CPU). Threshold fitted on the calibration folds ONLY (patients in folds 6-7), then miss rates measured on the test folds (8-9),
which no threshold ever saw (no pooling, no re-splitting). Alpha 0.05; hedge-level thresholds fall back to global if <40 confirmed calibration cases.
Patient-cluster bootstrap (1000 resamples of patients within calibration and within test separately) gives the 95% intervals. Model sets A and B, mean over 3 seeds."""
import warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; O = ROOT / "outputs"; F = ["pneumonia", "effusion", "pneumothorax", "edema"]; ST = {0: "absent", 1: "negated", 2: "affirmed", 3: "probable", 4: "possible"}
te = pd.read_csv(O / "test_meta.csv.gz"); cal = pd.read_csv(O / "cal_meta.csv.gz")
assert not set(cal.SUBJECT_ID) & set(te.SUBJECT_ID), "calibration and test patients overlap"
SETS = {"A": [np.load(O / f"report_scores_s{s}.npz") for s in (0, 1, 2)], "B": [np.load(O / f"v2_base_s{s}.npz") for s in (0, 1, 2)]}
def kth(m, a=0.05):
    m = np.sort(m); k = int(np.floor(a * (len(m) + 1))); return -np.inf if k < 1 else m[k - 1]
def fit(sc, y, st):
    lam = kth(sc[y == 1]); return lam, {s: (kth(sc[(y == 1) & (st == s)]) if ((y == 1) & (st == s)).sum() >= 40 else lam) for s in ST}
def miss(sc_c, y_c, st_c, sc_t, y_t, st_t):
    lam, lg = fit(sc_c, y_c, st_c); r = {}
    for s in ST:
        e = (y_t == 1) & (st_t == s)
        if e.sum() < 5: r[s] = (np.nan, np.nan); continue
        r[s] = ((sc_t[e] <= lam).mean(), (sc_t[e] <= lg[s]).mean())
    return r
rng = np.random.default_rng(0); B = 1000
sc_idx, sc_n = pd.factorize(cal.SUBJECT_ID); st_idx, st_n = pd.factorize(te.SUBJECT_ID)
cal_rows = [np.where(sc_idx == i)[0] for i in range(len(sc_n))]; te_rows = [np.where(st_idx == i)[0] for i in range(len(st_n))]
boots = [(np.concatenate([cal_rows[i] for i in rng.integers(0, len(sc_n), len(sc_n))]), np.concatenate([te_rows[i] for i in rng.integers(0, len(st_n), len(st_n))])) for _ in range(B)]
out = [f"Untouched-test conformal (alpha 0.05, nominal miss 0.05 among confirmed cases). Calibration reports {len(cal)}, test reports {len(te)}, disjoint patients. Miss = share of confirmed cases with score <= threshold, i.e. released rather than flagged. G = global threshold, H = hedge-level. 95% CI by patient bootstrap (seed 0 model of each set, since seeds are near-identical)."]
for k, f in enumerate(F):
    yc, yt = cal[f"y_{f}"].to_numpy(), te[f"y_{f}"].to_numpy(); stc, stt = cal[f"st_{f}"].to_numpy(), te[f"st_{f}"].to_numpy()
    for nm, Z in SETS.items():
        pts = [miss(z["P_cal"][:, k], yc, stc, z["P_test"][:, k], yt, stt) for z in Z]
        z0 = Z[0]; sc_c, sc_t = z0["P_cal"][:, k], z0["P_test"][:, k]
        bs = [miss(sc_c[bc], yc[bc], stc[bc], sc_t[bt], yt[bt], stt[bt]) for bc, bt in boots]
        for s in ST:
            n = int(((yt == 1) & (stt == s)).sum()); g = np.nanmean([p[s][0] for p in pts]); h = np.nanmean([p[s][1] for p in pts])
            if np.isnan(g): out.append(f"{f:13s} set {nm} {ST[s]:9s} n_conf_test={n:4d}  (fewer than 5 confirmed cases)"); continue
            bg = np.nanpercentile([b[s][0] for b in bs], [2.5, 97.5]); bh = np.nanpercentile([b[s][1] for b in bs], [2.5, 97.5])
            out.append(f"{f:13s} set {nm} {ST[s]:9s} n_conf_test={n:4d}  G {g:.3f} ({bg[0]:.3f}-{bg[1]:.3f})   H {h:.3f} ({bh[0]:.3f}-{bh[1]:.3f})")
s = "\n".join(out); print(s); (O / "conformal_untouched.txt").write_text(s)

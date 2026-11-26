"""RQ2/RQ3 analysis (CPU): discrimination vs baselines, calibration by hedge state, hedge-edit probes, conformal deferral global vs hedge-level (Mondrian)."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; O = Path(__import__("os").environ.get("HR_OUT", ROOT / "outputs")); F = ["pneumonia", "effusion", "pneumothorax", "edema"]; ALPHA = 0.05
SEEDS = [s for s in (0, 1, 2) if (O / f"report_scores_s{s}.npz").exists()]; print("seeds:", SEEDS)
te = pd.read_csv(O / "test_meta.csv.gz"); cal = pd.read_csv(O / "cal_meta.csv.gz"); Z = {s: np.load(O / f"report_scores_s{s}.npz") for s in SEEDS}
ST = {0: "absent", 1: "negated", 2: "affirmed", 3: "hedged-probable", 4: "hedged-possible"}
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
# ---------- baselines on the same cal/test admissions (trained on train folds)
full = pd.read_csv(ROOT / "data/chest.csv.gz"); trn = full[full.fold <= 5]
print("\n=== A. Discrimination (AUROC for ICD-confirmed finding on test admissions); LMs mean+-sd over seeds ===")
tf = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=60000, sublinear_tf=True).fit(trn.TEXT.fillna("").str.lower().sample(60000, random_state=0))
Xtr = tf.transform(trn.TEXT.fillna("").str.lower()); te = te.merge(full[["ROW_ID", "TEXT"]], on="ROW_ID", how="left"); Xte = tf.transform(te.TEXT.fillna("").str.lower())
def demo(d): return np.c_[d.age.fillna(60).to_numpy() / 90, (d.GENDER == "M").astype(float), (d.view == "portable").astype(float)]
base = {}
for k, f in enumerate(F):
    ytr, yte = trn[f"y_{f}"].to_numpy(), te[f"y_{f}"].to_numpy(); r = {}
    ohe = lambda d: np.eye(5)[d[f"st_{f}"].to_numpy()]
    r["demographics only"] = LogisticRegression(max_iter=300).fit(demo(trn), ytr).predict_proba(demo(te))[:, 1]
    r["hedge-state lexicon + demographics"] = LogisticRegression(max_iter=300).fit(np.c_[ohe(trn), demo(trn)], ytr).predict_proba(np.c_[ohe(te), demo(te)])[:, 1]
    r["TF-IDF LR (n-grams)"] = LogisticRegression(C=4, max_iter=300).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    base[f] = r
    print(f"{f:14s}" + "  ".join(f"{n}: {roc_auc_score(yte, p):.3f}" for n, p in r.items()) + "  | LMs: " + (f"{np.mean([roc_auc_score(yte, Z[s]['P_test'][:, k]) for s in SEEDS]):.3f} +- {np.std([roc_auc_score(yte, Z[s]['P_test'][:, k]) for s in SEEDS], ddof=1) if len(SEEDS) > 1 else float('nan'):.3f}"))
# ---------- B calibration by state
print("\n=== B. Does the model's confidence match confirmation within each hedge state? (seed-mean predicted vs observed rate, test) ===")
for k, f in enumerate(F):
    p = np.mean([Z[s]["P_test"][:, k] for s in SEEDS], axis=0); y = te[f"y_{f}"].to_numpy()
    print(f"{f}: " + "; ".join(f"{ST[s]}: pred {p[te[f'st_{f}'] == s].mean():.3f} / obs {y[te[f'st_{f}'] == s].mean():.3f} (n={(te[f'st_{f}'] == s).sum()})" for s in (1, 2, 3, 4)))
# ---------- C probes
print("\n=== C. Hedge-edit probes (affirmed reports; edit only the first mention of the finding), logit change vs original, mean over seeds ===")
for f in F:
    o = {s: Z[s] for s in SEEDS}; rows = {}
    for v in ("possible", "probable", "cannot_exclude", "negated"):
        d = np.mean([np.mean(logit(Z[s][f"probe_{f}_{v}"]) - logit(Z[s][f"probe_{f}_orig"])) for s in SEEDS]); rows[v] = d
    ordp = np.mean([np.mean((Z[s][f"probe_{f}_orig"] >= Z[s][f"probe_{f}_probable"]) & (Z[s][f"probe_{f}_probable"] >= Z[s][f"probe_{f}_possible"]) & (Z[s][f"probe_{f}_possible"] >= Z[s][f"probe_{f}_negated"])) for s in SEEDS])
    pn = np.mean([np.mean(Z[s][f"probe_{f}_negated"] < Z[s][f"probe_{f}_orig"]) for s in SEEDS])
    strip = np.mean([np.mean(Z[s][f"probeH_{f}_stripped"] > Z[s][f"probeH_{f}_orig"]) for s in SEEDS]); dstrip = np.mean([np.mean(logit(Z[s][f"probeH_{f}_stripped"]) - logit(Z[s][f"probeH_{f}_orig"])) for s in SEEDS])
    for tag in ("", "ALL_"):
        r2 = {v: np.mean([np.mean(logit(Z[s][f"probe_{f}_{tag}{v}"]) - logit(Z[s][f"probe_{f}_orig"])) for s in SEEDS]) for v in ("possible", "probable", "cannot_exclude", "negated") if f"probe_{f}_{tag}{v}" in Z[SEEDS[0]].files}
        if r2 and tag: print(f"{f:14s}  EDIT ALL MENTIONS  dlogit: " + " ".join(f"{k} {v:+.2f}" for k, v in r2.items()) + (f" | order holds {np.mean([np.mean((Z[s][f'probe_{f}_orig'] >= Z[s][f'probe_{f}_ALL_probable']) & (Z[s][f'probe_{f}_ALL_probable'] >= Z[s][f'probe_{f}_ALL_possible']) & (Z[s][f'probe_{f}_ALL_possible'] >= Z[s][f'probe_{f}_ALL_negated'])) for s in SEEDS]):.2f}" if f"probe_{f}_ALL_negated" in Z[SEEDS[0]].files else ""))
    if f"probe_{f}_mild" in Z[SEEDS[0]].files: print(f"{f:14s}  CONTROL neutral word 'mild' dlogit {np.mean([np.mean(logit(Z[s][f'probe_{f}_mild']) - logit(Z[s][f'probe_{f}_orig'])) for s in SEEDS]):+.2f}")
    print(f"{f:14s}n={len(Z[SEEDS[0]][f'probe_{f}_rows'])}  dlogit: " + " ".join(f"{k} {v:+.2f}" for k, v in rows.items()) + f" | full order orig>=probable>=possible>=negated holds {ordp:.2f}; negated<orig {pn:.2f} | removing a hedge on hedged reports raises score in {strip:.2f} (mean dlogit {dstrip:+.2f}, n={len(Z[SEEDS[0]][f'probeH_{f}_rows'])})")
# ---------- D conformal
print("\n=== D. Conformal deferral. A finding is 'cleared' if score <= lambda; critical = ICD-confirmed. Pool cal+test admissions, 200 random patient-level half/half splits, small-cell fallback if <40 confirmed cases in calibration half, alpha=0.05, mean over seeds ===")
rng = np.random.default_rng(0); pool = pd.concat([cal, te], ignore_index=True); N = len(pool)
ck = lambda s, k: np.r_[Z[s]["P_cal"][:, k], Z[s]["P_test"][:, k]]
def kth(m, a): m = np.sort(m); k = int(np.floor(a * (len(m) + 1))); return -np.inf if k < 1 else m[k - 1]
subj, nsub = pd.factorize(pool.SUBJECT_ID); halves = [(rng.random(len(nsub)) < .5)[subj] for _ in range(200)]   # halves split by PATIENT
for k, f in enumerate(F):
    y = pool[f"y_{f}"].to_numpy(); st = pool[f"st_{f}"].to_numpy(); ab = pd.cut(pool.age, [-1, 39, 64, 79, 200], labels=False).to_numpy()
    res = {"global": {s: [] for s in list(ST) + ["rel"]}, "hedge-level": {s: [] for s in list(ST) + ["rel"]}}
    for seed in SEEDS:
        sc = ck(seed, k)
        for h in halves:
            lam = kth(sc[h & (y == 1)], ALPHA); lg = {s: (kth(sc[h & (y == 1) & (st == s)], ALPHA) if (h & (y == 1) & (st == s)).sum() >= 40 else lam) for s in ST}
            for nm, thr in (("global", np.full(N, lam)), ("hedge-level", np.array([lg[s] for s in range(5)])[st])):
                rel = sc <= thr
                for s in ST:
                    e = ~h & (y == 1) & (st == s)
                    if e.sum(): res[nm][s].append(rel[e].mean())
                res[nm]["rel"].append(rel[~h & (y == 0)].mean())
    print(f"\n{f}: critical (confirmed) share {y.mean():.3f}")
    for nm, r in res.items():
        print(f"  {nm:12s} miss by state: " + "; ".join(f"{ST[s]} {np.mean(r[s]):.3f}" for s in ST if r[s]) + f" | released non-critical {np.mean(r['rel']):.3f}")

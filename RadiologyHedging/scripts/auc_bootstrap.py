"""Patient-cluster bootstrap CIs for the AUROC difference between Bio_ClinicalBERT (mean of 3 seeds, set A and set B separately) and TF-IDF logistic regression (CPU).
Test = folds 8-9, one report per admission. 1000 bootstrap replicates resampling PATIENTS."""
import warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; O = ROOT / "outputs"; F = ["pneumonia", "effusion", "pneumothorax", "edema"]
te = pd.read_csv(O / "test_meta.csv.gz"); full = pd.read_csv(ROOT / "data/chest.csv.gz"); trn = full[full.fold <= 5]
te = te.merge(full[["ROW_ID", "TEXT"]], on="ROW_ID", how="left")
tf = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=60000, sublinear_tf=True).fit(trn.TEXT.fillna("").str.lower().sample(60000, random_state=0))
Xtr = tf.transform(trn.TEXT.fillna("").str.lower()); Xte = tf.transform(te.TEXT.fillna("").str.lower())
A = np.mean([np.load(O / f"report_scores_s{s}.npz")["P_test"] for s in (0, 1, 2)], axis=0); B = np.mean([np.load(O / f"v2_base_s{s}.npz")["P_test"] for s in (0, 1, 2)], axis=0)
subj, inv = np.unique(te.SUBJECT_ID.to_numpy(), return_inverse=True); rng = np.random.default_rng(0); order = np.argsort(inv); starts = np.r_[0, np.cumsum(np.bincount(inv))]
members = [order[starts[i]:starts[i + 1]] for i in range(len(subj))]
out = ["AUROC difference (Bio_ClinicalBERT mean of 3 seeds minus TF-IDF LR) with patient-cluster bootstrap 95% CI (1000 reps). Point AUROCs in brackets: [LM, TF-IDF]."]
for k, f in enumerate(F):
    y = te[f"y_{f}"].to_numpy(); lr = LogisticRegression(C=4, max_iter=300).fit(Xtr, trn[f"y_{f}"].to_numpy()).predict_proba(Xte)[:, 1]
    for nm, P in (("set A", A), ("set B", B)):
        diffs = []
        for _ in range(1000):
            ix = np.concatenate([members[j] for j in rng.integers(0, len(subj), len(subj))])
            if y[ix].min() == y[ix].max(): continue
            diffs.append(roc_auc_score(y[ix], P[ix, k]) - roc_auc_score(y[ix], lr[ix]))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        out.append(f"{f:13s} {nm}: diff {roc_auc_score(y, P[:, k]) - roc_auc_score(y, lr):+.4f} [{lo:+.4f}, {hi:+.4f}]   [{roc_auc_score(y, P[:, k]):.4f}, {roc_auc_score(y, lr):.4f}]")
s = "\n".join(out); print(s); (O / "auc_bootstrap.txt").write_text(s)

"""RQ1: how often is a hedged finding 'confirmed' by an ICD code on the same admission? (CPU)
Unit = (admission, finding): one random chest report per admission among those that mention the finding (any state). Bootstrap over admissions."""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; df = pd.read_parquet(ROOT / "data/chest.parquet"); rng = np.random.default_rng(0)
NAMES = {1: "negated", 2: "affirmed", 3: "hedged-probable", 4: "hedged-possible"}; FINDS = ["pneumonia", "effusion", "pneumothorax", "edema"]
df["ageband"] = pd.cut(df.age, [-1, 39, 64, 79, 200], labels=["<40", "40-64", "65-79", "80+"])
def ci(y, g, B=400):
    r = np.array([y[rng.integers(0, len(y), len(y))].mean() for _ in range(B)]); return f"{y.mean():.3f} [{np.quantile(r, .025):.3f}, {np.quantile(r, .975):.3f}]"
print("RQ1a. Confirmation rate (ICD code on same admission) by assertion state, one random report per admission mentioning the finding")
tabs = {}
for f in FINDS:
    d = df[df[f"st_{f}"] > 0].sample(frac=1, random_state=0).drop_duplicates("HADM_ID"); tabs[f] = d
    print(f"\n{f}: n={len(d):,} admissions mentioning; overall code rate {d[f'y_{f}'].mean():.3f}")
    for s, n in NAMES.items():
        y = d[f"y_{f}"][d[f"st_{f}"] == s].to_numpy()
        if len(y) >= 30: print(f"   {n:18s} n={len(y):6d}  confirmed {ci(y, None)}")
print("\nRQ1b. Is the hedge ORDER monotone (affirmed > probable > possible > negated)? Fraction of findings where confirmation rates are in that order:")
ok = sum(tabs[f].groupby(f"st_{f}")[f"y_{f}"].mean().reindex([2, 3, 4, 1]).is_monotonic_decreasing for f in FINDS); print(f"   {ok} of {len(FINDS)}")
print("\nRQ1c. Hedged = probable or possible. Confirmation rate of HEDGED findings by subgroup (pooled over findings are NOT mixed: pneumonia and edema shown separately)")
for f in ("pneumonia", "edema", "effusion"):
    d = tabs[f]; h = d[d[f"st_{f}"].isin([3, 4])]; print(f"\n{f} (hedged n={len(h)})")
    for col in ("ageband", "GENDER", "view"):
        print("   " + "; ".join(f"{k}: {v.mean():.3f} (n={len(v)})" for k, v in h.groupby(col, observed=True)[f"y_{f}"]))
print("\nRQ1d. Same, difference hedged-possible minus affirmed rate within subgroup (how far below 'sure' a hedge sits):")
for f in ("pneumonia", "edema"):
    d = tabs[f]
    for col in ("ageband", "GENDER", "view"):
        s = []
        for k, v in d.groupby(col, observed=True):
            a, p = v[f"y_{f}"][v[f"st_{f}"] == 2], v[f"y_{f}"][v[f"st_{f}"] == 4]
            if len(p) >= 30: s.append(f"{k}: {p.mean()-a.mean():+.3f}")
        print(f"   {f:10s} {col:8s} " + "; ".join(s))

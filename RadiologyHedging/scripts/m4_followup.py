"""MIMIC-IV-Note replication of the follow-up resolution outcome (CPU, local). Next chest report in the same admission (strictly later charttime); resolved-negative = next report negates the finding
among next reports that mention it. Index states from lexicon v2 (and v1). Patient-cluster bootstrap (300) for gaps possible-vs-plain and probable-vs-plain."""
import warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; F = ["pneumonia", "effusion", "pneumothorax", "edema"]
d = pd.read_parquet(ROOT / "data/m4_chest.parquet", columns=["note_id", "subject_id", "hadm_id", "charttime"] + [f"st_{f}" for f in F] + [f"st2_{f}" for f in F])
d = d.sort_values(["hadm_id", "charttime", "note_id"]).reset_index(drop=True)
same = (d.hadm_id.values[1:] == d.hadm_id.values[:-1]) & (d.charttime.values[1:] > d.charttime.values[:-1]); idx = np.where(same)[0]
NAME = {0: "absent", 1: "negated", 2: "plain", 3: "probable", 4: "possible"}; rng = np.random.default_rng(0); pid = d.subject_id.values; subj, inv = np.unique(pid, return_inverse=True)
out = [f"MIMIC-IV-Note follow-up resolution: {len(d)} chest reports, {len(idx)} index->next pairs ({len(idx)/len(d):.1%} have a later chest report in the same admission)."]
for lex, pre in (("v2", "st2_"), ("v1", "st_")):
    for f in F:
        col = pre + f; s_idx = d[col].values; nxt = np.full(len(d), -1); nxt[idx] = d[col].values[idx + 1]; out.append(f"--- {f}, lexicon {lex}")
        for c in (2, 3, 4, 1):
            m = s_idx == c; fu = nxt[m] >= 0; row = nxt[m][fu]; ment = row[row != 0]
            out.append(f"   {NAME[c]:9s} n={int(m.sum()):6d} follow-up {fu.mean():.3f} | resolved-negative {np.mean(ment == 1) if len(ment) else np.nan:.3f} (n mentioned={len(ment)})")
        def rn(wt):
            r = {}
            for c in (2, 3, 4):
                m = (s_idx == c) & (nxt >= 0) & (nxt != 0); den = wt[m].sum(); r[c] = (wt[m] * (nxt[m] == 1)).sum() / den if den else np.nan
            return r[4] - r[2], r[3] - r[2]
        base = rn(np.ones(len(d))); bs = []
        for _ in range(300):
            pick = rng.integers(0, len(subj), len(subj)); bs.append(rn(np.bincount(pick, minlength=len(subj))[inv]))
        lo, hi = np.nanpercentile(np.array(bs), [2.5, 97.5], axis=0)
        out.append(f"   resolved-negative gap vs plain: possible {base[0]:+.3f} [{lo[0]:+.3f}, {hi[0]:+.3f}]; probable {base[1]:+.3f} [{lo[1]:+.3f}, {hi[1]:+.3f}]\n")
s = "\n".join(out); print(s); (ROOT / "outputs/m4_followup.txt").write_text(s)

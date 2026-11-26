"""Follow-up resolution outcome (CPU, local). For each chest report, find the NEXT chest report in the same admission (strictly later timestamp) and ask what it says about
the same finding. This is a radiology-based outcome independent of ICD codes. Selection bias: only patients who get a follow-up scan appear, so the follow-up rate per index state is reported.
Index states: v1 and v2 lexicons. Next-report states: same lexicon. Cluster bootstrap by patient (300 reps) for the headline contrasts."""
import re, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; F = ["pneumonia", "effusion", "pneumothorax", "edema"]
d = pd.read_parquet(ROOT / "data/chest.parquet", columns=["ROW_ID", "SUBJECT_ID", "HADM_ID", "CHARTDATE", "TEXT"] + [f"st_{f}" for f in F])
v2 = pd.read_parquet(ROOT / "data/chest_v2_states.parquet"); d = pd.concat([d.reset_index(drop=True), v2.drop(columns="HADM_ID").reset_index(drop=True)], axis=1)
tm = d.TEXT.str.extract(r"\]\s*(\d{1,2}:\d{2}\s*[AP]M)", flags=re.I)[0]
d["ts"] = pd.to_datetime(d.CHARTDATE.astype(str) + " " + tm.fillna("12:00 AM"), errors="coerce")
d["has_time"] = tm.notna(); d = d.drop(columns="TEXT").sort_values(["HADM_ID", "ts", "ROW_ID"]).reset_index(drop=True)
same = (d.HADM_ID.values[1:] == d.HADM_ID.values[:-1]) & (d.ts.values[1:] > d.ts.values[:-1])
idx = np.where(same)[0]; print("reports", len(d), "with a later report in the same admission:", len(idx), f"({len(idx)/len(d):.1%}); timestamps parsed: {d.has_time.mean():.1%}")
NAME = {0: "absent", 1: "negated", 2: "plain", 3: "probable", 4: "possible"}; rng = np.random.default_rng(0)
out = [f"Follow-up resolution. {len(idx)} index->next pairs ({len(idx)/len(d):.1%} of chest reports have a later chest report in the same admission).",
       "Columns: index state | n index reports | follow-up rate | among followed up: next report says [plain, probable, possible, negated, absent] | 'resolved-negative' = negated / (negated + plain + probable + possible) among pairs where the next report mentions the finding.\n"]
for lex, pre in (("v1", "st_"), ("v2", "st2_")):
    for f in F:
        col = pre + f; s_idx = d[col].values; nxt = np.full(len(d), -1); nxt[idx] = d[col].values[idx + 1]; pid = d.SUBJECT_ID.values
        out.append(f"--- {f}, lexicon {lex}")
        for c in (2, 3, 4, 1):
            m = s_idx == c; n = int(m.sum()); fu = nxt[m] >= 0; row = nxt[m][fu]
            shares = [np.mean(row == k) for k in (2, 3, 4, 1, 0)] if len(row) else [np.nan] * 5
            ment = row[row != 0]; resneg = np.mean(ment == 1) if len(ment) else np.nan
            out.append(f"   {NAME[c]:9s} n={n:6d} follow-up {fu.mean():.3f} | next: plain {shares[0]:.3f} probable {shares[1]:.3f} possible {shares[2]:.3f} negated {shares[3]:.3f} absent {shares[4]:.3f} | resolved-negative {resneg:.3f} (n mentioned={len(ment)})")
        # headline contrast with patient-cluster bootstrap: P(next mentions & negated | index state) among followed up and mentioned, possible vs plain
        def stat(sel):
            r = {}
            for c in (2, 3, 4):
                m = (s_idx == c) & (nxt >= 0) & (nxt != 0) & sel; r[c] = np.mean(nxt[m] == 1) if m.sum() else np.nan
            return r[4] - r[2], r[3] - r[2]
        base = stat(np.ones(len(d), bool)); subj, inv = np.unique(pid, return_inverse=True); bs = []
        for _ in range(300):
            w = rng.integers(0, 2, len(subj)) * 0  # placeholder to keep rng stream stable
            pick = rng.integers(0, len(subj), len(subj)); cnt = np.bincount(pick, minlength=len(subj)); wt = cnt[inv]
            r = {}
            for c in (2, 3, 4):
                m = (s_idx == c) & (nxt >= 0) & (nxt != 0); den = wt[m].sum(); r[c] = (wt[m] * (nxt[m] == 1)).sum() / den if den else np.nan
            bs.append((r[4] - r[2], r[3] - r[2]))
        bs = np.array(bs); lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
        out.append(f"   resolved-negative gap vs plain: possible {base[0]:+.3f} [{lo[0]:+.3f}, {hi[0]:+.3f}]; probable {base[1]:+.3f} [{lo[1]:+.3f}, {hi[1]:+.3f}] (patient-cluster bootstrap, 300 reps)\n")
s = "\n".join(out); print(s); (ROOT / "outputs/followup_outcome.txt").write_text(s)

"""MIMIC-IV-Note replication of RQ1 (CPU, local): confirmation rate by hedge state, and adjusted odds ratios vs AFFIRMED (age per decade, sex, portable view; patient-clustered SEs).
Outcome: ICD code for the condition on the same admission. ICD-9 patterns as in MIMIC-III; ICD-10 mapping (ours, not validated): pneumonia J12-J18, effusion J90/J91, pneumothorax J93/J95.81x, heart failure/edema I50/J81.
One random report per admission."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.api as sm
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; H = Path(__import__("os").environ.get("MIMIC_IV_HOSP_DIR", ROOT / "data/raw/mimic-iv-hosp")); F = ["pneumonia", "effusion", "pneumothorax", "edema"]
I9 = {"pneumonia": r"^48[1-6]", "effusion": r"^511", "pneumothorax": r"^512", "edema": r"^428|^5184"}
I10 = {"pneumonia": r"^J1[2-8]", "effusion": r"^J9[01]", "pneumothorax": r"^J93|^J95811", "edema": r"^I50|^J81"}
d = pd.read_parquet(ROOT / "data/m4_chest.parquet", columns=["subject_id", "hadm_id", "exam"] + [f"st_{f}" for f in F] + [f"st2_{f}" for f in F])
dx = pd.read_csv(H / "diagnoses_icd.csv.gz", usecols=["hadm_id", "icd_code", "icd_version"], dtype={"icd_code": str})
for f in F:
    ok = ((dx.icd_version == 9) & dx.icd_code.str.contains(I9[f])) | ((dx.icd_version == 10) & dx.icd_code.str.contains(I10[f])); d[f"y_{f}"] = d.hadm_id.isin(set(dx[ok].hadm_id)).astype(int)
ad = pd.read_csv(H / "admissions.csv.gz", usecols=["hadm_id"]); pt = pd.read_csv(H / "patients.csv.gz", usecols=["subject_id", "gender", "anchor_age"])
d = d.merge(pt, on="subject_id"); d["portable"] = d.exam.str.upper().str.contains("PORT").astype(float)
adm_dx = set(dx.hadm_id); d = d[d.hadm_id.isin(adm_dx)]  # admissions with at least one diagnosis row
d = d.sample(frac=1, random_state=0).drop_duplicates("hadm_id").reset_index(drop=True)
out = [f"MIMIC-IV-Note RQ1 replication: {len(d)} admissions (one random chest report each, admissions with diagnosis codes); ICD-9 and ICD-10 combined.", "Confirmation rate by state [n]:"]
NAME = {1: "negated", 3: "hedged-probable", 4: "hedged-possible"}; ST = {1: "negated", 2: "plain", 3: "probable", 4: "possible"}
for lex, pre in (("v1", "st_"), ("v2", "st2_")):
    out.append(f"-- lexicon {lex}")
    for f in F:
        out.append(f"   {f:13s} base rate {d[f'y_{f}'].mean():.3f} | " + "  ".join(f"{ST[c]} {d[d[pre + f] == c][f'y_{f}'].mean():.3f} [{int((d[pre + f] == c).sum())}]" for c in (1, 2, 3, 4)))
out.append("\nAdjusted odds ratios vs affirmed (patient-clustered 95% CI):")
for lex, pre in (("v1", "st_"), ("v2", "st2_")):
    for f in F:
        s = d[d[pre + f].isin([1, 2, 3, 4])].copy(); X = pd.DataFrame({NAME[c]: (s[pre + f] == c).astype(float) for c in NAME}); X["age_decade"] = (s.anchor_age - 60) / 10; X["male"] = (s.gender == "M").astype(float); X["portable"] = s.portable
        r = sm.Logit(s[f"y_{f}"].astype(float), sm.add_constant(X)).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(s.subject_id)[0]}); ci = r.conf_int()
        out.append(f"   {f:13s} lexicon {lex} | " + "; ".join(f"{k} OR {np.exp(r.params[k]):.2f} [{np.exp(ci.loc[k, 0]):.2f}, {np.exp(ci.loc[k, 1]):.2f}]" for k in NAME.values()))
t = "\n".join(out); print(t); (ROOT / "outputs/m4_rq1.txt").write_text(t)

"""RQ1 robustness (CPU): (1) age/sex/view-adjusted odds ratios for hedge state vs affirmed; (2) alternative outcome definitions
(any ICD code vs code in the first 5 diagnosis positions); (3) hedge states from lexicon v1 vs v2. One random report per admission."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.api as sm
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
from prep_reports import FIND, ICD
SRC = Path(__import__("os").environ.get("MIMIC_III_DIR", Path(__file__).resolve().parents[1] / "data/raw/mimic-iii"))
df = pd.read_parquet(ROOT / "data/chest.parquet", columns=["HADM_ID", "SUBJECT_ID", "age", "GENDER", "view"] + [f"st_{f}" for f in FIND] + [f"y_{f}" for f in FIND])
v2 = pd.read_parquet(ROOT / "data/chest_v2_states.parquet"); assert (v2.HADM_ID.to_numpy() == df.HADM_ID.to_numpy()).all(); df = df.join(v2.drop(columns="HADM_ID"))
dx = pd.read_csv(SRC / "DIAGNOSES_ICD.csv.gz", usecols=["HADM_ID", "SEQ_NUM", "ICD9_CODE"]); dx["ICD9_CODE"] = dx.ICD9_CODE.astype(str)
df = df.sample(frac=1, random_state=0).drop_duplicates("HADM_ID").reset_index(drop=True)
lines = ["RQ1 robustness. Odds ratios vs AFFIRMED, adjusted for age (per decade), sex, portable view. Logistic regression, 95% CI with standard errors clustered by patient (SUBJECT_ID).\n"]
NAME = {1: "negated", 3: "hedged-probable", 4: "hedged-possible"}
for f in FIND:
    ids5 = set(dx[(dx.SEQ_NUM <= 5) & dx.ICD9_CODE.str.contains(ICD[f])].HADM_ID); df[f"y5_{f}"] = df.HADM_ID.isin(ids5).astype(int)
    for lex, col in (("v1", f"st_{f}"), ("v2", f"st2_{f}")):
        for outc, ycol in (("any code", f"y_{f}"), ("code in top-5 positions", f"y5_{f}")):
            d = df[df[col].isin([1, 2, 3, 4])].copy()
            Xd = pd.DataFrame({f"{NAME[c]}": (d[col] == c).astype(float) for c in NAME}); Xd["age_decade"] = (d.age - 60) / 10; Xd["male"] = (d.GENDER == "M").astype(float); Xd["portable"] = (d.view == "portable").astype(float)
            r = sm.Logit(d[ycol].astype(float), sm.add_constant(Xd)).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(d.SUBJECT_ID)[0]}); ci = r.conf_int()
            lines.append(f"{f:13s} lexicon {lex}  outcome {outc:25s} base rate {d[ycol].mean():.3f} | " + "; ".join(f"{k} OR {np.exp(r.params[k]):.2f} [{np.exp(ci.loc[k, 0]):.2f}, {np.exp(ci.loc[k, 1]):.2f}]" for k in NAME.values()))
    lines.append("")
s = "\n".join(lines); print(s); (ROOT / "outputs/rq1_robust.txt").write_text(s)

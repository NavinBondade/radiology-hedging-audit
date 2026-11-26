"""Chest-report preprocessing (CPU, parallel): per-report assertion state of four findings + hedge level, outcome = ICD-9 on same admission."""
import re, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; SRC = Path(__import__("os").environ.get("MIMIC_III_DIR", Path(__file__).resolve().parents[1] / "data/raw/mimic-iii"))
FIND = {"pneumonia": r"pneumonia|consolidat|infiltrat|airspace (?:disease|opacit)|pneumonitis",
        "effusion": r"effusion", "pneumothorax": r"pneumothora", "edema": r"edema|\bchf\b|congestive|vascular congestion|venous (?:congestion|hypertension)"}
ICD = {"pneumonia": r"^48[1-6]", "effusion": r"^511", "pneumothorax": r"^512", "edema": r"^428|^5184"}
NEG = re.compile(r"\b(?:no|without|negative for|free of|clear of|resolved|resolution of|no evidence of|no definite|absence of|rule[sd]? out)\b")
H_PROB = re.compile(r"\b(?:likely|probabl[ey]|consistent with|compatible with|suggest(?:s|ive|ing)?|presumabl[ey]|suspicious|concerning for)\b")
H_POSS = re.compile(r"\b(?:possib(?:le|ly|ility)|may|might|could|questionabl[ey]|cannot (?:be )?(?:exclude[d]?|ruled out)|can not (?:be )?exclude[d]?|not (?:be )?excluded|versus|differential|equivocal)\b|\?")
SPLIT = re.compile(r"(?<=[.!?])\s+|\n\s*\n|\n(?=[A-Z ]+:)")
RX = {k: re.compile(v) for k, v in FIND.items()}
RANK = {0: 0, 1: 1, 4: 2, 3: 3, 2: 4}   # state codes: 0 absent, 1 negated, 2 affirmed, 3 hedged-probable, 4 hedged-possible
def one(text):
    t = text.lower() if isinstance(text, str) else ""
    sents = [s for s in SPLIT.split(t) if s]; st = {k: 0 for k in FIND}; nh = 0
    for s in sents:
        hp, hq = bool(H_PROB.search(s)), bool(H_POSS.search(s)); nh += hp + hq
        for k, rx in RX.items():
            m = rx.search(s)
            if not m: continue
            pre = s[max(0, m.start() - 60):m.start()]
            code = 1 if NEG.search(pre) else (4 if hq else (3 if hp else 2))
            if RANK[code] > RANK[st[k]]: st[k] = code
    return [st[k] for k in FIND] + [nh, len(t.split())]
def chunk(texts): return [one(t) for t in texts]
def main():
    df = pd.read_parquet(ROOT / "data/radiology.parquet")
    df = df[df.DESCRIPTION.str.upper().fillna("").str.contains("CHEST") & df.HADM_ID.notna()].copy(); df["HADM_ID"] = df.HADM_ID.astype(int)
    print("chest reports with admission:", len(df), "admissions", df.HADM_ID.nunique(), flush=True)
    parts = np.array_split(df.TEXT.to_numpy(object), 60)
    with Pool(6) as p: res = sum(p.map(chunk, parts), [])
    F = pd.DataFrame(res, columns=[f"st_{k}" for k in FIND] + ["n_hedge", "n_words"], index=df.index)
    df = pd.concat([df, F], axis=1)
    dx = pd.read_csv(SRC / "DIAGNOSES_ICD.csv.gz", usecols=["HADM_ID", "ICD9_CODE"]); dx["ICD9_CODE"] = dx.ICD9_CODE.astype(str)
    for k, pat in ICD.items():
        ids = set(dx[dx.ICD9_CODE.str.contains(pat)].HADM_ID); df[f"y_{k}"] = df.HADM_ID.isin(ids).astype(int)
    pt = pd.read_csv(SRC / "PATIENTS.csv", usecols=["SUBJECT_ID", "GENDER", "DOB"]); ad = pd.read_csv(SRC / "ADMISSIONS.csv", usecols=["HADM_ID", "ADMITTIME", "HOSPITAL_EXPIRE_FLAG"])
    df = df.merge(pt, on="SUBJECT_ID").merge(ad, on="HADM_ID")
    df["age"] = (pd.to_datetime(df.ADMITTIME).dt.year - pd.to_datetime(df.DOB).dt.year).clip(upper=90)
    df["view"] = np.where(df.DESCRIPTION.str.upper().str.contains("PORT"), "portable", "PA/lateral/other")
    df["fold"] = (pd.util.hash_array(df.SUBJECT_ID.to_numpy()) % 10).astype(int)       # 0-5 train, 6-7 calibration, 8-9 test (by patient)
    df.drop(columns=["DOB", "ADMITTIME"]).to_parquet(ROOT / "data/chest.parquet")
    print("saved", len(df), flush=True)
    for k in FIND:
        c = df[f"st_{k}"].value_counts(normalize=True).sort_index().round(3).to_dict(); print(k, "state share (0 abs,1 neg,2 aff,3 prob,4 poss):", c, "| code rate", round(df[f"y_{k}"].mean(), 3))
if __name__ == "__main__": main()

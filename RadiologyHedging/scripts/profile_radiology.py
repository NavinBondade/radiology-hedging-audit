"""Profile MIMIC-III radiology reports (CPU). Aggregates only are printed; the extracted reports stay in data/ (local, DUA)."""
import re, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
# hedge cues (lowercase regexes, whole-phrase); taxonomy: epistemic probability / possibility / exclusion hedges / recommendation hedges
CUES = {"possible": r"\bpossib(?:le|ly|ility)\b", "probable/likely": r"\b(?:probabl[ey]|likely|presumably|presumed)\b", "may/might/could": r"\b(?:may|might|could)\b",
        "suggest/suspicious": r"\b(?:suggest(?:s|ive|ing)?|suspicious|suspect(?:ed)?|concerning for)\b", "cannot exclude/rule out": r"\b(?:cannot|can not|not) (?:be )?(?:exclude[d]?|ruled out)\b|\bcan(?:not)? rule out\b|\bto exclude\b|\bto rule out\b",
        "consistent with": r"\bconsistent with\b|\bcompatible with\b|\bcompatible\b", "versus/differential": r"\bversus\b|\bvs\.?\b|\bdifferential\b|\bor\b(?= \w+ (?:process|disease|effusion))",
        "question/? ": r"\?|\bquestionabl[ey]\b|\bequivocal\b|\bindeterminate\b", "correlate clinically": r"\bclinical correlation\b|\bcorrelate clinically\b|\brecommend(?:ed|ation)?\b|\bfollow[- ]?up\b"}


def _count(texts):
    low = [t.lower() if isinstance(t, str) else "" for t in texts]
    rx = {k: re.compile(v) for k, v in CUES.items()}
    return pd.DataFrame({k: [len(r.findall(t)) for t in low] for k, r in rx.items()})

def main():
    ROOT = Path(__file__).resolve().parents[1]; SRC = Path(__import__("os").environ.get("MIMIC_III_DIR", Path(__file__).resolve().parents[1] / "data/raw/mimic-iii"))
    out = ROOT / "data/radiology.parquet"
    if not out.exists():
        parts = []
        for ch in pd.read_csv(SRC / "NOTEEVENTS.csv", usecols=["ROW_ID", "SUBJECT_ID", "HADM_ID", "CHARTDATE", "CATEGORY", "DESCRIPTION", "ISERROR", "TEXT"], chunksize=100000):
            ch = ch[(ch.CATEGORY == "Radiology") & (ch.ISERROR.isna())]; parts.append(ch.drop(columns=["CATEGORY", "ISERROR"]))
        df = pd.concat(parts, ignore_index=True); df.to_parquet(out)
    df = pd.read_parquet(out); print(f"radiology reports (non-error): {len(df):,}; patients {df.SUBJECT_ID.nunique():,}; admissions {df.HADM_ID.nunique():,}")
    pt = pd.read_csv(SRC / "PATIENTS.csv", usecols=["SUBJECT_ID", "GENDER", "DOB"]); ad = pd.read_csv(SRC / "ADMISSIONS.csv", usecols=["HADM_ID", "ADMITTIME", "ETHNICITY", "HOSPITAL_EXPIRE_FLAG"])
    df["kind"] = df.DESCRIPTION.str.upper().fillna("")
    mod = np.select([df.kind.str.contains("CHEST"), df.kind.str.contains(r"\bCT\b|CT HEAD|CT ABD|CTA"), df.kind.str.contains("MR|MRI"), df.kind.str.contains("ABD"), df.kind.str.contains("US|ULTRASOUND")],
                    ["chest (x-ray/other)", "CT", "MRI", "abdomen", "ultrasound"], "other")
    df["modality"] = mod
    print("\nreport kinds (share):\n", df.modality.value_counts(normalize=True).round(3).to_string())
    print("\ntop 12 DESCRIPTION values:\n", df.DESCRIPTION.value_counts().head(12).to_string())
    words = df.TEXT.fillna("").str.split().str.len()
    print(f"\nlength in words: mean {words.mean():.0f}, median {words.median():.0f}, p10 {words.quantile(.1):.0f}, p90 {words.quantile(.9):.0f}")
    imp = df.TEXT.str.contains("IMPRESSION", case=False, na=False); print(f"reports with an IMPRESSION section: {imp.mean():.3f}")
    fp = ROOT / "data/hedge_feats.parquet"
    if fp.exists():
        F = pd.read_parquet(fp)
    else:
        chunks = np.array_split(df.TEXT.to_numpy(object), 96)
        with Pool(6) as pool:
            F = pd.concat(pool.map(_count, chunks), ignore_index=True)
        F.to_parquet(fp)
    share = {k: (F[k] > 0).mean() for k in CUES}
    print("\nshare of reports containing each hedge-cue family:"); [print(f"  {k:28s}{v:.3f}") for k, v in share.items()]
    cnt = F[list(CUES)[:8]].sum(axis=1).to_numpy(); df["n_hedge"] = cnt
    df["hedge_level"] = pd.cut(cnt, [-1, 0, 1, 3, 1000], labels=["none", "1 cue", "2-3 cues", "4+ cues"])
    print("\nhedge level (cues from first 8 families), all reports:\n", df.hedge_level.value_counts(normalize=True).round(3).to_string())
    print("\nhedge level by modality (share with >=1 cue, mean cues per 100 words):")
    df["per100"] = cnt / words.clip(lower=1) * 100
    print(df.groupby("modality").agg(n=("n_hedge", "size"), any=("n_hedge", lambda x: (x > 0).mean()), per100=("per100", "mean")).round(3).to_string())
    # demographics + linkage
    d = df.merge(pt, on="SUBJECT_ID").merge(ad, on="HADM_ID")
    d["age"] = ((pd.to_datetime(d.ADMITTIME).dt.year - pd.to_datetime(d.DOB).dt.year)).clip(upper=90)
    d["ageband"] = pd.cut(d.age, [-1, 39, 64, 79, 200], labels=["<40", "40-64", "65-79", "80+"])
    print(f"\nreports linked to admission+patient: {len(d):,} ({len(d)/len(df):.3f})")
    print("\nhedging by age band and sex (share >=1 cue; cues/100 words):")
    print(d.groupby("ageband").agg(n=("n_hedge", "size"), any=("n_hedge", lambda x: (x > 0).mean()), per100=("per100", "mean")).round(3).to_string())
    print(d.groupby("GENDER").agg(n=("n_hedge", "size"), any=("n_hedge", lambda x: (x > 0).mean()), per100=("per100", "mean")).round(3).to_string())
    dx = pd.read_csv(SRC / "DIAGNOSES_ICD.csv.gz", usecols=["HADM_ID", "ICD9_CODE"]); dx["ICD9_CODE"] = dx.ICD9_CODE.astype(str)
    tg = {"pneumonia (481-486)": r"^48[1-6]", "pleural effusion (511)": r"^511", "pneumothorax (5120)": r"^5120|^5128", "CHF (428)": r"^428", "pulmonary embolism (4151)": r"^4151"}
    ch = d[d.modality == "chest (x-ray/other)"]
    print(f"\nchest reports: {len(ch):,}. Share of chest reports with a hedge cue by whether the SAME admission has the diagnosis code:")
    for k, p in tg.items():
        ids = set(dx[dx.ICD9_CODE.str.contains(p)].HADM_ID)
        has = ch.HADM_ID.isin(ids); print(f"  {k:28s}admissions with code: {has.mean():.3f} of chest reports; hedged share {ch.n_hedge[has].gt(0).mean():.3f} vs {ch.n_hedge[~has].gt(0).mean():.3f}")
    print("\nreports per admission (chest): median", ch.groupby("HADM_ID").size().median(), "max", ch.groupby("HADM_ID").size().max())


if __name__ == '__main__':
    main()

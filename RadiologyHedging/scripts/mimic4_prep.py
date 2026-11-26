"""Replication on MIMIC-IV-Note radiology reports (CPU, local only; patient text never leaves this machine).
Selects chest reports with an admission id (exam line contains CHEST, the same rule as the MIMIC-III analysis), computes v1 and v2 assertion states, patient-level fold, charttime.
Input: radiology.csv.gz from MIMIC-IV-Note (path in the environment variable MIMIC_IV_NOTE_RADIOLOGY); output data/m4_chest.parquet (local only). ICD outcomes are added by m4_rq1.py."""
import re, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
from prep_reports import one as one_v1, FIND
from lexicon_v2 import one2
SRC = Path(__import__("os").environ.get("MIMIC_IV_NOTE_RADIOLOGY", ROOT / "data/raw/mimic-iv-note/radiology.csv.gz")); EXAM = re.compile(r"EXAMINATION:\s*([^\n]*)")
def chunk(texts): return [one_v1(t)[:4] + one2(t) for t in texts]
if __name__ == "__main__":
    keep = []; n_all = 0
    for ch in pd.read_csv(SRC, usecols=["note_id", "subject_id", "hadm_id", "charttime", "text"], chunksize=200000):
        n_all += len(ch); ex = ch.text.str.extract(EXAM, expand=False).fillna("")
        sel = ch[ex.str.upper().str.contains("CHEST") & ch.hadm_id.notna()].copy(); sel["exam"] = ex[sel.index].str.strip(); keep.append(sel)
        print("read", n_all, "kept", sum(len(k) for k in keep), flush=True)
    d = pd.concat(keep, ignore_index=True); d["hadm_id"] = d.hadm_id.astype(int); d["charttime"] = pd.to_datetime(d.charttime)
    print("chest reports with admission:", len(d), "patients", d.subject_id.nunique(), "admissions", d.hadm_id.nunique(), flush=True)
    with Pool(6) as p: res = sum(p.map(chunk, np.array_split(d.text.to_numpy(object), 120)), [])
    F = list(FIND); S = pd.DataFrame(res, columns=[f"st_{k}" for k in F] + [f"st2_{k}" for k in F], index=d.index)
    d = pd.concat([d, S], axis=1); d["fold"] = (pd.util.hash_array(d.subject_id.to_numpy()) % 10).astype(int)
    d.to_parquet(ROOT / "data/m4_chest.parquet"); print("saved", len(d), flush=True)
    for k in F:
        print(k, "v1 state share (0 abs,1 neg,2 aff,3 prob,4 poss):", d[f"st_{k}"].value_counts(normalize=True).sort_index().round(3).to_dict(), "| v2:", d[f"st2_{k}"].value_counts(normalize=True).sort_index().round(3).to_dict())

"""Step 1 (main python): sample finding-mention sentences from chest reports with lexicon v1/v2 labels -> data/assertion_sample.csv (local only, patient text stays on this machine)."""
import csv, re, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
from prep_reports import RX, NEG, H_PROB, H_POSS, SPLIT
from lexicon_v2 import NEG2, CL, HDR
RANK = {0: 0, 1: 1, 4: 2, 3: 3, 2: 4}
def v1(s, rx):
    m = rx.search(s); pre = s[max(0, m.start() - 60):m.start()]
    return 1 if NEG.search(pre) else (4 if H_POSS.search(s) else (3 if H_PROB.search(s) else 2))
def v2(s, rx):
    best = 0
    for c in CL.split(s):
        m = rx.search(c)
        if not m: continue
        pre = c[max(0, m.start() - 60):m.start()]; code = 1 if NEG2.search(pre) else (4 if H_POSS.search(c) else (3 if H_PROB.search(c) else 2))
        best = code if RANK[code] > RANK[best] else best
    return best
df = pd.read_parquet(ROOT / "data/chest.parquet", columns=["TEXT"]).sample(12000, random_state=7); rows = []
for t in df.TEXT:
    t = HDR.sub("\n", t).lower()
    for s in SPLIT.split(t):
        s = re.sub(r"\s+", " ", s).strip()
        if not s or len(s) > 300: continue
        for k, rx in RX.items():
            if rx.search(s): rows.append((k, s, v1(s, rx), v2(s, rx)))
S = pd.DataFrame(rows, columns=["finding", "sent", "v1", "v2"]).drop_duplicates("sent").sample(frac=1, random_state=0).head(8000)
S.to_csv(ROOT / "data/assertion_sample.csv", index=False, quoting=csv.QUOTE_ALL); print("sentences", len(S), S.v1.value_counts().sort_index().to_dict())

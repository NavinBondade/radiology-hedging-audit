"""Sensitivity analysis: stricter assertion lexicon (v2) vs v1, RQ1 recomputed. CPU, local.
v2: drops INDICATION/HISTORY text; negation and hedge cues must lie in the same clause as the finding (clauses split on . ; , ? : ' but ' ' with ');
'rule out' and 'no (interval) change' are not negation; hedge cue must precede or follow the finding within the clause."""
import re, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
from prep_reports import RX, H_PROB, H_POSS, FIND
NEG2 = re.compile(r"\b(?:no|without|negative for|free of|clear of|resolved|resolution of|absence of)\b(?! (?:interval |significant |substantial )?(?:change|interval change|increase|progression))")
HDR = re.compile(r"(?:^|\n)\s*(?:INDICATION|HISTORY|CLINICAL HISTORY|REASON FOR EXAM\w*|CLINICAL INFORMATION)[^\n]*(?:\n(?!\s*[A-Z ]{4,}:)[^\n]*)*", re.I)
CL = re.compile(r"[.;,:?]|\bbut\b|(?<!consistent )(?<!compatible )\bwith\b|\n\s*\n")
RANK = {0: 0, 1: 1, 4: 2, 3: 3, 2: 4}
def one2(text):
    t = text if isinstance(text, str) else ""; t = HDR.sub("\n", t).lower(); st = {k: 0 for k in FIND}
    for c in CL.split(t):
        if not c.strip(): continue
        for k, rx in RX.items():
            m = rx.search(c)
            if not m: continue
            pre = c[max(0, m.start() - 60):m.start()]
            code = 1 if NEG2.search(pre) else (4 if H_POSS.search(c) else (3 if H_PROB.search(c) else 2))
            if RANK[code] > RANK[st[k]]: st[k] = code
    return [st[k] for k in FIND]
def chunk(ts): return [one2(t) for t in ts]
if __name__ == "__main__":
    df = pd.read_parquet(ROOT / "data/chest.parquet")
    with Pool(6) as p: res = sum(p.map(chunk, np.array_split(df.TEXT.to_numpy(object), 60)), [])
    V2 = pd.DataFrame(res, columns=list(FIND), index=df.index)
    names = {1: "negated", 2: "affirmed", 3: "hedged-probable", 4: "hedged-possible"}
    out = ["RQ1 under lexicon v2 (indication removed, clause-scoped cues) vs v1 (confirmation rate; n in brackets; one random report per admission)"]
    for k in FIND:
        d = pd.DataFrame({"v1": df[f"st_{k}"], "v2": V2[k], "y": df[f"y_{k}"], "h": df.HADM_ID}).sample(frac=1, random_state=0).drop_duplicates("h")
        agree = (df[f"st_{k}"] == V2[k]).mean()
        out.append(f"\n{k}: v1==v2 on {agree:.3f} of all reports")
        for c in (1, 2, 3, 4):
            a, b = d[d.v1 == c], d[d.v2 == c]
            out.append(f"   {names[c]:16s} v1 {a.y.mean():.3f} [{len(a)}]   v2 {b.y.mean():.3f} [{len(b)}]")
    s = "\n".join(out); print(s); (ROOT / "outputs/lexicon_v2_report.txt").write_text(s)
    V2.add_prefix("st2_").assign(HADM_ID=df.HADM_ID).to_parquet(ROOT / "data/chest_v2_states.parquet")

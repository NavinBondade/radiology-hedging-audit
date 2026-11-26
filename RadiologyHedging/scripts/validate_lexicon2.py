"""Second attempted check of the lexicon against a small local language model (CPU; no text leaves the machine, no text stored). Also unusable as validation (see README, Section 6).
Improvements over round 1: few-shot prompt with SYNTHETIC examples (no hedge-word list), the sentence is cut to the finding's clause, and BOTH lexicons
(v1 sentence-level, v2 clause-scoped) are compared with the LLM on the same sentences, including a sample where v1 and v2 disagree."""
import json, re, sys, urllib.request
from pathlib import Path
import numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from sklearn.metrics import cohen_kappa_score
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
from prep_reports import RX, NEG, H_PROB, H_POSS, SPLIT
from lexicon_v2 import NEG2, CL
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
df = pd.read_parquet(ROOT / "data/chest.parquet", columns=["TEXT"]).sample(8000, random_state=1)
rows = []
for t in df.TEXT:
    for s in SPLIT.split(t.lower()):
        if not s or len(s) > 300: continue
        for k, rx in RX.items():
            if rx.search(s): rows.append((k, s.strip(), v1(s, rx), v2(s, rx)))
S = pd.DataFrame(rows, columns=["finding", "sent", "v1", "v2"]).drop_duplicates("sent")
S["same"] = S.v1 == S.v2
samp = pd.concat([S[S.same].groupby("v1", group_keys=False).apply(lambda g: g.sample(min(len(g), 60), random_state=0)),
                  S[~S.same].sample(min((~S.same).sum(), 120), random_state=0)]).reset_index(drop=True)
print("sampled", len(samp), "agreeing sentences by state:", samp[samp.same].v1.value_counts().sort_index().to_dict(), "| disagreeing:", int((~samp.same).sum()), flush=True)
P = ("Classify how a radiology sentence asserts one finding. Reply with one word.\n"
     "ABSENT = the finding is stated as not present or ruled out.\nPRESENT = stated as present, without doubt.\nUNCERTAIN = the writer expresses doubt about whether the finding is present.\n\n"
     "Sentence: No focal consolidation. Finding: pneumonia. Answer: ABSENT\n"
     "Sentence: Moderate left pleural effusion. Finding: effusion. Answer: PRESENT\n"
     "Sentence: Right lower lobe opacity may represent pneumonia. Finding: pneumonia. Answer: UNCERTAIN\n"
     "Sentence: Small right pneumothorax is seen. Finding: pneumothorax. Answer: PRESENT\n"
     "Sentence: There is no significant change in the pleural effusion. Finding: effusion. Answer: PRESENT\n"
     "Sentence: Cannot exclude small pneumothorax. Finding: pneumothorax. Answer: UNCERTAIN\n"
     "Sentence: Mild pulmonary edema is present. Finding: edema. Answer: PRESENT\n"
     "Sentence: Lungs are clear without edema. Finding: edema. Answer: ABSENT\n"
     "Sentence: {s} Finding: {f}. Answer:")
def ask(r):
    body = json.dumps({"model": "llama3.2:3b", "prompt": P.format(f=r.finding, s=r.sent), "stream": False, "options": {"temperature": 0, "num_predict": 4, "num_gpu": 0, "num_thread": 6}}).encode()
    try: o = json.loads(urllib.request.urlopen(urllib.request.Request("http://localhost:11434/api/generate", body, {"Content-Type": "application/json"}), timeout=300).read())["response"].upper()
    except Exception: return "ERR"
    return next((w for w in ("ABSENT", "UNCERTAIN", "PRESENT") if w in o), "OTHER")
with ThreadPoolExecutor(2) as ex: samp["llm"] = list(ex.map(ask, samp.itertuples()))
M = {1: "ABSENT", 2: "PRESENT", 3: "UNCERTAIN", 4: "UNCERTAIN"}
for v in ("v1", "v2"): samp["l_" + v] = samp[v].map(M).fillna("NONE")
samp.drop(columns="sent").to_csv(ROOT / "outputs/lexicon_validation2_labels.csv", index=False)
ok = samp[samp.llm.isin(["ABSENT", "PRESENT", "UNCERTAIN"])]; print("LLM parse failures:", len(samp) - len(ok))
res = ["Round 2 (few-shot, CPU). Agreement of lexicon with local 3B LLM (3 classes: ABSENT / PRESENT / UNCERTAIN)"]
for nm, sub in (("sentences where v1 == v2", ok[ok.same]), ("sentences where v1 != v2", ok[~ok.same]), ("all sampled", ok)):
    for v in ("v1", "v2"):
        s = sub[sub["l_" + v] != "NONE"]
        res.append(f"{nm:26s} lexicon {v}: agreement {np.mean(s['l_' + v] == s.llm):.3f}  kappa {cohen_kappa_score(s['l_' + v], s.llm):.3f}  n={len(s)}")
a = ok[ok.same]; res.append("where v1==v2, LLM label share by lexicon class: " + "; ".join(f"{M[c]}-class '{c}': {a[a.v1 == c].llm.value_counts(normalize=True).round(2).to_dict()}" for c in (1, 2, 3, 4)))
d = ok[~ok.same]; res.append(f"disagreements: LLM sides with v1 {np.mean(d.l_v1 == d.llm):.2f}, with v2 {np.mean(d.l_v2 == d.llm):.2f}, neither {np.mean((d.l_v1 != d.llm) & (d.l_v2 != d.llm)):.2f} (n={len(d)})")
s = "\n".join(res); print(s); (ROOT / "outputs/lexicon_validation2.txt").write_text(s)

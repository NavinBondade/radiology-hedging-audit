"""Attempted check of the hedge/assertion lexicon against a small local language model on sampled finding sentences. Local only. Unusable as validation (see README, Section 6)."""
import json, re, sys, urllib.request
from pathlib import Path
import numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from sklearn.metrics import cohen_kappa_score, confusion_matrix
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
from prep_reports import RX, NEG, H_PROB, H_POSS, SPLIT
NAMES = {1: "negated", 2: "affirmed", 3: "hedged", 4: "hedged"}   # lexicon prob+poss collapsed (LLM can't separate reliably)
rng = np.random.default_rng(0)
df = pd.read_parquet(ROOT / "data/chest.parquet", columns=["TEXT"]).sample(6000, random_state=0)
rows = []
for t in df.TEXT:
    for s in SPLIT.split(t.lower()):
        if not s or len(s) > 400: continue
        for k, rx in RX.items():
            m = rx.search(s)
            if m:
                pre = s[max(0, m.start() - 60):m.start()]
                code = 1 if NEG.search(pre) else (4 if H_POSS.search(s) else (3 if H_PROB.search(s) else 2))
                rows.append((k, s.strip(), code))
S = pd.DataFrame(rows, columns=["finding", "sent", "code"]).drop_duplicates("sent")
S = S.groupby("code", group_keys=False).apply(lambda g: g.sample(min(len(g), 100 if g.name in (1, 2) else 75), random_state=0)).reset_index(drop=True)
print("sample sizes by lexicon code:", S.code.value_counts().sort_index().to_dict(), flush=True)
PROMPT = ("You read one sentence from a radiology report. Finding of interest: {f}. Decide how the sentence asserts it.\n"
          "Answer with exactly one word: ABSENT (the finding is stated to be not present), PRESENT (stated as definitely present), "
          "UNCERTAIN (stated with hedging: possible, probable, likely, cannot exclude, suggestive of, versus, may represent).\n"
          "Sentence: \"{s}\"\nAnswer:")
def ask(r):
    body = json.dumps({"model": "llama3.2:3b", "prompt": PROMPT.format(f=r.finding, s=r.sent), "stream": False, "options": {"temperature": 0, "num_predict": 6}}).encode()
    try:
        out = json.loads(urllib.request.urlopen(urllib.request.Request("http://localhost:11434/api/generate", body, {"Content-Type": "application/json"}), timeout=120).read())["response"].upper()
    except Exception as e: return "ERR"
    return next((w for w in ("ABSENT", "UNCERTAIN", "PRESENT") if w in out), "OTHER")
with ThreadPoolExecutor(4) as ex: S["llm"] = list(ex.map(ask, S.itertuples()))
S["lex"] = S.code.map({1: "ABSENT", 2: "PRESENT", 3: "UNCERTAIN", 4: "UNCERTAIN"})
S.drop(columns="sent").to_csv(ROOT / "outputs/lexicon_validation_labels.csv", index=False)   # no text stored
ok = S[S.llm.isin(["ABSENT", "PRESENT", "UNCERTAIN"])]
print("LLM parse failures:", len(S) - len(ok))
labs = ["ABSENT", "PRESENT", "UNCERTAIN"]
print("agreement lexicon vs LLM (3-way):", round((ok.lex == ok.llm).mean(), 3), "kappa:", round(cohen_kappa_score(ok.lex, ok.llm), 3), "n=", len(ok))
print(pd.DataFrame(confusion_matrix(ok.lex, ok.llm, labels=labs), index=["lex " + l for l in labs], columns=["llm " + l for l in labs]))
for c, nm in ((3, "probable"), (4, "possible")):
    g = ok[ok.code == c]; print(f"lexicon '{nm}' sentences: LLM says UNCERTAIN {np.mean(g.llm == 'UNCERTAIN'):.2f}, PRESENT {np.mean(g.llm == 'PRESENT'):.2f}, ABSENT {np.mean(g.llm == 'ABSENT'):.2f} (n={len(g)})")

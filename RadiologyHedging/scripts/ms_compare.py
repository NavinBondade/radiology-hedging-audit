"""Step 3: agreement between lexicon v1 / v2 and medSpaCy ConText on the same 8,000 finding sentences (local)."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score
ROOT = Path(__file__).resolve().parents[1]
S = pd.read_csv(ROOT / "data/assertion_sample.csv"); M = pd.read_csv(ROOT / "data/assertion_sample_ms.csv"); S["ms"] = M.ms.values
cls = {1: "negated", 2: "plain", 3: "uncertain", 4: "uncertain"}
out = [f"Agreement of the lexicons with medSpaCy ConText on {len(S)} finding sentences (3 classes: negated / plain / uncertain; medSpaCy 'hypothetical' reported separately)."]
out.append("medSpaCy label counts: " + str(S.ms.value_counts().to_dict()))
for v in ("v1", "v2"):
    S["lex_" + v] = S[v].map(cls)
    sub = S[S.ms.isin(["negated", "plain", "uncertain"])]
    out.append(f"\nlexicon {v} vs medSpaCy (excluding hypothetical): agreement {np.mean(sub['lex_' + v] == sub.ms):.3f}, kappa {cohen_kappa_score(sub['lex_' + v], sub.ms):.3f}, n={len(sub)}")
    out.append(pd.crosstab(sub["lex_" + v].rename("lexicon"), sub.ms.rename("medSpaCy")).to_string())
    for c in ("negated", "uncertain", "plain"):
        p = np.mean(sub.ms[sub["lex_" + v] == c] == c); r = np.mean(sub["lex_" + v][sub.ms == c] == c); out.append(f"   class {c:9s} lexicon->medSpaCy agreement (precision-like) {p:.3f}; medSpaCy->lexicon (recall-like) {r:.3f}")
h = S[S.ms == "hypothetical"]; out.append(f"\nmedSpaCy 'hypothetical' sentences: {len(h)}; lexicon v1 calls them " + str(h.lex_v1.value_counts().to_dict()) + "; v2 " + str(h.lex_v2.value_counts().to_dict()))
d = S[(S.v1 != S.v2)]; sub = d[d.ms.isin(["negated", "plain", "uncertain"])]
out.append(f"\nWhere v1 and v2 differ ({len(d)} sentences): medSpaCy agrees with v1 {np.mean(sub.lex_v1 == sub.ms):.3f}, with v2 {np.mean(sub.lex_v2 == sub.ms):.3f}, with neither {np.mean((sub.lex_v1 != sub.ms) & (sub.lex_v2 != sub.ms)):.3f} (n={len(sub)})")
s = "\n".join(out); print(s); (ROOT / "outputs/ms_compare.txt").write_text(s)

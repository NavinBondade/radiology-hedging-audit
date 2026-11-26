"""Step 2 (run with envs/medspacy2 python): medSpaCy ConText labels for the finding mention in each sentence. Local only, no model downloads (blank English + sentencizer + medspacy_context).
Output data/assertion_sample_ms.csv with columns idx, ms in {negated, uncertain, hypothetical, plain}."""
import csv, re, sys
from pathlib import Path
import spacy, medspacy
ROOT = Path(__file__).resolve().parents[1]
FIND = {"pneumonia": r"pneumonia|consolidat|infiltrat|airspace (?:disease|opacit)|pneumonitis", "effusion": r"effusion", "pneumothorax": r"pneumothora",
        "edema": r"edema|\bchf\b|congestive|vascular congestion|venous (?:congestion|hypertension)"}
RX = {k: re.compile(v) for k, v in FIND.items()}
nlp = spacy.blank("en"); nlp.add_pipe("sentencizer"); nlp.add_pipe("medspacy_context")
rows = list(csv.DictReader(open(ROOT / "data/assertion_sample.csv", encoding="utf-8"))); out = []
for i, r in enumerate(rows):
    s = r["sent"]; m = RX[r["finding"]].search(s); doc = nlp.make_doc(s)
    sp = doc.char_span(m.start(), m.end(), label=r["finding"], alignment_mode="expand")
    if sp is None: out.append((i, "none")); continue
    doc.ents = [sp]; doc = nlp.get_pipe("sentencizer")(doc); doc = nlp.get_pipe("medspacy_context")(doc); e = doc.ents[0]
    lab = "negated" if e._.is_negated else ("uncertain" if e._.is_uncertain else ("hypothetical" if e._.is_hypothetical else "plain"))
    out.append((i, lab))
with open(ROOT / "data/assertion_sample_ms.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["idx", "ms"]); w.writerows(out)
print("labelled", len(out))

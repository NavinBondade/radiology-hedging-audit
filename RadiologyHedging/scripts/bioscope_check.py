"""Check the hedge/negation cue lists against BioScope human annotations (abstracts + full papers; biomedical literature, NOT radiology: the radiology portion is masked for licensing).
Run with: python -I scripts/bioscope_check.py   (reads only abstracts.xml and full_papers.xml extracted into external/bioscope_extracted). Sentence-level precision/recall of cue detection and per-cue precision."""
import re, sys, zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prep_reports import NEG, H_PROB, H_POSS
EX = ROOT / "external/bioscope_extracted"; EX.mkdir(exist_ok=True)
with zipfile.ZipFile(ROOT / "external/bioscope_download/bioscope.zip") as z:
    for n in ("abstracts.xml", "full_papers.xml"):
        if not (EX / n).exists(): (EX / n).write_bytes(z.read(n))
NEGX = re.compile(NEG.pattern[:-3] + r"|not|cannot|nor|neither|absence|lack of|failed to|unable to|without)\b")  # NEG lexicon extended with generic negation words, to be fair outside radiology
out = []
for name in ("abstracts.xml", "full_papers.xml"):
    root = ET.parse(EX / name).getroot(); S = []
    for sent in root.iter("sentence"):
        text = "".join(sent.itertext()).strip().lower(); text = re.sub(r"\s+", " ", text)
        cues = [(c.get("type"), re.sub(r"\s+", " ", "".join(c.itertext()).strip().lower())) for c in sent.iter("cue")]
        S.append((text, cues))
    out.append(f"== {name}: {len(S)} sentences; with speculation cue {sum(any(t == 'speculation' for t, _ in c) for _, c in S)}; with negation cue {sum(any(t == 'negation' for t, _ in c) for _, c in S)}")
    for label, gold_type, pred in (("speculation vs hedge lexicon (probable+possible cues)", "speculation", lambda t: bool(H_PROB.search(t) or H_POSS.search(t))), ("negation vs NEG lexicon as used for findings", "negation", lambda t: bool(NEG.search(t))), ("negation vs NEG lexicon extended with not/cannot/nor/lack of", "negation", lambda t: bool(NEGX.search(t)))):
        tp = fp = fn = 0
        for t, c in S:
            g = any(ty == gold_type for ty, _ in c); p = pred(t); tp += g and p; fp += (not g) and p; fn += g and (not p)
        pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1); out.append(f"   {label}: sentence precision {pr:.3f} recall {rc:.3f} F1 {2 * pr * rc / max(pr + rc, 1e-9):.3f} (tp {tp}, fp {fp}, fn {fn})")
    # per-cue precision: for each lexicon hedge match, is that string an annotated speculation cue in the sentence?
    cnt, hit = Counter(), Counter()
    for t, c in S:
        gold = {cu for ty, cu in c if ty == "speculation"}
        for m in list(H_PROB.finditer(t)) + list(H_POSS.finditer(t)):
            k = m.group(0); cnt[k] += 1; hit[k] += any(k in g or g in k for g in gold)
    out.append("   per-cue precision (share of lexicon matches annotated as speculation cues), cues with >= 30 matches:")
    for k, n in cnt.most_common():
        if n >= 30: out.append(f"      {k:22s} n={n:5d} precision {hit[k] / n:.2f}")
s = "\n".join(out); print(s); (ROOT / "outputs/bioscope_check.txt").write_text(s)

"""Rule-level challenge set: hand-written SYNTHETIC sentences (no patient text) with known assertion state for the target finding.
Compares lexicon v1 (prep_reports.one) and v2 (lexicon_v2.one2). Codes: 0 absent, 1 negated, 2 affirmed, 3 probable, 4 possible."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prep_reports import one, FIND
from lexicon_v2 import one2
K = list(FIND)
C = [("There is a right pleural effusion.", "effusion", 2), ("Small left pleural effusion is seen.", "effusion", 2), ("No pneumothorax.", "pneumothorax", 1),
 ("No evidence of pneumonia.", "pneumonia", 1), ("Lungs are clear without edema.", "edema", 1), ("Findings are likely pneumonia.", "pneumonia", 3),
 ("Consistent with pulmonary edema.", "edema", 3), ("Suggestive of pneumonia in the right lower lobe.", "pneumonia", 3), ("Possible small effusion.", "effusion", 4),
 ("Cannot exclude a small pneumothorax.", "pneumothorax", 4), ("Pneumonia cannot be excluded.", "pneumonia", 4), ("Pneumonia versus atelectasis.", "pneumonia", 4),
 ("There may be a small effusion.", "effusion", 4), ("Questionable pneumothorax at the right apex.", "pneumothorax", 4),
 # scope traps
 ("There is no change in the pleural effusion.", "effusion", 2), ("No interval change in consolidation.", "pneumonia", 2), ("Unchanged pulmonary edema.", "edema", 2),
 ("Small effusion, likely atelectasis.", "effusion", 2), ("Pneumothorax; possible rib fracture.", "pneumothorax", 2), ("Large effusion with possible loculation.", "effusion", 2),
 ("No pneumothorax, but small effusion.", "effusion", 2), ("Small effusion but no pneumothorax.", "pneumothorax", 1), ("Moderate edema; no effusion.", "edema", 2),
 ("Rule out pneumonia.", "pneumonia", 0), ("Evaluate for pneumonia.", "pneumonia", 0)]
for name, fn in (("v1", lambda t: one(t)[:4]), ("v2", one2)):
    ok, bad = 0, []
    for t, f, want in C:
        got = fn(t)[K.index(f)]
        if got == want: ok += 1
        else: bad.append((t, want, got))
    print(f"{name}: {ok}/{len(C)} correct")
    for t, w, g in bad: print(f"   {t!r}: wanted {w}, got {g}")

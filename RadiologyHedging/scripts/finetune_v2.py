"""v2 fine-tuning: (a) baseline vs (b) HEDGE-AUGMENTED training, plus clean clause-scoped hedge probes. GPU.
python finetune_v2.py --seed 0 [--aug]   (run with a GPU-enabled Python environment)
Augmentation (--aug): for 30% of training reports, pick one finding stated plainly (v1 state 'affirmed'), insert a hedge cue before EVERY mention of it,
and shrink that finding's soft target by the ratio observed in the training fold (rate of hedged / rate of affirmed, per finding and cue class).
This is an assumption-laden, data-implied counterfactual: it teaches the model that a hedge lowers the probability by the amount seen in natural data.
Evaluation is on NATURAL held-out reports (AUROC, calibration inside hedge states, conformal), not on the inserted edits."""
import argparse, math, os, re, sys, time
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prep_reports import FIND, H_PROB, H_POSS, NEG
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--ntrain", type=int, default=70000); ap.add_argument("--aug", action="store_true"); ap.add_argument("--aug-heldout", action="store_true", help="augment with only {possible, may represent} / {probable, suggestive of}; probe cues cannot exclude, questionable, likely, suspected are never seen in training")
ap.add_argument("--aug-frac", type=float, default=0.3); ap.add_argument("--epochs", type=float, default=2); ap.add_argument("--batch", type=int, default=32); ap.add_argument("--max-len", type=int, default=320)
ap.add_argument("--model", default="emilyalsentzer/Bio_ClinicalBERT"); args = ap.parse_args()
ROOT = Path(__file__).resolve().parents[1]; F = list(FIND); torch.manual_seed(args.seed); assert torch.cuda.is_available()
RX = {f: re.compile(FIND[f], re.I) for f in F}; HC = re.compile(H_PROB.pattern + "|" + H_POSS.pattern, re.I); CL = re.compile(r"[.;,:?]|\bbut\b|\bwith\b|\n\s*\n", re.I)
CUES = {"possible": ["possible", "cannot exclude", "may represent", "questionable"], "probable": ["probable", "likely", "suspected", "suggestive of"]}
if args.aug_heldout: CUES = {"possible": ["possible", "may represent"], "probable": ["probable", "suggestive of"]}
df = pd.read_csv(ROOT / "data/chest.csv.gz")
def prep(t):
    t = re.sub(r"\s+", " ", t.replace("[**", "[").replace("**]", "]")).strip(); i = t.lower().find("impression:")
    return (t[i:] + " " + t[:i]).strip() if i > 0 else t
df["text"] = df.TEXT.fillna("").map(prep)
tr = df[df.fold <= 5].sample(args.ntrain, random_state=0).reset_index(drop=True)
ev = lambda folds: df[df.fold.isin(folds)].sample(frac=1, random_state=0).drop_duplicates("HADM_ID").reset_index(drop=True)
cal, te = ev([6, 7]), ev([8, 9]); print(f"train {len(tr)}  cal {len(cal)}  test {len(te)}", flush=True)
X, Y = tr.text.tolist(), tr[[f"y_{f}" for f in F]].to_numpy(np.float32)
ratio = {}
for f in F:
    a = df[(df.fold <= 5) & (df[f"st_{f}"] == 2)][f"y_{f}"].mean()
    ratio[f] = {"possible": df[(df.fold <= 5) & (df[f"st_{f}"] == 4)][f"y_{f}"].mean() / a, "probable": df[(df.fold <= 5) & (df[f"st_{f}"] == 3)][f"y_{f}"].mean() / a}
print("hedge/affirmed confirmation ratios (training fold):", {f: {k: round(v, 2) for k, v in r.items()} for f, r in ratio.items()}, flush=True)
def ins_all(t, f, cue): return RX[f].sub(lambda m: cue + " " + m.group(0), t)
if args.aug or args.aug_heldout:
    rng0 = np.random.default_rng(1000 + args.seed); n_aug = 0
    for i in range(len(X)):
        if rng0.random() > args.aug_frac: continue
        cand = [k for k, f in enumerate(F) if tr[f"st_{F[k]}"].iat[i] == 2 and RX[F[k]].search(X[i])]
        if not cand: continue
        k = int(rng0.choice(cand)); f = F[k]; cls = "possible" if rng0.random() < .5 else "probable"
        X[i] = ins_all(X[i], f, str(rng0.choice(CUES[cls]))); Y[i, k] = Y[i, k] * min(1.0, ratio[f][cls]); n_aug += 1
    print("augmented training reports:", n_aug, flush=True)
tok = AutoTokenizer.from_pretrained(args.model, do_lower_case=False)
model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=4, problem_type="multi_label_classification").to("cuda")
n = len(X); total = int(math.ceil(n / args.batch) * args.epochs)
opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01); sched = get_linear_schedule_with_warmup(opt, int(.05 * total), total)
enc = lambda t: tok(t, truncation=True, max_length=args.max_len, padding=True, return_tensors="pt").to("cuda")
rng = np.random.default_rng(args.seed); order = np.concatenate([rng.permutation(n) for _ in range(math.ceil(args.epochs))]); model.train(); t0 = time.time(); step = 0
for i in range(0, len(order), args.batch):
    ix = order[i:i + args.batch]
    with torch.autocast("cuda", dtype=torch.bfloat16): lg = model(**enc([X[j] for j in ix])).logits
    loss = torch.nn.functional.binary_cross_entropy_with_logits(lg.float(), torch.tensor(Y[ix], device="cuda"))
    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
    if step % 300 == 0: el = time.time() - t0; print(f"step {step}/{total} loss {loss.item():.4f} {el/60:.1f}min eta {(total-step)*el/step/60:.1f}min", flush=True)
    if step >= total: break
model.eval()
@torch.no_grad()
def score(t, bs=128):
    o = np.argsort([len(x) for x in t]); p = np.zeros((len(t), 4), np.float32)
    for i in range(0, len(t), bs):
        ix = o[i:i + bs]
        with torch.autocast("cuda", dtype=torch.bfloat16): lg = model(**enc([t[j] for j in ix])).logits
        p[ix] = torch.sigmoid(lg.float()).cpu().numpy()
    return p
out = {}
for nm, d in (("cal", cal), ("test", te)): out[f"P_{nm}"], out[f"hadm_{nm}"] = score(d.text.tolist()), d.HADM_ID.to_numpy()
aucs = [roc_auc_score(te[f"y_{f}"], out["P_test"][:, k]) for k, f in enumerate(F)]; print("test AUROC per finding", dict(zip(F, np.round(aucs, 4))), flush=True)
def clean_mentions(t, f):
    """True if the finding is mentioned and NO mention has a negation or hedge cue in its own clause."""
    ms = list(RX[f].finditer(t));
    if not ms: return False
    for m in ms:
        a = max([0] + [x.end() for x in CL.finditer(t, 0, m.start())]); b = next((x.start() for x in CL.finditer(t, m.end())), len(t)); cl = t[a:b].lower()
        if NEG.search(cl) or HC.search(cl) or re.search(r"\b(?:unchanged|change|r/o|rule)\b", cl): return False
    return True
def strip_clause_cues(t, f):
    def rep(m):
        return m.group(0)
    out_t, last = [], 0
    for m in RX[f].finditer(t):
        a = max([0] + [x.end() for x in CL.finditer(t, 0, m.start())]); b = next((x.start() for x in CL.finditer(t, m.end())), len(t))
        if a < last: continue
        out_t.append(t[last:a]); out_t.append(HC.sub("", t[a:b])); last = b
    out_t.append(t[last:]); return "".join(out_t)
V = {"questionable": "questionable", "possible": "possible", "probable": "probable", "likely": "likely", "cannot_exclude": "cannot exclude", "suspected": "suspected", "negated": "no", "ctrl_right": "right", "ctrl_visible": "visible"}
for k, f in enumerate(F):
    sel = te[(te[f"st_{f}"] == 2)]; rows, texts = [], []
    for r, t in zip(sel.index, sel.text):
        if clean_mentions(t, f): rows.append(r); texts.append(t)
        if len(rows) >= 2500: break
    out[f"pv2_{f}_rows"] = np.array(rows); out[f"pv2_{f}_orig"] = score(texts)[:, k]
    for v, cue in V.items(): out[f"pv2_{f}_{v}"] = score([ins_all(t, f, cue) for t in texts])[:, k]
    d2 = te[te[f"st_{f}"].isin([3, 4])]; rows2, t2 = [], []
    for r, t in zip(d2.index, d2.text):
        if RX[f].search(t): rows2.append(r); t2.append(t)
        if len(rows2) >= 2500: break
    out[f"ph2_{f}_rows"] = np.array(rows2); out[f"ph2_{f}_orig"] = score(t2)[:, k]; out[f"ph2_{f}_stripped"] = score([strip_clause_cues(t, f) for t in t2])[:, k]
    print("probes done", f, len(rows), len(rows2), flush=True)
tag = "augh" if args.aug_heldout else ("aug" if args.aug else "base"); SUF = os.environ.get("HR_SUFFIX", "")
np.savez(ROOT / f"outputs/v2_{tag}_s{args.seed}{SUF}.npz", **out); te.drop(columns=["TEXT", "text"]).to_csv(ROOT / "outputs/test_meta.csv.gz", index=False); cal.drop(columns=["TEXT", "text"]).to_csv(ROOT / "outputs/cal_meta.csv.gz", index=False)
print("total minutes:", round((time.time() - t0) / 60, 1), flush=True)

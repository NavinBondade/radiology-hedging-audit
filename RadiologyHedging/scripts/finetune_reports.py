"""Fine-tune Bio_ClinicalBERT (multi-label: 4 ICD-confirmed findings) on chest reports, then score cal/test (one random report per admission)
and the hedge-edit probes. GPU. python finetune_reports.py --seed 0   (run with a GPU-enabled Python environment)"""
import argparse, math, os, re, sys, time
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prep_reports import FIND, H_PROB, H_POSS
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--ntrain", type=int, default=70000)
ap.add_argument("--epochs", type=float, default=2); ap.add_argument("--batch", type=int, default=32); ap.add_argument("--max-len", type=int, default=320)
ap.add_argument("--model", default="emilyalsentzer/Bio_ClinicalBERT"); args = ap.parse_args()
ROOT = Path(__file__).resolve().parents[1]; F = list(FIND); torch.manual_seed(args.seed); assert torch.cuda.is_available()
df = pd.read_csv(ROOT / "data/chest.csv.gz")
def prep(t):
    t = re.sub(r"\s+", " ", t.replace("[**", "[").replace("**]", "]")).strip(); i = t.lower().find("impression:")
    return (t[i:] + " " + t[:i]).strip() if i > 0 else t
df["text"] = df.TEXT.fillna("").map(prep)
tr = df[df.fold <= 5].sample(args.ntrain, random_state=0)
ev = lambda folds: df[df.fold.isin(folds)].sample(frac=1, random_state=0).drop_duplicates("HADM_ID").reset_index(drop=True)
cal, te = ev([6, 7]), ev([8, 9]); print(f"train {len(tr)}  cal {len(cal)}  test {len(te)}", flush=True)
tok = AutoTokenizer.from_pretrained(args.model, do_lower_case=False)
model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=4, problem_type="multi_label_classification").to("cuda")
X, Y = tr.text.tolist(), tr[[f"y_{f}" for f in F]].to_numpy(np.float32); n = len(X); total = int(math.ceil(n / args.batch) * args.epochs)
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
for nm, d in (("cal", cal), ("test", te)):
    out[f"P_{nm}"], out[f"hadm_{nm}"] = score(d.text.tolist()), d.HADM_ID.to_numpy()
aucs = [roc_auc_score(te[f"y_{f}"], out["P_test"][:, k]) for k, f in enumerate(F)]; print("test AUROC per finding", dict(zip(F, np.round(aucs, 4))), flush=True)
# hedge-edit probes on affirmed (state 2) and hedged (3,4) test reports; edits touch only the first mention of the finding
rx = {f: re.compile(FIND[f], re.I) for f in F}; HC = re.compile(H_PROB.pattern + "|" + H_POSS.pattern, re.I)
for k, f in enumerate(F):
    d = te[te[f"st_{f}"] == 2].head(3000); texts, rows = [], []
    for r, t in zip(d.index, d.text):
        m = rx[f].search(t)
        if m and m.start() < 900: rows.append(r); texts.append((t, m))
    var = {"orig": [t for t, m in texts], "possible": [t[:m.start()] + "possible " + t[m.start():] for t, m in texts],
           "probable": [t[:m.start()] + "probable " + t[m.start():] for t, m in texts], "cannot_exclude": [t[:m.start()] + "cannot exclude " + t[m.start():] for t, m in texts],
           "negated": [t[:m.start()] + "no " + t[m.start():] for t, m in texts]}
    # control + all-mention variants (the report usually mentions the finding in both FINDINGS and IMPRESSION; editing only the first mention can be offset by the second)
    var["mild"] = [t[:m.start()] + "mild " + t[m.start():] for t, m in texts]
    for v, pre in (("possible", "possible "), ("probable", "probable "), ("cannot_exclude", "cannot exclude "), ("negated", "no ")):
        var["ALL_" + v] = [rx[f].sub(lambda mm, pre=pre: pre + mm.group(0), t) for t, m in texts]
    out[f"probe_{f}_rows"] = np.array(rows)
    for v, tx in var.items(): out[f"probe_{f}_{v}"] = score(tx)[:, k]
    d2 = te[te[f"st_{f}"].isin([3, 4])].head(3000); texts, rows = [], []
    for r, t in zip(d2.index, d2.text):
        m = rx[f].search(t)
        if m and m.start() < 900: rows.append(r); texts.append(t)
    out[f"probeH_{f}_rows"] = np.array(rows); out[f"probeH_{f}_orig"] = score(texts)[:, k]
    out[f"probeH_{f}_stripped"] = score([HC.sub("", t, count=1) for t in texts])[:, k]
    print("probes done", f, len(rows), flush=True)
np.savez(ROOT / f"outputs/report_scores_s{args.seed}.npz", **out); te.drop(columns=["TEXT", "text"]).to_csv(ROOT / "outputs/test_meta.csv.gz", index=False); cal.drop(columns=["TEXT", "text"]).to_csv(ROOT / "outputs/cal_meta.csv.gz", index=False)
print("total minutes:", round((time.time() - t0) / 60, 1), flush=True)

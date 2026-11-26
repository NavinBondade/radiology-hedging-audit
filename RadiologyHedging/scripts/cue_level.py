"""Per-cue calibration (CPU, local). For each (report, finding) the clause containing the first non-negated mention (lexicon v2 clause rules, indication text removed) is inspected;
if it holds exactly ONE distinct hedge cue (after normalisation) the report is assigned to that cue, if none it is 'plain'. Outcomes: ICD code on the admission (one random report per admission)
and the share of NEXT chest reports in the same admission that negate the finding among those that mention it. Pooled ratio = observed / expected, expected = n_cue x plain rate of that finding (1 = same as plain); approximate 95% intervals use a Poisson approximation to the observed count and ignore clustering."""
import re, sys, warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
from prep_reports import RX, H_PROB, H_POSS, FIND
from lexicon_v2 import NEG2, HDR, CL
F = list(FIND); ANY = re.compile(H_PROB.pattern + "|" + H_POSS.pattern)
NORM = [(r"^(?:cannot|can not) (?:be )?(?:exclude[d]?|ruled out)$|^not (?:be )?excluded$", "cannot exclude / not excluded"), (r"^possib", "possible"), (r"^probabl", "probable"), (r"^suggest", "suggest(ive)"),
        (r"^(?:may|might|could)$", "may / might / could"), (r"^likely$", "likely"), (r"^consistent with$", "consistent with"), (r"^compatible with$", "compatible with"), (r"^questionabl", "questionable"),
        (r"^versus$", "versus"), (r"^\?$", "?"), (r"^suspicious$", "suspicious"), (r"^concerning for$", "concerning for"), (r"^presumabl", "presumably")]
def norm(c):
    for pat, name in NORM:
        if re.search(pat, c): return name
    return "other"
def one(text):
    t = HDR.sub("\n", text if isinstance(text, str) else "").lower(); res = []
    for f in F:
        cue = "absent"
        for c in CL.split(t):
            m = RX[f].search(c)
            if not m: continue
            if NEG2.search(c[max(0, m.start() - 60):m.start()]): cue = "negated" if cue == "absent" else cue; continue
            cues = {norm(x.group(0)) for x in ANY.finditer(c)}
            cue = "plain" if not cues else (next(iter(cues)) if len(cues) == 1 else "multiple"); break
        res.append(cue)
    return res
def chunk(ts): return [one(t) for t in ts]
if __name__ == "__main__":
    d = pd.read_parquet(ROOT / "data/chest.parquet", columns=["ROW_ID", "SUBJECT_ID", "HADM_ID", "CHARTDATE", "TEXT"] + [f"y_{f}" for f in F])
    with Pool(6) as p: res = sum(p.map(chunk, np.array_split(d.TEXT.to_numpy(object), 60)), [])
    C = pd.DataFrame(res, columns=[f"cue_{f}" for f in F], index=d.index); tm = d.TEXT.str.extract(r"\]\s*(\d{1,2}:\d{2}\s*[AP]M)", flags=re.I)[0]
    d = pd.concat([d.drop(columns="TEXT"), C], axis=1); d["ts"] = pd.to_datetime(d.CHARTDATE.astype(str) + " " + tm.fillna("12:00 AM"), errors="coerce")
    d = d.sort_values(["HADM_ID", "ts", "ROW_ID"]).reset_index(drop=True); same = (d.HADM_ID.values[1:] == d.HADM_ID.values[:-1]) & (d.ts.values[1:] > d.ts.values[:-1]); idx = np.where(same)[0]
    out = ["Per-cue calibration (v2 clause rules). conf = ICD-confirmed rate (one random report per admission); resneg = share of next-report mentions that negate the finding; n shown; rows with n < 80 omitted."]
    pooled_c, pooled_r = {}, {}
    for f in F:
        cue = d[f"cue_{f}"].values; nxt_cue = np.full(len(d), "", dtype=object); nxt_cue[idx] = cue[idx + 1]
        dd = d[["HADM_ID", f"y_{f}"]].assign(cue=cue, nxt=nxt_cue).sample(frac=1, random_state=0)
        a = dd.drop_duplicates("HADM_ID"); plain_conf = a[a.cue == "plain"][f"y_{f}"].mean()
        ment = dd[(dd.nxt != "") & (dd.nxt != "absent")]; plain_rn = (ment[ment.cue == "plain"].nxt == "negated").mean()
        out.append(f"\n--- {f}: plain confirmation {plain_conf:.3f} (n={int((a.cue == 'plain').sum())}); plain resolved-negative {plain_rn:.3f}")
        for c in sorted(set(cue) - {"absent", "plain", "negated"}, key=lambda k: -(a.cue == k).sum()):
            g = a[a.cue == c]; m = ment[ment.cue == c]
            if len(g) < 80: continue
            rn = (m.nxt == "negated").mean() if len(m) else np.nan
            out.append(f"   {c:30s} n={len(g):5d} conf {g[f'y_{f}'].mean():.3f}   resneg {rn:.3f} (n={len(m)})")
            pooled_c.setdefault(c, [0, 0.0]); pooled_c[c][0] += g[f"y_{f}"].sum(); pooled_c[c][1] += len(g) * plain_conf
            pooled_r.setdefault(c, [0, 0.0]); pooled_r[c][0] += (m.nxt == "negated").sum(); pooled_r[c][1] += len(m) * plain_rn
    out.append("\nPOOLED over findings (cells with n >= 80): confirmation ratio observed/expected-under-plain (<1 = confirmed less than a plain statement); resolved-negative ratio (>1 = negated in the next report more than plain)")
    for c in sorted(pooled_c, key=lambda k: pooled_c[k][0] / pooled_c[k][1]):
        o, e = pooled_c[c]; orr, er = pooled_r[c]; lo, hi = (o - 1.96 * np.sqrt(o)) / e, (o + 1.96 * np.sqrt(o)) / e; lo2, hi2 = (orr - 1.96 * np.sqrt(max(orr, 1))) / er, (orr + 1.96 * np.sqrt(max(orr, 1))) / er
        out.append(f"   {c:30s} confirmation ratio {o / e:.2f} ({lo:.2f}-{hi:.2f}; {int(o)} confirmed)   resolved-negative ratio {orr / er:.2f} ({lo2:.2f}-{hi2:.2f}; {int(orr)} negated)")
    s = "\n".join(out); print(s); (ROOT / "outputs/cue_level.txt").write_text(s)

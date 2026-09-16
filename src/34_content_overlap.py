# -*- coding: utf-8 -*-
"""Content-overlap diagnostics between the flat summary and the label-stripped stage prose: per-work lexical similarity between the flat summary and
the label-stripped stage prose (same construction as 31_label_control_retrieve.py, one-line prefix removed). Char 1-4 TF-IDF cosine + content-token Jaccard.
Aggregates only; no text is written."""
import csv, re
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
REPO = Path(__file__).resolve().parents[1]; PROC = REPO / "data" / "processed"  # withheld summaries (not released); output is released
HERE = REPO / "results"
SD = ["발단", "상승", "절정", "하강", "결말"]; SE = ["기", "승", "전", "결"]
def load(name, cols):
    d = {}
    for r in csv.DictReader(open(PROC / name, encoding="utf-8")): d[f"{r['isbn']}_{r['order']}"] = {c: (r.get(c) or "").strip() for c in cols}
    return d
fr = load("data_freytag_tagged.csv", SD); gs = load("data_giseungjeongyeol_tagged.csv", SE); fl = load("data_flat_tagged.csv", ["flat_summary"])
ids = [k for k in fl if fl[k]["flat_summary"] and all(fr[k][s] for s in SD) and all(gs[k][s] for s in SE)]
C = [fl[k]["flat_summary"] for k in ids]; D = [" ".join(fr[k][s] for s in SD) for k in ids]; E = [" ".join(gs[k][s] for s in SE) for k in ids]
vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 4), sublinear_tf=True).fit(C + D + E)
Xc, Xd, Xe = vec.transform(C), vec.transform(D), vec.transform(E)
def rowcos(A, B): return np.asarray(A.multiply(B).sum(1)).ravel() / (np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel()) * np.sqrt(np.asarray(B.multiply(B).sum(1)).ravel()) + 1e-12)
tok = lambda t: set(w for w in re.findall(r"[가-힣]{2,}", t))
jac = lambda a, b: np.mean([len(tok(x) & tok(y)) / max(1, len(tok(x) | tok(y))) for x, y in zip(a, b)])
cov = lambda a, b: np.mean([len(tok(x) & tok(y)) / max(1, len(tok(x))) for x, y in zip(a, b)])  # share of a's tokens present in b
cd, ce, de = rowcos(Xc, Xd), rowcos(Xc, Xe), rowcos(Xd, Xe)
rng = np.random.default_rng(0); cross_runs = [rowcos(Xc, Xd[rng.permutation(len(ids))]).mean() for _ in range(10)]; cross = np.array(cross_runs)
stem = lambda t: set(w[:2] for w in re.findall(r"[가-힣]{2,}", t))  # crude 2-character stem truncation (sensitivity check)
jac_stem = lambda a, b: np.mean([len(stem(x) & stem(y)) / max(1, len(stem(x) | stem(y))) for x, y in zip(a, b)])
lines = [f"n works {len(ids)}", f"char1-4 TF-IDF cosine: C-D {cd.mean():.3f} (sd {cd.std():.3f}) | C-E {ce.mean():.3f} | D-E {de.mean():.3f} | C vs other work's D (permutation baseline, 10 runs) {cross.mean():.3f} ± {cross.std():.3f}",
         f"content-token Jaccard is a lower bound (eojeol tokens, no morphological analysis); 2-char stem-truncated Jaccard: C-D {jac_stem(C, D):.3f} | C-E {jac_stem(C, E):.3f} | D-E {jac_stem(D, E):.3f}",
         f"content-token Jaccard: C-D {jac(C, D):.3f} | C-E {jac(C, E):.3f} | D-E {jac(D, E):.3f}", f"coverage of C tokens in D {cov(C, D):.3f} | in E {cov(C, E):.3f}; coverage of D tokens in C {cov(D, C):.3f}",
         f"mean chars: C {np.mean([len(x) for x in C]):.0f} D-stages {np.mean([len(x) for x in D]):.0f} E-stages {np.mean([len(x) for x in E]):.0f}"]
(HERE / "content_overlap_20260916.txt").write_text("\n".join(lines), encoding="utf-8"); print("\n".join(lines))

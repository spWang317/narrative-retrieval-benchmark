# -*- coding: utf-8 -*-
"""Analysis for the non-Solar summarizer replication.

1. E_qwen - D_qwen  (primary)  paired t, Wilcoxon, d, TOST |d|<0.3
2. E_solar  - D_solar   (same-subcorpus control)
3. diff-in-diff: (E-D)_qwen - (E-D)_solar
4. summarizer main effects (descriptive): D_qwen-D_solar, E_qwen-E_solar
Plus tag-match P@3 for all four conditions and stage-length statistics.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"


def per_query_means(judge_file):
    scores = defaultdict(lambda: defaultdict(list))
    for j in json.loads(Path(judge_file).read_text(encoding="utf-8"))["judgments"]:
        if j.get("ok"):
            scores[j["condition"]][j["query_id"]].append(j["score"])
    return {c: {q: float(np.mean(v)) for q, v in qs.items()} for c, qs in scores.items()}


def paired(means, a, b, tost_margin=None):
    qs = sorted(set(means[a]) & set(means[b]))
    diff = np.array([means[a][q] - means[b][q] for q in qs])
    t, p_t = stats.ttest_rel([means[a][q] for q in qs], [means[b][q] for q in qs])
    try:
        _, p_w = stats.wilcoxon(diff)
    except ValueError:
        p_w = 1.0
    d = diff.mean() / diff.std(ddof=1)
    line = f"{a} - {b:12} n={len(qs)}  Δ={diff.mean():+.3f}  d={d:+.3f}  p_t={p_t:.4f}  p_w={p_w:.4f}"
    if tost_margin is not None:
        n, mn, sd = len(diff), diff.mean(), diff.std(ddof=1)
        se, delta = sd / np.sqrt(n), tost_margin * sd
        p_tost = max(stats.t.sf((mn + delta) / se, n - 1),
                     stats.t.cdf((mn - delta) / se, n - 1))
        line += f"  TOST|d|<{tost_margin}: p={p_tost:.4f}"
    print(line)
    print(f"    full precision: Δ={diff.mean():+.6f}  d={d:+.6f}  p_t={p_t:.6g}  p_w={p_w:.6g}"
          + (f"  TOST p={p_tost:.6g}" if tost_margin is not None else ""))
    return diff, qs


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default=None, help="explicit judge file (default: newest judge_nonsolar_*)")
    ap.add_argument("--retrieval", default=None, help="explicit retrieval file (default: newest retrieval_nonsolar_*)")
    a = ap.parse_args()
    judge_path = Path(a.judge) if a.judge else sorted((ROOT / "results").glob("judge_nonsolar_*.json"))[-1]
    retr_path = Path(a.retrieval) if a.retrieval else sorted((ROOT / "results").glob("retrieval_nonsolar_*.json"))[-1]
    print(f"files: judge {judge_path} | retrieval {retr_path}")
    means = per_query_means(judge_path)
    print("=== pre-specified contrasts (per-query mean judge score) ===")
    d_ex, qs_ex = paired(means, "E_qwen", "D_qwen", tost_margin=0.3)
    d_sol, qs_sol = paired(means, "E_solar", "D_solar", tost_margin=0.3)

    qs = sorted(set(qs_ex) & set(qs_sol))
    ex = {q: v for q, v in zip(qs_ex, d_ex)}
    so = {q: v for q, v in zip(qs_sol, d_sol)}
    dd = np.array([ex[q] - so[q] for q in qs])
    t, p = stats.ttest_rel([ex[q] for q in qs], [so[q] for q in qs])
    print(f"diff-in-diff (E-D)_qwen - (E-D)_solar: n={len(qs)}  "
          f"Δ={dd.mean():+.3f}  d={dd.mean()/dd.std(ddof=1):+.3f}  p={p:.4f}")
    print(f"    full precision: Δ={dd.mean():+.6f}  d={dd.mean()/dd.std(ddof=1):+.6f}  p={p:.6g}")

    print("\n=== summarizer main effects (descriptive) ===")
    paired(means, "D_qwen", "D_solar")
    paired(means, "E_qwen", "E_solar")

    # manipulation check: did the summarizer swap actually change retrieval?
    retrieval = json.loads(retr_path.read_text(encoding="utf-8"))
    print("\n=== manipulation check: top-3 overlap between summarizers ===")
    for a, b in (("D_solar", "D_qwen"), ("E_solar", "E_qwen"), ("D_qwen", "E_qwen"), ("D_solar", "E_solar")):
        ov = []
        for q in retrieval["results"]:
            ta = set(q["condition_results"][a]["top10_ids"][:3])
            tb = set(q["condition_results"][b]["top10_ids"][:3])
            ov.append(len(ta & tb))
        print(f"  {a} vs {b}: mean {np.mean(ov):.2f}/3  identical {sum(1 for v in ov if v == 3)}/{len(ov)}  zero {sum(1 for v in ov if v == 0)}/{len(ov)}")

    print("\n=== condition means ===")
    for c in sorted(means):
        v = list(means[c].values())
        print(f"  {c:10} {np.mean(v):.3f} (n={len(v)})")

    # length statistics (Qwen vs Solar, D vs E) — requires the withheld summary files
    if not (PROC / "qwen_summaries.jsonl").exists():
        print("\n(withheld qwen_summaries.jsonl not present; skipping length statistics)")
        return
    subcorpus = set(retrieval["doc_ids"]) if "doc_ids" in retrieval else None  # length statistics over the retrieval subcorpus
    qwen_data = defaultdict(dict)
    for line in (PROC / "qwen_summaries.jsonl").read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        if o.get("ok") and (subcorpus is None or o["doc_id"] in subcorpus):
            qwen_data[o["cond"]][o["doc_id"]] = sum(len(v) for v in o["data"].values())
    meta = json.loads((PROC / "nonsolar_meta.json").read_text(encoding="utf-8"))
    sol = {"D": {k: sum(len(v) for v in m["solar_D"].values()) for k, m in meta.items() if subcorpus is None or k in subcorpus},
           "E": {k: sum(len(v) for v in m["solar_E"].values()) for k, m in meta.items() if subcorpus is None or k in subcorpus}}
    print(f"\n=== total stage-text length (chars, mean; works: {len(sol['D'])} Solar, {len(qwen_data['D'])} Qwen) ===")
    for src, dat in (("qwen", qwen_data), ("solar", sol)):
        for c in ("D", "E"):
            v = list(dat[c].values())
            if v:
                print(f"  {src}_{c}: {np.mean(v):.2f}")


if __name__ == "__main__":
    main()

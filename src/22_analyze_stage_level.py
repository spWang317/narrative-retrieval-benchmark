# -*- coding: utf-8 -*-
"""Analysis for the stage-level scoring experiment: paired t + Wilcoxon + Holm
over the pre-specified 6-contrast family, TOST equivalence (|d| < 0.3) for the
vector-count-matched schema contrast, and tag-match P@3 for all conditions.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PUB = ROOT / "data" / "public" / "data_public.csv"

CONTRASTS = [  # pre-specified Holm family (m=6)
    ("E_stage@max", "D_merged4@max"),   # 1. vector-count-matched cultural contrast (primary)
    ("E_stage@max", "D_stage@max"),     # 2. uncontrolled cultural contrast (secondary)
    ("D_stage@max", "D_noprefix@max"),  # 3. segmentation gain, Freytag
    ("E_stage@max", "E_noprefix@max"),  # 4. segmentation gain, giseungjeongyeol
    ("D_stage@max", "C_chunk5@max"),    # 5. structure vs. capacity-matched chunks
    ("E_stage@max", "C_chunk4@max"),    # 6. structure vs. capacity-matched chunks
]


def per_query_means(judge_file):
    scores = defaultdict(lambda: defaultdict(list))
    for j in json.loads(judge_file.read_text())["judgments"]:
        if j.get("ok"):
            scores[j["condition"]][j["query_id"]].append(j["score"])
    return {c: {q: float(np.mean(v)) for q, v in qs.items()} for c, qs in scores.items()}


def tag_match_p3(retrieval, meta):
    """Paper's tag-match P@3: a document matches iff it agrees on every dimension the query specifies
    (worldview exact; >=1 shared narrative-type label and >=1 shared emotion label where specified;
    unspecified dimensions pass)."""
    out = defaultdict(list)
    for q in retrieval["results"]:
        exp = q.get("expected") or {}
        w, narr, emo = exp.get("세계관"), exp.get("서사형") or {}, exp.get("정서") or {}
        narr_any = set((narr or {}).get("include_any") or [])
        emo_any = set((emo or {}).get("include_any") or [])
        for cond, res in q["condition_results"].items():
            hits = 0
            for doc_id in res["top10_ids"][:3]:
                if doc_id not in meta.index:
                    continue
                m = meta.loc[doc_id]
                ok_w = (w is None) or (str(m["worldview"]) == w)
                doc_n = set(str(m["narrative_type"]).split(","))
                doc_e = set(str(m["emotion"]).split(","))
                ok_n = (not narr_any) or bool(narr_any & doc_n)
                ok_e = (not emo_any) or bool(emo_any & doc_e)
                hits += ok_w and ok_n and ok_e
            out[cond].append(hits / 3)
    return {c: float(np.mean(v)) for c, v in out.items()}



# ---- both-test significance printout (print only; the analysis above is unchanged) ----
def _holm_adj(ps):
    ps = [float(p) for p in ps]
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, ps[i] * (len(ps) - k))
        adj[i] = min(run, 1.0)
    return adj


def _stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "-"


def _both_line(label, d, p_t, p_w, h_t=None, h_w=None, zero=False):
    s = f"  {label:<36} d={d:+.3f} p_t={p_t:.6f} p_w={p_w:.6f}"
    if h_t is not None:
        s += (f" holm_t={h_t:.6f} holm_w={h_w:.6f} dagger_both={'Y' if (h_t <= 0.05 and h_w <= 0.05) else 'N'}"
              f" dagger_t_only={'Y' if h_t <= 0.05 else 'N'}")
    s += f" stars={_stars(p_t)}"
    if zero:
        s += " [Wilcoxon not computable: all paired differences are zero; p_w set to 1]"
    return s


def _both_header(title, family):
    return ([f"\n=== both-test significance: {title}", f"  family: {family}; dagger_both = Holm-adjusted p <= .05 under both the "
             "paired t and the Wilcoxon signed-rank test; stars from the raw paired-t p (* <.05, ** <.01, *** <.001)"])


def print_both_test_stage(means, p3_per_query):
    from scipy import stats as _st
    for metric in ("judge score", "tag-match P@3"):
        rows = []
        for a, b in CONTRASTS:
            if metric == "judge score":
                qs = sorted(set(means[a]) & set(means[b]))
                da = np.array([means[a][q] for q in qs]); db = np.array([means[b][q] for q in qs])
            else:
                da, db = p3_per_query(a), p3_per_query(b)
            diff = da - db
            zero = not np.any(diff != 0)
            p_t = float(_st.ttest_rel(da, db).pvalue)
            p_w = 1.0 if zero else float(_st.wilcoxon(diff).pvalue)
            d = diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) > 0 else 0.0
            rows.append((f"{a} - {b}", d, p_t, p_w, zero))
        h_t = _holm_adj([r[2] for r in rows]); h_w = _holm_adj([r[3] for r in rows])
        for line in _both_header(f"stage-level {metric}", "Holm over the 6 pre-specified contrasts (m=6)"):
            print(line)
        for r, ht, hw in zip(rows, h_t, h_w):
            print(_both_line(r[0], r[1], r[2], r[3], ht, hw, r[4]))


def main():
    means = per_query_means(sorted((ROOT / "results").glob("judge_stagelevel_me5_*.json"))[-1])
    retrieval = json.loads(sorted((ROOT / "results").glob("retrieval_stagelevel_me5_*.json"))[-1].read_text())
    raw = pd.read_csv(PUB)
    raw["doc_id"] = raw["isbn"].astype(str) + "_" + raw["order"].astype(str)
    meta = raw.set_index("doc_id")

    print("=== tag-match P@3 (all conditions in retrieval file)")
    for c, v in sorted(tag_match_p3(retrieval, meta).items()):
        print(f"  {c:24} {v:.3f}")

    # paired tests on per-query P@3 for the pre-specified contrasts
    def p3_per_query(cond):
        out = []
        for q in retrieval["results"]:
            exp = q.get("expected") or {}
            w = exp.get("세계관")
            narr = set(((exp.get("서사형") or {}).get("include_any")) or [])
            emo = set(((exp.get("정서") or {}).get("include_any")) or [])
            hits = 0
            for doc_id in q["condition_results"][cond]["top10_ids"][:3]:
                if doc_id not in meta.index:
                    continue
                m = meta.loc[doc_id]
                ok_w = (w is None) or (str(m["worldview"]) == w)
                ok_n = (not narr) or bool(narr & set(str(m["narrative_type"]).split(",")))
                ok_e = (not emo) or bool(emo & set(str(m["emotion"]).split(",")))
                hits += ok_w and ok_n and ok_e
            out.append(hits / 3)
        return np.array(out)

    print("\n=== paired tests on per-query P@3 (pre-specified contrasts)")
    p3_rows = []
    for a, b in CONTRASTS:
        da, db = p3_per_query(a), p3_per_query(b)
        t, p = stats.ttest_rel(da, db)
        diff = da - db
        p3_rows.append((a, b, p))
        print(f"  {a} - {b:20} Δ={diff.mean():+.3f}  "
              f"d={diff.mean() / diff.std(ddof=1):+.3f}  p={p:.4f}")
    # Holm (family m=6, same procedure as the judge-score family below) on the P@3 paired t-tests
    p3_order = np.argsort([r[2] for r in p3_rows])
    p3_holm, run = {}, 0.0
    for rank, i in enumerate(p3_order):
        run = max(run, min(1.0, (len(p3_rows) - rank) * p3_rows[i][2]))
        p3_holm[i] = run
    print("=== P@3 paired t-tests, Holm m=6")
    for i, (a, b, p) in enumerate(p3_rows):
        print(f"  {a} - {b:20} p={p:.6f}  p_holm={p3_holm[i]:.6f}")

    print("\n=== pre-specified contrasts (judge score, paired, Holm m=6)")
    rows = []
    for a, b in CONTRASTS:
        qs = sorted(set(means[a]) & set(means[b]))
        diff = np.array([means[a][q] - means[b][q] for q in qs])
        t, p_t = stats.ttest_rel([means[a][q] for q in qs], [means[b][q] for q in qs])
        try:
            _, p_w = stats.wilcoxon(diff)
        except ValueError:
            p_w = 1.0
        d = diff.mean() / diff.std(ddof=1)
        rows.append([f"{a} - {b}", len(qs), diff.mean(), d, p_t, p_w])
    # Holm on t-test p-values (family m=6)
    order = np.argsort([r[4] for r in rows])
    m = len(rows)
    holm = {}
    running_max = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (m - rank) * rows[i][4])
        running_max = max(running_max, adj)
        holm[i] = running_max
    for i, r in enumerate(rows):
        print(f"  {r[0]:44} n={r[1]}  Δ={r[2]:+.3f}  d={r[3]:+.3f}  "
              f"p_t={r[4]:.4f}  p_holm={holm[i]:.4f}  p_wilcoxon={r[5]:.4f}")

    # TOST for the schema contrast
    a, b = CONTRASTS[0]
    qs = sorted(set(means[a]) & set(means[b]))
    diff = np.array([means[a][q] - means[b][q] for q in qs])
    n, mean, sd = len(diff), diff.mean(), diff.std(ddof=1)
    se, delta = sd / np.sqrt(n), 0.3 * sd
    p_tost = max(stats.t.sf((mean + delta) / se, n - 1),
                 stats.t.cdf((mean - delta) / se, n - 1))
    print(f"\n=== TOST |d|<0.3 for {a} - {b}: d={mean/sd:+.3f}, p={p_tost:.4f}")
    print_both_test_stage(means, p3_per_query)


if __name__ == "__main__":
    main()

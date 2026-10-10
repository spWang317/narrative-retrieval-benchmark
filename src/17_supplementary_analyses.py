"""
Supplementary analyses: schema distinctness and formal equivalence testing.

Both analyses run end-to-end from the released files in results/ — no corpus
text, embeddings, or API access required.

(1) Schema distinctness (behavior level): D vs. E top-3 overlap per system.
(2) Equivalence tests (TOST) on the per-query E-D judge-score contrast.

Usage: python src/17_supplementary_analyses.py
"""
import glob
import json
import numpy as np
from scipy import stats

RETRIEVAL_PATTERNS = {
    'solar': 'results/retrieval_full_n91_pure_[0-9]*.json',
    'e5':    'results/retrieval_e5_n91_[0-9]*.json',
    'bm25':  'results/retrieval_bm25_n91_[0-9]*.json',
}
JUDGE_PATTERNS = {
    'solar': 'results/judge_judge_full_n91_[0-9]*.json',
    'e5':    'results/judge_judge_full_n91_e5_[0-9]*.json',
    'bm25':  'results/judge_judge_full_n91_bm25_[0-9]*.json',
}
TOST_MARGINS = (0.2, 0.25, 0.3)  # Cohen's d of the paired differences; 0.3 = conventional negligible/small boundary


import argparse
FILES = {}  # explicit files from the command line: ('retrieval'|'judge', system) -> path


def newest(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(pattern)
    return files[-1]


def overlap_stats():
    print('=' * 72)
    print('(1) D vs. E top-3 overlap (behavior-level schema distinctness)')
    print('=' * 72)
    for system, pattern in RETRIEVAL_PATTERNS.items():
        path = FILES.get(('retrieval', system)) or newest(pattern)
        print(f"{system:5s}  file {path}")
        results = json.load(open(path))['results']
        overlaps, ranked_identical, zero = [], 0, 0
        for r in results:
            d = r['condition_results']['D']['top10_ids'][:3]
            e = r['condition_results']['E']['top10_ids'][:3]
            if not d or not e:
                continue
            overlaps.append(len(set(d) & set(e)))
            ranked_identical += (d == e)
            zero += (len(set(d) & set(e)) == 0)
        n = len(overlaps)
        print(f"{system:5s}  n={n}  mean top-3 overlap = {np.mean(overlaps):.2f}/3  "
              f"identical ranked lists = {ranked_identical}/{n}  zero overlap = {zero}/{n}")


def per_query_means(judge_path):
    agg = {}
    for j in json.load(open(judge_path))['judgments']:
        if j.get('score') is None:
            continue
        agg.setdefault((j['query_id'], j['condition']), []).append(j['score'])
    return agg


def tost():
    print('=' * 72)
    print('(2) TOST equivalence tests on per-query E-D judge-score differences')
    print('    (delta = margin_d x SD_diff; non-superiority = upper one-sided test)')
    print('=' * 72)
    for system, pattern in JUDGE_PATTERNS.items():
        path = FILES.get(('judge', system)) or newest(pattern)
        print(f"{system:5s}  file {path}")
        agg = per_query_means(path)
        qids = sorted({q for q, _ in agg})
        diff = np.array([np.mean(agg[(q, 'E')]) - np.mean(agg[(q, 'D')])
                         for q in qids if (q, 'E') in agg and (q, 'D') in agg])
        n, m, s = len(diff), diff.mean(), diff.std(ddof=1)
        se = s / np.sqrt(n)
        cells = []
        for md in TOST_MARGINS:
            delta = md * s
            p_lo = 1 - stats.t.cdf((m + delta) / se, n - 1)   # H0: diff <= -delta
            p_hi = stats.t.cdf((m - delta) / se, n - 1)       # H0: diff >= +delta
            cells.append(f"|d|<{md}: p={max(p_lo, p_hi):.4f}")
        nonsup = stats.t.cdf((m - 0.3 * s) / se, n - 1)        # H0: E-D >= +0.3*SD (E superior)
        print(f"{system:5s}  n={n}  mean E-D = {m:+.3f}  SD = {s:.3f}  d = {m/s:+.3f}")
        print(f"       TOST  {'  '.join(cells)}   non-superiority(d<0.3): p={nonsup:.2e}")
        full = [max(1 - stats.t.cdf((m + md * s) / se, n - 1), stats.t.cdf((m - md * s) / se, n - 1)) for md in TOST_MARGINS]
        print(f"       full precision: TOST p " + "  ".join(f"|d|<{md}: {float(p)!r}" for md, p in zip(TOST_MARGINS, full))
              + f"   non-superiority p {float(nonsup)!r}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--judge', default=None, help='solar=...,e5=...,bm25=...')
    ap.add_argument('--retrieval', default=None, help='solar=...,e5=...,bm25=...')
    a = ap.parse_args()
    for kind, arg in (('judge', a.judge), ('retrieval', a.retrieval)):
        for kv in (arg.split(',') if arg else []):
            k, v = kv.split('=', 1)
            FILES[(kind, k)] = v
    overlap_stats()
    tost()

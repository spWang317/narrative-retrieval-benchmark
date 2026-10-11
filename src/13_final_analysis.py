"""
Final analysis: per-system paired tests across three retrieval systems.

Loads the three judge files (Solar, mE5, BM25) and the three retrieval
files, then reports:
  - Cross-system P@3 table (from retrieval files)
  - Per-system mean judge score per condition (from judge files)
  - Per-system paired t-tests on per-query mean judge scores,
    for 6 key contrasts: E-D, E-C, D-C, B-A, C-A, C-B
  - Cross-system consistency check for the schema contrast (E-D) and
    the length contrasts (B-A, C-A, C-B)
  - A JSON summary under results/final_summary_<TS>.json

This script reproduces the numbers reported in the paired-test tables
of the paper.

Usage:
  python src/13_final_analysis.py
"""

import os
import json
import argparse
import numpy as np
from glob import glob
from scipy import stats
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from datetime import datetime


CONDITIONS = ['A', 'B', 'C', 'D', 'E']
COND_NAMES = {
    'A': 'A (full)',
    'B': 'B (one-line)',
    'C': 'C (flat)',
    'D': 'D (Freytag)',
    'E': 'E (giseung)',
}

CONTRASTS = [
    ('E', 'D', 'E-D (cultural)'),
    ('E', 'C', 'E-C (structure)'),
    ('D', 'C', 'D-C (structure)'),
    ('B', 'A', 'B-A (compression)'),
    ('C', 'A', 'C-A (compression)'),
    ('C', 'B', 'C-B (elaboration)'),
]

# Explicit filename patterns for each system. Explicit patterns avoid the
# alphabetical-glob pitfall where, e.g., `judge_judge_full_n91_*.json`
# could grab any of solar / e5 / bm25 depending on sort order.
JUDGE_PATTERNS = {
    'solar': 'results/judge_judge_full_n91_[0-9]*.json',
    'e5':    'results/judge_judge_full_n91_e5_*.json',
    'bm25':  'results/judge_judge_full_n91_bm25_*.json',
}

RETRIEVAL_PATTERNS = {
    'solar': 'results/retrieval_full_n91_pure_*.json',
    'e5':    'results/retrieval_e5_n91_*.json',
    'bm25':  'results/retrieval_bm25_n91_*.json',
}


def load_path(path):
    """Load an explicitly named file."""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f), path


def parse_files(arg):
    """'solar=path,e5=path,bm25=path' -> dict."""
    return dict(kv.split('=', 1) for kv in arg.split(',')) if arg else {}


def load_latest(pattern):
    """Load the newest file matching pattern (sorted last)."""
    files = sorted(glob(pattern))
    if not files:
        return None, None
    path = files[-1]
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f), path


def per_query_p3(retrieval_data):
    """Per-query P@3 per condition from a retrieval file."""
    if not retrieval_data:
        return None
    per_cond = {c: [] for c in CONDITIONS}
    for r in retrieval_data.get('results', []):
        for c in CONDITIONS:
            cond_res = r.get('condition_results', {}).get(c)
            if cond_res and 'eval' in cond_res and 'P@3' in cond_res['eval']:
                per_cond[c].append(cond_res['eval']['P@3'])
    return per_cond


def per_query_judge_means(judge_data):
    """
    Per (query_id, condition) mean judge score across top-k ranks.
    Returns dict: {query_id: {condition: mean_score}}.
    """
    if not judge_data:
        return None
    by_qc = defaultdict(lambda: defaultdict(list))
    for j in judge_data.get('judgments', []):
        qid = j.get('query_id')
        cond = j.get('condition')
        score = j.get('score')
        if qid and cond and score is not None:
            by_qc[qid][cond].append(score)
    return {qid: {c: float(np.mean(s)) for c, s in conds.items()}
            for qid, conds in by_qc.items()}


def paired_test(per_query, c1, c2):
    """Paired t-test + Wilcoxon signed-rank across queries that have
    both conditions. Wilcoxon is the non-parametric standard for paired
    ordinal data (P@3 is discrete; judge-score Wilcoxon is supplementary)."""
    common = [q for q in per_query
              if c1 in per_query[q] and c2 in per_query[q]]
    if len(common) < 3:
        return None
    x = np.array([per_query[q][c1] for q in common])
    y = np.array([per_query[q][c2] for q in common])
    diff = x - y
    t, p = stats.ttest_rel(x, y)
    nz = diff[diff != 0]
    if len(nz) == 0:
        p_w = 1.0
    else:
        p_w = float(stats.wilcoxon(x, y, alternative='two-sided').pvalue)
    denom = np.std(diff, ddof=1)
    d = float(np.mean(diff) / denom) if denom > 0 else 0.0
    return {
        'delta': float(np.mean(diff)),
        'p': float(p),
        'p_wilcoxon': p_w,
        'd': d,
        'n': len(common),
    }


def holm_bonferroni(per_query, alpha=0.05, key='p'):
    """Holm--Bonferroni correction across all C(5,2)=10 pairwise contrasts.
    Returns {'C1-C2': survives_bool} with both direction-aliases."""
    pairs = []
    for c1, c2 in combinations(CONDITIONS, 2):
        res = paired_test(per_query, c1, c2)
        if res is not None:
            pairs.append((f'{c1}-{c2}', res[key]))
    pairs.sort(key=lambda kv: kv[1])
    m = len(pairs)
    out = {}
    rejected_so_far = True
    for i, (k, p) in enumerate(pairs):
        thresh = alpha / (m - i)
        survives = rejected_so_far and p <= thresh
        out[k] = survives
        a, b = k.split('-')
        out[f'{b}-{a}'] = survives
        if not survives:
            rejected_so_far = False
    return out


def bootstrap_ci_diff(per_query, c1, c2, n_boot=10000, seed=42):
    """Bootstrap 95% CI for paired mean difference."""
    rng = np.random.default_rng(seed)
    common = [q for q in per_query
              if c1 in per_query[q] and c2 in per_query[q]]
    if len(common) < 3:
        return None
    diff = np.array([per_query[q][c1] - per_query[q][c2] for q in common])
    n = len(diff)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = diff[idx].mean()
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def fmt_p(p):
    if p < 1e-5:
        return '<1e-5'
    if p < 1e-3:
        return '<1e-3'
    return f'{p:.3f}'


def sig_marker(p):
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return ''


def print_p3_table(retrieval_per_q):
    print('\n' + '=' * 75)
    print('P@3 per condition per system (mean over 91 queries)')
    print('=' * 75)
    print(f"{'Cond':<14} {'Solar':>10} {'mE5':>10} {'BM25':>10}")
    print('-' * 50)
    for c in CONDITIONS:
        row = [COND_NAMES[c]]
        for sys_name in ['solar', 'e5', 'bm25']:
            per_q = retrieval_per_q.get(sys_name)
            if per_q and per_q[c]:
                row.append(f'{np.mean(per_q[c]):.3f}')
            else:
                row.append('  --')
        print(f'{row[0]:<14} {row[1]:>10} {row[2]:>10} {row[3]:>10}')


def print_judge_table(judge_per_q):
    print('\n' + '=' * 75)
    print('Mean judge score per condition per system')
    print('=' * 75)
    print(f"{'Cond':<14} {'Solar':>10} {'mE5':>10} {'BM25':>10}")
    print('-' * 50)
    for c in CONDITIONS:
        row = [COND_NAMES[c]]
        for sys_name in ['solar', 'e5', 'bm25']:
            per_q = judge_per_q.get(sys_name)
            if per_q:
                scores = [q[c] for q in per_q.values() if c in q]
                row.append(f'{np.mean(scores):.3f}' if scores else '  --')
            else:
                row.append('  --')
        print(f'{row[0]:<14} {row[1]:>10} {row[2]:>10} {row[3]:>10}')


def print_paired_tests(judge_per_q):
    print('\n' + '=' * 75)
    print('Paired t-tests on per-query mean judge scores, per system')
    print('=' * 75)
    for sys_name in ['solar', 'e5', 'bm25']:
        per_q = judge_per_q.get(sys_name)
        if not per_q:
            continue
        print(f'\n[{sys_name.upper()}]')
        print(f"  {'Contrast':<20} {'delta':>8} {'p':>10} {'d':>8} {'n':>4} {'CI 95%':>20}")
        print('  ' + '-' * 73)
        for c1, c2, desc in CONTRASTS:
            res = paired_test(per_q, c1, c2)
            if not res:
                print(f'  {desc:<20} (insufficient data)')
                continue
            ci = bootstrap_ci_diff(per_q, c1, c2)
            ci_str = f'[{ci[0]:+.3f}, {ci[1]:+.3f}]' if ci else '  --'
            print(f"  {desc:<20} {res['delta']:+8.3f} {fmt_p(res['p']):>10}"
                  f"{sig_marker(res['p']):<3} {res['d']:+8.3f} {res['n']:>4} "
                  f"{ci_str:>20}")


def print_consistency_checks(judge_per_q):
    print('\n' + '=' * 75)
    print('Cross-system consistency checks')
    print('=' * 75)

    for label, contrast_names in [
        ('Schema contrast (E-D)',
         ['E-D (cultural)']),
        ('Structure vs flat (encoder-dependent)',
         ['E-C (structure)', 'D-C (structure)']),
        ('Length contrasts',
         ['B-A (compression)', 'C-A (compression)', 'C-B (elaboration)']),
    ]:
        print(f'\n{label}')
        for contrast_desc in contrast_names:
            c1, c2, _ = next(c for c in CONTRASTS if c[2] == contrast_desc)
            print(f'  {contrast_desc}:')
            for sys_name in ['solar', 'e5', 'bm25']:
                per_q = judge_per_q.get(sys_name)
                if not per_q:
                    continue
                res = paired_test(per_q, c1, c2)
                if not res:
                    continue
                marker = 'sig' if res['p'] < 0.05 else 'n.s.'
                print(f"    {sys_name:<6} d={res['d']:+.3f}, "
                      f"p={fmt_p(res['p'])}  [{marker}]")


def build_summary(judge_per_q, retrieval_per_q, judge_paths, retrieval_paths):
    """Compact JSON summary for reproducibility."""
    out = {
        'timestamp': datetime.now().isoformat(),
        'sources': {
            'judge': judge_paths,
            'retrieval': retrieval_paths,
        },
        'systems': {},
    }
    for sys_name in ['solar', 'e5', 'bm25']:
        sys_out = {}
        per_q = judge_per_q.get(sys_name)
        if per_q:
            sys_out['judge_mean_per_condition'] = {
                c: float(np.mean([q[c] for q in per_q.values() if c in q]))
                for c in CONDITIONS
            }
            holm_t = holm_bonferroni(per_q, key='p')
            holm_w = holm_bonferroni(per_q, key='p_wilcoxon')
            sys_out['contrasts'] = {}
            for c1, c2, desc in CONTRASTS:
                res = paired_test(per_q, c1, c2)
                if res:
                    ci = bootstrap_ci_diff(per_q, c1, c2)
                    key = f'{c1}-{c2}'
                    sys_out['contrasts'][desc] = {
                        **res,
                        'ci95': list(ci) if ci else None,
                        'holm_survives_t': bool(holm_t.get(key, False)),
                        'holm_survives_wilcoxon': bool(holm_w.get(key, False)),
                    }
        rper_q = retrieval_per_q.get(sys_name)
        if rper_q:
            sys_out['p_at_3_per_condition'] = {
                c: float(np.mean(rper_q[c])) if rper_q[c] else None
                for c in CONDITIONS
            }
        out['systems'][sys_name] = sys_out
    return out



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


def print_both_test(title, per_query):
    from scipy import stats as _st
    pairs = list(combinations(CONDITIONS, 2))
    res = {}
    for c1, c2 in pairs:
        r = paired_test(per_query, c1, c2)
        common = [q for q in per_query if c1 in per_query[q] and c2 in per_query[q]]
        zero = all(per_query[q][c1] == per_query[q][c2] for q in common)
        res[(c1, c2)] = (r, zero)
    h_t = dict(zip(pairs, _holm_adj([res[k][0]['p'] for k in pairs])))
    h_w = dict(zip(pairs, _holm_adj([res[k][0]['p_wilcoxon'] for k in pairs])))
    for line in _both_header(title, "Holm over the 10 pairwise condition contrasts (m=10)"):
        print(line)
    for c1, c2, desc in CONTRASTS:
        k = (c1, c2) if (c1, c2) in res else (c2, c1)
        r = paired_test(per_query, c1, c2)
        print(_both_line(f"{c1}-{c2}", r['d'], r['p'], r['p_wilcoxon'], h_t[k], h_w[k], res[k][1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out_dir', default='results/')
    parser.add_argument('--judge', default=None, help='explicit judge files: solar=...,e5=...,bm25=...')
    parser.add_argument('--retrieval', default=None, help='explicit retrieval files: solar=...,e5=...,bm25=...')
    args = parser.parse_args()
    judge_files, retrieval_files = parse_files(args.judge), parse_files(args.retrieval)

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    print('=' * 75)
    print('FINAL ANALYSIS (three retrieval systems)')
    print('=' * 75)

    # Load judge files
    judge_data = {}
    judge_paths = {}
    for sys_name, pat in JUDGE_PATTERNS.items():
        d, p = load_path(judge_files[sys_name]) if sys_name in judge_files else load_latest(pat)
        judge_data[sys_name] = d
        judge_paths[sys_name] = p
        status = '[ok]' if d else '[--]'
        print(f'  {status} judge ({sys_name}): {p if p else "not found"}')

    # Load retrieval files
    retrieval_data = {}
    retrieval_paths = {}
    for sys_name, pat in RETRIEVAL_PATTERNS.items():
        d, p = load_path(retrieval_files[sys_name]) if sys_name in retrieval_files else load_latest(pat)
        retrieval_data[sys_name] = d
        retrieval_paths[sys_name] = p
        status = '[ok]' if d else '[--]'
        print(f'  {status} retrieval ({sys_name}): {p if p else "not found"}')

    # Derive per-query structures
    judge_per_q = {
        sys_name: per_query_judge_means(judge_data[sys_name])
        for sys_name in judge_data
    }
    retrieval_per_q = {
        sys_name: per_query_p3(retrieval_data[sys_name])
        for sys_name in retrieval_data
    }

    print_p3_table(retrieval_per_q)
    print_judge_table(judge_per_q)
    print_paired_tests(judge_per_q)
    print_consistency_checks(judge_per_q)

    print('\n' + '=' * 75)
    print('Full precision: judgment-level d and paired t p per system and contrast')
    print('=' * 75)
    for sys_name in ['solar', 'e5', 'bm25']:
        per_q = judge_per_q.get(sys_name)
        if not per_q:
            continue
        for c1, c2, desc in CONTRASTS:
            res = paired_test(per_q, c1, c2)
            if res:
                print(f"  {sys_name:<6} {desc:<20} d={res['d']:+.6f} p={res['p']:.6g} p_w={res['p_wilcoxon']:.6g}")

    # Save summary
    summary = build_summary(
        judge_per_q, retrieval_per_q, judge_paths, retrieval_paths)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_path = os.path.join(args.out_dir, f'final_summary_{ts}.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f'\n[Save] {out_path}')
    for sys_name in ['solar', 'e5', 'bm25']:
        if judge_per_q.get(sys_name):
            print_both_test(f"{sys_name} judge score, judgment-level d (paired-test table)", judge_per_q[sys_name])


if __name__ == '__main__':
    main()

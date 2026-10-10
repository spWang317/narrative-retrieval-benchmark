"""
16_reranker_analysis.py — Paired t-tests on reranked judge scores per system.

Mirrors 13_final_analysis.py exactly, but for reranked judge data.
Produces the numerical values for the reranking table in the paper.

Output:
  - stdout: per-system paired tests (original vs reranked)
  - results/reranker_analysis_<timestamp>.json: numerical summary

Usage:
  python src/16_reranker_analysis.py
"""

import os
import json
import glob
import argparse
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy import stats


# ============================================================
# Constants (match 13_final_analysis.py)
# ============================================================

CONDITIONS = ['A', 'B', 'C', 'D', 'E']

CONTRASTS = [
    ('E', 'D', 'E-D (cultural)'),
    ('E', 'C', 'E-C (structure)'),
    ('D', 'C', 'D-C (structure)'),
    ('B', 'A', 'B-A (compression)'),
    ('C', 'A', 'C-A (compression)'),
    ('C', 'B', 'C-B (elaboration)'),
]

# Original judge file patterns (from 13_final_analysis.py)
ORIGINAL_JUDGE_PATTERNS = {
    'solar': 'results/judge_judge_full_n91_[0-9]*.json',
    'e5':    'results/judge_judge_full_n91_e5_*.json',
    'bm25':  'results/judge_judge_full_n91_bm25_*.json',
}

# Reranked judge file patterns
RERANKED_JUDGE_PATTERNS = {
    'solar': 'results/judge_reranked_solar_*.json',
    'e5':    'results/judge_reranked_e5_*.json',
    'bm25':  'results/judge_reranked_bm25_*.json',
}


# ============================================================
# Load helpers (match 13_final_analysis.py)
# ============================================================

def load_latest(pattern):
    matches = sorted(glob.glob(pattern))
    if not matches:
        return None, None
    path = matches[-1]
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f), path


def per_query_judge_means(judge_data):
    """Per (query_id, condition) mean judge score across top-k ranks.
    Returns dict: {query_id: {condition: mean_score}}."""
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


# ============================================================
# Stats (identical to 13_final_analysis.py)
# ============================================================

def paired_test(per_query, c1, c2):
    """Paired t-test + Wilcoxon signed-rank. See 13_final_analysis.py."""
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
    """Holm--Bonferroni across all C(5,2)=10 pairwise contrasts."""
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


# ============================================================
# Printing & reporting
# ============================================================

def print_system_block(sys_name, per_q_orig, per_q_rer):
    print(f'\n[{sys_name.upper()}]')
    print(f"  {'Contrast':<22} {'Original':<26} {'Reranked':<26} {'Δd':>8}")
    print(f"  {'':22} {'d (p)':<26} {'d (p)':<26} {'':>8}")
    print('  ' + '-' * 82)
    for c1, c2, desc in CONTRASTS:
        row_orig = paired_test(per_q_orig, c1, c2) if per_q_orig else None
        row_rer = paired_test(per_q_rer, c1, c2) if per_q_rer else None

        def fmt_dp(r):
            if not r:
                return '(insufficient)'
            d_str = f"{r['d']:+.2f}"
            p_str = fmt_p(r['p'])
            mark = sig_marker(r['p'])
            return f"{d_str} ({p_str}){mark}"

        orig_str = fmt_dp(row_orig)
        rer_str = fmt_dp(row_rer)

        if row_orig and row_rer:
            delta_d = row_rer['d'] - row_orig['d']
            delta_str = f"{delta_d:+.2f}"
        else:
            delta_str = '--'

        print(f"  {desc:<22} {orig_str:<26} {rer_str:<26} {delta_str:>8}")


def build_summary_dict(per_q_orig_all, per_q_rer_all):
    """Build nested summary dict for JSON output."""
    out = {}
    for sys_name in ['solar', 'e5', 'bm25']:
        per_q_orig = per_q_orig_all.get(sys_name)
        per_q_rer = per_q_rer_all.get(sys_name)
        if not per_q_rer:
            continue
        sys_out = {
            'n_queries_original': len(per_q_orig) if per_q_orig else None,
            'n_queries_reranked': len(per_q_rer),
            'contrasts': {},
        }
        holm_t_orig = holm_bonferroni(per_q_orig, key='p') if per_q_orig else {}
        holm_w_orig = holm_bonferroni(per_q_orig, key='p_wilcoxon') if per_q_orig else {}
        holm_t_rer = holm_bonferroni(per_q_rer, key='p')
        holm_w_rer = holm_bonferroni(per_q_rer, key='p_wilcoxon')
        for c1, c2, desc in CONTRASTS:
            entry = {'contrast': desc}
            key = f'{c1}-{c2}'
            if per_q_orig:
                test_orig = paired_test(per_q_orig, c1, c2)
                ci_orig = bootstrap_ci_diff(per_q_orig, c1, c2)
                if test_orig:
                    entry['original'] = {
                        **test_orig,
                        'ci_95': list(ci_orig) if ci_orig else None,
                        'holm_survives_t': bool(holm_t_orig.get(key, False)),
                        'holm_survives_wilcoxon': bool(holm_w_orig.get(key, False)),
                    }
            test_rer = paired_test(per_q_rer, c1, c2)
            ci_rer = bootstrap_ci_diff(per_q_rer, c1, c2)
            if test_rer:
                entry['reranked'] = {
                    **test_rer,
                    'ci_95': list(ci_rer) if ci_rer else None,
                    'holm_survives_t': bool(holm_t_rer.get(key, False)),
                    'holm_survives_wilcoxon': bool(holm_w_rer.get(key, False)),
                }
            sys_out['contrasts'][desc] = entry
        out[sys_name] = sys_out
    return out


def print_reranking_table(per_q_rer_all):
    """Compact table of the reranked contrasts per system."""
    print('\n' + '=' * 75)
    print('RERANKING TABLE (reranked contrasts per system)')
    print('=' * 75)

    # Contrasts shown in the reranking table
    key_contrasts = [
        ('E', 'D', 'E-D (cultural)'),
        ('E', 'C', 'E-C (structure)'),
        ('D', 'C', 'D-C (structure)'),
        ('B', 'A', 'B-A (compression)'),
    ]

    print(f"\n{'Contrast':<22} {'Solar':<18} {'mE5':<18} {'BM25':<18}")
    print(f"{'':22} {'d (p)':<18} {'d (p)':<18} {'d (p)':<18}")
    print('-' * 76)
    for c1, c2, desc in key_contrasts:
        row = [desc]
        for sys_name in ['solar', 'e5', 'bm25']:
            per_q = per_q_rer_all.get(sys_name)
            if not per_q:
                row.append('--')
                continue
            r = paired_test(per_q, c1, c2)
            if not r:
                row.append('--')
                continue
            d_str = f"{r['d']:+.2f}"
            p_str = fmt_p(r['p'])
            mark = sig_marker(r['p'])
            row.append(f"{d_str} ({p_str}){mark}")
        print(f"{row[0]:<22} {row[1]:<18} {row[2]:<18} {row[3]:<18}")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out_dir', default='results/')
    parser.add_argument('--orig', default=None, help='explicit first-stage judge files: solar=...,e5=...,bm25=...')
    parser.add_argument('--reranked', default=None, help='explicit reranked judge files: solar=...,e5=...,bm25=...')
    args = parser.parse_args()
    explicit = {'orig': dict(kv.split('=', 1) for kv in args.orig.split(',')) if args.orig else {},
                'rer': dict(kv.split('=', 1) for kv in args.reranked.split(',')) if args.reranked else {}}

    def load_named(path):
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f), path

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    print('=' * 75)
    print('RERANKER ROBUSTNESS ANALYSIS (three retrieval systems)')
    print('=' * 75)

    # Load original judge files
    orig_data = {}
    orig_paths = {}
    for sys_name, pat in ORIGINAL_JUDGE_PATTERNS.items():
        d, p = load_named(explicit['orig'][sys_name]) if sys_name in explicit['orig'] else load_latest(pat)
        orig_data[sys_name] = d
        orig_paths[sys_name] = p
        status = '[ok]' if d else '[--]'
        print(f'  {status} original ({sys_name}): {p if p else "not found"}')

    # Load reranked judge files
    rer_data = {}
    rer_paths = {}
    for sys_name, pat in RERANKED_JUDGE_PATTERNS.items():
        d, p = load_named(explicit['rer'][sys_name]) if sys_name in explicit['rer'] else load_latest(pat)
        rer_data[sys_name] = d
        rer_paths[sys_name] = p
        status = '[ok]' if d else '[--]'
        print(f'  {status} reranked ({sys_name}): {p if p else "not found"}')

    # Derive per-query structures
    per_q_orig_all = {
        sys_name: per_query_judge_means(orig_data[sys_name])
        for sys_name in orig_data
    }
    per_q_rer_all = {
        sys_name: per_query_judge_means(rer_data[sys_name])
        for sys_name in rer_data
    }

    # Per-system side-by-side table
    print('\n' + '=' * 75)
    print('Side-by-side: paired t-tests on per-query mean judge scores')
    print('Format: Cohen d (p-value) + significance marker')
    print('=' * 75)
    for sys_name in ['solar', 'e5', 'bm25']:
        print_system_block(
            sys_name,
            per_q_orig_all.get(sys_name),
            per_q_rer_all.get(sys_name),
        )

    # Compact reranking table
    print_reranking_table(per_q_rer_all)

    # Save JSON summary
    summary = build_summary_dict(per_q_orig_all, per_q_rer_all)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_path = f"{args.out_dir}/reranker_analysis_{ts}.json"
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump({
            'timestamp': ts,
            'original_judge_paths': orig_paths,
            'reranked_judge_paths': rer_paths,
            'contrasts': [{'c1': c1, 'c2': c2, 'desc': desc}
                          for c1, c2, desc in CONTRASTS],
            'per_system': summary,
        }, f, ensure_ascii=False, indent=2)
    print(f'\n[Save] {out_path}')


if __name__ == '__main__':
    main()

"""
Human Annotation CLI Tool — 3 Systems Blind Version.

3 systems (Solar, mE5, BM25) integrated, shuffled, system-blind annotation.
- Same 20 stratified queries across all 3 systems (same seed=42)
- Each system: 20 queries × 5 conditions × 3 top_k = 300 pairs
- Total: 900 unique pairs plus 30 repeated pairs per system for intra-annotator consistency
- Annotator does NOT see which system each pair is from (blind)
- System identity preserved in JSON for analysis

Usage:
  python src/12_human_annotation_3sys.py --prepare
  python src/12_human_annotation_3sys.py --annotate
  python src/12_human_annotation_3sys.py --analyze
"""

import os
import json
import argparse
import random
import sys
from datetime import datetime
from pathlib import Path
from collections import defaultdict, Counter

import pandas as pd
import numpy as np


DEFAULT_N_QUERIES = 20
TOP_K = 3
CONDITIONS = ['A', 'B', 'C', 'D', 'E']
N_DUPLICATES_PER_SYSTEM = 30

SPEC_TARGETS = {'high': 12, 'medium': 6, 'low': 2}

def _pick_latest(patterns):
    """Pick the most recent file matching any of the given glob patterns.
    Returns the absolute path; raises FileNotFoundError if no match."""
    import glob
    matches = []
    for p in patterns:
        matches.extend(glob.glob(p))
    if not matches:
        raise FileNotFoundError(f"No file matches {patterns}")
    return sorted(matches)[-1]


# Glob patterns ordered most-specific -> least; first existing match wins.
SYSTEM_PATTERNS = {
    'solar': ['results/retrieval_full_n91_pure_*.json',
              'results/retrieval_solar_n91_*.json'],
    'e5':    ['results/retrieval_e5_n91_*.json'],
    'bm25':  ['results/retrieval_bm25_n91_*.json'],
}

JUDGE_PATTERNS = {
    'solar': ['results/judge_judge_full_n91_[0-9]*.json',
              'results/judge_judge_full_n91_solar_*.json'],
    'e5':    ['results/judge_judge_full_n91_e5_*.json'],
    'bm25':  ['results/judge_judge_full_n91_bm25_*.json'],
}

# Resolve at import time so older callers using SYSTEMS/JUDGE_FILES still work.
SYSTEMS = {sys_name: _pick_latest(pats) for sys_name, pats in SYSTEM_PATTERNS.items()}
JUDGE_FILES = {sys_name: _pick_latest(pats) for sys_name, pats in JUDGE_PATTERNS.items()}


# ============================================================
# Preparation
# ============================================================

def stratified_sample(benchmark, n_queries=DEFAULT_N_QUERIES, seed=42):
    random.seed(seed)
    by_spec = defaultdict(list)
    for q in benchmark:
        by_spec[q.get('specificity', 'medium')].append(q)

    selected = []
    for spec, target in SPEC_TARGETS.items():
        available = by_spec.get(spec, [])
        n_to_pick = min(target, len(available))
        if available:
            selected.extend(random.sample(available, n_to_pick))

    while len(selected) < n_queries:
        remaining = [q for q in benchmark if q not in selected]
        if not remaining:
            break
        selected.append(random.choice(remaining))
    return selected[:n_queries]


def load_doc_metadata(data_path='data/processed/data_giseungjeongyeol_tagged.csv'):
    df = pd.read_csv(data_path)
    df['_id'] = df.apply(lambda r: f"{r['isbn']}_{r['order']}", axis=1)
    result = {}
    for _, row in df.iterrows():
        result[row['_id']] = {
            '제목': str(row.get('title', '')),
            '작가': str(row.get('작가', '')),
            '세계관': str(row.get('세계관', '')),
            '서사형': str(row.get('서사형', '')) if not pd.isna(row.get('서사형')) else '',
            '정서': str(row.get('정서', '')) if not pd.isna(row.get('정서')) else '',
            '한줄요약': str(row.get('한줄요약', '')),
        }
    return result


def build_tasks_one_system(system_name, retrieval_data, sampled_queries, doc_meta,
                           top_k=TOP_K, n_duplicates=N_DUPLICATES_PER_SYSTEM, seed=42):
    """Build tasks for a single system (no shuffle yet)."""
    random.seed(seed)
    retrieval_by_qid = {r['query_id']: r for r in retrieval_data['results']}

    tasks = []
    for q in sampled_queries:
        qid = q['id']
        if qid not in retrieval_by_qid:
            continue
        retrieval = retrieval_by_qid[qid]
        for cond in CONDITIONS:
            if cond not in retrieval['condition_results']:
                continue
            top_ids = retrieval['condition_results'][cond]['top10_ids'][:top_k]
            for rank, doc_id in enumerate(top_ids):
                if doc_id not in doc_meta:
                    continue
                tasks.append({
                    'task_id': f"{system_name}_{qid}_{cond}_{rank+1}",
                    'system': system_name,
                    'query_id': qid,
                    'query_text': q['query'],
                    'query_specificity': q.get('specificity'),
                    'query_category': q.get('category'),
                    'condition': cond,
                    'rank': rank + 1,
                    'doc_id': doc_id,
                    'doc_meta': doc_meta[doc_id],
                    'is_duplicate': False,
                })

    # Per-system duplicates
    duplicate_candidates = random.sample(tasks, min(n_duplicates, len(tasks)))
    for i, orig in enumerate(duplicate_candidates):
        dup = {**orig,
               'task_id': f"DUP_{system_name}_{i+1}_{orig['task_id']}",
               'is_duplicate': True}
        tasks.append(dup)

    return tasks


def prepare(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.benchmark, 'r', encoding='utf-8') as f:
        benchmark = json.load(f)
    print(f"[Load] benchmark: {len(benchmark)} queries")

    doc_meta = load_doc_metadata(args.data_csv)
    print(f"[Load] doc metadata: {len(doc_meta)} docs")

    sampled = stratified_sample(benchmark, args.n_queries, seed=42)
    actual_spec = Counter(q.get('specificity') for q in sampled)
    actual_cat = Counter(q.get('category') for q in sampled)
    print(f"\n[Stratified sample] {len(sampled)} queries (same for all 3 systems)")
    print(f"  specificity: {dict(actual_spec)}")
    print(f"  category: {dict(actual_cat)}")

    # Build tasks per system
    all_tasks = []
    for system_name, retrieval_path in SYSTEMS.items():
        with open(retrieval_path, 'r', encoding='utf-8') as f:
            retrieval = json.load(f)
        tasks = build_tasks_one_system(
            system_name, retrieval, sampled, doc_meta,
            top_k=args.top_k, n_duplicates=N_DUPLICATES_PER_SYSTEM, seed=42
        )
        n_unique = sum(1 for t in tasks if not t['is_duplicate'])
        n_dup = sum(1 for t in tasks if t['is_duplicate'])
        print(f"  [{system_name}] {n_unique} unique + {n_dup} duplicates = {len(tasks)}")
        all_tasks.extend(tasks)

    # Shuffle ALL 3 systems together — BLIND
    random.seed(42)
    random.shuffle(all_tasks)
    for i, t in enumerate(all_tasks):
        t['seq'] = i + 1

    print(f"\n[Total] {len(all_tasks)} tasks after shuffle (BLIND: system identity hidden)")
    by_sys = Counter(t['system'] for t in all_tasks)
    print(f"  system distribution: {dict(by_sys)}")

    tasks_path = out_dir / 'annotation_tasks.json'
    with open(tasks_path, 'w', encoding='utf-8') as f:
        json.dump({
            'created_at': datetime.now().isoformat(),
            'n_queries_per_system': len(sampled),
            'top_k': args.top_k,
            'n_duplicates_per_system': N_DUPLICATES_PER_SYSTEM,
            'systems': list(SYSTEMS.keys()),
            'total_tasks': len(all_tasks),
            'sampled_queries': sampled,
            'tasks': all_tasks,
        }, f, ensure_ascii=False, indent=2)
    print(f"[Save] {tasks_path}")

    ann_path = out_dir / 'annotations.json'
    if not ann_path.exists():
        with open(ann_path, 'w', encoding='utf-8') as f:
            json.dump({'annotations': [], 'meta': {}}, f)
        print(f"[Create empty] {ann_path}")
    else:
        print(f"[Exists] {ann_path} — will resume")


# ============================================================
# Annotation UI (BLIND: no system info shown)
# ============================================================

def display_task(task, progress_info):
    os.system('clear' if os.name != 'nt' else 'cls')
    print(f"{'='*70}")
    print(f" {progress_info}")
    print('='*70)
    print()
    print(f"[쿼리]")
    print(f"  {task['query_text']}")
    print()
    print(f"{'─'*70}")
    print(f"[검색된 작품]")
    print()
    meta = task['doc_meta']
    print(f"  제목: {meta.get('제목', '(미상)')}")
    print(f"  작가: {meta.get('작가', '(미상)')}")
    print(f"  한줄요약: {meta.get('한줄요약', '')}")
    print(f"  정서 태그: {meta.get('정서', '')}")
    print(f"  세계관: {meta.get('세계관', '')}")
    print(f"  서사형: {meta.get('서사형', '')}")
    print(f"{'─'*70}")
    print()
    print(f"[평가 기준]")
    print(f"  이 작품이 쿼리에 얼마나 적합한가?")
    print(f"  10 = 완벽 | 8-9 = 매우 적합 | 6-7 = 관련 있음 |")
    print(f"  4-5 = 약하게 관련 | 2-3 = 거의 관련 없음 | 1 = 전혀 관련 없음")
    print()


def get_score_input():
    while True:
        try:
            user_input = input("점수 (1-10, q=저장후종료, s=skip): ").strip().lower()
            if user_input == 'q':
                return 'quit', None
            if user_input == 's':
                return 'skip', None
            score = int(user_input)
            if 1 <= score <= 10:
                return 'ok', score
            print("  ⚠ 1-10 사이 숫자를 입력하세요.")
        except ValueError:
            print("  ⚠ 숫자를 입력하세요 (또는 q/s).")
        except KeyboardInterrupt:
            return 'quit', None


def annotate(args):
    tasks_path = Path(args.out_dir) / 'annotation_tasks.json'
    ann_path = Path(args.out_dir) / 'annotations.json'

    if not tasks_path.exists():
        print(f"[ERROR] Run --prepare first")
        return

    with open(tasks_path, 'r', encoding='utf-8') as f:
        tasks_data = json.load(f)
    tasks = tasks_data['tasks']
    total = len(tasks)

    with open(ann_path, 'r', encoding='utf-8') as f:
        ann_data = json.load(f)
    annotations = ann_data.get('annotations', [])
    done_task_ids = {a['task_id'] for a in annotations}

    print(f"[Resume] {len(annotations)}/{total} already annotated")

    remaining = [t for t in tasks if t['task_id'] not in done_task_ids]
    if not remaining:
        print("✓ All tasks completed! Run --analyze to see results.")
        return

    print(f"▶ {len(remaining)} remaining. Press q any time to save+quit.")
    input("Press Enter to begin...")

    start_time = datetime.now()
    session_count = 0

    try:
        for task in remaining:
            done = len(annotations)
            progress = f"[{done+1}/{total}] ({(done+1)/total*100:.0f}%) - session: {session_count}"
            display_task(task, progress)
            status, score = get_score_input()

            if status == 'quit':
                print("\n[Saving progress...]")
                break
            if status == 'skip':
                continue

            # Preserve system identity in JSON (for analysis)
            # but annotator never saw it during annotation
            annotations.append({
                'task_id': task['task_id'],
                'seq': task['seq'],
                'system': task['system'],
                'query_id': task['query_id'],
                'condition': task['condition'],
                'rank': task['rank'],
                'doc_id': task['doc_id'],
                'is_duplicate': task['is_duplicate'],
                'score': score,
                'timestamp': datetime.now().isoformat(),
            })
            session_count += 1

            if session_count % 5 == 0:
                ann_data['annotations'] = annotations
                ann_data['meta']['last_save'] = datetime.now().isoformat()
                with open(ann_path, 'w', encoding='utf-8') as f:
                    json.dump(ann_data, f, ensure_ascii=False, indent=2)
    except KeyboardInterrupt:
        print("\n\n[Interrupted] Saving...")

    ann_data['annotations'] = annotations
    ann_data['meta']['last_save'] = datetime.now().isoformat()
    ann_data['meta']['total_annotations'] = len(annotations)
    with open(ann_path, 'w', encoding='utf-8') as f:
        json.dump(ann_data, f, ensure_ascii=False, indent=2)

    elapsed = (datetime.now() - start_time).total_seconds() / 60
    print(f"\n[Session done]")
    print(f"  Annotated: {session_count}, Total: {len(annotations)}/{total}")
    print(f"  Time: {elapsed:.1f} min, avg: {elapsed/max(session_count,1)*60:.0f}s/item")


# ============================================================
# Analysis (per-system + overall)
# ============================================================

def analyze(args):
    from scipy import stats
    import re

    ann_path = Path(args.out_dir) / 'annotations.json'
    with open(ann_path, 'r', encoding='utf-8') as f:
        ann_data = json.load(f)
    annotations = ann_data['annotations']

    print(f"{'='*70}")
    print(f"Human Annotation Analysis — 3 Systems Blind")
    print('='*70)
    print(f"Total: {len(annotations)}")

    # Per-system breakdown
    by_system = defaultdict(list)
    for a in annotations:
        by_system[a['system']].append(a)

    print(f"\n[Per-system counts]")
    for sys_name, anns in by_system.items():
        uniq = sum(1 for a in anns if not a['is_duplicate'])
        dup = sum(1 for a in anns if a['is_duplicate'])
        print(f"  {sys_name}: {uniq} unique + {dup} duplicates = {len(anns)}")

    # Overall intra-annotator consistency (all 3 systems combined)
    print(f"\n[Intra-annotator consistency — OVERALL (all 3 systems)]")
    all_pairs = []
    for sys_name in by_system:
        anns = by_system[sys_name]
        originals = {a['task_id']: a['score'] for a in anns if not a['is_duplicate']}
        duplicates = [a for a in anns if a['is_duplicate']]
        for d in duplicates:
            # Strip the DUP_<system>_<idx>_ prefix to recover the original task_id.
            orig_task_id = re.sub(r'^DUP_[a-z0-9]+_\d+_', '', d['task_id'])
            # Task id prefixed with system name
            if orig_task_id in originals:
                all_pairs.append((originals[orig_task_id], d['score']))

    if len(all_pairs) >= 3:
        xs, ys = zip(*all_pairs)
        r, p = stats.pearsonr(xs, ys)
        print(f"  Pearson r = {r:.3f} (p={p:.4e}, n={len(all_pairs)})")
        print(f"  Spearman ρ = {stats.spearmanr(xs, ys).correlation:.3f}")

    # Per-system intra-annotator
    print(f"\n[Intra-annotator consistency — PER SYSTEM]")
    for sys_name in by_system:
        anns = by_system[sys_name]
        originals = {a['task_id']: a['score'] for a in anns if not a['is_duplicate']}
        duplicates = [a for a in anns if a['is_duplicate']]
        pairs = []
        for d in duplicates:
            orig_task_id = re.sub(r'^DUP_[a-z0-9]+_\d+_', '', d['task_id'])
            if orig_task_id in originals:
                pairs.append((originals[orig_task_id], d['score']))
        if len(pairs) >= 3:
            xs, ys = zip(*pairs)
            r, p = stats.pearsonr(xs, ys)
            print(f"  {sys_name}: r = {r:.3f} (n={len(pairs)})")

    # Judge-human agreement per system
    print(f"\n[Judge–Human Agreement — PER SYSTEM]")
    for sys_name, judge_path in JUDGE_FILES.items():
        if sys_name not in by_system:
            continue
        anns = by_system[sys_name]
        uniq_anns = [a for a in anns if not a['is_duplicate']]

        # Human scores by (query, condition, rank)
        human_by_key = {
            (a['query_id'], a['condition'], a['rank']): a['score']
            for a in uniq_anns
        }

        if not Path(judge_path).exists():
            print(f"  {sys_name}: judge file not found ({judge_path})")
            continue

        with open(judge_path) as f:
            jdata = json.load(f)
        judge_by_key = {}
        for j in jdata['judgments']:
            if j.get('ok') and j.get('score') is not None:
                judge_by_key[(j['query_id'], j['condition'], j['rank'])] = j['score']

        pairs = []
        for key, hscore in human_by_key.items():
            if key in judge_by_key:
                pairs.append((hscore, judge_by_key[key]))

        if len(pairs) >= 10:
            hs, js = zip(*pairs)
            r, p = stats.pearsonr(hs, js)
            rho = stats.spearmanr(hs, js).correlation
            mad = np.mean([abs(h-j) for h, j in pairs])
            print(f"  {sys_name}: Pearson r = {r:.3f}, Spearman ρ = {rho:.3f}, "
                  f"MAD = {mad:.2f}, n={len(pairs)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--annotate', action='store_true')
    parser.add_argument('--analyze', action='store_true')
    parser.add_argument('--benchmark', default='benchmark/benchmark_main_final.json')
    parser.add_argument('--data_csv', default='data/processed/data_giseungjeongyeol_tagged.csv')
    parser.add_argument('--out_dir', default='human_annotation_3sys/')
    parser.add_argument('--n_queries', type=int, default=DEFAULT_N_QUERIES)
    parser.add_argument('--top_k', type=int, default=TOP_K)
    args = parser.parse_args()

    if args.prepare:
        prepare(args)
    elif args.annotate:
        annotate(args)
    elif args.analyze:
        analyze(args)
    else:
        parser.print_help()
        print("\nQuick start:")
        print("  python src/12_human_annotation_3sys.py --prepare")
        print("  python src/12_human_annotation_3sys.py --annotate")
        print("  python src/12_human_annotation_3sys.py --analyze")


if __name__ == "__main__":
    main()

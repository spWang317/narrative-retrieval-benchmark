"""
14_reranker.py — Cross-encoder reranker for the reranking robustness check.

For each (system, condition, query) tuple, take the top-10 retrieved documents
from the first-stage retriever and rerank them with dragonkue/bge-reranker-v2-m3-ko,
a 278M-parameter Korean-optimized cross-encoder. Output top-3 reranked.

Each condition uses the same document representation as was used for the first-stage
retrieval (A: full text, B: 한줄요약, C: B + flat_summary, D: B + Freytag stages,
E: B + giseungjeongyeol stages), matching 05_build_db_solar.py.

Usage:
  python src/14_reranker.py
  python src/14_reranker.py --system solar  # only one system
  python src/14_reranker.py --batch_size 64
"""

import os
import json
import argparse
import glob
from pathlib import Path
from datetime import datetime

import pandas as pd
import torch
from sentence_transformers import CrossEncoder
import numpy as np


# ============================================================
# Constants
# ============================================================

CONDITIONS = ['A', 'B', 'C', 'D', 'E']
TOP_N_INPUT = 10  # rerank top-10 from first stage
TOP_N_OUTPUT = 3  # output top-3 after rerank
MAX_TEXT_LEN = 7500  # match first-stage Solar truncation

FREYTAG_STAGES = ['발단', '상승', '절정', '하강', '결말']
GISEUNG_STAGES = ['기', '승', '전', '결']

RERANKER_MODEL = 'dragonkue/bge-reranker-v2-m3-ko'

# Retrieval file patterns per system
RETRIEVAL_PATTERNS = {
    'solar': 'results/retrieval_full_n91_pure_*.json',
    'e5':    'results/retrieval_e5_n91_*.json',
    'bm25':  'results/retrieval_bm25_n91_*.json',
}


# ============================================================
# Document text construction (matches 05_build_db_solar.py)
# ============================================================

def build_doc_text(row, condition, max_text_len=MAX_TEXT_LEN):
    """Condition-specific document text for reranker input."""
    한줄요약 = str(row.get('한줄요약', '')).strip()

    if condition == 'A':
        text = str(row.get('text', ''))[:max_text_len]
        return text if text.strip() else 한줄요약

    elif condition == 'B':
        return 한줄요약

    elif condition == 'C':
        flat = str(row.get('flat_summary', '')).strip()
        if not flat or flat == 'nan':
            return 한줄요약
        return f"{한줄요약}\n{flat}"

    elif condition == 'D':
        parts = [한줄요약]
        for stage in FREYTAG_STAGES:
            val = str(row.get(stage, '')).strip()
            if val and val != 'nan':
                parts.append(f"{stage}: {val}")
        return '\n'.join(parts)

    elif condition == 'E':
        parts = [한줄요약]
        for stage in GISEUNG_STAGES:
            val = str(row.get(stage, '')).strip()
            if val and val != 'nan':
                parts.append(f"{stage}: {val}")
        return '\n'.join(parts)

    raise ValueError(f"Unknown condition: {condition}")


# ============================================================
# Doc metadata loader (merged across all CSVs)
# ============================================================

def load_merged_doc_df():
    """Merge all tagged CSVs into a single DataFrame indexed by doc_id (isbn_order)."""
    print("[Load] Merging tagged CSVs...")

    # Start with giseungjeongyeol (has base + giseung stages)
    base = pd.read_csv('data/processed/data_giseungjeongyeol_tagged.csv')
    base['doc_id'] = base.apply(lambda r: f"{r['isbn']}_{r['order']}", axis=1)

    # Merge Freytag stages
    freytag = pd.read_csv('data/processed/data_freytag_tagged.csv')
    freytag['doc_id'] = freytag.apply(lambda r: f"{r['isbn']}_{r['order']}", axis=1)
    freytag_cols = ['doc_id'] + FREYTAG_STAGES
    base = base.merge(freytag[freytag_cols], on='doc_id', how='left')

    # Merge flat_summary
    flat = pd.read_csv('data/processed/data_flat_tagged.csv')
    flat['doc_id'] = flat.apply(lambda r: f"{r['isbn']}_{r['order']}", axis=1)
    flat_cols = ['doc_id', 'flat_summary']
    base = base.merge(flat[flat_cols], on='doc_id', how='left')

    # Indexable by doc_id
    base = base.set_index('doc_id')
    print(f"[Load] {len(base)} docs merged")
    return base


# ============================================================
# Reranking per system
# ============================================================

def rerank_one_system(reranker, retrieval_path, doc_df, output_path, batch_size=64):
    print(f"\n{'='*70}")
    print(f"[Rerank] {retrieval_path}")
    print('='*70)

    with open(retrieval_path, 'r', encoding='utf-8') as f:
        retrieval = json.load(f)

    results = retrieval['results']
    total_reranks = len(results) * len(CONDITIONS)
    done = 0
    skipped_docs = 0

    new_results = []
    for q in results:
        qid = q['query_id']
        query_text = q['query']
        new_q = {
            'query_id': qid,
            'query': query_text,
            'specificity': q.get('specificity'),
            'category': q.get('category'),
            'expected': q.get('expected'),
            'structured': q.get('structured'),
            'condition_results': {},
        }

        for cond in CONDITIONS:
            if cond not in q['condition_results']:
                continue
            cond_result = q['condition_results'][cond]
            top10_ids = cond_result['top10_ids']

            # Build (query, doc_text) pairs for this condition
            pairs = []
            valid_ids = []
            for doc_id in top10_ids[:TOP_N_INPUT]:
                if doc_id not in doc_df.index:
                    skipped_docs += 1
                    continue
                row = doc_df.loc[doc_id]
                # Handle duplicate doc_id (shouldn't happen but safety)
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                doc_text = build_doc_text(row, cond)
                if not doc_text.strip():
                    skipped_docs += 1
                    continue
                pairs.append([query_text, doc_text])
                valid_ids.append(doc_id)

            if not pairs:
                new_q['condition_results'][cond] = {
                    'top10_ids': top10_ids,
                    'reranked_top3_ids': [],
                    'reranker_scores': [],
                    'original_first_stage_top3': top10_ids[:3],
                    'note': 'no valid docs for reranking',
                }
                done += 1
                continue

            # Rerank (batched internally by CrossEncoder)
            scores = reranker.predict(pairs, batch_size=batch_size, show_progress_bar=False)
            scores = np.asarray(scores).tolist()
            if not isinstance(scores, list):
                scores = [scores]

            # Sort by score desc
            scored = sorted(zip(valid_ids, scores), key=lambda x: -x[1])
            reranked_top3_ids = [s[0] for s in scored[:TOP_N_OUTPUT]]
            reranked_top3_scores = [float(s[1]) for s in scored[:TOP_N_OUTPUT]]
            reranked_all = [{'doc_id': s[0], 'score': float(s[1])} for s in scored]

            new_q['condition_results'][cond] = {
                'top10_ids': top10_ids,                       # original first-stage top-10
                'reranked_top3_ids': reranked_top3_ids,       # after reranker
                'reranked_top3_scores': reranked_top3_scores,
                'reranked_all': reranked_all,                 # full top-10 reranker order
                'original_first_stage_top3': top10_ids[:3],   # for comparison
            }
            done += 1

            if done % 50 == 0:
                print(f"  [{done}/{total_reranks}] {qid}/{cond}")

        new_results.append(new_q)

    output_data = {
        'tag': retrieval.get('tag', '') + '_reranked',
        'source_retrieval': retrieval_path,
        'reranker_model': RERANKER_MODEL,
        'top_n_input': TOP_N_INPUT,
        'top_n_output': TOP_N_OUTPUT,
        'timestamp': datetime.now().isoformat(),
        'n_queries': len(new_results),
        'skipped_docs': skipped_docs,
        'results': new_results,
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    print(f"\n[Save] {output_path}")
    print(f"  {done} (query, condition) reranked")
    if skipped_docs:
        print(f"  skipped: {skipped_docs} docs not in merged CSV")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--system', default='all', choices=['all', 'listed', 'solar', 'e5', 'bm25'])
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--out_dir', default='results/')
    parser.add_argument('--inputs', default=None, help='explicit top-10 list files: solar=...,e5=...,bm25=...')
    args = parser.parse_args()
    inputs = dict(kv.split('=', 1) for kv in args.inputs.split(',')) if args.inputs else {}
    if inputs and args.system == 'all':
        args.system = 'listed'

    # Select systems
    if args.system == 'listed':
        systems_to_run = [s for s in RETRIEVAL_PATTERNS if s in inputs]
    elif args.system == 'all':
        systems_to_run = list(RETRIEVAL_PATTERNS.keys())
    else:
        systems_to_run = [args.system]

    # Load merged doc df
    doc_df = load_merged_doc_df()

    # Load reranker (sentence-transformers CrossEncoder avoids FlagEmbedding tokenizer issue)
    print(f"\n[Load] Reranker: {RERANKER_MODEL}")
    print(f"  batch_size={args.batch_size}")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if torch.cuda.is_available():
        print(f"  CUDA: {torch.cuda.get_device_name(0)}")
    else:
        print("  CUDA: not available — running on CPU (slow)")
    reranker = CrossEncoder(
        RERANKER_MODEL,
        default_activation_function=torch.nn.Sigmoid(),
        max_length=512,
        device=device,
    )

    # Run per system
    for system in systems_to_run:
        if system in inputs:
            retrieval_path = inputs[system]
        else:
            pattern = RETRIEVAL_PATTERNS[system]
            matches = sorted(glob.glob(pattern))
            if not matches:
                print(f"\n[Warn] No retrieval file found for '{system}' (pattern: {pattern})")
                continue
            retrieval_path = matches[-1]  # most recent

        # Output path
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_path = f"{args.out_dir}/retrieval_{system}_reranked_{ts}.json"

        rerank_one_system(reranker, retrieval_path, doc_df, output_path, batch_size=args.batch_size)

    print("\n[Done]")


if __name__ == '__main__':
    main()

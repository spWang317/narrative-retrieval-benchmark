"""
BM25 sparse retrieval baseline.

Classic baseline alongside the dense Solar / E5 retrievers, using the same
five conditions (A through E). Tokenization is simple whitespace-based
after stripping non-Korean / non-alphanumeric punctuation.
"""
import os
import json
import argparse
import pickle
import time
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import pandas as pd
import numpy as np
from rank_bm25 import BM25Okapi
from tqdm import tqdm

BM25_PATH = "./bm25_index"
MAX_TEXT_LEN = 7500
CONDITIONS = ['A', 'B', 'C', 'D', 'E']


def build_text(row, condition):
    """Build the BM25 input text per condition (mirrors Solar / E5 builders)."""
    한줄요약 = str(row.get('한줄요약', '')).strip()
    
    if condition == 'A':
        text = str(row.get('text', ''))[:MAX_TEXT_LEN]
        return text if text.strip() else 한줄요약
    elif condition == 'B':
        return 한줄요약
    elif condition == 'C':
        flat = str(row.get('flat_summary', '')).strip()
        return f"{한줄요약}\n{flat}" if flat else 한줄요약
    elif condition == 'D':
        parts = [한줄요약]
        for stage in ['발단', '상승', '절정', '하강', '결말']:
            val = str(row.get(stage, '')).strip()
            if val:
                parts.append(f"{stage}: {val}")
        return "\n".join(parts) if len(parts) > 1 else 한줄요약
    elif condition == 'E':
        parts = [한줄요약]
        for stage in ['기', '승', '전', '결']:
            val = str(row.get(stage, '')).strip()
            if val:
                parts.append(f"{stage}: {val}")
        return "\n".join(parts) if len(parts) > 1 else 한줄요약


def simple_tokenize(text):
    """Whitespace tokenizer after stripping non-Korean / non-alphanumeric punctuation."""
    import re
    text = re.sub(r'[^\w\s가-힣]', ' ', text)
    tokens = text.split()
    return [t for t in tokens if len(t) > 0]


def build_metadata(row):
    return {
        "id": f"{row['isbn']}_{row['order']}",
        "제목": str(row.get('title', '')),
        "작가": str(row.get('작가', '')),
        "세계관": str(row.get('세계관', '')),
        "서사형": str(row.get('서사형', '')) if pd.notna(row.get('서사형')) else "",
        "정서": str(row.get('정서', '')) if pd.notna(row.get('정서')) else "",
        "한줄요약": str(row.get('한줄요약', '')),
    }


def merge_condition_dfs(args):
    print(f"[Load] {args.giseungjeongyeol_tagged}")
    df = pd.read_csv(args.giseungjeongyeol_tagged)
    print(f"  {len(df)} rows")
    
    if args.sample:
        df = df.head(args.sample).reset_index(drop=True)
    
    df['_id'] = df.apply(lambda r: f"{r['isbn']}_{r['order']}", axis=1)
    
    if os.path.exists(args.flat_tagged):
        flat_df = pd.read_csv(args.flat_tagged)
        flat_df['_id'] = flat_df.apply(lambda r: f"{r['isbn']}_{r['order']}", axis=1)
        flat_map = dict(zip(flat_df['_id'], flat_df['flat_summary']))
        df['flat_summary'] = df['_id'].map(flat_map).fillna('')
    else:
        df['flat_summary'] = ''
    
    if os.path.exists(args.freytag_tagged):
        frey_df = pd.read_csv(args.freytag_tagged)
        frey_df['_id'] = frey_df.apply(lambda r: f"{r['isbn']}_{r['order']}", axis=1)
        for stage in ['발단', '상승', '절정', '하강', '결말']:
            frey_map = dict(zip(frey_df['_id'], frey_df[stage]))
            df[stage] = df['_id'].map(frey_map).fillna('')
    else:
        for stage in ['발단', '상승', '절정', '하강', '결말']:
            df[stage] = ''
    
    return df


def build_bm25_index(df, condition, index_dir):
    """Build the BM25 index for one condition."""
    corpus = []
    metadatas = []
    skipped = 0

    for _, row in df.iterrows():
        text = build_text(row, condition)
        if not text or not text.strip():
            skipped += 1
            continue
        tokens = simple_tokenize(text)
        if len(tokens) < 2:
            skipped += 1
            continue
        corpus.append(tokens)
        metadatas.append(build_metadata(row))

    if skipped:
        print(f"  [{condition}] skipped: {skipped}")

    print(f"  [{condition}] building index on {len(corpus)} docs...")
    bm25 = BM25Okapi(corpus)

    # Persist to disk
    index_path = os.path.join(index_dir, f"bm25_{condition}.pkl")
    with open(index_path, 'wb') as f:
        pickle.dump({
            'bm25': bm25,
            'metadatas': metadatas,
            'condition': condition,
        }, f)
    print(f"  [{condition}] saved: {index_path}")
    
    return bm25, metadatas


def search_bm25(bm25, metadatas, query_tokens, k=10):
    """BM25 search, top-k."""
    scores = bm25.get_scores(query_tokens)
    top_k_idx = np.argsort(scores)[::-1][:k]

    candidates = []
    for idx in top_k_idx:
        meta = metadatas[idx]
        candidates.append({
            "id": meta['id'],
            "제목": meta['제목'],
            "세계관": meta['세계관'],
            "서사형": meta['서사형'],
            "정서": meta['정서'],
            "한줄요약": meta['한줄요약'],
            "bm25_score": float(scores[idx]),
            "vector_distance": float(1.0 / (1.0 + scores[idx])),  # Heuristic normalize for dense-style display.
        })

    return candidates


# ============================================================
# Evaluation (same metrics as the Solar / E5 retrievers)
# ============================================================

def parse_doc_tags(cand):
    return {
        "세계관": cand.get("세계관", ""),
        "정서": [t.strip() for t in str(cand.get("정서", "")).split(",") if t.strip()],
        "서사형": [t.strip() for t in str(cand.get("서사형", "")).split(",") if t.strip()],
    }


def check_match(expected, doc_tags):
    result = {}
    if expected.get("정서"):
        wanted = set(expected["정서"].get("include_any", []))
        got = set(doc_tags["정서"])
        result["정서_match"] = len(wanted & got) > 0 if wanted else True
    else:
        result["정서_match"] = True
    
    if expected.get("세계관"):
        result["세계관_match"] = doc_tags["세계관"] == expected["세계관"]
    else:
        result["세계관_match"] = True
    
    if expected.get("서사형"):
        wanted = set(expected["서사형"].get("include_any", []))
        got = set(doc_tags["서사형"])
        result["서사형_match"] = len(wanted & got) > 0 if wanted else True
    else:
        result["서사형_match"] = True
    
    result["전체_match"] = all([
        result["정서_match"], result["세계관_match"], result["서사형_match"]
    ])
    return result


def eval_p_at_k(expected, candidates, k_values=(3, 5, 10)):
    results = {}
    for k in k_values:
        top_k = candidates[:k]
        matches = 0
        for c in top_k:
            doc_tags = parse_doc_tags(c)
            match = check_match(expected, doc_tags)
            if match["전체_match"]:
                matches += 1
        results[f"P@{k}"] = matches / k if k > 0 else 0.0
    
    results["avg_emotion_match"] = 0
    results["avg_worldview_match"] = 0
    results["avg_narrative_match"] = 0
    k = min(10, len(candidates))
    if k > 0:
        e_sum = w_sum = n_sum = 0
        for c in candidates[:k]:
            doc_tags = parse_doc_tags(c)
            m = check_match(expected, doc_tags)
            e_sum += int(m["정서_match"])
            w_sum += int(m["세계관_match"])
            n_sum += int(m["서사형_match"])
        results["avg_emotion_match"] = round(e_sum / k, 3)
        results["avg_worldview_match"] = round(w_sum / k, 3)
        results["avg_narrative_match"] = round(n_sum / k, 3)
    
    return results


def summarize_by_condition(all_results):
    summary = {}
    for cond in CONDITIONS:
        p3 = p5 = p10 = 0
        e_match = w_match = n_match = 0
        n = 0
        for r in all_results:
            if cond not in r["condition_results"]:
                continue
            ev = r["condition_results"][cond]["eval"]
            p3 += ev["P@3"]
            p5 += ev["P@5"]
            p10 += ev["P@10"]
            e_match += ev.get("avg_emotion_match", 0)
            w_match += ev.get("avg_worldview_match", 0)
            n_match += ev.get("avg_narrative_match", 0)
            n += 1
        if n > 0:
            summary[cond] = {
                "P@3": round(p3/n, 3),
                "P@5": round(p5/n, 3),
                "P@10": round(p10/n, 3),
                "avg_emotion_match": round(e_match/n, 3),
                "avg_worldview_match": round(w_match/n, 3),
                "avg_narrative_match": round(n_match/n, 3),
                "n_queries": n,
            }
    return summary


def summarize_by_specificity(all_results):
    by_spec = defaultdict(lambda: defaultdict(list))
    for r in all_results:
        spec = r.get("specificity", "unknown")
        for cond in CONDITIONS:
            if cond not in r["condition_results"]:
                continue
            ev = r["condition_results"][cond]["eval"]
            by_spec[spec][cond].append(ev["P@3"])
    
    result = {}
    for spec, cond_scores in by_spec.items():
        result[spec] = {}
        for cond, scores in cond_scores.items():
            result[spec][cond] = {
                "P@3": round(sum(scores)/len(scores), 3),
                "n": len(scores),
            }
    return result


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', default='full',
                        choices=['build', 'eval', 'full'],
                        help='build: index only, eval: evaluation only, full: both')
    parser.add_argument('--sample', type=int, default=None)
    parser.add_argument('--giseungjeongyeol_tagged',
                        default='data/processed/data_giseungjeongyeol_tagged.csv')
    parser.add_argument('--flat_tagged',
                        default='data/processed/data_flat_tagged.csv')
    parser.add_argument('--freytag_tagged',
                        default='data/processed/data_freytag_tagged.csv')
    parser.add_argument('--index_dir', default=BM25_PATH)
    parser.add_argument('--bench',
                        default='benchmark/benchmark_main_final.json')
    parser.add_argument('--out_dir', default='results/')
    parser.add_argument('--tag', default='bm25_n91')
    parser.add_argument('--conditions', default='A,B,C,D,E')
    args = parser.parse_args()
    
    Path(args.index_dir).mkdir(parents=True, exist_ok=True)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    
    conditions = [c.strip() for c in args.conditions.split(',')]
    
    # === Step 1: Build BM25 indices ===
    if args.mode in ['build', 'full']:
        print("\n[Prepare data]")
        df = merge_condition_dfs(args)

        print(f"\n[Build BM25] conditions: {conditions}")
        for cond in conditions:
            print(f"\n=== Condition {cond} ===")
            try:
                build_bm25_index(df, cond, args.index_dir)
            except Exception as e:
                print(f"  [ERROR] {cond}: {e}")
    
    # === Step 2: Evaluate ===
    if args.mode in ['eval', 'full']:
        print(f"\n[Eval] loading benchmark...")
        with open(args.bench, 'r', encoding='utf-8') as f:
            benchmark = json.load(f)
        print(f"  {len(benchmark)} queries")
        
        # Load all indices
        print("[Eval] loading BM25 indices...")
        indices = {}
        for cond in conditions:
            index_path = os.path.join(args.index_dir, f"bm25_{cond}.pkl")
            with open(index_path, 'rb') as f:
                indices[cond] = pickle.load(f)
            print(f"  novels_{cond}: {len(indices[cond]['metadatas'])} documents")

        # Evaluate
        print(f"\n[Evaluate] {len(benchmark)} queries x {len(conditions)} conditions")
        all_results = []
        t_start = time.time()
        
        for q in tqdm(benchmark, desc="Queries"):
            query_text = q["query"]
            expected = q["expected"]
            query_tokens = simple_tokenize(query_text)
            
            cond_results = {}
            for cond in conditions:
                bm25 = indices[cond]['bm25']
                metadatas = indices[cond]['metadatas']
                candidates = search_bm25(bm25, metadatas, query_tokens, k=10)
                eval_result = eval_p_at_k(expected, candidates)
                
                cond_results[cond] = {
                    "top10_ids": [c["id"] for c in candidates],
                    "top10_titles": [c["제목"] for c in candidates],
                    "top10_scores": [c["bm25_score"] for c in candidates],
                    "eval": eval_result,
                }
            
            all_results.append({
                "query_id": q["id"],
                "query": query_text,
                "specificity": q.get("specificity"),
                "category": q.get("category"),
                "expected": expected,
                "condition_results": cond_results,
            })
        
        t_elapsed = time.time() - t_start
        print(f"\n[Done] {len(all_results)} queries in {t_elapsed:.1f}s")
        
        # Summary
        summary = summarize_by_condition(all_results)
        spec_summary = summarize_by_specificity(all_results)
        
        print(f"\n{'='*75}")
        print(f"BM25 Retrieval Results")
        print('='*75)
        print(f"{'Cond':<12} {'P@3':<8} {'P@5':<8} {'P@10':<8} {'emotion':<8} {'world':<8} {'narr':<8}")
        print('-'*75)
        cond_names = {'A': 'A (full)', 'B': 'B (terse)', 'C': 'C (flat)',
                      'D': 'D (Freytag)', 'E': 'E (giseung)'}
        for cond in conditions:
            if cond not in summary:
                continue
            s = summary[cond]
            print(f"{cond_names[cond]:<12} {s['P@3']:<8} {s['P@5']:<8} {s['P@10']:<8} "
                  f"{s['avg_emotion_match']:<8} {s['avg_worldview_match']:<8} "
                  f"{s['avg_narrative_match']:<8}")
        
        # Head-to-head
        print(f"\n[Head-to-head (P@3)]")
        for c1, c2, desc in [
            ('B', 'A', 'Terse vs Full'),
            ('C', 'B', 'Flat vs Terse'),
            ('D', 'C', 'Freytag vs Flat'),
            ('E', 'C', 'Giseung vs Flat'),
            ('E', 'D', 'East Asian vs Western'),
        ]:
            if c1 in summary and c2 in summary:
                diff = summary[c1]['P@3'] - summary[c2]['P@3']
                print(f"  {c1}-{c2} ({desc}): {diff:+.3f}")
        
        # Specificity
        if spec_summary:
            print(f"\n[Specificity] P@3:")
            print(f"{'spec':<10} " + " ".join(f"{c:<10}" for c in conditions))
            for spec in ['high', 'medium', 'low']:
                if spec not in spec_summary:
                    continue
                row = f"{spec:<10} "
                for cond in conditions:
                    if cond in spec_summary[spec]:
                        row += f"{spec_summary[spec][cond]['P@3']:<10} "
                    else:
                        row += f"{'--':<10} "
                print(row)
        
        # Save
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(args.out_dir, f"retrieval_{args.tag}_{timestamp}.json")
        output = {
            "tag": args.tag,
            "mode": "bm25",
            "method": "BM25Okapi (simple whitespace tokenization)",
            "timestamp": timestamp,
            "benchmark": args.bench,
            "n_queries": len(all_results),
            "summary": summary,
            "specificity_summary": spec_summary,
            "results": all_results,
        }
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        print(f"\n[Save] {out_path}")


if __name__ == "__main__":
    main()

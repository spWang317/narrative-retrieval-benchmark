"""
Solar dense retrieval over five condition databases.

Computes top-10 cosine similarity matches for each (query, condition) pair
across all five document representations (A: full text, B: one-line summary,
C: flat summary, D: Freytag stages, E: giseungjeongyeol stages).

Usage:
  python src/08_retrieval_solar.py --bench benchmark/benchmark_main_final.json
"""

import os
import json
import argparse
import time
from datetime import datetime
from pathlib import Path
from collections import defaultdict

import chromadb
from openai import OpenAI
from tqdm import tqdm
from dotenv import load_dotenv
load_dotenv('.env', override=True)

CHROMA_PATH = "./chroma_db_solar"
EMBED_MODEL_QUERY = "solar-embedding-1-large-query"
CONDITIONS = ['A', 'B', 'C', 'D', 'E']


def get_solar_client():
    return OpenAI(
        api_key=os.environ["UPSTAGE_API_KEY"],
        base_url="https://api.upstage.ai/v1"
    )


def embed_query(client, text):
    time.sleep(0.3)  # Rate-limit guard.
    response = client.embeddings.create(
        model=EMBED_MODEL_QUERY,
        input=[text]
    )
    return response.data[0].embedding


def retrieve_pure(collection, q_embed, k=10):
    """Pure cosine similarity, top-k."""
    results = collection.query(query_embeddings=[q_embed], n_results=k)

    candidates = []
    for i in range(len(results['ids'][0])):
        meta = results['metadatas'][0][i]
        dist = results['distances'][0][i]
        candidates.append({
            "id": results['ids'][0][i],
            "제목": meta.get('제목'),
            "작가": meta.get('작가'),
            "세계관": meta.get('세계관'),
            "서사형": meta.get('서사형'),
            "정서": meta.get('정서'),
            "한줄요약": meta.get('한줄요약'),
            "vector_distance": round(dist, 4),
            "final_score": round(max(0, 1 - dist / 2), 4),
        })
    return candidates


def parse_doc_tags(cand):
    """Extract worldview / emotion / narrative tags from candidate metadata."""
    return {
        "세계관": cand.get("세계관", ""),
        "정서": [t.strip() for t in str(cand.get("정서", "")).split(",") if t.strip()],
        "서사형": [t.strip() for t in str(cand.get("서사형", "")).split(",") if t.strip()],
    }


def check_match(expected, doc_tags):
    """Tag-match over the dimensions the query specifies (worldview exact; emotion / narrative >=1 overlap where specified; unspecified dimensions pass)."""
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
    """P@k plus per-axis tag-match averages over the top-k."""
    results = {}
    for k in k_values:
        top_k = candidates[:k]
        matches = sum(
            1 for c in top_k if check_match(expected, parse_doc_tags(c))["전체_match"]
        )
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

    if candidates[:k]:
        avg_dist = sum(c["vector_distance"] for c in candidates[:k]) / k
        results["avg_distance"] = round(avg_dist, 4)

    return results


def evaluate_query(client, chroma_client, query_spec):
    """Evaluate one query against all five conditions."""
    query_text = query_spec["query"]
    expected = query_spec["expected"]
    q_embed = embed_query(client, query_text)

    results = {}
    for cond in CONDITIONS:
        col = chroma_client.get_collection(f"novels_{cond}")
        candidates = retrieve_pure(col, q_embed, k=10)
        eval_result = eval_p_at_k(expected, candidates)
        results[cond] = {
            "top10_ids": [c["id"] for c in candidates],
            "top10_titles": [c["제목"] for c in candidates],
            "top10_scores": [c["final_score"] for c in candidates],
            "top10_distances": [c["vector_distance"] for c in candidates],
            "eval": eval_result,
        }
    return results


def summarize_by_condition(all_results):
    summary = {}
    for cond in CONDITIONS:
        p3 = p5 = p10 = 0
        e_match = w_match = n_match = 0
        avg_dist = 0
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
            avg_dist += ev.get("avg_distance", 0)
            n += 1
        if n > 0:
            summary[cond] = {
                "P@3": round(p3 / n, 3),
                "P@5": round(p5 / n, 3),
                "P@10": round(p10 / n, 3),
                "avg_emotion_match": round(e_match / n, 3),
                "avg_worldview_match": round(w_match / n, 3),
                "avg_narrative_match": round(n_match / n, 3),
                "avg_distance": round(avg_dist / n, 4),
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
                "P@3": round(sum(scores) / len(scores), 3),
                "n": len(scores),
            }
    return result


def print_summary_table(summary):
    print(f"\n{'='*75}")
    print(f"{'Condition':<12} {'P@3':<8} {'P@5':<8} {'P@10':<8} {'emotion':<8} {'world':<8} {'narr':<8} {'dist':<8}")
    print('='*75)
    cond_names = {
        'A': 'A (full)',
        'B': 'B (terse)',
        'C': 'C (flat)',
        'D': 'D (Freytag)',
        'E': 'E (giseung)',
    }
    for cond in CONDITIONS:
        if cond not in summary:
            continue
        s = summary[cond]
        print(f"{cond_names[cond]:<12} {s['P@3']:<8} {s['P@5']:<8} {s['P@10']:<8} "
              f"{s['avg_emotion_match']:<8} {s['avg_worldview_match']:<8} "
              f"{s['avg_narrative_match']:<8} {s['avg_distance']:<8}")
    print('='*75)


def print_head_to_head(summary):
    print(f"\n{'='*50}")
    print("Head-to-head comparisons (P@3)")
    print('='*50)
    comparisons = [
        ('B', 'A', 'Terse vs Full text'),
        ('C', 'B', 'Flat vs Terse (length effect)'),
        ('D', 'C', 'Freytag vs Flat (structure effect)'),
        ('E', 'C', 'Giseungjeongyeol vs Flat'),
        ('E', 'D', 'East Asian vs Western (CULTURAL)'),
    ]
    for c1, c2, desc in comparisons:
        if c1 in summary and c2 in summary:
            diff = summary[c1]['P@3'] - summary[c2]['P@3']
            print(f"  {c1} - {c2} ({desc}): {diff:+.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bench', default='benchmark/benchmark_main_final.json')
    parser.add_argument('--chroma_path', default=CHROMA_PATH)
    parser.add_argument('--out_dir', default='results/')
    parser.add_argument('--tag', default='full_n91_pure')
    args = parser.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    print(f"[Load] {args.bench}")
    with open(args.bench, 'r', encoding='utf-8') as f:
        benchmark = json.load(f)
    print(f"  {len(benchmark)} queries")

    print(f"[Init] Solar client + Chroma ({args.chroma_path})")
    client = get_solar_client()
    chroma_client = chromadb.PersistentClient(path=args.chroma_path)

    for cond in CONDITIONS:
        col = chroma_client.get_collection(f"novels_{cond}")
        print(f"  novels_{cond}: {col.count()} documents")

    print(f"\n[Evaluate] {len(benchmark)} queries x {len(CONDITIONS)} conditions = "
          f"{len(benchmark) * len(CONDITIONS)} retrievals")

    all_results = []
    t_start = time.time()

    for q in tqdm(benchmark, desc="Queries"):
        try:
            results = evaluate_query(client, chroma_client, q)
            all_results.append({
                "query_id": q["id"],
                "query": q["query"],
                "specificity": q.get("specificity"),
                "category": q.get("category"),
                "expected": q["expected"],
                "condition_results": results,
            })
        except Exception as e:
            print(f"\n[Error] {q['id']}: {e}")
            import traceback
            traceback.print_exc()

    t_elapsed = time.time() - t_start
    print(f"\n[Done] {len(all_results)}/{len(benchmark)} in {t_elapsed:.1f}s")

    summary = summarize_by_condition(all_results)
    spec_summary = summarize_by_specificity(all_results)

    print_summary_table(summary)
    print_head_to_head(summary)

    print(f"\n[Specificity breakdown] P@3 per condition:")
    print(f"{'spec':<10} " + " ".join(f"{c:<10}" for c in CONDITIONS))
    for spec in ['high', 'medium', 'low']:
        if spec not in spec_summary:
            continue
        row = f"{spec:<10} "
        for cond in CONDITIONS:
            if cond in spec_summary[spec]:
                row += f"{spec_summary[spec][cond]['P@3']:<10} "
            else:
                row += f"{'--':<10} "
        print(row)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(args.out_dir, f"retrieval_{args.tag}_{timestamp}.json")

    output = {
        "tag": args.tag,
        "mode": "pure",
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

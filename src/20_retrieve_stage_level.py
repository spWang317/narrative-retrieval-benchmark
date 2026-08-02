# -*- coding: utf-8 -*-
"""Stage-level retrieval: MaxP (primary) and MeanP (secondary) aggregation over
per-stage embeddings. Output follows the schema of the other retrieval results:
results[].condition_results["{cond}@{agg}"].top10_ids/titles/scores.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmark" / "benchmark_main_final.json"
TOP_K = 10
AGGS = ("max", "mean")


def main():
    docs = json.loads((ROOT / "data" / "processed" / "stage_segments.json").read_text())
    seg = np.load(ROOT / "me5_stage_embeddings.npz", allow_pickle=True)
    qnpz = np.load(ROOT / "me5_stage_queries.npz", allow_pickle=True)

    # group segment vectors: cond -> doc_id -> matrix
    by_cond = defaultdict(dict)
    idx = defaultdict(list)
    for i, k in enumerate(seg["keys"]):
        doc_id, cond, _ = str(k).rsplit("|", 2)
        idx[(cond, doc_id)].append(i)
    emb = seg["emb"]
    conds = sorted({str(k).rsplit("|", 2)[1] for k in seg["keys"]})
    for (cond, doc_id), rows in idx.items():
        by_cond[cond][doc_id] = emb[rows]

    titles = {doc_id: d["title"] for doc_id, d in docs.items()}
    queries = json.loads(BENCH.read_text())
    if isinstance(queries, dict):
        queries = queries.get("queries", queries.get("results", []))
    qemb = {str(k): v for k, v in zip(qnpz["keys"], qnpz["emb"])}

    results = []
    for q in queries:
        qid = q.get("id") or q.get("query_id")
        qv = qemb[str(qid)]
        entry = {"query_id": qid, "query": q["query"],
                 "specificity": q.get("specificity"), "category": q.get("category"),
                 "expected": q.get("expected"), "condition_results": {}}
        for cond in conds:
            doc_ids = list(by_cond[cond].keys())
            # score all docs under both aggregations
            sims = {agg: np.empty(len(doc_ids)) for agg in AGGS}
            for j, doc_id in enumerate(doc_ids):
                s = by_cond[cond][doc_id] @ qv
                sims["max"][j] = s.max()
                sims["mean"][j] = s.mean()
            for agg in AGGS:
                order = np.argsort(-sims[agg])[:TOP_K]
                entry["condition_results"][f"{cond}@{agg}"] = {
                    "top10_ids": [doc_ids[j] for j in order],
                    "top10_titles": [titles[doc_ids[j]] for j in order],
                    "top10_scores": [round(float(sims[agg][j]), 4) for j in order],
                }
        results.append(entry)
        print(f"done {qid}")

    out = {"tag": "stagewise_me5", "model": "multilingual-e5-large",
           
           "n_queries": len(results), "results": results}
    import datetime
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    (ROOT / "results" / f"retrieval_stagelevel_me5_{ts}.json").write_text(
        json.dumps(out, ensure_ascii=False))
    print(f"wrote results/retrieval_stagelevel_me5_{ts}.json")


if __name__ == "__main__":
    main()

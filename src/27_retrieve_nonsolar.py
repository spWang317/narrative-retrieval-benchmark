# -*- coding: utf-8 -*-
"""Embed the four summarizer-replication conditions with mE5 and retrieve top-10.

Field construction mirrors src/06_build_db_e5.py exactly:
  passage: {한줄요약}\n{stage}: {val}...   (one-line prefix fixed to Solar output)
Conditions: D_solar / E_solar / D_qwen / E_qwen over the same stage-complete
corpus (works with complete Solar stage fields that also have a validated Qwen summary; the count is printed at run time); queries embedded with the "query: " prefix; cosine similarity.

Output: retrieval_nonsolar.json (same schema family as results retrieval files)
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
BENCH = ROOT / "benchmark" / "benchmark_main_final.json"
STAGES_D = ["발단", "상승", "절정", "하강", "결말"]
STAGES_E = ["기", "승", "전", "결"]


def build_field(one_line, stages):
    parts = [one_line]
    for name, val in stages:
        v = str(val).strip()
        if v:
            parts.append(f"{name}: {v}")
    return "\n".join(parts) if len(parts) > 1 else one_line


def main():
    from sentence_transformers import SentenceTransformer
    meta = json.loads((PROC / "nonsolar_meta.json").read_text(encoding="utf-8"))
    qwen_data = {}
    for line in (PROC / "qwen_summaries.jsonl").read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        if o.get("ok"):
            qwen_data[(o["doc_id"], o["cond"])] = o["data"]

    docs, fields = [], {"D_solar": [], "E_solar": [], "D_qwen": [], "E_qwen": []}
    n_miss = 0
    for doc_id, m in sorted(meta.items()):
        dE, dD = qwen_data.get((doc_id, "E")), qwen_data.get((doc_id, "D"))
        if dE is None or dD is None:
            n_miss += 1
            continue
        docs.append(doc_id)
        ol = m["한줄요약"]
        fields["D_solar"].append(build_field(ol, [(s, m["solar_D"][s]) for s in STAGES_D]))
        fields["E_solar"].append(build_field(ol, [(s, m["solar_E"][s]) for s in STAGES_E]))
        fields["D_qwen"].append(build_field(ol, [(s, dD[s]) for s in STAGES_D]))
        fields["E_qwen"].append(build_field(ol, [(s, dE[s]) for s in STAGES_E]))
    print(f"subcorpus docs: {len(docs)} (excluded for missing Qwen output: {n_miss})")

    bench = json.loads(BENCH.read_text(encoding="utf-8"))
    queries = bench["queries"] if isinstance(bench, dict) else bench
    model = SentenceTransformer("intfloat/multilingual-e5-large")
    q_emb = model.encode([f'query: {q["query"]}' for q in queries],
                         normalize_embeddings=True, show_progress_bar=True)

    results = [{"query_id": q.get("query_id", q.get("id")), "query": q["query"],
                "expected": q.get("expected"), "condition_results": {}} for q in queries]
    for cond, texts in fields.items():
        emb = model.encode([f"passage: {t}" for t in texts],
                           normalize_embeddings=True, batch_size=32,
                           show_progress_bar=True)
        sims = q_emb @ np.asarray(emb).T
        for qi, row in enumerate(sims):
            top = np.argsort(-row)[:10]
            results[qi]["condition_results"][cond] = {
                "top10_ids": [docs[j] for j in top],
                "top10_titles": [meta[docs[j]]["title"] for j in top],
                "top10_scores": [float(row[j]) for j in top],
            }
    out = {"tag": "nonsolar_replication", "model": "multilingual-e5-large",
           "n_docs": len(docs), "n_queries": len(queries), "results": results}
    import datetime
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    (ROOT / "results" / f"retrieval_nonsolar_{ts}.json").write_text(
        json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"wrote results/retrieval_nonsolar_{ts}.json")


if __name__ == "__main__":
    main()

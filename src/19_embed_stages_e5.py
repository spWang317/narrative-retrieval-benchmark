# -*- coding: utf-8 -*-
"""Embed stage-level segments and benchmark queries with multilingual-e5-large.

GPU recommended (~30-60 min). Outputs are regenerable and not committed:
me5_stage_embeddings.npz (key "{doc_id}|{cond}|{i}") and me5_stage_queries.npz.
"""
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmark" / "benchmark_main_final.json"

MODEL = "intfloat/multilingual-e5-large"


def main():
    docs = json.loads((ROOT / "data" / "processed" / "stage_segments.json").read_text())
    model = SentenceTransformer(MODEL)

    # flatten segments
    keys, texts = [], []
    for doc_id, doc in docs.items():
        for cond, segs in doc["conditions"].items():
            for i, seg in enumerate(segs):
                keys.append(f"{doc_id}|{cond}|{i}")
                texts.append("passage: " + seg)
    print(f"embedding {len(texts)} segments ...")
    emb = model.encode(texts, batch_size=64, normalize_embeddings=True,
                       show_progress_bar=True)
    np.savez_compressed(ROOT / "me5_stage_embeddings.npz",
                        keys=np.array(keys), emb=emb.astype(np.float32))

    queries = json.loads(BENCH.read_text())
    if isinstance(queries, dict):
        queries = queries.get("queries", queries.get("results", []))
    qids = [q.get("id") or q.get("query_id") for q in queries]
    qtexts = ["query: " + q["query"] for q in queries]
    qemb = model.encode(qtexts, batch_size=64, normalize_embeddings=True)
    np.savez_compressed(ROOT / "me5_stage_queries.npz",
                        keys=np.array(qids), emb=qemb.astype(np.float32))
    print(f"embedded {len(qids)} queries. done.")


if __name__ == "__main__":
    main()

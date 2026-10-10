# -*- coding: utf-8 -*-
"""Deep (top-k, default k=50) first-stage lists over the existing indexes, used only to fill the reranker input
(top-10) after the excluded works are removed from the stored top-10 lists.

Systems
  e5    : query embeddings with 09_retrieval_e5.embed_query (GPU), queried against the mE5 Chroma index.
  solar : query embeddings with 08_retrieval_solar.embed_query (Upstage API), queried against the Solar Chroma index.
  bm25  : BM25 indexes of 10_retrieval_bm25 (existing pickles if present, otherwise built from the same CSVs);
          ranking uses a stable sort.

Checks against the stored first-stage lists (results/retrieval_*_n91_20260429_*.json, written by 08-10):
  dense : distances recomputed from the new query vector and the stored document vectors of the stored top-10
          (cosine space: 1 - cos) versus the recorded top10_distances (4 decimals), and whether the stored order
          is preserved by the recomputed distances.
          e5    PASS iff max |delta| <= 1e-4 and cos(new query, reference query) >= 0.9999; cells whose recomputed
                distances invert the stored order by more than 1e-4 are counted and logged only.
          solar tier 1 iff max |delta| <= 1e-3 and order preserved; tier 2 otherwise (fill proof in 47).
                Every query embedding is retried up to 5 times with exponential backoff. Tier 3 (no deep list)
                only when the API rejects the key (401/403) or the model is not found (404); the script then exits
                with code 4. A missing key or any other persisting error exits with code 1.
  bm25  : recomputed scores of the stored top-10 versus the recorded top10_scores, PASS iff max |delta| <= 1e-6.
Outputs: <out_dir>/deep50_<system>.json (ids and distances/scores only) and <out_dir>/deep50_<system>_check.json.
Exit codes: 0 pass, 1 failed check or error, 4 Solar tier 3 (stop and report).

Open the Chroma indexes only from a copy when running with a chromadb version newer than the one that wrote them.

Usage:
  python src/46_deep_lists.py --system e5 --chroma_path ./chroma_db_e5 --ref_qemb ref/q_emb.npy
  python src/46_deep_lists.py --system solar --chroma_path ./chroma_db_solar
  python src/46_deep_lists.py --system bm25 [--bm25_index_dir ./bm25_index]
"""
import argparse
import importlib.util
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ["A", "B", "C", "D", "E"]
STORED = {
    "solar": "results/retrieval_full_n91_pure_20260429_175845.json",
    "e5": "results/retrieval_e5_n91_20260429_175903.json",
    "bm25": "results/retrieval_bm25_n91_20260429_175910.json",
}
SCRIPT = {"solar": "08_retrieval_solar.py", "e5": "09_retrieval_e5.py", "bm25": "10_retrieval_bm25.py"}


def stored_path(rel):
    return ROOT / rel


def classify_api_error(ex):
    """'fatal' for a rejected key or an unknown model, 'transient' otherwise."""
    status = getattr(ex, "status_code", None) or getattr(getattr(ex, "response", None), "status_code", None)
    text = str(ex).lower()
    if status in (401, 403, 404) or "model_not_found" in text or "model not found" in text or "invalid api key" in text:
        return "fatal"
    return "transient"


def embed_with_retry(mod, client, text, tries=5):
    import time
    for attempt in range(tries):
        try:
            return mod.embed_query(client, text)
        except Exception as ex:
            if classify_api_error(ex) == "fatal" or attempt == tries - 1:
                raise
            time.sleep(2 ** (attempt + 1))


def load_module(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", "").replace("0", "m0", 1), ROOT / "src" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def dense_distance(space, q, D):
    q = np.asarray(q, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64)
    if space == "cosine":
        return 1.0 - (D @ q) / (np.linalg.norm(D, axis=1) * np.linalg.norm(q))
    if space == "ip":
        return 1.0 - D @ q
    return ((D - q) ** 2).sum(axis=1)


def order_preserved(values, tol=1e-6):
    return all(values[i] <= values[i + 1] + tol for i in range(len(values) - 1))


def run_dense(system, args, stored):
    import chromadb
    client = chromadb.PersistentClient(path=str(resolve(args.chroma_path)))
    cols = {c: client.get_collection(f"novels_{c}") for c in CONDITIONS}
    space = (cols["A"].metadata or {}).get("hnsw:space", "l2")
    print(f"[{system}] index {args.chroma_path} space={space} counts " + " ".join(f"{c}:{cols[c].count()}" for c in CONDITIONS), flush=True)

    mod = load_module(SCRIPT[system])
    check = {"system": system, "space": space, "k": args.k}
    qvecs = {}
    if system == "e5":
        model = mod.load_model(args.device)
        for q in stored["results"]:
            qvecs[q["query_id"]] = np.asarray(mod.embed_query(model, q["query"]), dtype=np.float64)
        if args.ref_qemb:
            ref = np.load(resolve(args.ref_qemb))
            qids = [q["query_id"] for q in stored["results"]]
            cos = [float(qvecs[qid] @ ref[i] / (np.linalg.norm(qvecs[qid]) * np.linalg.norm(ref[i]))) for i, qid in enumerate(qids)]
            check["ref_query_cos_min"] = min(cos)
    else:
        try:
            client_api = mod.get_solar_client()
        except KeyError:
            print(f"[{system}] UPSTAGE_API_KEY is not set", flush=True)
            sys.exit(1)
        for q in stored["results"]:
            try:
                qvecs[q["query_id"]] = np.asarray(embed_with_retry(mod, client_api, q["query"]), dtype=np.float64)
            except Exception as ex:
                if classify_api_error(ex) == "fatal":
                    check.update({"tier": 3, "error": str(ex)[:300]})
                    print(f"[{system}] key rejected or model not found -> tier 3: {check['error']}", flush=True)
                    return None, check
                print(f"[{system}] embedding failed after retries: {str(ex)[:300]}", flush=True)
                sys.exit(1)

    tol = 1e-4 if system == "e5" else 1e-6
    deltas, order_bad, out = [], 0, {}
    for q in stored["results"]:
        qid = q["query_id"]
        out[qid] = {}
        for c in CONDITIONS:
            res = q["condition_results"][c]
            got = cols[c].get(ids=res["top10_ids"], include=["embeddings"])
            vec = {i: e for i, e in zip(got["ids"], got["embeddings"])}
            dist = dense_distance(space, qvecs[qid], [vec[i] for i in res["top10_ids"]])
            deltas.extend(np.abs(dist - np.asarray(res["top10_distances"], dtype=np.float64)).tolist())
            order_bad += not order_preserved(dist.tolist(), tol)
            r = cols[c].query(query_embeddings=[qvecs[qid].tolist()], n_results=args.k, include=["distances"])
            out[qid][c] = {"ids": r["ids"][0], "distances": [float(x) for x in r["distances"][0]]}
    check.update({"max_abs_delta": float(max(deltas)), "n_distances": len(deltas), "cells_order_not_preserved": order_bad,
                  "order_tolerance": tol})
    if system == "e5":
        ok = check["max_abs_delta"] <= 1e-4 and check.get("ref_query_cos_min", 1.0) >= 0.9999
        check["pass"] = bool(ok)
    else:
        check["tier"] = 1 if (check["max_abs_delta"] <= 1e-3 and order_bad == 0) else 2
    return out, check


def run_bm25(args, stored):
    mod = load_module(SCRIPT["bm25"])
    index_dir = resolve(args.bm25_index_dir) if args.bm25_index_dir else None
    indices = {}
    if index_dir and all((index_dir / f"bm25_{c}.pkl").exists() for c in CONDITIONS):
        for c in CONDITIONS:
            with open(index_dir / f"bm25_{c}.pkl", "rb") as f:
                indices[c] = pickle.load(f)
        source = f"existing pickles {index_dir.name}"
    else:
        ns = argparse.Namespace(giseungjeongyeol_tagged=str(ROOT / "data/processed/data_giseungjeongyeol_tagged.csv"),
                                flat_tagged=str(ROOT / "data/processed/data_flat_tagged.csv"),
                                freytag_tagged=str(ROOT / "data/processed/data_freytag_tagged.csv"), sample=None)
        df = mod.merge_condition_dfs(ns)
        build_dir = ROOT / "bm25_index"  # withheld (tokenized texts); kept outside results/
        build_dir.mkdir(parents=True, exist_ok=True)
        for c in CONDITIONS:
            bm25, metas = mod.build_bm25_index(df, c, str(build_dir))
            indices[c] = {"bm25": bm25, "metadatas": metas}
        source = f"rebuilt from processed CSVs into {build_dir.name}"
    print(f"[bm25] {source}", flush=True)
    deltas, out = [], {}
    for q in stored["results"]:
        qid = q["query_id"]
        toks = mod.simple_tokenize(q["query"])
        out[qid] = {}
        for c in CONDITIONS:
            bm25, metas = indices[c]["bm25"], indices[c]["metadatas"]
            scores = bm25.get_scores(toks)
            pos = {m["id"]: i for i, m in enumerate(metas)}
            res = q["condition_results"][c]
            rec = np.asarray([scores[pos[i]] for i in res["top10_ids"]], dtype=np.float64)
            deltas.extend(np.abs(rec - np.asarray(res["top10_scores"], dtype=np.float64)).tolist())
            order = np.argsort(-scores, kind="stable")[:args.k]
            out[qid][c] = {"ids": [metas[i]["id"] for i in order], "scores": [float(scores[i]) for i in order]}
    check = {"system": "bm25", "source": source, "k": args.k, "max_abs_delta": float(max(deltas)), "n_scores": len(deltas)}
    check["pass"] = check["max_abs_delta"] <= 1e-6
    return out, check


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, help="comma-separated: e5,solar,bm25")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--out_dir", default="results/deep")
    ap.add_argument("--chroma_path", default=None, help="index path (e5 or solar); required for dense systems")
    ap.add_argument("--chroma_path_e5", default=None)
    ap.add_argument("--chroma_path_solar", default=None)
    ap.add_argument("--ref_qemb", default=None, help="reference mE5 query embeddings (.npy, benchmark order)")
    ap.add_argument("--bm25_index_dir", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    os.chdir(ROOT)
    out_dir = resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    failed = False
    for system in [s.strip() for s in args.system.split(",") if s.strip()]:
        stored = json.loads(stored_path(STORED[system]).read_text(encoding="utf-8"))
        if system == "bm25":
            lists, check = run_bm25(args, stored)
        else:
            path = getattr(args, f"chroma_path_{system}") or args.chroma_path
            if not path:
                sys.exit(f"--chroma_path_{system} (or --chroma_path) is required for {system}")
            args.chroma_path = path
            lists, check = run_dense(system, args, stored)
        check["stored_file"] = STORED[system]
        (out_dir / f"deep50_{system}_check.json").write_text(json.dumps(check, ensure_ascii=False, indent=1), encoding="utf-8")
        if lists is not None:
            (out_dir / f"deep50_{system}.json").write_text(
                json.dumps({"system": system, "k": args.k, "stored_file": STORED[system], "results": lists}, ensure_ascii=False),
                encoding="utf-8")
        print(f"[{system}] check {json.dumps(check, ensure_ascii=False)}", flush=True)
        if check.get("pass") is False:
            print(f"[{system}] CHECK FAIL", flush=True)
            failed = True
        if check.get("tier") == 3:
            print(f"[{system}] TIER 3: stop and report", flush=True)
            sys.exit(4)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

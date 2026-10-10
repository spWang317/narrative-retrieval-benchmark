# -*- coding: utf-8 -*-
"""Label-removed prose control on mE5 (exact cosine).
Builds five conditions from the same stage summaries used in the main analysis: C (flat), D and E (labeled stages),
and D' and E' (the same stage texts with labels removed and joined as one paragraph). Works whose giseungjeongyeol stage fields are empty
are excluded from all five conditions; retrieval uses exact cosine over normalized mE5 embeddings. The lists are restricted to the
analysis corpus by 47_retrieval_lists_2518.py --top3-only."""
import json, datetime
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"  # withheld stage/flat summaries (not released); outputs are released
BENCH = ROOT / "benchmark" / "benchmark_main_final.json"
ORIG_E5 = ROOT / "results" / "retrieval_e5_n91_20260429_175903.json"
HERE = ROOT / "results"
SD = ["발단", "상승", "절정", "하강", "결말"]; SE = ["기", "승", "전", "결"]
MAX_LEN = 2000

def load(name, cols):
    df = pd.read_csv(PROC / name, usecols=["isbn", "order"] + cols, dtype=str).fillna("")
    df["doc_id"] = df["isbn"].astype(str) + "_" + df["order"].astype(str)
    return df.set_index("doc_id")

def main():
    base = load("data_tagged.csv", ["title", "한줄요약"])
    fr = load("data_freytag_tagged.csv", SD)
    gs = load("data_giseungjeongyeol_tagged.csv", SE)
    fl = load("data_flat_tagged.csv", ["flat_summary"])
    docs = list(base.index)
    # Exclude works whose giseungjeongyeol stage fields are empty (generation failed).
    empty_e = {d for d in docs if d in gs.index and not any(str(gs.at[d, s]).strip() for s in SE)}
    docs = [d for d in docs if d not in empty_e]
    print("excluded (empty giseungjeongyeol stages):", len(empty_e), flush=True)
    fields = {k: [] for k in ["C", "D_lab", "D_prose", "E_lab", "E_prose"]}
    n_fb = {"D": 0, "E": 0, "C": 0}
    for d in docs:
        ol = base.at[d, "한줄요약"].strip()
        flat = fl.at[d, "flat_summary"].strip() if d in fl.index else ""
        fields["C"].append(f"{ol}\n{flat}" if flat else ol); n_fb["C"] += (not flat)
        for key, df, stages in (("D", fr, SD), ("E", gs, SE)):
            vals = [(s, df.at[d, s].strip()) for s in stages if d in df.index and df.at[d, s].strip()]
            if vals:
                fields[f"{key}_lab"].append(ol + "\n" + "\n".join(f"{s}: {v}" for s, v in vals))
                fields[f"{key}_prose"].append(ol + "\n" + " ".join(v for _, v in vals))
            else:
                fields[f"{key}_lab"].append(ol); fields[f"{key}_prose"].append(ol); n_fb[key] += 1
    print("docs", len(docs), "fallback", n_fb, flush=True)
    for k, v in fields.items():
        L = [len(t) for t in v]; print(f"{k}: mean {np.mean(L):.0f} max {max(L)} chars", flush=True)

    bench = json.loads(BENCH.read_text(encoding="utf-8"))
    queries = bench["queries"] if isinstance(bench, dict) else bench
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("intfloat/multilingual-e5-large", device="cpu")
    q_emb = model.encode([f'query: {q["query"]}' for q in queries], normalize_embeddings=True, batch_size=16)
    results = [{"query_id": q.get("id"), "query": q["query"], "expected": q.get("expected"), "condition_results": {}} for q in queries]
    for cond, texts in fields.items():
        emb = model.encode([f"passage: {t[:MAX_LEN]}" for t in texts], normalize_embeddings=True, batch_size=16, show_progress_bar=False)
        sims = q_emb @ np.asarray(emb).T
        for qi, row in enumerate(sims):
            top = np.argsort(-row)[:10]
            results[qi]["condition_results"][cond] = {
                "top10_ids": [docs[j] for j in top],
                "top10_titles": [base.at[docs[j], "title"] for j in top],
                "top10_scores": [float(row[j]) for j in top]}
        print("embedded", cond, datetime.datetime.now().strftime("%H:%M:%S"), flush=True)
    # sanity: exact-cosine D_lab vs original HNSW D top-3 overlap
    orig = json.loads(ORIG_E5.read_text(encoding="utf-8"))
    omap = {r["query_id"]: r for r in orig["results"]}
    ov = []
    for r in results:
        o = omap.get(r["query_id"])
        if o:
            oids = o["condition_results"]["D"]["top10_ids"][:3]
            ov.append(len(set(oids) & set(r["condition_results"]["D_lab"]["top10_ids"][:3])))
    # sanity (reporting only): same comparison for C and E_lab against the original HNSW C and E top-3
    ov_ce = {}
    for cond_new, cond_orig in (("C", "C"), ("E_lab", "E")):
        v = []
        for r in results:
            o = omap.get(r["query_id"])
            if o:
                v.append(len(set(o["condition_results"][cond_orig]["top10_ids"][:3]) & set(r["condition_results"][cond_new]["top10_ids"][:3])))
        ov_ce[cond_new] = float(np.mean(v)) if v else None
    print("sanity C vs orig C / E_lab vs orig E top-3 overlap:", ov_ce, flush=True)
    out = {"tag": "label_ablation_me5_exact", "model": "multilingual-e5-large", "n_docs": len(docs),
           "n_queries": len(queries), "fallback": n_fb, "n_excluded_empty_e": len(empty_e), "sanity_Dlab_vs_origD_top3_overlap_mean": float(np.mean(ov)) if ov else None, "sanity_C_vs_origC_top3_overlap_mean": ov_ce["C"], "sanity_Elab_vs_origE_top3_overlap_mean": ov_ce["E_lab"],
           "results": results}
    (HERE / "retrieval_label_ablation_20261011.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print("sanity D_lab vs orig D top-3 overlap:", out["sanity_Dlab_vs_origD_top3_overlap_mean"], flush=True)
    print("wrote retrieval_label_ablation.json", flush=True)

if __name__ == "__main__":
    main()

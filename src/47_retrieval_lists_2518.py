# -*- coding: utf-8 -*-
"""Ranked lists over the analysis corpus (data/public/analysis_corpus_ids.txt): the stored first-stage lists with the
excluded works removed.

Modes
  --top3-only  Main lists: top-3 per (system, query, condition) from the stored top-10 after removal, written to
               results/stage2518/top3_<system>.json (staging; not a retrieval file). Label-removed control (31) and
               summarizer replication (27): exact-cosine lists, so removing works from the stored top-10 equals a run
               on the reduced corpus; written as new retrieval files with the 31 sanity overlaps recomputed against
               the main mE5 top-3.
  --mode main  Main retrieval files with a full top-10: stored order for the kept works, then the deep list
               (results/deep/deep50_<system>.json, written by 46) in its order for works not yet present and not
               excluded, up to 10. eval / summary / specificity_summary are recomputed with the functions of
               08/09/10. Solar fill follows the tier in deep50_solar_check.json:
                 tier 1: fill; tier 2: fill and record per cell whether the fill is provably the same as under the
                 stored query vector (distance gap after the last filled work > 2 x max |delta|);
                 tier 3: no fill (remaining stored works only).
Stored inputs (the first-stage lists of 08/09/10, 27 and 31) are read from results/.
Checks (exit 1 on failure): the pass flags of the deep-list check files (e5, bm25), no excluded work, 3 (top-3) or 10 (main; fewer only under Solar tier 3) works per cell,
the eval functions reproduce the eval block of the stored lists, unchanged cells keep their stored top-3,
and in --mode main the top-3 equals the staging top-3.

Usage:
  python src/47_retrieval_lists_2518.py --top3-only
  python src/47_retrieval_lists_2518.py --mode main --deep results/deep
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CONDITIONS = ["A", "B", "C", "D", "E"]
STORED = {
    "solar": ("retrieval_full_n91_pure_20260429_175845.json", "08_retrieval_solar.py", "retrieval_full_n91_pure"),
    "e5": ("retrieval_e5_n91_20260429_175903.json", "09_retrieval_e5.py", "retrieval_e5_n91"),
    "bm25": ("retrieval_bm25_n91_20260429_175910.json", "10_retrieval_bm25.py", "retrieval_bm25_n91"),
}
LABEL_IN = "retrieval_label_ablation_20261011.json"
NONSOLAR_IN = "retrieval_nonsolar_20261010_134748.json"
STAGE = RES / "stage2518"


def corpus_ids():
    path = ROOT / "data" / "public" / "analysis_corpus_ids.txt"
    print(f"corpus ids {path.name} sha256 {__import__('hashlib').sha256(path.read_bytes()).hexdigest()}")
    return set(path.read_text(encoding="utf-8").split())


def res_path(name):
    return RES / name


def helpers(script):
    """Pure-python evaluation helpers of 08/09/10, loaded without their client/index imports."""
    src = (ROOT / "src" / script).read_text(encoding="utf-8")
    ns = {"defaultdict": __import__("collections").defaultdict}
    for name in ("parse_doc_tags", "check_match", "eval_p_at_k", "summarize_by_condition", "summarize_by_specificity"):
        start = src.index(f"def {name}(")
        end = src.find("\ndef ", start + 1)
        exec(src[start:end if end != -1 else None], ns)
    ns["CONDITIONS"] = CONDITIONS
    return ns


def public_meta():
    pub = pd.read_csv(ROOT / "data" / "public" / "data_public.csv", dtype=str).fillna("")
    pub["doc_id"] = pub["isbn"] + "_" + pub["order"]
    return {r.doc_id: {"제목": r.title, "세계관": r.worldview, "서사형": r.narrative_type, "정서": r.emotion} for r in pub.itertuples()}


def candidates(meta, ids, dists):
    return [dict(meta[i], vector_distance=d) for i, d in zip(ids, dists)]


def eval_repro(system, stored, ns, meta):
    mism = 0
    for q in stored["results"]:
        for c in CONDITIONS:
            res = q["condition_results"][c]
            dists = res.get("top10_distances") or [1.0 / (1.0 + s) for s in res["top10_scores"]]
            ev = ns["eval_p_at_k"](q["expected"], candidates(meta, res["top10_ids"], dists))
            mism += sum(abs(ev[k] - res["eval"][k]) > 1e-9 for k in ("P@3", "P@5", "P@10"))
    return mism


def top3_main(keep):
    out, stats = {}, {}
    for system, (fname, script, _) in STORED.items():
        stored = json.loads(res_path(fname).read_text(encoding="utf-8"))
        top3, unchanged, short = {}, 0, 0
        for q in stored["results"]:
            top3[q["query_id"]] = {}
            for c in CONDITIONS:
                ids = q["condition_results"][c]["top10_ids"]
                kept = [x for x in ids if x in keep]
                short += len(kept) < 3
                top3[q["query_id"]][c] = kept[:3]
                unchanged += kept[:3] == ids[:3]
        out[system] = top3
        stats[system] = {"cells": len(stored["results"]) * len(CONDITIONS), "unchanged_top3": unchanged, "cells_short": short}
    return out, stats


def filter_exact(fname, keep, extra=None):
    d = json.loads(res_path(fname).read_text(encoding="utf-8"))
    removed, short = 0, 0
    for q in d["results"]:
        for c, res in q["condition_results"].items():
            idx = [i for i, x in enumerate(res["top10_ids"]) if x in keep]
            removed += len(res["top10_ids"]) - len(idx)
            short += len(idx) < 3
            for key in ("top10_ids", "top10_titles", "top10_scores"):
                if key in res:
                    res[key] = [res[key][i] for i in idx]
    d["source_retrieval"] = fname
    d["corpus_ids"] = "data/public/analysis_corpus_ids.txt"
    if extra:
        d.update(extra)
    return d, removed, short


def top3_only():
    keep = corpus_ids()
    ok = True
    meta = public_meta()
    for system, (fname, script, _) in STORED.items():
        mism = eval_repro(system, json.loads(res_path(fname).read_text(encoding="utf-8")), helpers(script), meta)
        print(f"[gate] eval reproduction on stored {system} list: mismatches {mism}")
        ok &= mism == 0
    top3, stats = top3_main(keep)
    STAGE.mkdir(parents=True, exist_ok=True)
    for system, t in top3.items():
        bad = sum(1 for q in t.values() for ids in q.values() for x in ids if x not in keep)
        n3 = sum(1 for q in t.values() for ids in q.values() if len(ids) == 3)
        print(f"[gate] {system}: cells {stats[system]['cells']}, cells with 3 works {n3}, excluded works {bad}, "
              f"unchanged top-3 {stats[system]['unchanged_top3']}, cells short {stats[system]['cells_short']}")
        ok &= bad == 0 and n3 == stats[system]["cells"]
        (STAGE / f"top3_{system}.json").write_text(json.dumps(t, ensure_ascii=False), encoding="utf-8")
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    lab, removed, short = filter_exact(LABEL_IN, keep)
    main_e5 = top3["e5"]
    for new, orig in (("C", "C"), ("D_lab", "D"), ("E_lab", "E")):
        ov = [len(set(main_e5[q["query_id"]][orig]) & set(q["condition_results"][new]["top10_ids"][:3])) for q in lab["results"]]
        lab[f"sanity_{'Dlab_vs_origD' if new == 'D_lab' else 'C_vs_origC' if new == 'C' else 'Elab_vs_origE'}_top3_overlap_mean"] = sum(ov) / len(ov)
    lab.update({"n_docs": len(keep), "fallback": {"D": 0, "E": 0, "C": 0}, "n_excluded_empty_e": 0,
                "n_excluded_generation_failed": 40, "sanity_reference": "main mE5 top-3 over the analysis corpus"})
    out_lab = RES / f"retrieval_label_ablation_2518_{ts}.json"
    out_lab.write_text(json.dumps(lab, ensure_ascii=False), encoding="utf-8")
    print(f"[label] removed {removed} list entries, cells short {short}, n_docs {lab['n_docs']} -> {out_lab.name}")
    ok &= short == 0

    nm = json.loads((ROOT / "data" / "processed" / "nonsolar_meta.json").read_text(encoding="utf-8"))
    qok = {}
    for line in (ROOT / "data" / "processed" / "qwen_summaries.jsonl").read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        if o.get("ok"):
            qok.setdefault(o["doc_id"], set()).add(o["cond"])
    sub_all = sorted(d for d in nm if {"D", "E"} <= qok.get(d, set()))
    sub = [d for d in sub_all if d in keep]
    ns, removed, short = filter_exact(NONSOLAR_IN, set(sub), {"n_docs": len(sub), "doc_ids": sub})
    out_ns = RES / f"retrieval_nonsolar_2518_{ts}.json"
    out_ns.write_text(json.dumps(ns, ensure_ascii=False), encoding="utf-8")
    print(f"[nonsolar] subcorpus {len(sub_all)} -> {len(sub)}, removed {removed} list entries, cells short {short} -> {out_ns.name}")
    ok &= short == 0 and ns["n_docs"] == len(sub)
    print("GATE PASS" if ok else "GATE FAIL")
    sys.exit(0 if ok else 1)


def main_mode(deep_dir):
    keep = corpus_ids()
    meta = public_meta()
    ok = True
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    for system, (fname, script, prefix) in STORED.items():
        ns = helpers(script)
        stored = json.loads(res_path(fname).read_text(encoding="utf-8"))
        staging = json.loads((STAGE / f"top3_{system}.json").read_text(encoding="utf-8"))
        check = json.loads((deep_dir / f"deep50_{system}_check.json").read_text(encoding="utf-8"))
        if check.get("pass") is False:
            print(f"[{system}] deep-list check failed ({deep_dir / f'deep50_{system}_check.json'})")
            sys.exit(1)
        tier = check.get("tier", 1)
        deep = None if tier == 3 else json.loads((deep_dir / f"deep50_{system}.json").read_text(encoding="utf-8"))["results"]
        max_delta = check.get("max_abs_delta", 0.0)
        is_bm25 = system == "bm25"
        results, filled_cells, unproven, bad, short, mismatch3 = [], 0, 0, 0, 0, 0
        for q in stored["results"]:
            qid = q["query_id"]
            new_q = {k: q[k] for k in ("query_id", "query", "specificity", "category", "expected")}
            new_q["condition_results"] = {}
            for c in CONDITIONS:
                res = q["condition_results"][c]
                idx = [i for i, x in enumerate(res["top10_ids"]) if x in keep]
                ids = [res["top10_ids"][i] for i in idx]
                titles = [res["top10_titles"][i] for i in idx]
                scores = [res["top10_scores"][i] for i in idx]
                dists = [res["top10_distances"][i] for i in idx] if not is_bm25 else None
                src = ["stored"] * len(ids)
                if len(ids) < 10 and deep is not None:
                    filled_cells += 1
                    dl = deep[qid][c]
                    vals = dl["scores"] if is_bm25 else dl["distances"]
                    last = None
                    for j, x in enumerate(dl["ids"]):
                        if len(ids) == 10:
                            break
                        if x in keep and x not in ids:
                            ids.append(x); titles.append(meta[x]["제목"]); src.append("deep")
                            if is_bm25:
                                scores.append(float(vals[j]))
                            else:
                                dists.append(round(float(vals[j]), 4)); scores.append(round(max(0, 1 - float(vals[j]) / 2), 4))
                            last = j
                    if system == "solar" and tier == 2 and last is not None:
                        nxt = next((vals[j] for j in range(last + 1, len(dl["ids"]))
                                    if dl["ids"][j] in keep and dl["ids"][j] not in ids), None)
                        unproven += not (nxt is not None and (nxt - vals[last]) > 2 * max_delta)
                bad += sum(x not in keep for x in ids)
                short += len(ids) < 10 and tier != 3
                mismatch3 += ids[:3] != staging[qid][c]
                cdists = dists if dists is not None else [1.0 / (1.0 + s) for s in scores]
                entry = {"top10_ids": ids, "top10_titles": titles, "top10_scores": scores,
                         "eval": ns["eval_p_at_k"](q["expected"], candidates(meta, ids, cdists)), "top10_source": src}
                if dists is not None:
                    entry["top10_distances"] = dists
                new_q["condition_results"][c] = entry
            results.append(new_q)
        summary = ns["summarize_by_condition"](results)
        spec = ns["summarize_by_specificity"](results)
        out = {"tag": stored.get("tag"), "mode": stored.get("mode"), "timestamp": ts, "benchmark": stored.get("benchmark"),
               "n_queries": len(results), "corpus_ids": "data/public/analysis_corpus_ids.txt", "source_retrieval": fname,
               "deep_list": f"deep50_{system}.json" if deep is not None else None, "solar_tier": tier if system == "solar" else None,
               "summary": summary, "specificity_summary": spec, "results": results}
        if system == "solar" and tier == 2:
            out["fill_cells"] = filled_cells
            out["fill_cells_not_proven_identical"] = unproven
        path = RES / f"{prefix}_{ts}.json"
        path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{system}] tier {tier} | filled cells {filled_cells} | unproven fills {unproven} | excluded {bad} | "
              f"cells short {short} | top-3 differing from staging {mismatch3} -> {path.name}")
        ok &= bad == 0 and short == 0 and mismatch3 == 0
    print("GATE PASS" if ok else "GATE FAIL")
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top3-only", dest="top3_only", action="store_true")
    ap.add_argument("--mode", choices=["main"], default=None)
    ap.add_argument("--deep", default="results/deep")
    a = ap.parse_args()
    if a.top3_only:
        top3_only()
    elif a.mode == "main":
        d = Path(a.deep)
        main_mode(d if d.is_absolute() else ROOT / d)
    else:
        ap.error("choose --top3-only or --mode main")


if __name__ == "__main__":
    main()

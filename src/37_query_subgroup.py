# -*- coding: utf-8 -*-
"""Pre-specified query-subgroup re-analysis of the schema and structure contrasts.
Two pre-specified file-defined cuts (primary) + one exploratory label-subset cut (sensitivity only):
  (a) benchmark `category` == '서사'  (narrative-driven queries)
  (b) benchmark `expected.서사형` specified (queries that constrain narrative type)
Contrasts: E-D (primary), D-C, E-C on judge score (paired t, Wilcoxon, d) per system; P@3 secondary.
Subset tests are descriptive: no multiple-comparison correction is applied across subsets or contrasts, and the
exploratory cut is not part of the pre-specified family. Inputs: released files only."""
import json
from pathlib import Path
from collections import defaultdict
import numpy as np, pandas as pd
from scipy import stats
REPO = Path(__file__).resolve().parents[1]
J = {"solar": "judge_judge_full_n91_20260429_183152.json", "e5": "judge_judge_full_n91_e5_20260429_190036.json", "bm25": "judge_judge_full_n91_bm25_20260429_192644.json"}
R = {"solar": "retrieval_full_n91_pure_20260429_175845.json", "e5": "retrieval_e5_n91_20260429_175903.json", "bm25": "retrieval_bm25_n91_20260429_175910.json"}
b = json.loads((REPO / "benchmark" / "benchmark_main_final.json").read_text(encoding="utf-8")); qs = b["queries"] if isinstance(b, dict) else b
cuts = {"all": [q["id"] for q in qs],
        "cat_narrative": [q["id"] for q in qs if q.get("category") == "서사"],
        "narrtype_specified": [q["id"] for q in qs if (q.get("expected") or {}).get("서사형")],
        # exploratory cut (not pre-specified)
        "exploratory_structure_adjacent": [q["id"] for q in qs if set((((q.get("expected") or {}).get("서사형") or {}).get("include_any")) or []) & {"회상", "깨달음", "균열"}]}
raw = pd.read_csv(REPO / "data" / "public" / "data_public.csv"); raw["doc_id"] = raw["isbn"].astype(str) + "_" + raw["order"].astype(str); meta = raw.set_index("doc_id")
def per_query(sysname):
    sc = defaultdict(lambda: defaultdict(list))
    for j in json.loads((REPO / "results" / J[sysname]).read_text(encoding="utf-8"))["judgments"]:
        if j.get("ok"): sc[j["condition"]][j["query_id"]].append(j["score"])
    judge = {c: {q: float(np.mean(v)) for q, v in d.items()} for c, d in sc.items()}
    ret = json.loads((REPO / "results" / R[sysname]).read_text(encoding="utf-8")); p3 = defaultdict(dict)
    for q in ret["results"]:
        exp = q.get("expected") or {}; w = exp.get("세계관"); narr = set(((exp.get("서사형") or {}).get("include_any")) or []); emo = set(((exp.get("정서") or {}).get("include_any")) or [])
        for c, res in q["condition_results"].items():
            hits = 0
            for d in res["top10_ids"][:3]:
                if d not in meta.index: continue
                m = meta.loc[d]; hits += ((w is None) or str(m["worldview"]) == w) and ((not narr) or bool(narr & set(str(m["narrative_type"]).split(",")))) and ((not emo) or bool(emo & set(str(m["emotion"]).split(","))))
            p3[c][q["query_id"]] = hits / 3
    return judge, p3
def contrast(per, a, b, ids):
    ids = [q for q in ids if q in per[a] and q in per[b]]; da = np.array([per[a][q] for q in ids]); db = np.array([per[b][q] for q in ids]); diff = da - db
    d = diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) > 0 else 0.0; p = stats.ttest_rel(da, db).pvalue; pw = stats.wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
    return len(ids), diff.mean(), d, p, pw
out = {"cuts": {k: len(v) for k, v in cuts.items()}, "results": {}}; lines = [f"query subgroup re-analysis — cut sizes {out['cuts']} (descriptive; no multiplicity correction across subsets)"]
for sysname in J:
    judge, p3 = per_query(sysname); out["results"][sysname] = {}
    for metric, per in (("judge", judge), ("P@3", p3)):
        for cut, ids in cuts.items():
            for a, bb in (("E", "D"), ("D", "C"), ("E", "C")):
                n, delta, d, p, pw = contrast(per, a, bb, ids)
                out["results"][sysname][f"{metric}|{cut}|{a}-{bb}"] = {"n": n, "delta": delta, "d": d, "p_t": p, "p_w": pw}
                lines.append(f"{sysname:5} {metric:5} {cut:18} {a}-{bb} n={n:2d} Δ={delta:+.3f} d={d:+.3f} p_t={p:.3f} p_w={pw:.3f}")
(REPO / "results" / "query_subgroup_20260916.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"); (REPO / "results" / "query_subgroup_20260916.txt").write_text("\n".join(lines), encoding="utf-8"); print("\n".join(lines))

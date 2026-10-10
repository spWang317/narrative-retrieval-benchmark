# -*- coding: utf-8 -*-
"""Human validation over the analysis corpus: intra-annotator consistency and judge-human agreement.

Reads human_annotation_3sys_2518/annotations_2518.json (900 target slots, 20 queries x 5 conditions x top-3 per
system, plus repeated slots for intra-annotator consistency; scored blind with the screen of
12_human_annotation_3sys.py) and the main judge files.

--analyze  Per-system intra-annotator r (repeated slots, paired with their originals through the DUP_<system>_<n>_
           task-id prefix), judge-human Pearson r / Spearman rho / MAD / n on (system, query, condition, document),
           and pooled intra r. Writes results/human_validation_2518_<ts>.{json,txt}.

Usage:
  python src/49_human_validation_2518.py --analyze
  python src/49_human_validation_2518.py --analyze --judge solar=...,e5=...,bm25=...
"""
import argparse
import datetime
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NEW = ROOT / "human_annotation_3sys_2518"
SYSTEMS = ["solar", "e5", "bm25"]
MAIN_JUDGE = "solar=results/judge_judge_full_n91_20261011_013825.json,e5=results/judge_judge_full_n91_e5_20261011_013943.json," \
             "bm25=results/judge_judge_full_n91_bm25_20261011_014012.json"


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def analyze(judge_arg):
    from scipy import stats
    judge_files = dict(kv.split("=", 1) for kv in judge_arg.split(","))
    anns = jload(NEW / "annotations_2518.json")["annotations"]
    lines = ["human validation over the analysis corpus (keys: system, query, condition, document)"]
    pooled = []
    out = {"systems": {}}
    for s in SYSTEMS:
        rows = [a for a in anns if a["system"] == s]
        orig = {a["task_id"]: a["score"] for a in rows if not a["is_duplicate"]}
        dup_pairs = [(orig[re.sub(r"^DUP_[a-z0-9]+_\d+_", "", a["task_id"])], a["score"]) for a in rows if a["is_duplicate"]]
        pooled += dup_pairs
        jf = Path(judge_files[s])
        judge = {(j["query_id"], j["condition"], j["doc_id"]): j["score"]
                 for j in jload(jf if jf.is_absolute() else ROOT / jf)["judgments"] if j.get("ok")}
        hj = [(a["score"], judge[(a["query_id"], a["condition"], a["doc_id"])]) for a in rows
              if not a["is_duplicate"] and (a["query_id"], a["condition"], a["doc_id"]) in judge]
        intra = stats.pearsonr(*zip(*dup_pairs))[0]
        hs, js = zip(*hj)
        res = {"intra_r": float(intra), "n_dup": len(dup_pairs), "judge_r": float(stats.pearsonr(hs, js)[0]),
               "spearman": float(stats.spearmanr(hs, js).correlation), "mad": float(np.mean([abs(h - j) for h, j in hj])),
               "n_judge_human": len(hj), "judge_file": jf.name}
        out["systems"][s] = res
        lines.append(f"{s:5} intra r {res['intra_r']:.3f} (n={res['n_dup']}) | judge-human r {res['judge_r']:.3f} "
                     f"rho {res['spearman']:.3f} MAD {res['mad']:.2f} n={res['n_judge_human']}")
    out["pooled_intra_r"] = float(stats.pearsonr(*zip(*pooled))[0])
    out["pooled_intra_n"] = len(pooled)
    lines.append(f"pooled intra r {out['pooled_intra_r']:.3f} (n={len(pooled)})")
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    (ROOT / "results" / f"human_validation_2518_{ts}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (ROOT / "results" / f"human_validation_2518_{ts}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze", action="store_true", required=True)
    ap.add_argument("--judge", default=MAIN_JUDGE, help="main judge files: solar=...,e5=...,bm25=...")
    a = ap.parse_args()
    analyze(a.judge)


if __name__ == "__main__":
    main()

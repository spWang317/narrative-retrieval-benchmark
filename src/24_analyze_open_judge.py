# -*- coding: utf-8 -*-
"""Open-judge replication analysis: correlations of the open-weight judge
(Qwen2.5-14B-Instruct) with (a) human scores on the 900-pair validated
subsample and (b) the Claude judge, per system — mirroring the human-validation table.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
HA = ROOT / "human_annotation_3sys_2518"
JUDGE_FILES = {
    "solar": ROOT / "results" / "judge_judge_full_n91_20261011_013825.json",
    "e5": ROOT / "results" / "judge_judge_full_n91_e5_20261011_013943.json",
    "bm25": ROOT / "results" / "judge_judge_full_n91_bm25_20261011_014012.json",
}


def _rel(p):
    p = Path(p)
    return str(p.relative_to(ROOT)) if p.is_absolute() and ROOT in p.parents else str(p)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--open_judge", default=None, help="open-judge file (default: newest results/open_judge_qwen_*.json)")
    ap.add_argument("--tasks", default=str(HA / "annotation_tasks_2518.json"))
    ap.add_argument("--annotations", default=str(HA / "annotations_2518.json"))
    ap.add_argument("--judge", default=None, help="Claude judge files: solar=...,e5=...,bm25=...")
    a = ap.parse_args()
    if a.judge:
        JUDGE_FILES.update({k: Path(v) for k, v in (kv.split("=", 1) for kv in a.judge.split(","))})
    open_file = Path(a.open_judge) if a.open_judge else sorted((ROOT / "results").glob("open_judge_qwen_*.json"))[-1]
    print(f"files: open {_rel(open_file)} | tasks {_rel(a.tasks)} | annotations {_rel(a.annotations)} | judge {[_rel(p) for p in JUDGE_FILES.values()]}")
    open_scores = {k: v["score"] for k, v in
                   json.load(open(open_file))["results"].items()}
    tasks = {t["task_id"]: t for t in
             json.load(open(a.tasks))["tasks"]}
    human = json.load(open(a.annotations))["annotations"]

    claude = {}
    for sysname, fp in JUDGE_FILES.items():
        for j in json.load(open(fp))["judgments"]:
            if j.get("ok"):
                claude[(sysname, j["query_id"], j["doc_id"])] = j["score"]

    per_sys = defaultdict(lambda: {"open": [], "human": [], "claude_m": [], "open_m": []})
    for a in human:
        if a.get("is_duplicate"):
            continue
        t = tasks.get(a["task_id"])
        if not t:
            continue
        key = f'{t["query_id"]}|{t["doc_id"]}'
        o = open_scores.get(key)
        if o is None:
            continue
        d = per_sys[t["system"]]
        d["open"].append(o)
        d["human"].append(a["score"])
        c = claude.get((t["system"], t["query_id"], t["doc_id"]))
        if c is not None:
            d["claude_m"].append(c)
            d["open_m"].append(o)

    print(f"{'system':6} {'n':>4} {'open-human r':>13} {'ρ':>7} {'open-claude r':>14}")
    allo, allh = [], []
    for sysname, d in sorted(per_sys.items()):
        r, _ = stats.pearsonr(d["open"], d["human"])
        rho, _ = stats.spearmanr(d["open"], d["human"])
        rc, _ = stats.pearsonr(d["open_m"], d["claude_m"]) if len(d["claude_m"]) > 2 else (float("nan"), 0)
        allo += d["open"]; allh += d["human"]
        print(f"{sysname:6} {len(d['open']):>4} {r:>13.3f} {rho:>7.3f} {rc:>14.3f}")
        print(f"{sysname:6} full precision: open-human r {r:.6f} rho {rho:.6f} open-claude r {rc:.6f} (n open-claude {len(d['claude_m'])})")
    r_all, _ = stats.pearsonr(allo, allh)
    print(f"pooled open-human Pearson r = {r_all:.3f}")

    # E-D contrast on the validated subsample, per rater x system (nine paired tests)
    per_q = defaultdict(lambda: defaultdict(list))  # rater -> (system, qid, cond) -> scores
    for a in human:
        if a.get("is_duplicate"):
            continue
        t = tasks.get(a["task_id"])
        if not t or t["condition"] not in ("D", "E"):
            continue
        key = (t["system"], t["query_id"], t["condition"])
        per_q["human"][key].append(a["score"])
        c = claude.get((t["system"], t["query_id"], t["doc_id"]))
        if c is not None:
            per_q["claude"][key].append(c)
        o = open_scores.get(f'{t["query_id"]}|{t["doc_id"]}')
        if o is not None:
            per_q["qwen"][key].append(o)
    print("\nE-D paired tests on the validated subsample (rater x system):")
    for rater in ("human", "claude", "qwen"):
        by_sys = defaultdict(dict)
        for (sysname, qid, cond), v in per_q[rater].items():
            by_sys[sysname].setdefault(qid, {})[cond] = float(np.mean(v))
        for sysname in sorted(by_sys):
            pairs = [(d["E"], d["D"]) for d in by_sys[sysname].values()
                     if "E" in d and "D" in d]
            e, d = zip(*pairs)
            t_stat, p = stats.ttest_rel(e, d)
            diff = np.array(e) - np.array(d)
            print(f"  {rater:6} {sysname:6} n={len(pairs):3}  "
                  f"d={diff.mean() / diff.std(ddof=1):+.3f}  p={p:.4f}")


if __name__ == "__main__":
    main()

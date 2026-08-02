# -*- coding: utf-8 -*-
"""Open-judge replication analysis: correlations of the open-weight judge
(Qwen2.5-14B-Instruct) with (a) human scores on the 900-pair validated
subsample and (b) the Claude judge, per system — mirroring Table 6.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
HA = ROOT / "human_annotation_3sys"
JUDGE_FILES = {
    "solar": ROOT / "results" / "judge_judge_full_n91_20260429_183152.json",
    "e5": ROOT / "results" / "judge_judge_full_n91_e5_20260429_190036.json",
    "bm25": ROOT / "results" / "judge_judge_full_n91_bm25_20260429_192644.json",
}


def main():
    open_file = sorted((ROOT / "results").glob("open_judge_qwen_*.json"))[-1]
    open_scores = {k: v["score"] for k, v in
                   json.load(open(open_file))["results"].items()}
    tasks = {t["task_id"]: t for t in
             json.load(open(HA / "annotation_tasks.json"))["tasks"]}
    human = json.load(open(HA / "annotations.json"))["annotations"]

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
    r_all, _ = stats.pearsonr(allo, allh)
    print(f"pooled open-human Pearson r = {r_all:.3f}")
    print("(paper Table 6 claude-human r = 0.644/0.624/0.606)")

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

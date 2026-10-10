# -*- coding: utf-8 -*-
"""Judge top-3 of the stage-level conditions with claude-sonnet-4-5, using the
exact judge prompt and the same within-system reuse rule as the reranking
pass: (query_id, doc_id) pairs already judged in the first-stage mE5 judge file
(withheld) are reused, not re-called.

Judged conditions = those entering the pre-specified contrasts (JUDGE_CONDS);
secondary conditions can be judged later by editing JUDGE_CONDS.

Requires .env with ANTHROPIC_API_KEY. Cost guard: prints call count and
asks for confirmation before issuing API calls.
"""
import json
import re
import os
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
PUB = ROOT / "data" / "public" / "data_public.csv"
EXISTING_JUDGE = ROOT / "results" / "judge_judge_full_n91_e5_20260429_190036.json"
MODEL = "claude-sonnet-4-5"
JUDGE_CONDS = ["D_stage@max", "E_stage@max", "D_merged4@max",
               "C_chunk5@max", "C_chunk4@max",
               "D_noprefix@max", "E_noprefix@max"]
TOP_K = 3

# Prompt: loaded verbatim from src/11_llm_judge.py so that every Claude/Qwen judgment uses the identical string.
PROMPT = (Path(__file__).resolve().parent / "11_llm_judge.py").read_text(encoding="utf-8").split('JUDGE_PROMPT = """')[1].split('"""')[0]
assert "{query}" in PROMPT
assert __import__("hashlib").md5(PROMPT.encode()).hexdigest() == "b316ac7391d462942cacfa5d88b74621"  # same string as 11_llm_judge.py


def main():
    load_dotenv(ROOT / ".env")
    import anthropic
    client = anthropic.Anthropic()

    meta = pd.read_csv(PUB).fillna("").set_index(  # missing tags render as empty, as in 11_llm_judge.py
        pd.read_csv(PUB, usecols=["isbn", "order"]).apply(
            lambda r: f"{r['isbn']}_{r['order']}", axis=1))
    retr_files = sorted((ROOT / "results").glob("retrieval_stagelevel_me5_*.json"))
    retrieval = json.loads(retr_files[-1].read_text())

    reuse = {}
    for j in json.loads(EXISTING_JUDGE.read_text())["judgments"]:
        if j.get("ok"):
            reuse[(j["query_id"], j["doc_id"])] = j["score"]
    import datetime
    prev = sorted((ROOT / "results").glob("judge_stagelevel_me5_*.json"))
    prior = json.loads(prev[-1].read_text())["judgments"] if prev else []
    out_path = prev[-1] if prev else (ROOT / "results" /
        f"judge_stagelevel_me5_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    for j in prior:
        if j.get("ok"):
            reuse[(j["query_id"], j["doc_id"])] = j["score"]

    todo = []
    for q in retrieval["results"]:
        for cond in JUDGE_CONDS:
            for rank, doc_id in enumerate(q["condition_results"][cond]["top10_ids"][:TOP_K]):
                todo.append((q["query_id"], q["query"], cond, rank, doc_id))
    new = [t for t in todo if (t[0], t[4]) not in reuse]
    uniq_new = {(t[0], t[4]) for t in new}
    print(f"pairs total {len(todo)}, reusable {len(todo)-len(new)}, "
          f"new unique API calls {len(uniq_new)}")
    if input("proceed with API calls? [y/N] ").strip().lower() != "y":
        return

    # Restart-safe: keep only successful rows already written for this retrieval; rows are keyed by
    # (query, condition, rank) so a resumed run never duplicates a cell.
    judgments = [j for j in prior if j.get("ok")]
    written = {(j["query_id"], j["condition"], j["rank"]) for j in judgments}
    done_pairs = dict(reuse)
    for qid, qtext, cond, rank, doc_id in todo:
        key = (qid, doc_id)
        if (qid, cond, rank) in written:
            continue
        if key in done_pairs:
            judgments.append({"query_id": qid, "condition": cond, "rank": rank,
                              "doc_id": doc_id, "ok": True,
                              "score": done_pairs[key], "reused": True})
            continue
        m = meta.loc[doc_id]
        prompt = PROMPT.format(
            query=qtext, title=m["title"], author=m["author"],
            summary=m["one_line_summary"], emotion=m["emotion"],
            worldview=m["worldview"], narrative=m["narrative_type"])
        r, last_err = None, None
        for attempt in range(3):
            try:
                msg = client.messages.create(model=MODEL, max_tokens=300,
                                             messages=[{"role": "user", "content": prompt}])
                txt = msg.content[0].text.strip()
                mj = re.search(r"\{.*\}", txt, re.S)
                r = json.loads(mj.group(0) if mj else txt)
                int(r["score"])
                break
            except Exception as ex:
                r, last_err = None, ex
                time.sleep(2 ** attempt)
        try:
            if r is None:
                raise last_err
            score = int(r["score"])
            judgments.append({"query_id": qid, "condition": cond, "rank": rank,
                              "doc_id": doc_id, "ok": True, "score": score,
                              "reasoning": r.get("reasoning"),
                              "confidence": r.get("confidence"), "reused": False})
            done_pairs[key] = score
        except Exception as ex:
            judgments.append({"query_id": qid, "condition": cond, "rank": rank,
                              "doc_id": doc_id, "ok": False, "error": str(ex)})
        if len(judgments) % 50 == 0:
            out_path.write_text(json.dumps(
                {"model": MODEL, "judgments": judgments}, ensure_ascii=False))
            print(f"progress {len(judgments)}/{len(todo)}")
        time.sleep(0.2)

    out_path.write_text(json.dumps(
        {"model": MODEL, "judgments": judgments}, ensure_ascii=False))
    ok = sum(1 for j in judgments if j.get("ok"))
    print(f"done: {ok} ok / {len(judgments)} total -> {out_path}")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Judge top-3 of the four summarizer-replication conditions with claude-sonnet-4-5.

Identical judge prompt; within-system (mE5-family) reuse: (query_id, doc_id)
pairs already judged in the mE5 judge files (first-stage, stage-level, and any
--reuse_extra files) are reused, not re-called. Requires the withheld first-stage
judgments.

Requires .env with ANTHROPIC_API_KEY. Cost guard: prints call count and asks
for confirmation before issuing API calls.
Output: results/judge_nonsolar_<TS>.json
"""
import json
import re
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PUB = ROOT / "data" / "public" / "data_public.csv"
REUSE_FILES = [
    ROOT / "results" / "judge_judge_full_n91_e5_20260429_190036.json",
    *sorted((ROOT / "results").glob("judge_stagelevel_me5_202610*.json")),
]
# Only judgment files produced with the prompt string of 11_llm_judge.py (md5 asserted) are reused.
# Order of reuse (setdefault, first source wins): REUSE_FILES, then output(s) of an interrupted run of this step (--prior),
# then --reuse_extra.
MODEL = "claude-sonnet-4-5"
CONDS = ["D_solar", "E_solar", "D_qwen", "E_qwen"]
TOP_K = 3

# Prompt: loaded verbatim from src/11_llm_judge.py so that every Claude/Qwen judgment uses the identical string.
PROMPT = (Path(__file__).resolve().parent / "11_llm_judge.py").read_text(encoding="utf-8").split('JUDGE_PROMPT = """')[1].split('"""')[0]
assert "{query}" in PROMPT
assert __import__("hashlib").md5(PROMPT.encode()).hexdigest() == "b316ac7391d462942cacfa5d88b74621"  # same string as 11_llm_judge.py


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval", default=None, help="explicit retrieval file (default: newest retrieval_nonsolar_*)")
    ap.add_argument("--prior", default=None, help="comma-separated outputs of an interrupted run of this step; rows of current slots are kept in their order")
    ap.add_argument("--reuse_extra", default=None, help="comma-separated judge files reused after all other sources")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    ap.add_argument("--budget-usd", dest="budget", type=float, default=None)
    a = ap.parse_args()
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    import anthropic
    client = anthropic.Anthropic()

    raw = pd.read_csv(PUB).fillna("")  # missing tags render as empty, as in 11_llm_judge.py
    raw["doc_id"] = raw["isbn"].astype(str) + "_" + raw["order"].astype(str)
    meta = raw.set_index("doc_id")
    retr_path = Path(a.retrieval) if a.retrieval else sorted((ROOT / "results").glob("retrieval_nonsolar_*.json"))[-1]
    retrieval = json.loads(retr_path.read_text(encoding="utf-8"))
    print(f"retrieval {retr_path}")

    reuse = {}
    for fp in REUSE_FILES:
        if not fp.exists():
            raise SystemExit(f"reuse file missing: {fp}")
        for j in json.loads(fp.read_text(encoding="utf-8"))["judgments"]:
            if j.get("ok"):
                reuse.setdefault((j["query_id"], j["doc_id"]), j["score"])
    import datetime
    prior_files = [Path(x) for x in a.prior.split(",")] if a.prior else []
    out_path = ROOT / "results" / f"judge_nonsolar_2518_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    prior_all = []  # (row, index of the --prior file); rows of the first file keep their order in the output
    for fi, fp in enumerate(prior_files):
        prior_all += [(j, fi) for j in json.loads(fp.read_text(encoding="utf-8"))["judgments"] if j.get("ok")]
    for j, _ in prior_all:
        reuse.setdefault((j["query_id"], j["doc_id"]), j["score"])
    for fp in [Path(x) for x in a.reuse_extra.split(",")] if a.reuse_extra else []:
        for j in json.loads(fp.read_text(encoding="utf-8"))["judgments"]:
            if j.get("ok"):
                reuse.setdefault((j["query_id"], j["doc_id"]), j["score"])

    todo = []
    for q in retrieval["results"]:
        for cond in CONDS:
            for rank, doc_id in enumerate(q["condition_results"][cond]["top10_ids"][:TOP_K]):
                todo.append((q["query_id"], q["query"], cond, rank, doc_id))
    slot_rank = {(t[0], t[2], t[4]): t[3] for t in todo}
    slot_pos = {(t[0], t[2], t[4]): i for i, t in enumerate(todo)}
    prior, carried, seen_prior = [], [], set()
    for j, fi in prior_all:  # rows of current slots; rank follows the current list
        key = (j["query_id"], j["condition"], j["doc_id"])
        if key in slot_rank and key not in seen_prior:
            (prior if fi == 0 else carried).append({**j, "rank": slot_rank[key]})
            seen_prior.add(key)
    todo = [t for t in todo if (t[0], t[2], t[4]) not in seen_prior]
    new_pairs = {(t[0], t[4]) for t in todo if (t[0], t[4]) not in reuse}
    print(f"slots {len(slot_rank)} | kept prior rows {len(prior)} | carried rows {len(carried)} | rows to add {len(todo)}, of which fresh unique API pairs "
          f"{len(new_pairs)} | estimated cost ${len(new_pairs) * 0.0034:.2f} -> {out_path.name}")
    if a.dry:
        return
    if new_pairs and not a.yes and input("proceed with API calls? [y/N] ").strip().lower() != "y":
        return
    spent = 0.0

    judgments = []
    done_pairs = dict(reuse)
    for qid, qtext, cond, rank, doc_id in todo:
        key = (qid, doc_id)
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
                spent += msg.usage.input_tokens * 3e-6 + msg.usage.output_tokens * 15e-6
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
                              "confidence": r.get("confidence"), "reused": False,
                              "response_model": getattr(msg, "model", None)})
            done_pairs[key] = score
        except Exception as ex:
            judgments.append({"query_id": qid, "condition": cond, "rank": rank,
                              "doc_id": doc_id, "ok": False, "error": str(ex)})
        if len(judgments) % 50 == 0:
            print(f"progress {len(judgments)}")
        time.sleep(0.2)
        if a.budget and spent > a.budget:
            print(f"BUDGET STOP at ${spent:.2f}: pausing")
            break

    # first --prior file's rows in their order, then every other row in slot order
    made = sorted(carried + judgments, key=lambda j: slot_pos[(j["query_id"], j["condition"], j["doc_id"])])
    judgments = prior + made
    out_path.write_text(json.dumps(
        {"model": MODEL, "judgments": judgments}, ensure_ascii=False),
        encoding="utf-8")
    ok = sum(1 for j in judgments if j.get("ok"))
    print(f"done: {ok} ok / {len(judgments)} total of {len(slot_rank)} slots -> {out_path} | cost ${spent:.2f}")
    if ok != len(slot_rank):
        resume = ",".join([a.prior, str(out_path)]) if a.prior else str(out_path)
        print(f"INCOMPLETE: re-run with --prior {resume}" + (f" --reuse_extra {a.reuse_extra}" if a.reuse_extra else ""))
        raise SystemExit(2)


if __name__ == "__main__":
    main()

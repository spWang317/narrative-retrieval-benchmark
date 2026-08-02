# -*- coding: utf-8 -*-
"""Judge top-3 of the four summarizer-replication conditions with claude-sonnet-4-5
(Appendix H).

Identical Appendix E prompt; within-system (mE5-family) reuse: (query_id, doc_id)
pairs already judged in the released mE5 judge files (main, stage-level, reranked)
are reused, not re-called.

Requires .env with ANTHROPIC_API_KEY. Cost guard: prints call count and asks
for confirmation before issuing API calls.
Output: results/judge_nonsolar_<TS>.json
"""
import json
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PUB = ROOT / "data" / "public" / "data_public.csv"
REUSE_FILES = [
    ROOT / "results" / "judge_judge_full_n91_e5_20260429_190036.json",
    ROOT / "results" / "judge_stagelevel_me5_20260802.json",
    ROOT / "results" / "judge_reranked_e5_20260429_210332.json",
]
MODEL = "claude-sonnet-4-5"
CONDS = ["D_solar", "E_solar", "D_qwen", "E_qwen"]
TOP_K = 3

PROMPT = """다음은 한국 초단편 소설 검색 시스템의 결과입니다. 사용자 쿼리에 대해 검색된 작품이 얼마나 적합한지 평가해주세요.

=== 사용자 쿼리 ===
{query}

=== 검색된 작품 ===
제목: {title}
작가: {author}
한줄요약: {summary}
정서 태그: {emotion}
세계관: {worldview}
서사형 태그: {narrative}

=== 평가 기준 ===
다음 세 측면을 종합해 1--10점으로 평가:
1. 정서적 적합성 (쿼리가 요구하는 감정/분위기와 얼마나 맞는가)
2. 주제적 관련성 (쿼리의 주제/상황과 얼마나 맞는가)
3. 사용자 만족도 (실제 사용자가 이 작품을 받으면 만족할까)

점수 가이드: 10 완벽하게 적합 / 8--9 매우 적합 / 6--7 관련 있음 / 4--5 약하게 관련 / 2--3 거의 관련 없음 / 1 전혀 관련 없음

=== 출력 형식 (JSON만) ===
{{"score": 정수 1--10, "reasoning": "한 문장 근거", "confidence": "high" | "medium" | "low"}}

JSON만 출력."""


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    import anthropic
    client = anthropic.Anthropic()

    raw = pd.read_csv(PUB)
    raw["doc_id"] = raw["isbn"].astype(str) + "_" + raw["order"].astype(str)
    meta = raw.set_index("doc_id")
    retrieval = json.loads(sorted((ROOT / "results").glob("retrieval_nonsolar_*.json"))[-1].read_text(encoding="utf-8"))

    reuse = {}
    for fp in REUSE_FILES:
        if not fp.exists():
            print(f"[warn] reuse file missing: {fp.name}")
            continue
        for j in json.loads(fp.read_text(encoding="utf-8"))["judgments"]:
            if j.get("ok"):
                reuse.setdefault((j["query_id"], j["doc_id"]), j["score"])
    import datetime
    prev = sorted((ROOT / "results").glob("judge_nonsolar_*.json"))
    prior = json.loads(prev[-1].read_text(encoding="utf-8"))["judgments"] if prev else []
    out_path = prev[-1] if prev else (ROOT / "results" /
        f"judge_nonsolar_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    for j in prior:
        if j.get("ok"):
            reuse.setdefault((j["query_id"], j["doc_id"]), j["score"])

    todo = []
    for q in retrieval["results"]:
        for cond in CONDS:
            for rank, doc_id in enumerate(q["condition_results"][cond]["top10_ids"][:TOP_K]):
                todo.append((q["query_id"], q["query"], cond, rank, doc_id))
    seen_prior = {(j["query_id"], j["condition"], j["doc_id"]) for j in prior}
    todo = [t for t in todo if (t[0], t[2], t[4]) not in seen_prior]
    new_pairs = {(t[0], t[4]) for t in todo if (t[0], t[4]) not in reuse}
    print(f"rows to add {len(todo)}, of which fresh unique API pairs {len(new_pairs)}")
    if new_pairs and input("proceed with API calls? [y/N] ").strip().lower() != "y":
        return

    judgments = list(prior)
    done_pairs = dict(reuse)
    for qid, qtext, cond, rank, doc_id in todo:
        key = (qid, doc_id)
        if key in done_pairs:
            judgments.append({"query_id": qid, "condition": cond, "rank": rank,
                              "doc_id": doc_id, "ok": True,
                              "score": done_pairs[key], "reused": True})
            continue
        m = meta.loc[doc_id]
        try:
            msg = client.messages.create(
                model=MODEL, max_tokens=300,
                messages=[{"role": "user", "content": PROMPT.format(
                    query=qtext, title=m["title"], author=m["author"],
                    summary=m["one_line_summary"], emotion=m["emotion"],
                    worldview=m["worldview"], narrative=m["narrative_type"])}])
            r = json.loads(msg.content[0].text.strip().strip("`").lstrip("json"))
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
                {"model": MODEL, "judgments": judgments}, ensure_ascii=False),
                encoding="utf-8")
            print(f"progress {len(judgments)}")
        time.sleep(0.2)

    out_path.write_text(json.dumps(
        {"model": MODEL, "judgments": judgments}, ensure_ascii=False),
        encoding="utf-8")
    ok = sum(1 for j in judgments if j.get("ok"))
    print(f"done: {ok} ok / {len(judgments)} total -> {out_path}")


if __name__ == "__main__":
    main()

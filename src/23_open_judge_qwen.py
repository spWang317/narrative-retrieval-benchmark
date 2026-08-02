# -*- coding: utf-8 -*-
"""Open-weight judge replication on the 900-pair human-validated subsample.

Re-judges every unique (query, document) pair from the human annotation tasks
with Qwen2.5-14B-Instruct (open weights, greedy decoding), using the exact
Appendix E prompt.

GPU required (fp16 ~28GB, ~30-60 min on one A6000):
    python src/23_open_judge_qwen.py
Output: results/open_judge_qwen_<timestamp>.json
"""
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import datetime
ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "human_annotation_3sys" / "annotation_tasks.json"
OUT = ROOT / "results" / f"open_judge_qwen_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
MODEL = "Qwen/Qwen2.5-14B-Instruct"
BATCH = 8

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


def parse_score(text):
    m = re.search(r'"score"\s*:\s*(\d+)', text)
    if m:
        v = int(m.group(1))
        if 1 <= v <= 10:
            return v
    m = re.search(r'\b([1-9]|10)\b', text)
    return int(m.group(1)) if m else None


def main():
    tasks = json.load(open(TASKS))["tasks"]
    # judge unique (query_id, doc_id) pairs only (greedy: duplicates score identically)
    uniq = {}
    for t in tasks:
        uniq.setdefault((t["query_id"], t["doc_id"]), t)
    pairs = list(uniq.values())
    print(f"tasks {len(tasks)}, unique pairs {len(pairs)}")

    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16, device_map="cuda")
    model.eval()

    results = {}
    for i in range(0, len(pairs), BATCH):
        chunk = pairs[i:i + BATCH]
        prompts = []
        for t in chunk:
            m = t["doc_meta"]
            content = PROMPT.format(
                query=t["query_text"], title=m.get("제목", ""), author=m.get("작가", ""),
                summary=m.get("한줄요약", ""), emotion=m.get("정서", ""),
                worldview=m.get("세계관", ""), narrative=m.get("서사형", ""))
            prompts.append(tok.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False, add_generation_prompt=True))
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=120, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        for t, out_ids in zip(chunk, gen):
            text = tok.decode(out_ids[enc["input_ids"].shape[1]:],
                              skip_special_tokens=True)
            results[f'{t["query_id"]}|{t["doc_id"]}'] = {
                "score": parse_score(text), "raw": text[:200]}
        if (i // BATCH) % 10 == 0:
            print(f"{i + len(chunk)}/{len(pairs)}")
            OUT.write_text(json.dumps(
                {"model": MODEL, "decoding": "greedy", "results": results},
                ensure_ascii=False))

    OUT.write_text(json.dumps(
        {"model": MODEL, "decoding": "greedy", "results": results},
        ensure_ascii=False))
    ok = sum(1 for r in results.values() if r["score"] is not None)
    print(f"done: parsed {ok}/{len(results)} -> {OUT}")


if __name__ == "__main__":
    main()

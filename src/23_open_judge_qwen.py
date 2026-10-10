# -*- coding: utf-8 -*-
"""Open-weight judge replication on the 900-pair human-validated subsample.

Re-judges every unique (query, document) pair from the human annotation tasks
with Qwen2.5-14B-Instruct (open weights, greedy decoding), using the exact
judge prompt of 11_llm_judge.py.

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
TASKS = ROOT / "human_annotation_3sys_2518" / "annotation_tasks_2518.json"
OUT = ROOT / "results" / f"open_judge_qwen_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
MODEL = "Qwen/Qwen2.5-14B-Instruct"
BATCH = 8

# Prompt: loaded verbatim from src/11_llm_judge.py so that every Claude/Qwen judgment uses the identical string.
PROMPT = (Path(__file__).resolve().parent / "11_llm_judge.py").read_text(encoding="utf-8").split('JUDGE_PROMPT = """')[1].split('"""')[0]
assert "{query}" in PROMPT
assert __import__("hashlib").md5(PROMPT.encode()).hexdigest() == "b316ac7391d462942cacfa5d88b74621"  # same string as 11_llm_judge.py


def parse_score(text):
    m = re.search(r'"score"\s*:\s*(\d+)', text)
    if m:
        v = int(m.group(1))
        if 1 <= v <= 10:
            return v
    m = re.search(r'\b([1-9]|10)\b', text)
    return int(m.group(1)) if m else None


def main():
    import argparse
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=str(TASKS), help="human-validation task file (unique (query, doc) pairs are judged)")
    ap.add_argument("--tag", default=None, help="output name suffix")
    a = ap.parse_args()
    if a.tag:
        OUT = ROOT / "results" / f"open_judge_qwen_{a.tag}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    tasks = json.load(open(a.tasks))["tasks"]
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
    if ok != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

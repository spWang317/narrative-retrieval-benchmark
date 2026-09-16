# -*- coding: utf-8 -*-
"""Re-extract the three categorical tags with an open-weight model (Qwen2.5-14B-Instruct).

The tagging prompt, closed vocabularies, and parser are copied verbatim from src/01_tag_base.py;
decoding parameters mirror the original Solar call (temperature 0.3, max_new_tokens 200).
Responses without a valid worldview label are retried in up to MAX_ROUNDS rounds.
usage: python src/40_tag_qwen.py [--limit N]   (--limit runs a smoke test on the N shortest works; delete the output afterwards)

GPU required (fp16 ~28 GB).
Input : data/processed/tag_reextraction_input.csv (doc_id,text; withheld - contains the works)
Output: results/qwen_tags_raw_20260917.jsonl (checkpointed, resumable; one record per attempt: parsed tags; model output kept only for failed parses; no text, no summary)
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen2.5-14B-Instruct"
INP = REPO / "data" / "processed" / "tag_reextraction_input.csv"
OUT = REPO / "results" / "qwen_tags_raw_20260917.jsonl"
SEED = 42
MAX_ROUNDS = 3
BATCH = 8
MAX_NEW_TOKENS = 200
TEMPERATURE = 0.3

VALID_WORLDVIEW = {"일상", "환상"}
VALID_NARRATIVE = {"깨달음", "관계", "균열", "회상", "변화", "대결"}
VALID_EMOTION = {"고독", "그리움", "무기력", "불안", "온기",
                 "설렘", "상실", "유머", "분노", "평온"}

TAGGING_PROMPT = """다음 초단편소설을 분석해 태그를 부여하세요.
아래 지침을 엄격히 따르세요.

=== 지침 ===
1. 각 태그는 반드시 제시된 목록에서만 선택하세요. 목록에 없는 단어는 절대 쓰지 마세요.
2. 서사형은 작품의 '주된 구조'를 포착하세요. 확실하면 1개, 두 구조가 동등하게 작동하면 최대 2개.
3. '관계+변화'를 관성적으로 붙이지 마세요. 인물 간 감정이 전경에 있을 때만 '관계', 내적 상태 전환이 명시적일 때만 '변화'.

=== 서사형 판별 기준 ===

[깨달음]
- 판별: 주인공이 결말 근처에서 무언가를 '알게 되는' 순간이 작품의 핵심인가?
- 예: 일상적 행동 중 과거 한 사건의 의미를 새롭게 이해함

[관계]
- 판별: 두 인물 사이의 감정(사랑/증오/애증/단절)이 작품의 중심축인가?
- 예: 연인의 이별, 가족 간 미묘한 긴장, 친구와의 거리감

[균열]
- 판별: 평범한 일상에 이질적 사건/존재/소리가 침입해 일상이 흔들리는가?
- 예: 옆집에서 이상한 소리, 갑자기 나타난 낯선 사람, 사라진 물건

[회상]
- 판별: 현재 시점의 인물이 과거를 되짚는 액자/회고 구조가 지배적인가?
- 힌트: 현재에서 과거로 이동하는 명시적 프레임이 있어야 함
- 주의: 단순히 과거 시제로 서술되는 건 회상이 아님

[변화]
- 판별: 주인공의 내적 상태가 서사 전개에 따라 A에서 B로 명확히 바뀌는가?
- 예: 무관심 → 애정, 분노 → 체념, 두려움 → 결심

[대결]
- 판별: 외부의 명확한 대상(인물/집단/상황)과 맞서거나 갈등하는 구조인가?
- 예: 이웃과의 분쟁, 제도와의 충돌, 복수, 경쟁
- 중요: 인물 간 감정이 '갈등' 중심이면 '관계'가 아니라 '대결'입니다.

=== 정서 (반드시 아래 10개 중에서만, 최대 2개) ===
고독 / 그리움 / 무기력 / 불안 / 온기 / 설렘 / 상실 / 유머 / 분노 / 평온

=== 출력 형식 (이 형식만, 다른 말 금지) ===
[세계관] 일상 | 환상
[서사형] 태그1 (, 태그2)
[정서] 태그1 (, 태그2)
[한줄요약] 20자 이내

---
{text}
"""


def clean_tag(raw):
    """Strip parentheses, colons, and surrounding whitespace."""
    if not raw:
        return ""
    raw = re.sub(r'[\(\)（）\[\]]', '', raw)
    raw = raw.split(':')[0].split('：')[0]
    return raw.strip()


def parse_tags(text):
    """Parse the LLM response and keep only allowed tags."""
    result = {"세계관": None, "서사형": [], "정서": [], "한줄요약": None}
    for line in text.strip().split('\n'):
        line = line.strip()
        if line.startswith('[세계관]'):
            raw = clean_tag(line.replace('[세계관]', '').strip())
            first_word = raw.split()[0] if raw else ""
            # If a '|' separator slipped through, take the first token only.
            first_word = first_word.split('|')[0].strip()
            if first_word in VALID_WORLDVIEW:
                result["세계관"] = first_word
        elif line.startswith('[서사형]'):
            raw = line.replace('[서사형]', '').strip()
            tags = [clean_tag(t) for t in re.split(r'[,/]', raw)]
            result["서사형"] = [t for t in tags if t in VALID_NARRATIVE][:2]
        elif line.startswith('[정서]'):
            raw = line.replace('[정서]', '').strip()
            tags = [clean_tag(t) for t in re.split(r'[,/]', raw)]
            result["정서"] = [t for t in tags if t in VALID_EMOTION][:2]
        elif line.startswith('[한줄요약]'):
            result["한줄요약"] = line.replace('[한줄요약]', '').strip()
    return result

# The prompt must stay identical to src/01_tag_base.py.
assert hashlib.md5(TAGGING_PROMPT.encode("utf-8")).hexdigest() == "3d4311926476319456ecc626e1b047c6", "prompt drifted from src/01_tag_base.py"


def load_done():
    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            try:
                o = json.loads(line)
                if o.get("ok"):
                    done.add(o["doc_id"])
            except Exception:
                pass
    return done


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=None, help="tag only the first N works (smoke test)"); args = ap.parse_args()
    torch.manual_seed(SEED)
    df = pd.read_csv(INP, dtype=str).fillna("")
    texts = {r["doc_id"]: r["text"] for _, r in df.iterrows()}

    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="cuda")
    model.eval()
    print("generation_config:", model.generation_config, flush=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    f = open(OUT, "a", encoding="utf-8")
    for rnd in range(MAX_ROUNDS):
        done = load_done()
        todo = [d for d in texts if d not in done]
        if not todo:
            break
        todo.sort(key=lambda d: len(texts[d]))
        if args.limit: todo = todo[:args.limit]
        print(f"[round {rnd}] todo {len(todo)} (done {len(done)})", flush=True)
        n_ok = 0
        for i in range(0, len(todo), BATCH):
            chunk = todo[i:i + BATCH]
            prompts = [tok.apply_chat_template(
                [{"role": "user", "content": TAGGING_PROMPT.format(text=texts[d])}],
                tokenize=False, add_generation_prompt=True) for d in chunk]

            def generate(prompt_list):
                enc = tok(prompt_list, return_tensors="pt", padding=True).to("cuda")
                with torch.no_grad():
                    g = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=True,
                                       temperature=TEMPERATURE, top_p=1.0, pad_token_id=tok.pad_token_id)
                return [tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True) for o in g]

            try:
                outs = generate(prompts)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"[oom] batch at {i}, retrying singly", flush=True)
                outs = []
                for pr in prompts:
                    try:
                        outs.extend(generate([pr]))
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        outs.append("")
            for doc_id, out in zip(chunk, outs):
                tags = parse_tags(out)
                ok = tags["세계관"] is not None
                n_ok += ok
                # Only the parsed tags are stored. The prompt also yields a one-line summary, which is not used (the
                # one-line summary is a retrieval field and stays fixed); the model output is kept only for failed parses.
                rec = {"doc_id": doc_id, "round": rnd, "ok": ok,
                       "worldview": tags["세계관"], "narrative_type": tags["서사형"], "emotion": tags["정서"]}
                if not ok:
                    rec["raw"] = "\n".join(l for l in out.split("\n") if not l.strip().startswith("[한줄요약]"))[:300]
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if (i // BATCH) % 10 == 0:
                print(f"[round {rnd}] {i + len(chunk)}/{len(todo)} (ok {n_ok})", flush=True)
        print(f"[round {rnd}] finished, ok {n_ok}", flush=True)
        if args.limit:
            break
    f.close()
    done = load_done()
    print(f"done: {len(done)}/{len(texts)} -> {OUT}")


if __name__ == "__main__":
    main()

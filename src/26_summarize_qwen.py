# -*- coding: utf-8 -*-
"""Qwen2.5 D/E stage summarization over the full stage-complete corpus (Appendix H).

Prompts, temperature (0.2), max_new_tokens (800 D / 700 E), input caps
(7500 D / 8000 E chars), >=3-char validation, and <=3 retry rounds mirror the
original Solar pipeline (repo/src/02, 03) character-for-character. Generation
is batched (left padding) for throughput; retries run as later rounds.

GPU required (fp16 ~28 GB).
Input : data/processed/nonsolar_input.csv (doc_id,text; withheld)
Output: data/processed/qwen_summaries.jsonl (checkpointed, resumable; withheld —
contains stage-summary text)
"""
import json
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MODEL = "Qwen/Qwen2.5-14B-Instruct"
OUT = PROC / "qwen_summaries.jsonl"
SEED = 42
MAX_ROUNDS = 3
BATCH = 8

GISEUNGJEONGYEOL_PROMPT = """다음 초단편소설 본문을 **기승전결의 4단 서사 구조**로 분석해 JSON으로 출력하세요.

=== 본문 ===
{text}

=== 출력 규칙 ===

기승전결은 동아시아 문학 전통의 4단 서사 구조입니다.
각 단계를 1-2문장으로 간결히 요약하세요.
구체적 장면과 인물 행동 위주로, 해석이 아닌 사실 묘사로.

- **기 (Exposition)**: 상황/인물의 설정, 이야기가 시작되는 지점
- **승 (Development)**: 사건의 전개/심화, 갈등/긴장이 쌓이는 지점
- **전 (Turning Point)**: 전환/깨달음/반전의 순간, 정서적 핵심
- **결 (Resolution)**: 귀결/여운, 이야기가 닫히는 방식

주의: 초단편은 서사 무게중심이 앞쪽(기)에 올 수도, 중앙(전)에 올 수도 있습니다.
어느 경우든 4단계를 모두 추출하되, 본문의 실제 흐름을 따라 충실히 요약하세요.

=== 예시 ===
{{"기": "장마철 집에만 있던 주인공이 소설책을 펼친다.",
  "승": "전날 친구 모임에서 만난 친구들 근황이 떠오른다. 다들 승진·결혼·유학으로 변했다.",
  "전": "미혼으로 아이 이야기에 끼지 못했던 소외감이 사무친다. 자신만 꿈을 잊고 살았음을 깨닫는다.",
  "결": "휴대전화 연락처를 열어 천천히 내려보기 시작한다."}}

=== 출력 형식 (JSON만) ===
{{"기": "...", "승": "...", "전": "...", "결": "..."}}

JSON만 출력하세요. 다른 설명 금지.
"""

FREYTAG_PROMPT = """다음 초단편소설 본문을 **Freytag의 5단 서사 구조**로 분석해 JSON으로 출력하세요.

=== 본문 ===
{text}

=== 출력 규칙 ===

Freytag은 서양 희곡 이론의 5단 서사 구조입니다.
각 단계를 1-2문장으로 간결히 요약하세요.
구체적 장면과 인물 행동 위주로, 해석이 아닌 사실 묘사로.

- **발단 (Exposition)**: 배경/인물의 설정, 이야기가 시작되는 지점
- **상승 (Rising Action)**: 사건의 전개/심화, 갈등/긴장이 쌓이는 지점
- **절정 (Climax)**: 갈등이 최고조에 달하는 순간, 정서적 핵심
- **하강 (Falling Action)**: 절정 이후 사건이 해소 방향으로 전개되는 과정
- **결말 (Denouement)**: 귀결/여운, 이야기가 닫히는 방식

주의: 초단편은 서사 무게중심이 앞쪽(발단)에 올 수도, 중앙(절정)에 올 수도 있습니다.
어느 경우든 5단계를 모두 추출하되, 본문의 실제 흐름을 따라 충실히 요약하세요.

=== 예시 ===
{{"발단": "장마철 집에만 있던 주인공이 소설책을 펼친다.",
  "상승": "전날 친구 모임에서 만난 친구들 근황이 떠오른다. 다들 승진·결혼·유학으로 변했다.",
  "절정": "미혼으로 아이 이야기에 끼지 못했던 소외감이 사무친다. 자신만 꿈을 잊고 살았음을 깨닫는다.",
  "하강": "숨을 고르며 휴대전화를 집어든다.",
  "결말": "연락처를 열어 천천히 내려보기 시작한다."}}

=== 출력 형식 (JSON만) ===
{{"발단": "...", "상승": "...", "절정": "...", "하강": "...", "결말": "..."}}

JSON만 출력하세요. 다른 설명 금지.
"""

CONDS = {
    "D": {"prompt": FREYTAG_PROMPT, "keys": ["발단", "상승", "절정", "하강", "결말"],
          "max_new": 800, "cap": 7500},
    "E": {"prompt": GISEUNGJEONGYEOL_PROMPT, "keys": ["기", "승", "전", "결"],
          "max_new": 700, "cap": 8000},
}


def extract_json(text):
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    return text[start:end + 1]


def validate(data, keys):
    for k in keys:
        if k not in data or not isinstance(data[k], str) or len(data[k].strip()) < 3:
            return f"{k} missing or too short"
    return None


def load_done():
    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            try:
                o = json.loads(line)
                if o.get("ok"):
                    done.add((o["doc_id"], o["cond"]))
            except Exception:
                pass
    return done


def main():
    torch.manual_seed(SEED)
    df = pd.read_csv(PROC / "nonsolar_input.csv")
    texts = {r["doc_id"]: str(r["text"]) for _, r in df.iterrows()}

    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16, device_map="cuda")
    model.eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    f = open(OUT, "a", encoding="utf-8")
    for rnd in range(MAX_ROUNDS):
        done = load_done()
        todo = [(d, c) for d in texts for c in ("D", "E") if (d, c) not in done]
        if not todo:
            break
        # sort by input length to reduce padding waste
        todo.sort(key=lambda t: len(texts[t[0]]))
        print(f"[round {rnd}] todo {len(todo)} (done {len(done)})")
        n_ok = 0
        for i in range(0, len(todo), BATCH):
            chunk = todo[i:i + BATCH]
            prompts, max_new = [], 0
            for doc_id, cond in chunk:
                spec = CONDS[cond]
                max_new = max(max_new, spec["max_new"])
                content = spec["prompt"].format(text=texts[doc_id][:spec["cap"]])
                prompts.append(tok.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False, add_generation_prompt=True))
            def generate(prompt_list):
                enc = tok(prompt_list, return_tensors="pt", padding=True).to("cuda")
                with torch.no_grad():
                    g = model.generate(
                        **enc, max_new_tokens=max_new, do_sample=True,
                        temperature=0.2, top_p=1.0, pad_token_id=tok.pad_token_id)
                return [tok.decode(o[enc["input_ids"].shape[1]:],
                                   skip_special_tokens=True) for o in g]
            try:
                outs = generate(prompts)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"[oom] batch at {i}, retrying singly")
                outs = []
                for pr in prompts:
                    try:
                        outs.extend(generate([pr]))
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        outs.append("")
            for (doc_id, cond), out in zip(chunk, outs):
                spec = CONDS[cond]
                rec = {"doc_id": doc_id, "cond": cond, "ok": False}
                js = extract_json(out)
                if js:
                    try:
                        data = json.loads(js)
                        if validate(data, spec["keys"]) is None:
                            rec = {"doc_id": doc_id, "cond": cond, "ok": True,
                                   "data": {k: data[k].strip() for k in spec["keys"]}}
                            n_ok += 1
                    except Exception:
                        pass
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if (i // BATCH) % 10 == 0:
                print(f"[round {rnd}] {i + len(chunk)}/{len(todo)} (ok {n_ok})")
        print(f"[round {rnd}] finished, ok {n_ok}")
    f.close()
    done = load_done()
    print(f"done: {len(done)}/{len(texts) * 2} -> {OUT}")


if __name__ == "__main__":
    main()

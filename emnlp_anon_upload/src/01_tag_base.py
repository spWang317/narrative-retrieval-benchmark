"""
Stage 2: tag worldview / narrative type / emotion / one-line summary
via the Upstage Solar API.

Usage:
  python src/01_tag_base.py --sample       # 50-document sanity sample
  python src/01_tag_base.py                # full batch
  python src/01_tag_base.py --resume       # resume from a partial run
  python src/01_tag_base.py --merge        # merge a completed jsonl into csv
"""
import os
import json
import re
import time
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from openai import OpenAI
from tqdm import tqdm

INPUT_CSV = "data_filtered.csv"
OUTPUT_JSONL = "tagged.jsonl"
SAMPLE_JSONL = "sample_tagged.jsonl"
OUTPUT_CSV = "data_tagged.csv"

MODEL = "solar-pro2"
MAX_WORKERS = 3               # Tuned for the free-tier rate limit.
MAX_TOKENS = 200
TEMPERATURE = 0.3
MAX_RETRIES = 5
RETRY_BASE_DELAY = 2          # Seconds; base for exponential backoff.

# Closed vocabularies enforced during parsing.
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


def get_client():
    api_key = os.environ.get("UPSTAGE_API_KEY")
    if not api_key:
        raise ValueError("UPSTAGE_API_KEY environment variable is not set")
    return OpenAI(api_key=api_key, base_url="https://api.upstage.ai/v1")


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


def tag_one(client, row_id, text):
    """Tag one document with retries on rate limit and 5xx errors."""
    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                temperature=TEMPERATURE,
                messages=[{"role": "user", "content": TAGGING_PROMPT.format(text=text)}]
            )
            raw = response.choices[0].message.content
            tags = parse_tags(raw)
            # Worldview is mandatory; reject the parse if missing.
            if tags["세계관"] is None:
                last_err = f"parse_failed: {raw[:100]}"
                if attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_BASE_DELAY)
                    continue
                return {"row_id": row_id, "ok": False, "error": last_err, "raw": raw}
            return {"row_id": row_id, "ok": True, "raw": raw, **tags}
        except Exception as e:
            err_str = str(e)
            last_err = err_str
            # 429 rate limit: exponential backoff.
            if "429" in err_str or "too_many_requests" in err_str.lower():
                wait = RETRY_BASE_DELAY * (2 ** attempt)
                time.sleep(wait)
                continue
            # 5xx server errors: short retry.
            if any(code in err_str for code in ["500", "502", "503", "504"]):
                time.sleep(RETRY_BASE_DELAY)
                continue
            # Anything else: fail immediately.
            return {"row_id": row_id, "ok": False, "error": err_str}
    return {"row_id": row_id, "ok": False, "error": f"max_retries_exceeded: {last_err}"}


def load_done_ids(jsonl_path):
    """Load row_ids already successfully tagged (used by --resume)."""
    done = set()
    if not Path(jsonl_path).exists():
        return done
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                obj = json.loads(line)
                if obj.get("ok"):
                    done.add(obj["row_id"])
            except json.JSONDecodeError:
                continue
    return done


def clean_jsonl_keep_success(jsonl_path):
    """Drop failure records and keep only successful entries."""
    if not Path(jsonl_path).exists():
        return 0
    keep = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                obj = json.loads(line)
                if obj.get("ok"):
                    keep.append(obj)
            except json.JSONDecodeError:
                continue
    with open(jsonl_path, 'w', encoding='utf-8') as f:
        for obj in keep:
            f.write(json.dumps(obj, ensure_ascii=False) + '\n')
    return len(keep)


def run_tagging(df, output_path, resume=False):
    if resume:
        n = clean_jsonl_keep_success(output_path)
        print(f"[RESUME] kept {n} successful records")
        done_ids = load_done_ids(output_path)
        df = df[~df['row_id'].isin(done_ids)].reset_index(drop=True)

    if len(df) == 0:
        print("nothing to process")
        return

    print(f"to process: {len(df)} | workers={MAX_WORKERS}")
    client = get_client()
    errors = []

    mode = 'a' if resume else 'w'
    with open(output_path, mode, encoding='utf-8') as f:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {
                executor.submit(tag_one, client, row['row_id'], row['text']): row['row_id']
                for _, row in df.iterrows()
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="tagging"):
                result = future.result()
                f.write(json.dumps(result, ensure_ascii=False) + '\n')
                f.flush()
                if not result.get("ok"):
                    errors.append(result)

    success = len(futures) - len(errors)
    print(f"\nsuccess {success} / failed {len(errors)}")
    if errors[:3]:
        print("failure examples:")
        for e in errors[:3]:
            print(f"  {e['row_id']}: {e.get('error', '')[:120]}")


def print_sample_results(jsonl_path, df, n=20):
    results = {}
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            obj = json.loads(line)
            if obj.get("ok"):
                results[obj["row_id"]] = obj

    print(f"\n===== sample inspection (first {n}) =====")
    for i, (_, row) in enumerate(df.head(n).iterrows()):
        rid = row['row_id']
        if rid not in results:
            continue
        r = results[rid]
        print(f"\n[{i+1}] {row['title']} / {row['작가']}")
        print(f"    worldview: {r['세계관']}")
        print(f"    narrative: {r['서사형']}")
        print(f"    emotion  : {r['정서']}")
        print(f"    summary  : {r['한줄요약']}")
        print(f"    excerpt  : {row['text'][:50].strip()}...")


def merge_to_csv(input_csv, jsonl_path, output_csv):
    df = pd.read_csv(input_csv)
    df['row_id'] = df.apply(lambda r: f"{r['isbn']}_{r['order']}", axis=1)

    tags_by_id = {}
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                obj = json.loads(line)
                if obj.get("ok"):
                    tags_by_id[obj["row_id"]] = obj
            except json.JSONDecodeError:
                continue

    def get_tag(rid, key, join=False):
        v = tags_by_id.get(rid, {}).get(key)
        if join and isinstance(v, list):
            return ",".join(v)
        return v

    df['세계관'] = df['row_id'].map(lambda x: get_tag(x, '세계관'))
    df['서사형'] = df['row_id'].map(lambda x: get_tag(x, '서사형', join=True))
    df['정서']  = df['row_id'].map(lambda x: get_tag(x, '정서', join=True))
    df['한줄요약'] = df['row_id'].map(lambda x: get_tag(x, '한줄요약'))

    df_tagged = df.dropna(subset=['세계관']).reset_index(drop=True)
    df_tagged.to_csv(output_csv, index=False)
    print(f"\n[MERGE] {output_csv} ({len(df_tagged)} rows)")

    print("\n[worldview distribution]")
    print(df_tagged['세계관'].value_counts())

    print("\n[narrative-type distribution]")
    flat = [t for s in df_tagged['서사형'].dropna() for t in s.split(',') if t]
    print(pd.Series(flat).value_counts())

    print("\n[emotion distribution]")
    flat = [t for s in df_tagged['정서'].dropna() for t in s.split(',') if t]
    print(pd.Series(flat).value_counts())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sample', action='store_true', help='Sample 50 documents only')
    parser.add_argument('--resume', action='store_true', help='Resume from partial run')
    parser.add_argument('--merge', action='store_true', help='Merge jsonl into csv only')
    args = parser.parse_args()

    if args.merge:
        merge_to_csv(INPUT_CSV, OUTPUT_JSONL, OUTPUT_CSV)
        return

    df = pd.read_csv(INPUT_CSV)
    df['row_id'] = df.apply(lambda r: f"{r['isbn']}_{r['order']}", axis=1)

    if args.sample:
        df = df.sample(50, random_state=42).reset_index(drop=True)
        print("[SAMPLE MODE] 50 documents")
        run_tagging(df, SAMPLE_JSONL, resume=False)
        print_sample_results(SAMPLE_JSONL, df)
    else:
        run_tagging(df, OUTPUT_JSONL, resume=args.resume)
        merge_to_csv(INPUT_CSV, OUTPUT_JSONL, OUTPUT_CSV)


if __name__ == "__main__":
    main()

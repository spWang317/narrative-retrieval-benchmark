"""
Add five-act Freytag fields (발단/상승/절정/하강/결말) to the base-tagged
data via the Solar API.

Freytag's pyramid (1863):
- Exposition (발단)
- Rising Action (상승)
- Climax (절정)
- Falling Action (하강)
- Denouement (결말)
"""
import os
import json
import time
import argparse
import pandas as pd
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from dotenv import load_dotenv
load_dotenv(override=True)

INPUT_CSV = "data/processed/data_tagged.csv"
OUTPUT_CSV = "data/processed/data_freytag_tagged.csv"
OUTPUT_JSONL = "data/processed/freytag_tagged.jsonl"
MODEL = "solar-pro2"
MAX_WORKERS = 1
MAX_RETRIES = 3
MAX_TEXT_LEN = 7500  # Matches Solar embedding context (~4k tokens / ~7.5k Korean chars).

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


def get_client():
    return OpenAI(
        api_key=os.environ["UPSTAGE_API_KEY"],
        base_url="https://api.upstage.ai/v1"
    )


def extract_json(text):
    text = text.strip()
    if text.startswith("```"):
        lines = text.split('\n')
        text = '\n'.join(l for l in lines if not l.startswith("```"))
    start = text.find('{')
    end = text.rfind('}')
    if start == -1 or end == -1:
        return None
    return text[start:end+1]


def freytag_tag_one(client, row):
    time.sleep(0.5)  # Rate-limit guard.
    text = str(row.get("text", ""))[:MAX_TEXT_LEN]
    if not text.strip():
        return {"ok": False, "error": "empty text"}

    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                max_tokens=800,
                temperature=0.2,
                messages=[{
                    "role": "user",
                    "content": FREYTAG_PROMPT.format(text=text)
                }],
                response_format={"type": "json_object"}
            )
            raw = response.choices[0].message.content
            json_str = extract_json(raw)
            if not json_str:
                last_err = "JSON extraction failed"
                continue
            data = json.loads(json_str)
            required = ["발단", "상승", "절정", "하강", "결말"]
            ok = True
            for key in required:
                if key not in data or not isinstance(data[key], str) or len(data[key].strip()) < 3:
                    last_err = f"{key} missing or too short"
                    ok = False
                    break
            if ok:
                return {"ok": True, "data": data}
        except Exception as e:
            err = str(e)
            last_err = err
            if "429" in err:
                time.sleep(2 ** attempt)
                continue
            break
    return {"ok": False, "error": last_err}


def load_existing(jsonl_path):
    """Treat only ok=True entries as done; failures will be retried."""
    done = {}
    if os.path.exists(jsonl_path):
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    if obj.get("ok"):
                        done[obj["id"]] = obj
                except:
                    pass
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sample', type=int, default=None,
                        help='Sample size for a pilot run (None = full corpus)')
    parser.add_argument('--input', default=INPUT_CSV)
    parser.add_argument('--output_csv', default=OUTPUT_CSV)
    parser.add_argument('--output_jsonl', default=OUTPUT_JSONL)
    args = parser.parse_args()
    
    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
    
    df = pd.read_csv(args.input)
    print(f"[Load] {len(df)} rows")

    if args.sample:
        # Pilot mode: take the first N rows only.
        df = df.head(args.sample).reset_index(drop=True)
        print(f"[Pilot] processing {args.sample} rows")

    done = load_existing(args.output_jsonl)
    print(f"[Resume] already completed: {len(done)}")

    df["_id"] = df.apply(lambda r: f"{r['isbn']}_{r['order']}", axis=1)
    todo = df[~df["_id"].isin(done.keys())]
    print(f"[Target] new: {len(todo)}")

    if len(todo) > 0:
        client = get_client()
        f = open(args.output_jsonl, 'a', encoding='utf-8')

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {
                executor.submit(freytag_tag_one, client, row): row["_id"]
                for _, row in todo.iterrows()
            }
            success, fail = 0, 0
            for future in tqdm(as_completed(futures), total=len(futures)):
                _id = futures[future]
                result = future.result()
                entry = {"id": _id, **result}
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                f.flush()
                if result["ok"]:
                    success += 1
                else:
                    fail += 1
        f.close()
        print(f"\n[Done] success {success} / failed {fail}")

    # Merge into csv
    print("\n[Merge] writing csv")
    done = load_existing(args.output_jsonl)
    cols = {"발단": [], "상승": [], "절정": [], "하강": [], "결말": []}
    for _, row in df.iterrows():
        entry = done.get(row["_id"])
        if entry and entry.get("ok"):
            d = entry["data"]
            for k in cols.keys():
                cols[k].append(d.get(k, ""))
        else:
            for k in cols.keys():
                cols[k].append("")

    for k, v in cols.items():
        df[k] = v
    df.drop(columns=["_id"], inplace=True)
    df.to_csv(args.output_csv, index=False)

    non_empty = sum(1 for t in cols["발단"] if t)
    print(f"[Save] {args.output_csv}")
    print(f"[Quality] Freytag-filled documents: {non_empty}/{len(df)}")


if __name__ == "__main__":
    main()

"""
Add a flat (unstructured) prose summary field to the base-tagged data
via the Solar API. Serves as the length-matched control for the Freytag
and giseungjeongyeol structured summaries.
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
OUTPUT_CSV = "data/processed/data_flat_tagged.csv"
OUTPUT_JSONL = "data/processed/flat_tagged.jsonl"
MODEL = "solar-pro2"
MAX_WORKERS = 1
MAX_RETRIES = 3
MAX_TEXT_LEN = 7500

FLAT_PROMPT = """다음 초단편소설 본문을 **구조 없는 연속 서술**로 요약해 JSON으로 출력하세요.

=== 본문 ===
{text}

=== 출력 규칙 ===

중요: 이 요약은 '5막'이나 '기승전결' 같은 서사 구조로 분할하지 않습니다.
사건, 인물 감정, 갈등, 결말을 **하나의 자연스러운 문단 서술**로 풀어내세요.

주의사항:
1. 구조적 분할 절대 금지 (번호 매기기, 단계 이름 사용 금지)
2. 하나의 연속된 문단으로 약 250-300자 분량
3. 시간순으로 자연스럽게 흐르도록
4. 구체적 장면과 인물 행동 위주, 해석이 아닌 사실 묘사

=== 예시 ===
{{"summary": "장마철 집에만 있던 주인공이 소설책을 펼친다. 전날 친구 모임에서 만난 친구들 근황이 떠오르는데 다들 승진과 결혼, 유학으로 변해 있었다. 특히 미혼인 자신만 아이 이야기에 끼지 못했던 소외감이 사무친다. 자신만 꿈을 잊고 살았음을 깨닫고, 휴대전화 연락처를 열어 천천히 내려보기 시작한다."}}

=== 출력 형식 (JSON만) ===
{{"summary": "..."}}

JSON만 출력하세요. 다른 설명 금지. 구조적 분할 금지.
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


def flat_tag_one(client, row):
    time.sleep(0.5)  # Rate-limit guard.
    text = str(row.get("text", ""))[:MAX_TEXT_LEN]
    if not text.strip():
        return {"ok": False, "error": "empty text"}

    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                max_tokens=600,
                temperature=0.2,
                messages=[{
                    "role": "user",
                    "content": FLAT_PROMPT.format(text=text)
                }],
                response_format={"type": "json_object"}
            )
            raw = response.choices[0].message.content
            json_str = extract_json(raw)
            if not json_str:
                last_err = "JSON extraction failed"
                continue
            data = json.loads(json_str)

            # Validate
            if "summary" not in data or not isinstance(data["summary"], str):
                last_err = "summary field missing"
                continue

            summary = data["summary"].strip()
            if len(summary) < 50:
                last_err = f"summary too short ({len(summary)} chars)"
                continue
            if len(summary) > 500:
                last_err = f"summary too long ({len(summary)} chars)"
                continue

            # Reject any explicit structural split (heuristic).
            structural_markers = ["발단:", "상승:", "절정:", "하강:", "결말:",
                                  "기:", "승:", "전:", "결:",
                                  "1.", "2.", "3.", "4.", "5.",
                                  "첫째", "둘째", "셋째"]
            if any(marker in summary for marker in structural_markers):
                last_err = "structural split detected"
                continue
            
            return {"ok": True, "data": {"summary": summary}}
        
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
    parser.add_argument('--sample', type=int, default=None)
    parser.add_argument('--input', default=INPUT_CSV)
    parser.add_argument('--output_csv', default=OUTPUT_CSV)
    parser.add_argument('--output_jsonl', default=OUTPUT_JSONL)
    args = parser.parse_args()
    
    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
    
    df = pd.read_csv(args.input)
    print(f"[Load] {len(df)} rows")

    if args.sample:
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
                executor.submit(flat_tag_one, client, row): row["_id"]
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
    summaries = []
    for _, row in df.iterrows():
        entry = done.get(row["_id"])
        if entry and entry.get("ok"):
            summaries.append(entry["data"]["summary"])
        else:
            summaries.append("")

    df["flat_summary"] = summaries
    df.drop(columns=["_id"], inplace=True)
    df.to_csv(args.output_csv, index=False)

    non_empty = sum(1 for s in summaries if s)
    avg_len = sum(len(s) for s in summaries if s) / max(non_empty, 1)
    print(f"[Save] {args.output_csv}")
    print(f"[Quality] flat-summary-filled documents: {non_empty}/{len(df)}")
    print(f"[Quality] mean length: {avg_len:.0f} chars")


if __name__ == "__main__":
    main()

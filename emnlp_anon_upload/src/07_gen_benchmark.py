"""
Benchmark query generation via GPT-4o.

Generates 100 naturalistic Korean reader queries in four batches of 25
with explicit specificity and category stratification.
"""

import os
import json
import argparse
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv(override=True)

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
MODEL = "gpt-4o-2024-11-20"

# ============================================================
# Style reference examples (passed into the GPT-4o prompt as anchors)
# ============================================================

STYLE_EXAMPLES = """
[자연스러운 한국어 쿼리 스타일 예시]

구어체 / 심리 상태:
- "요즘 무기력하고 퇴근하고 집에만 있어"
- "아무도 날 이해 못 하는 것 같은 기분"
- "친구랑 멀어진 기분"

요청형:
- "직장에서 스트레스 받아서 쉬어갈 만한 글"
- "따뜻하고 잔잔한 이야기"
- "오랜만에 웃을 수 있는 짧은 이야기"

극단적 짧음:
- "쓸쓸한 거"

긴 문어체 (필요시):
- "반복되는 일상 속에서 의미를 찾지 못하고 공허함을 느끼는 사람의 이야기"
- "예전에 알던 사람을 우연히 마주치는 장면이 나오는 이야기"

상황 묘사:
- "이별 후에 혼자 지내는 이야기"
- "묘하게 불안한 일상 이야기"
- "별거 아닌 일에서 뭔가 깨닫는 이야기"
- "부당한 상황에 맞서는 통쾌한 이야기"
- "답답한 사람한테 한 방 먹이는 얘기"

관계 중심:
- "연인 사이의 미묘한 감정"
- "가족이랑 시간 보내고 싶은 기분이 드는 글"
- "학창시절이 그리워지는 이야기"

환상:
- "마법 같은 일이 일어나는 따뜻한 이야기"
- "현실에서는 일어나지 않을 법한 이상한 사건"
"""

# ============================================================
# Design specification (passed into the GPT-4o prompt)
# ============================================================

DESIGN_SPEC = """
[구체성 분포]

- High specificity (구체적 상황/관계/정서 포함):
  특징: 명확한 상황·인물·정서·갈등 구조. 문장이 길거나 짧을 수 있음.
  예: "예전에 알던 사람을 우연히 마주치는 장면이 나오는 이야기"
  예: "이별 후에 혼자 지내는 이야기"

- Medium specificity (정서/주제 중심, 상황 유연):
  특징: 정서나 분위기는 있지만 상황은 열려 있음.
  예: "쓸쓸한 거"
  예: "묘하게 불안한 일상"

- Low specificity (매우 포괄/주관적):
  특징: 기준이 모호하거나 매우 넓음.
  예: "오랜만에 웃을 수 있는 짧은 이야기"
  예: "기분 좋아지는 글"

[카테고리]
- 정서: 고독/그리움/온기 등 특정 정서 중심 ("쓸쓸한 거")
- 서사: 깨달음/회상/변화 등 서사 구조 변별 ("문득 깨닫게 되는 결말")
- 복합: 인물+정서+갈등 복합 ("친구랑 멀어진 기분")
- 비정형: 구어체/요청형 ("뭐 좀 읽을 거 없나")

[Expected 태그 스키마]
{
  "정서": {"include_any": [태그들]} 또는 null,
  "세계관": "일상" / "환상" / null,
  "서사형": {"include_any": [태그들]} 또는 null
}

[중요] 정서/서사형 태그는 반드시 아래 closed vocabulary 내에서만 선택.
이 vocab 은 §3.2 의 document tagging 과 동일 (editor consultation 기반).

사용 가능 정서 태그 (반드시 이 10개 중에서만, 최대 2개):
고독, 그리움, 무기력, 불안, 온기, 설렘, 상실, 유머, 분노, 평온

사용 가능 서사형 태그 (반드시 이 6개 중에서만, 최대 2개):
깨달음, 관계, 균열, 회상, 변화, 대결
"""

# ============================================================
# Strict rules section of the prompt
# ============================================================

RULES = """
[필수 규칙]

1. 어미 다양화 (핵심):
   - "~이야기"로 끝나는 쿼리는 20개 중 최대 6개 (30%)
   - 다른 어미 다양하게 사용:
     - "~기분" / "~느낌" / "~거" / "~글" / "~얘기"
     - "~추천해줘" / "~읽고 싶어요" / "~뭐 없나"
     - 체언 마무리 ("쓸쓸한 거")
     - 구어체 서술 ("요즘 ~해")

2. 자연스러운 한국어:
   - 구어체 허용 (오히려 장려)
   - 문어체 남용 금지
   - 한자어 남용 금지

3. 의미 중복 금지:
   - 20개 모두 의미적으로 서로 다른 의도
   - 유사 주제라도 다른 각도/상황

4. 금지:
   - 작가명, 작품명, 장르 메타 질문
   - 단순 1-2어절 ("슬픔", "사랑") - 요청문/서술문 형태로
   - 영어/외래어 남용

5. Expected 태그:
   - 쿼리 의도와 정확히 매치
   - 억지 태그 금지 (애매하면 null)
   - include_any는 1-2개 태그 (doc tagging 의 max 2 와 일치)
"""

# ============================================================
# Pilot prompt (20-query warm-up batch)
# ============================================================

PILOT_PROMPT = f"""당신은 한국 초단편 소설 큐레이션 시스템을 위한 벤치마크 쿼리를 작성합니다.

{STYLE_EXAMPLES}

{DESIGN_SPEC}

{RULES}

[작업] 위 설계·규칙·스타일을 준수하여 정확히 20개 쿼리 생성.

[20개 분포 엄수]
- 구체성: high 12개, medium 6개, low 2개
- 세계관: 일상 17개, 환상 3개
- 카테고리: 정서 6개, 서사 6개, 복합 4개, 비정형 4개

[어미 분포 예상 (참고)]
- ~이야기: 최대 6개
- ~기분/~느낌/~거/~글: 4-6개
- 요청형 (~추천해, ~읽고싶어요, ~없나): 4-6개
- 서술 문장 ("요즘 ~해"): 3-4개
- 기타 자유: 나머지

[출력 형식]
"queries" 키를 가진 JSON 객체:

{{
  "queries": [
    {{
      "id": "pilot_001",
      "query": "...",
      "specificity": "high" | "medium" | "low",
      "category": "정서" | "서사" | "복합" | "비정형",
      "length_chars": 실제 쿼리 글자수(공백포함),
      "expected": {{
        "정서": {{"include_any": [태그]}} 또는 null,
        "세계관": "일상" / "환상" / null,
        "서사형": {{"include_any": [태그]}} 또는 null
      }},
      "rationale": "이 쿼리 의도 한 줄 설명"
    }},
    ...20개
  ]
}}

정확히 20개. 분포 엄수. 다양한 어미. JSON만 출력."""

# ============================================================
# Full 100-query prompt (single-shot variant)
# ============================================================

FULL_MAIN_PROMPT = f"""당신은 한국 초단편 소설 큐레이션 시스템을 위한 벤치마크 쿼리를 작성합니다.

{STYLE_EXAMPLES}

{DESIGN_SPEC}

{RULES}

[작업] 위 설계·규칙·스타일을 준수하여 정확히 100개 쿼리 생성.

[100개 분포 엄수]
- 구체성: high 60개, medium 30개, low 10개
- 세계관: 일상 85개, 환상 15개
- 카테고리: 정서 30개, 서사 30개, 복합 20개, 비정형 20개
- 길이: 3-10자 10개, 11-20자 30개, 21-40자 35개, 41-70자 20개, 71-100자 5개

[어미 다양화]
- "~이야기" 최대 25개 (전체 25%)
- 나머지 75개는 다양한 어미 사용

[출력 형식]
"queries" 키를 가진 JSON 객체. id는 main_001~main_100.
Pilot과 동일한 스키마.

정확히 100개. JSON만."""

# ============================================================
# Robustness paraphrase prompt
# ============================================================

ROBUSTNESS_PROMPT_TEMPLATE = """아래 10개 anchor 쿼리 각각에 대해 3개의 paraphrase 생성.

[원칙]
- 의도는 정확히 동일
- 표현/길이/말투는 다르게 (한국어 자연스러움 유지)
- 동일 expected 태그 유지

[Anchors]
{anchors}

[출력 형식]
"paraphrases" 키를 가진 JSON 객체. 총 30개.

{{
  "paraphrases": [
    {{
      "id": "para_main_xxx_v1",
      "anchor_id": "main_xxx",
      "query": "...",
      "variant": 1,
      "expected": anchor와 동일
    }},
    ...
  ]
}}

정확히 30개. JSON만."""


# ============================================================
# Closed vocabulary (must match §3.2 document tagging)
# ============================================================

ALLOWED_EMOTIONS = {
    "고독", "그리움", "무기력", "불안", "온기",
    "설렘", "상실", "유머", "분노", "평온",
}
ALLOWED_NARRATIVES = {
    "깨달음", "관계", "균열", "회상", "변화", "대결",
}
ALLOWED_WORLDVIEWS = {"일상", "환상"}


def sanitize_expected(expected):
    """Drop tags outside the closed vocabulary; keep order, dedupe.
    Returns (sanitized_expected, list_of_dropped_tags).
    """
    if not isinstance(expected, dict):
        return {"정서": None, "세계관": None, "서사형": None}, []

    dropped = []

    def _filter_list(tag_list, allowed, axis):
        if not isinstance(tag_list, list):
            return None
        kept = []
        seen = set()
        for t in tag_list:
            if not isinstance(t, str):
                continue
            t = t.strip()
            if t in allowed and t not in seen:
                kept.append(t)
                seen.add(t)
            elif t and t not in allowed:
                dropped.append((axis, t))
        return kept if kept else None

    out = {"정서": None, "세계관": None, "서사형": None}

    e = expected.get("정서")
    if isinstance(e, dict):
        kept = _filter_list(e.get("include_any"), ALLOWED_EMOTIONS, "정서")
        out["정서"] = {"include_any": kept} if kept else None

    n = expected.get("서사형")
    if isinstance(n, dict):
        kept = _filter_list(n.get("include_any"), ALLOWED_NARRATIVES, "서사형")
        out["서사형"] = {"include_any": kept} if kept else None

    w = expected.get("세계관")
    if isinstance(w, str) and w.strip() in ALLOWED_WORLDVIEWS:
        out["세계관"] = w.strip()

    return out, dropped


# ============================================================
# Driver functions
# ============================================================

def _call_gpt(prompt, max_tokens=16000, temperature=0.7):
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a Korean literary curator. Output only valid JSON."},
            {"role": "user", "content": prompt}
        ],
        response_format={"type": "json_object"},
        temperature=temperature,
        max_tokens=max_tokens
    )
    return json.loads(resp.choices[0].message.content)


def gen_pilot(outpath):
    print(f"[Pilot] Generating 20 queries with improved prompt...")
    data = _call_gpt(PILOT_PROMPT, max_tokens=8000, temperature=0.8)
    queries = data.get("queries", [])

    # Sanitize expected to closed 10+6+2 vocabulary.
    all_dropped = []
    for q in queries:
        sanitized, dropped = sanitize_expected(q.get('expected') or {})
        q['expected'] = sanitized
        if dropped:
            all_dropped.extend([(q.get('id', '?'), axis, t) for axis, t in dropped])
    if all_dropped:
        print(f"  [Sanitize] dropped {len(all_dropped)} out-of-vocab tags:")
        for qid, axis, t in all_dropped[:10]:
            print(f"    - {qid} {axis}: {t!r}")

    with open(outpath, 'w', encoding='utf-8') as f:
        json.dump(queries, f, ensure_ascii=False, indent=2)

    print(f"[Pilot] Saved {len(queries)} queries to {outpath}")
    return queries


def gen_full_main(outpath):
    """100개를 25개씩 4번 나눠 생성 (메타 강제 포함)"""
    
    BATCH_SPECS = [
        # id_start, count, spec_dist, cat_dist, world_dist
        (1,   25, {"high":15,"medium":7,"low":3},  {"정서":8,"서사":8,"복합":5,"비정형":4},  {"일상":22,"환상":3}),
        (26,  25, {"high":15,"medium":7,"low":3},  {"정서":8,"서사":8,"복합":5,"비정형":4},  {"일상":21,"환상":4}),
        (51,  25, {"high":15,"medium":8,"low":2},  {"정서":7,"서사":7,"복합":5,"비정형":6},  {"일상":21,"환상":4}),
        (76,  25, {"high":15,"medium":8,"low":2},  {"정서":7,"서사":7,"복합":5,"비정형":6},  {"일상":21,"환상":4}),
    ]
    
    all_queries = []
    
    for batch_num, (start_id, count, spec_d, cat_d, world_d) in enumerate(BATCH_SPECS, start=1):
        print(f"[Batch {batch_num}/4] {count} queries (id start={start_id})...")
        
        batch_prompt = f"""당신은 한국 초단편 소설 큐레이션 벤치마크 쿼리를 작성합니다.

{STYLE_EXAMPLES}

{DESIGN_SPEC}

{RULES}

[작업] 정확히 {count}개 쿼리 생성.

[분포 엄수 - 필수]
- 구체성: high {spec_d['high']}개, medium {spec_d['medium']}개, low {spec_d['low']}개
- 카테고리: 정서 {cat_d['정서']}개, 서사 {cat_d['서사']}개, 복합 {cat_d['복합']}개, 비정형 {cat_d['비정형']}개
- 세계관: 일상 {world_d['일상']}개, 환상 {world_d['환상']}개

[어미 다양화]
- "~이야기" 최대 {max(1, count // 4)}개
- 나머지는 다양한 어미

[CRITICAL - 모든 쿼리는 반드시 이 필드를 모두 포함]
{{
  "id": "main_XXX",
  "query": "...",
  "specificity": "high" | "medium" | "low",
  "category": "정서" | "서사" | "복합" | "비정형",
  "length_chars": 정수,
  "expected": {{
    "정서": {{"include_any": [태그들]}} 또는 null,
    "세계관": "일상" 또는 "환상" 또는 null,
    "서사형": {{"include_any": [태그들]}} 또는 null
  }},
  "rationale": "의도 한 줄"
}}

[출력] "queries" 키를 가진 JSON 객체:
{{
  "queries": [
    {{위 스키마의 전체 필드를 모두 채운 객체}},
    ... 정확히 {count}개
  ]
}}

id는 main_{start_id:03d}부터 main_{start_id + count - 1:03d}까지.
specificity, category, expected 필드를 절대 누락하지 마세요.
JSON만 출력."""
        
        data = _call_gpt(batch_prompt, max_tokens=10000, temperature=0.8)
        queries = data.get("queries", [])
        
        # Validate, sanitize closed-vocab compliance, and fill missing fields.
        valid_count = 0
        all_dropped_tags = []
        for q in queries:
            if not q.get('specificity'):
                q['specificity'] = 'medium'  # fallback
            if not q.get('category'):
                q['category'] = '정서'  # fallback
            if 'length_chars' not in q or not q.get('length_chars'):
                q['length_chars'] = len(q.get('query', ''))
            # Sanitize expected to closed 10+6+2 vocabulary; record drops.
            sanitized, dropped = sanitize_expected(q.get('expected') or {})
            q['expected'] = sanitized
            if dropped:
                all_dropped_tags.extend([(q.get('id', '?'), axis, t) for axis, t in dropped])
            if q.get('specificity') and q.get('category') and q.get('expected'):
                valid_count += 1

        print(f"  Got {len(queries)} queries, {valid_count} valid")
        if all_dropped_tags:
            print(f"  [Sanitize] dropped {len(all_dropped_tags)} out-of-vocab tags:")
            for qid, axis, t in all_dropped_tags[:10]:
                print(f"    - {qid} {axis}: {t!r}")
            if len(all_dropped_tags) > 10:
                print(f"    ... +{len(all_dropped_tags) - 10} more")
        all_queries.extend(queries)
    
    # Reassign sequential IDs
    for i, q in enumerate(all_queries, start=1):
        q["id"] = f"main_{i:03d}"
    
    with open(outpath, 'w', encoding='utf-8') as f:
        json.dump(all_queries, f, ensure_ascii=False, indent=2)
    
    print(f"[Full] Saved {len(all_queries)} main queries to {outpath}")
    return all_queries


def gen_robustness(main_queries_path, outpath):
    with open(main_queries_path, 'r', encoding='utf-8') as f:
        main = json.load(f)
    
    high = [q for q in main if q.get('specificity') == 'high'][:6]
    med = [q for q in main if q.get('specificity') == 'medium'][:3]
    low = [q for q in main if q.get('specificity') == 'low'][:1]
    anchors = high + med + low
    
    anchor_text = "\n".join([
        f"- id={q['id']}, query=\"{q['query']}\", expected={json.dumps(q['expected'], ensure_ascii=False)}"
        for q in anchors
    ])
    
    print(f"[Robust] Generating paraphrases for {len(anchors)} anchors...")
    prompt = ROBUSTNESS_PROMPT_TEMPLATE.format(anchors=anchor_text)
    data = _call_gpt(prompt, max_tokens=6000, temperature=0.9)
    paraphrases = data.get("paraphrases", [])
    
    with open(outpath, 'w', encoding='utf-8') as f:
        json.dump(paraphrases, f, ensure_ascii=False, indent=2)
    
    print(f"[Robust] Saved {len(paraphrases)} paraphrases to {outpath}")
    return paraphrases


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['pilot', 'full'], required=True)
    parser.add_argument('--out_dir', default='benchmark/')
    args = parser.parse_args()
    
    os.makedirs(args.out_dir, exist_ok=True)
    
    if args.mode == 'pilot':
        gen_pilot(os.path.join(args.out_dir, 'benchmark_pilot_20.json'))
    
    elif args.mode == 'full':
        main_path = os.path.join(args.out_dir, 'benchmark_main_100.json')
        robust_path = os.path.join(args.out_dir, 'benchmark_robust_30.json')
        
        gen_full_main(main_path)
        gen_robustness(main_path, robust_path)

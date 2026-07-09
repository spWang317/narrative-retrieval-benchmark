"""
Claude relevance judge over the top-3 of every (query, condition) pair.

Per system: 91 queries x 5 conditions x top-3 = 1,365 Claude calls.
Approximate cost: ~$2.50 per system; runtime ~30-45 minutes.
"""

import os
import json
import argparse
import time
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict

from tqdm import tqdm
from dotenv import load_dotenv
load_dotenv('.env', override=True)

import anthropic
import pandas as pd

CLAUDE_MODEL = "claude-sonnet-4-5"
MAX_WORKERS = 5
MAX_RETRIES = 3
TOP_K_TO_JUDGE = 3
CONDITIONS = ['A', 'B', 'C', 'D', 'E']


JUDGE_PROMPT = """다음은 한국 초단편 소설 검색 시스템의 결과입니다.
사용자 쿼리에 대해 검색된 작품이 얼마나 적합한지 평가해주세요.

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
다음 세 측면을 종합해 1-10점으로 평가:
1. **정서적 적합성** (쿼리가 요구하는 감정/분위기와 얼마나 맞는가)
2. **주제적 관련성** (쿼리의 주제/상황과 얼마나 맞는가)
3. **사용자 만족도** (실제 사용자가 이 작품을 받으면 만족할까)

점수 가이드:
- 10: 완벽하게 적합
- 8-9: 매우 적합
- 6-7: 관련 있음
- 4-5: 약하게 관련
- 2-3: 거의 관련 없음
- 1: 전혀 관련 없음

=== 출력 형식 (JSON만) ===
{{
  "score": 정수 1-10,
  "reasoning": "한 문장 근거",
  "confidence": "high" | "medium" | "low"
}}

JSON만 출력."""


_claude_client = None
def get_claude():
    global _claude_client
    if _claude_client is None:
        _claude_client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    return _claude_client


def judge_with_claude(query, candidate):
    client = get_claude()
    prompt = JUDGE_PROMPT.format(
        query=query,
        title=candidate.get('제목', ''),
        author=candidate.get('작가', ''),
        summary=candidate.get('한줄요약', ''),
        emotion=candidate.get('정서', ''),
        worldview=candidate.get('세계관', ''),
        narrative=candidate.get('서사형', ''),
    )
    
    for attempt in range(MAX_RETRIES):
        try:
            response = client.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=300,
                messages=[{"role": "user", "content": prompt}],
            )
            text = response.content[0].text.strip()
            
            if text.startswith("```"):
                text = '\n'.join(l for l in text.split('\n') if not l.startswith("```"))
            start = text.find('{')
            end = text.rfind('}')
            if start == -1 or end == -1:
                continue
            data = json.loads(text[start:end+1])
            
            if 'score' in data and isinstance(data['score'], (int, float)):
                return {
                    "ok": True,
                    "score": int(data['score']),
                    "reasoning": data.get('reasoning', ''),
                    "confidence": data.get('confidence', 'medium'),
                }
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
                continue
            return {"ok": False, "error": str(e)[:200]}
    
    return {"ok": False, "error": "parse failed"}


def load_doc_metadata(data_path='data/processed/data_giseungjeongyeol_tagged.csv'):
    df = pd.read_csv(data_path)
    df['_id'] = df.apply(lambda r: f"{r['isbn']}_{r['order']}", axis=1)
    
    result = {}
    for _, row in df.iterrows():
        result[row['_id']] = {
            '제목': str(row.get('title', '')),
            '작가': str(row.get('작가', '')),
            '세계관': str(row.get('세계관', '')),
            '서사형': str(row.get('서사형', '')) if not pd.isna(row.get('서사형')) else '',
            '정서': str(row.get('정서', '')) if not pd.isna(row.get('정서')) else '',
            '한줄요약': str(row.get('한줄요약', '')),
        }
    return result


def judge_single_task(task):
    query, cand_meta, query_id, cond, rank = task
    result = judge_with_claude(query, cand_meta)
    return {
        'query_id': query_id,
        'condition': cond,
        'rank': rank,
        'judge': 'claude',
        'doc_id': cand_meta.get('_id', ''),
        'doc_title': cand_meta.get('제목', ''),
        **result,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--retrieval_results', required=True)
    parser.add_argument('--data_csv',
                        default='data/processed/data_giseungjeongyeol_tagged.csv')
    parser.add_argument('--out_dir', default='results/')
    parser.add_argument('--tag', default='judge')
    parser.add_argument('--top_k', type=int, default=TOP_K_TO_JUDGE)
    parser.add_argument('--max_workers', type=int, default=MAX_WORKERS)
    parser.add_argument('--conditions', default='A,B,C,D,E')
    parser.add_argument('--limit', type=int, default=None)
    args = parser.parse_args()
    
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"[Load] retrieval: {args.retrieval_results}")
    with open(args.retrieval_results, 'r', encoding='utf-8') as f:
        retrieval_data = json.load(f)
    results = retrieval_data['results']
    
    if args.limit:
        results = results[:args.limit]
        print(f"  Limit: {len(results)} queries")
    else:
        print(f"  {len(results)} queries")
    
    print(f"[Load] doc metadata")
    doc_meta = load_doc_metadata(args.data_csv)
    print(f"  {len(doc_meta)} docs")
    
    conditions = [c.strip() for c in args.conditions.split(',')]
    
    tasks = []
    for r in results:
        query_id = r['query_id']
        query_text = r['query']
        for cond in conditions:
            if cond not in r['condition_results']:
                continue
            top_ids = r['condition_results'][cond]['top10_ids'][:args.top_k]
            for rank, doc_id in enumerate(top_ids):
                if doc_id not in doc_meta:
                    continue
                cand_meta = {**doc_meta[doc_id], '_id': doc_id}
                tasks.append((
                    query_text, cand_meta,
                    query_id, cond, rank + 1
                ))
    
    print(f"\n[Tasks] {len(tasks)} Claude calls")
    print(f"  = {len(results)} queries × {len(conditions)} conds × {args.top_k} top")
    est_cost = len(tasks) * 0.002
    print(f"  Estimated cost: ~${est_cost:.2f}")
    
    print(f"\n[Judging] workers={args.max_workers}")
    all_judgments = []
    failures = []
    
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {executor.submit(judge_single_task, t): t for t in tasks}
        for future in tqdm(as_completed(futures), total=len(futures)):
            result = future.result()
            if result.get('ok'):
                all_judgments.append(result)
            else:
                failures.append(result)
    
    print(f"\n[Done] {len(all_judgments)} OK / {len(failures)} failed")
    if failures[:3]:
        print(f"Sample failures: {failures[:3]}")
    
    # Summary
    by_cond = defaultdict(list)
    for j in all_judgments:
        if j.get('score') is not None:
            by_cond[j['condition']].append(j['score'])
    
    print(f"\n{'='*60}")
    print(f"Average Claude Score (1-10)")
    print('='*60)
    print(f"{'Cond':<12} {'Mean':<10} {'Std':<10} {'n':<6}")
    print('-'*50)
    
    import numpy as np
    cond_names = {'A': 'A (full)', 'B': 'B (terse)', 'C': 'C (flat)',
                  'D': 'D (Freytag)', 'E': 'E (giseung)'}
    for cond in conditions:
        scores = by_cond.get(cond, [])
        if scores:
            print(f"{cond_names[cond]:<12} {np.mean(scores):<10.3f} {np.std(scores):<10.3f} {len(scores):<6}")
    
    # Save
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(args.out_dir, f"judge_{args.tag}_{timestamp}.json")
    output = {
        "tag": args.tag,
        "timestamp": timestamp,
        "source_retrieval": args.retrieval_results,
        "top_k": args.top_k,
        "judges": ["claude"],
        "model": CLAUDE_MODEL,
        "n_queries": len(results),
        "n_judgments": len(all_judgments),
        "n_failures": len(failures),
        "judgments": all_judgments,
        "failures": failures[:50],
    }
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n[Save] {out_path}")


if __name__ == "__main__":
    main()

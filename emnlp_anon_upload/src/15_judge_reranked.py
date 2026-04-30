"""
15_judge_reranked.py — Claude judge on reranked top-3, reusing existing judgments.

For each (system, query, condition, rank) in the reranked top-3:
  1. If we already have a judgment in the original judge file → reuse
  2. Otherwise, call Claude API (same prompt as 11_llm_judge.py)

This minimizes API cost: only new candidates surfaced by the reranker
require fresh judgments.

Usage:
  python src/15_judge_reranked.py
  python src/15_judge_reranked.py --system solar
  python src/15_judge_reranked.py --dry_run  # print API call count, no actual calls
"""

import os
import sys
import json
import argparse
import glob
import time
from pathlib import Path
from datetime import datetime

import pandas as pd
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv(override=True)


# ============================================================
# Constants (match 11_llm_judge.py)
# ============================================================

JUDGE_MODEL = "claude-sonnet-4-5"
JUDGE_MAX_TOKENS = 300
JUDGE_SYSTEM = "You are a helpful assistant."

CONDITIONS = ['A', 'B', 'C', 'D', 'E']
TOP_N = 3

# Paths
RERANKED_PATTERNS = {
    'solar': 'results/retrieval_solar_reranked_*.json',
    'e5':    'results/retrieval_e5_reranked_*.json',
    'bm25':  'results/retrieval_bm25_reranked_*.json',
}

ORIGINAL_JUDGE_PATTERNS = {
    'solar': 'results/judge_judge_full_n91_2*.json',     # not e5/bm25 suffix
    'e5':    'results/judge_judge_full_n91_e5_*.json',
    'bm25':  'results/judge_judge_full_n91_bm25_*.json',
}


# ============================================================
# Judge prompt (match Appendix B of paper)
# ============================================================

JUDGE_PROMPT_TEMPLATE = """다음은 한국 초단편 소설 검색 시스템의 결과입니다.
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


# ============================================================
# Helpers
# ============================================================

def load_doc_metadata(data_path='data/processed/data_giseungjeongyeol_tagged.csv'):
    """Load doc metadata matching 11_llm_judge.py exactly (same CSV, same keys)."""
    df = pd.read_csv(data_path)
    df['_id'] = df.apply(lambda r: f"{r['isbn']}_{r['order']}", axis=1)
    result = {}
    for _, row in df.iterrows():
        result[row['_id']] = {
            '제목': str(row.get('title', '')),
            '작가': str(row.get('작가', '')),
            '세계관': str(row.get('세계관', '')),
            '서사형': str(row.get('서사형', '')),
            '정서': str(row.get('정서', '')),
            '한줄요약': str(row.get('한줄요약', '')),
        }
    return result


def build_judgment_key(qid, cond, doc_id):
    """Unique key for judgment lookup (independent of rank)."""
    return f"{qid}|{cond}|{doc_id}"


def load_existing_judgments(judge_path):
    """Load original judge file, index by (qid, cond, doc_id)."""
    with open(judge_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    index = {}
    for j in data['judgments']:
        if not j.get('ok') or j.get('score') is None:
            continue
        key = build_judgment_key(j['query_id'], j['condition'], j['doc_id'])
        index[key] = j
    return index


def call_claude_judge(client, query, doc_meta, max_retries=3):
    """Single Claude API call. Matches 11_llm_judge.py call/parse logic."""
    prompt = JUDGE_PROMPT_TEMPLATE.format(
        query=query,
        title=doc_meta['제목'],
        author=doc_meta['작가'],
        summary=doc_meta['한줄요약'],
        emotion=doc_meta['정서'],
        worldview=doc_meta['세계관'],
        narrative=doc_meta['서사형'],
    )
    for attempt in range(max_retries):
        try:
            response = client.messages.create(
                model=JUDGE_MODEL,
                max_tokens=JUDGE_MAX_TOKENS,
                messages=[{"role": "user", "content": prompt}],
            )
            text = response.content[0].text.strip()

            # Strip markdown fences like 11_llm_judge.py
            if text.startswith("```"):
                text = '\n'.join(l for l in text.split('\n') if not l.startswith("```"))

            start = text.find('{')
            end = text.rfind('}')
            if start == -1 or end == -1:
                continue
            data = json.loads(text[start:end + 1])

            if 'score' in data and isinstance(data['score'], (int, float)):
                return {
                    "ok": True,
                    "score": int(data['score']),
                    "reasoning": data.get('reasoning', ''),
                    "confidence": data.get('confidence', 'medium'),
                }
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            return {"ok": False, "error": str(e)[:200]}

    return {"ok": False, "error": "parse failed"}


# ============================================================
# Per-system judge re-run
# ============================================================

def judge_reranked_system(system, reranked_path, original_judge_path,
                          doc_meta, client, output_path, dry_run=False):
    print(f"\n{'=' * 70}")
    print(f"[{system}] Judging reranked top-3")
    print(f"  reranked:     {reranked_path}")
    print(f"  orig judge:   {original_judge_path}")
    print('=' * 70)

    # Load reranked retrieval
    with open(reranked_path, 'r', encoding='utf-8') as f:
        reranked = json.load(f)

    # Load existing judgments
    existing = load_existing_judgments(original_judge_path)
    print(f"[Load] {len(existing)} existing judgments from original judge file")

    # Walk reranked top-3 → determine reuse vs new
    all_pairs = []  # list of (qid, query, cond, rank, doc_id, source)
    for q in reranked['results']:
        qid = q['query_id']
        query_text = q['query']
        for cond in CONDITIONS:
            if cond not in q['condition_results']:
                continue
            cr = q['condition_results'][cond]
            top3 = cr.get('reranked_top3_ids', [])
            for rank, doc_id in enumerate(top3[:TOP_N]):
                key = build_judgment_key(qid, cond, doc_id)
                source = 'reuse' if key in existing else 'new'
                all_pairs.append((qid, query_text, cond, rank + 1, doc_id, source))

    # Counts
    total = len(all_pairs)
    n_reuse = sum(1 for p in all_pairs if p[5] == 'reuse')
    n_new = sum(1 for p in all_pairs if p[5] == 'new')
    print(f"\n[Plan] {total} total pairs ({n_reuse} reuse / {n_new} new API calls)")
    if total > 0:
        print(f"  reuse rate: {100*n_reuse/total:.1f}%")

    if dry_run:
        print("[DRY-RUN] Skipping API calls.")
        return

    # Process: reuse or call API
    judgments = []
    failures = []
    new_call_count = 0
    start = time.time()
    for i, (qid, query_text, cond, rank, doc_id, source) in enumerate(all_pairs):
        if source == 'reuse':
            j = dict(existing[build_judgment_key(qid, cond, doc_id)])
            j['rank'] = rank  # update rank since reranked
            j['source'] = 'reused_from_original'
        else:
            if doc_id not in doc_meta:
                failures.append({'query_id': qid, 'condition': cond, 'rank': rank,
                                 'doc_id': doc_id, 'reason': 'doc_not_in_metadata'})
                continue
            result = call_claude_judge(client, query_text, doc_meta[doc_id])
            new_call_count += 1
            # Hardened failure detection:
            # call_claude_judge can return: success dict, {"ok": False, ...}, or None
            if (result is None
                    or not result.get("ok")
                    or result.get("score") is None
                    or not isinstance(result.get("score"), (int, float))):
                err = (result.get("error") if isinstance(result, dict) else "None returned")
                failures.append({'query_id': qid, 'condition': cond, 'rank': rank,
                                 'doc_id': doc_id, 'reason': f'api_or_parse_failure: {err}'})
                continue
            j = {
                'query_id': qid,
                'condition': cond,
                'rank': rank,
                'judge': 'claude',
                'doc_id': doc_id,
                'doc_title': doc_meta[doc_id]['제목'],
                'ok': True,
                'score': int(result['score']),
                'reasoning': result.get('reasoning', ''),
                'confidence': result.get('confidence', ''),
                'source': 'new_api_call',
            }

        judgments.append(j)

        # Progress
        if (i + 1) % 50 == 0:
            elapsed = time.time() - start
            rate = new_call_count / max(1, elapsed) * 60
            print(f"  [{i+1}/{total}] new calls: {new_call_count}, "
                  f"elapsed: {elapsed/60:.1f}m, rate: {rate:.0f} calls/min")

        # Save periodically (every 100)
        if (i + 1) % 100 == 0:
            _save_partial(output_path, reranked_path, original_judge_path,
                          judgments, failures, total)

    # Final save
    _save_partial(output_path, reranked_path, original_judge_path,
                  judgments, failures, total, final=True)

    elapsed = time.time() - start
    n_reuse_saved = sum(1 for j in judgments if j.get('source') == 'reused_from_original')
    n_new_saved = sum(1 for j in judgments if j.get('source') == 'new_api_call')
    print(f"\n[Done] {len(judgments)} judgments saved "
          f"(reused: {n_reuse_saved}, new API: {n_new_saved})")
    print(f"  API calls attempted: {new_call_count}")
    print(f"  Failures: {len(failures)}")
    if failures:
        # Summary of failure reasons
        from collections import Counter
        reasons = Counter(f['reason'][:40] for f in failures)
        print("  Failure reasons:")
        for reason, count in reasons.most_common(5):
            print(f"    {count:4d} × {reason}")
    print(f"  Time: {elapsed/60:.1f} min")


def _save_partial(output_path, reranked_path, original_judge_path,
                  judgments, failures, total, final=False):
    data = {
        'tag': 'judge_reranked',
        'source_reranked': reranked_path,
        'source_original_judge': original_judge_path,
        'timestamp': datetime.now().isoformat(),
        'judge_model': JUDGE_MODEL,
        'n_total_pairs': total,
        'n_judgments': len(judgments),
        'n_failures': len(failures),
        'n_reused': sum(1 for j in judgments if j.get('source') == 'reused_from_original'),
        'n_new_api': sum(1 for j in judgments if j.get('source') == 'new_api_call'),
        'judgments': judgments,
        'failures': failures,
    }
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    if final:
        print(f"[Save] {output_path}")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--system', default='all', choices=['all', 'solar', 'e5', 'bm25'])
    parser.add_argument('--dry_run', action='store_true')
    parser.add_argument('--out_dir', default='results/')
    args = parser.parse_args()

    # Select systems
    if args.system == 'all':
        systems_to_run = list(RERANKED_PATTERNS.keys())
    else:
        systems_to_run = [args.system]

    # Load doc metadata
    print("[Load] Document metadata...")
    doc_meta = load_doc_metadata()
    print(f"[Load] {len(doc_meta)} docs")

    # Anthropic client
    client = None
    if not args.dry_run:
        api_key = os.getenv('ANTHROPIC_API_KEY')
        if not api_key:
            print("[Error] ANTHROPIC_API_KEY not set")
            sys.exit(1)
        client = Anthropic(api_key=api_key)

    for system in systems_to_run:
        reranked_matches = sorted(glob.glob(RERANKED_PATTERNS[system]))
        if not reranked_matches:
            print(f"\n[Warn] No reranked file for '{system}'")
            continue
        reranked_path = reranked_matches[-1]

        orig_matches = sorted(glob.glob(ORIGINAL_JUDGE_PATTERNS[system]))
        # For solar, the pattern matches e5/bm25 too — filter them out
        if system == 'solar':
            orig_matches = [p for p in orig_matches
                            if '_e5' not in p and '_bm25' not in p]
        if not orig_matches:
            print(f"\n[Warn] No original judge file for '{system}'")
            continue
        original_judge_path = orig_matches[-1]

        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_path = f"{args.out_dir}/judge_reranked_{system}_{ts}.json"

        judge_reranked_system(
            system, reranked_path, original_judge_path,
            doc_meta, client, output_path, dry_run=args.dry_run,
        )

    print("\n[All done]")


if __name__ == '__main__':
    main()

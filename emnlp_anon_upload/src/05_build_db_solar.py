from dotenv import load_dotenv; load_dotenv(override=True)
"""
Build five Solar embedding databases (one Chroma collection per condition).

Conditions:
- A: Full text
- B: Terse (one-line summary only)
- C: Flat summary (one-line + length-matched flat prose)
- D: Freytag (one-line + 5 stages)
- E: Giseungjeongyeol (one-line + 4 stages)
"""
import os
import time
import argparse
import pandas as pd
import chromadb
from openai import OpenAI
from tqdm import tqdm
from dotenv import load_dotenv
load_dotenv(override=True)

CHROMA_PATH = "./chroma_db_solar"
EMBED_MODEL_PASSAGE = "solar-embedding-1-large-passage"
BATCH_SIZE = 50
MAX_TEXT_LEN = 7500


def build_text(row, condition):
    """Build the embedding input text for a given condition."""
    한줄요약 = str(row.get('한줄요약', '')).strip()

    if condition == 'A':
        # Full text, truncated.
        text = str(row.get('text', ''))[:MAX_TEXT_LEN]
        return text if text.strip() else 한줄요약

    elif condition == 'B':
        # One-line summary only.
        return 한줄요약

    elif condition == 'C':
        # One-line + flat summary.
        flat = str(row.get('flat_summary', '')).strip()
        if not flat:
            return 한줄요약
        return f"{한줄요약}\n{flat}"

    elif condition == 'D':
        # One-line + Freytag five stages.
        parts = [한줄요약]
        for stage in ['발단', '상승', '절정', '하강', '결말']:
            val = str(row.get(stage, '')).strip()
            if val:
                parts.append(f"{stage}: {val}")
        return "\n".join(parts) if len(parts) > 1 else 한줄요약

    elif condition == 'E':
        # One-line + giseungjeongyeol four stages.
        parts = [한줄요약]
        for stage in ['기', '승', '전', '결']:
            val = str(row.get(stage, '')).strip()
            if val:
                parts.append(f"{stage}: {val}")
        return "\n".join(parts) if len(parts) > 1 else 한줄요약

    raise ValueError(f"Unknown condition: {condition}")


def build_metadata(row):
    """Chroma metadata, identical across conditions."""
    return {
        "제목": str(row.get('title', '')),
        "작가": str(row.get('작가', '')),
        "세계관": str(row.get('세계관', '')),
        "서사형": str(row.get('서사형', '')) if pd.notna(row.get('서사형')) else "",
        "정서": str(row.get('정서', '')) if pd.notna(row.get('정서')) else "",
        "한줄요약": str(row.get('한줄요약', '')),
    }


def merge_condition_dfs(args):
    """Build a single dataframe with all fields needed by every condition.

    Starts from the giseungjeongyeol-tagged csv (which already carries the
    base tags and the one-line summary) and merges in flat_summary and the
    Freytag stage fields keyed on (isbn, order).
    """
    print(f"[Load] base: {args.giseungjeongyeol_tagged}")
    df = pd.read_csv(args.giseungjeongyeol_tagged)
    print(f"  {len(df)} rows")

    if args.sample:
        df = df.head(args.sample).reset_index(drop=True)
        print(f"[Pilot] processing {args.sample} rows")

    df['_id'] = df.apply(lambda r: f"{r['isbn']}_{r['order']}", axis=1)

    # Merge flat summary
    if os.path.exists(args.flat_tagged):
        print(f"[Merge] Flat: {args.flat_tagged}")
        flat_df = pd.read_csv(args.flat_tagged)
        flat_df['_id'] = flat_df.apply(lambda r: f"{r['isbn']}_{r['order']}", axis=1)
        flat_map = dict(zip(flat_df['_id'], flat_df['flat_summary']))
        df['flat_summary'] = df['_id'].map(flat_map).fillna('')
        print(f"  flat_summary matched: {df['flat_summary'].str.len().gt(0).sum()}/{len(df)}")
    else:
        print(f"[Warning] {args.flat_tagged} missing; condition C unavailable")
        df['flat_summary'] = ''

    # Merge Freytag stages
    if os.path.exists(args.freytag_tagged):
        print(f"[Merge] Freytag: {args.freytag_tagged}")
        frey_df = pd.read_csv(args.freytag_tagged)
        frey_df['_id'] = frey_df.apply(lambda r: f"{r['isbn']}_{r['order']}", axis=1)
        for stage in ['발단', '상승', '절정', '하강', '결말']:
            frey_map = dict(zip(frey_df['_id'], frey_df[stage]))
            df[stage] = df['_id'].map(frey_map).fillna('')
        print(f"  Freytag matched: {df['발단'].str.len().gt(0).sum()}/{len(df)}")
    else:
        print(f"[Warning] {args.freytag_tagged} missing; condition D unavailable")
        for stage in ['발단', '상승', '절정', '하강', '결말']:
            df[stage] = ''

    return df


def build_collection(client, chroma_client, df, condition):
    """Build the Chroma collection for one condition."""
    collection_name = f"novels_{condition}"

    # Drop any existing collection with the same name.
    try:
        chroma_client.delete_collection(collection_name)
        print(f"  [{condition}] dropped existing collection")
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine", "condition": condition}
    )

    # Materialize embedding inputs.
    texts_to_embed = []
    ids_list = []
    metadatas = []
    skipped = 0

    for _, row in df.iterrows():
        text = build_text(row, condition)
        if not text or not text.strip():
            skipped += 1
            continue

        texts_to_embed.append(text)
        ids_list.append(row['_id'])
        metadatas.append(build_metadata(row))

    if skipped:
        print(f"  [{condition}] skipped {skipped} empty inputs")

    # Length distribution
    lengths = [len(t) for t in texts_to_embed]
    print(f"  [{condition}] text length: mean={sum(lengths)/len(lengths):.0f} chars, "
          f"max={max(lengths)} chars, min={min(lengths)} chars")

    # Batched embedding
    embeddings = []
    for i in tqdm(range(0, len(texts_to_embed), BATCH_SIZE),
                  desc=f"  [{condition}] embed"):
        batch = texts_to_embed[i:i+BATCH_SIZE]
        time.sleep(0.5)  # Rate-limit guard.
        response = client.embeddings.create(
            model=EMBED_MODEL_PASSAGE,
            input=batch
        )
        embeddings.extend([item.embedding for item in response.data])

    # Persist to ChromaDB
    for i in range(0, len(ids_list), BATCH_SIZE):
        collection.add(
            ids=ids_list[i:i+BATCH_SIZE],
            embeddings=embeddings[i:i+BATCH_SIZE],
            metadatas=metadatas[i:i+BATCH_SIZE]
        )

    print(f"  [{condition}] saved: {collection.count()} documents")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sample', type=int, default=None,
                        help='Sample size for a pilot run')
    parser.add_argument('--giseungjeongyeol_tagged',
                        default='data/processed/data_giseungjeongyeol_tagged.csv',
                        help='Base tagging plus giseungjeongyeol fields csv')
    parser.add_argument('--flat_tagged',
                        default='data/processed/data_flat_tagged.csv',
                        help='Flat summary csv')
    parser.add_argument('--freytag_tagged',
                        default='data/processed/data_freytag_tagged.csv',
                        help='Freytag csv')
    parser.add_argument('--chroma_path', default=CHROMA_PATH)
    parser.add_argument('--conditions', default='A,B,C,D,E',
                        help='Comma-separated conditions to build')
    args = parser.parse_args()

    api_key = os.environ.get("UPSTAGE_API_KEY")
    if not api_key:
        raise ValueError("UPSTAGE_API_KEY environment variable is not set")
    client = OpenAI(api_key=api_key, base_url="https://api.upstage.ai/v1")

    print(f"\n[Chroma] {args.chroma_path}")
    chroma_client = chromadb.PersistentClient(path=args.chroma_path)

    print("\n[Prepare data]")
    df = merge_condition_dfs(args)

    conditions = args.conditions.split(',')
    print(f"\n[Build] conditions: {conditions}")

    for cond in conditions:
        cond = cond.strip()
        print(f"\n=== Condition {cond} ===")
        try:
            build_collection(client, chroma_client, df, cond)
        except Exception as e:
            print(f"  [ERROR] {cond} failed: {e}")

    print("\n[Done]")
    print(f"Chroma DB: {args.chroma_path}")
    print(f"Collections: {[f'novels_{c}' for c in conditions]}")


if __name__ == "__main__":
    main()

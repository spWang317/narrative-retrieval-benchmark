"""
Build five multilingual-E5 embedding databases (one Chroma collection per
condition), running locally on GPU or CPU.

E5 conventions:
- "passage: ..." prefix for documents
- "query: ..." prefix for queries
- 1024-dim output, normalized to unit length
- 512-token input limit
"""
import os
import argparse
import pandas as pd
import chromadb
import torch
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

CHROMA_PATH = "./chroma_db_e5"
MODEL_NAME = "intfloat/multilingual-e5-large"
BATCH_SIZE = 16  # Tuned for typical GPU memory.
MAX_TEXT_LEN = 2000  # Coarse char cap to bound input; the tokenizer then enforces the 512-token limit (~1,500 Korean chars).


def build_text(row, condition):
    """Build the embedding input for a given condition (with E5 prefix)."""
    한줄요약 = str(row.get('한줄요약', '')).strip()

    if condition == 'A':
        text = str(row.get('text', ''))[:MAX_TEXT_LEN]
        body = text if text.strip() else 한줄요약
    elif condition == 'B':
        body = 한줄요약
    elif condition == 'C':
        flat = str(row.get('flat_summary', '')).strip()
        body = f"{한줄요약}\n{flat}" if flat else 한줄요약
    elif condition == 'D':
        parts = [한줄요약]
        for stage in ['발단', '상승', '절정', '하강', '결말']:
            val = str(row.get(stage, '')).strip()
            if val:
                parts.append(f"{stage}: {val}")
        body = "\n".join(parts) if len(parts) > 1 else 한줄요약
    elif condition == 'E':
        parts = [한줄요약]
        for stage in ['기', '승', '전', '결']:
            val = str(row.get(stage, '')).strip()
            if val:
                parts.append(f"{stage}: {val}")
        body = "\n".join(parts) if len(parts) > 1 else 한줄요약
    else:
        raise ValueError(f"Unknown condition: {condition}")

    return f"passage: {body}"


def build_metadata(row):
    return {
        "제목": str(row.get('title', '')),
        "작가": str(row.get('작가', '')),
        "세계관": str(row.get('세계관', '')),
        "서사형": str(row.get('서사형', '')) if pd.notna(row.get('서사형')) else "",
        "정서": str(row.get('정서', '')) if pd.notna(row.get('정서')) else "",
        "한줄요약": str(row.get('한줄요약', '')),
    }


def merge_condition_dfs(args):
    """Same merge logic as the Solar-side build script."""
    print(f"[Load] base: {args.giseungjeongyeol_tagged}")
    df = pd.read_csv(args.giseungjeongyeol_tagged)
    print(f"  {len(df)} rows")

    if args.sample:
        df = df.head(args.sample).reset_index(drop=True)
        print(f"[Sample] processing {args.sample} rows")

    df['_id'] = df.apply(lambda r: f"{r['isbn']}_{r['order']}", axis=1)

    if os.path.exists(args.flat_tagged):
        print(f"[Merge] Flat: {args.flat_tagged}")
        flat_df = pd.read_csv(args.flat_tagged)
        flat_df['_id'] = flat_df.apply(lambda r: f"{r['isbn']}_{r['order']}", axis=1)
        flat_map = dict(zip(flat_df['_id'], flat_df['flat_summary']))
        df['flat_summary'] = df['_id'].map(flat_map).fillna('')
        print(f"  flat matched: {df['flat_summary'].str.len().gt(0).sum()}/{len(df)}")
    else:
        df['flat_summary'] = ''

    if os.path.exists(args.freytag_tagged):
        print(f"[Merge] Freytag: {args.freytag_tagged}")
        frey_df = pd.read_csv(args.freytag_tagged)
        frey_df['_id'] = frey_df.apply(lambda r: f"{r['isbn']}_{r['order']}", axis=1)
        for stage in ['발단', '상승', '절정', '하강', '결말']:
            frey_map = dict(zip(frey_df['_id'], frey_df[stage]))
            df[stage] = df['_id'].map(frey_map).fillna('')
        print(f"  Freytag matched: {df['발단'].str.len().gt(0).sum()}/{len(df)}")
    else:
        for stage in ['발단', '상승', '절정', '하강', '결말']:
            df[stage] = ''

    return df


def build_collection(model, chroma_client, df, condition, device):
    """Build the Chroma collection for one condition."""
    collection_name = f"novels_{condition}"

    try:
        chroma_client.delete_collection(collection_name)
        print(f"  [{condition}] dropped existing collection")
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine", "condition": condition, "model": "e5-large"}
    )

    texts_to_embed = []
    ids_list = []
    metadatas = []
    skipped = 0

    for _, row in df.iterrows():
        text = build_text(row, condition)
        if not text or len(text) < 15:  # "passage: " plus a few chars minimum.
            skipped += 1
            continue
        texts_to_embed.append(text)
        ids_list.append(row['_id'])
        metadatas.append(build_metadata(row))

    if skipped:
        print(f"  [{condition}] skipped {skipped} empty inputs")

    lengths = [len(t) for t in texts_to_embed]
    print(f"  [{condition}] text length: mean={sum(lengths)/len(lengths):.0f} chars, "
          f"max={max(lengths)} chars")

    # Local-GPU batched embedding.
    print(f"  [{condition}] embedding... (device={device})")
    embeddings = model.encode(
        texts_to_embed,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,  # E5 recommendation.
        convert_to_numpy=True,
    )

    save_batch = 200
    for i in range(0, len(ids_list), save_batch):
        collection.add(
            ids=ids_list[i:i+save_batch],
            embeddings=embeddings[i:i+save_batch].tolist(),
            metadatas=metadatas[i:i+save_batch]
        )

    print(f"  [{condition}] saved: {collection.count()} documents")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sample', type=int, default=None)
    parser.add_argument('--giseungjeongyeol_tagged',
                        default='data/processed/data_giseungjeongyeol_tagged.csv')
    parser.add_argument('--flat_tagged',
                        default='data/processed/data_flat_tagged.csv')
    parser.add_argument('--freytag_tagged',
                        default='data/processed/data_freytag_tagged.csv')
    parser.add_argument('--chroma_path', default=CHROMA_PATH)
    parser.add_argument('--conditions', default='A,B,C,D,E')
    parser.add_argument('--device', default=None,
                        help='cuda / cpu / None for auto')
    args = parser.parse_args()

    if args.device:
        device = args.device
    else:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n[Device] {device}")
    if device == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    print(f"\n[Model] loading {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME, device=device)
    print(f"  loaded")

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
            build_collection(model, chroma_client, df, cond, device)
        except Exception as e:
            print(f"  [ERROR] {cond} failed: {e}")
            import traceback
            traceback.print_exc()

    print("\n[Done]")
    print(f"Chroma DB: {args.chroma_path}")
    print(f"Collections: {[f'novels_{c}' for c in conditions]}")


if __name__ == "__main__":
    main()

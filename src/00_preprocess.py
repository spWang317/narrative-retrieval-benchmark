"""
Stage 1: load raw corpus, compute sentence/character counts, apply joint
p5-p95 length filter on both axes.
"""
import pandas as pd
import kss
from tqdm import tqdm

# Hook tqdm into pandas progress_apply.
tqdm.pandas()

INPUT_CSV = "data.csv"
OUTPUT_CSV = "data_filtered.csv"

# Force the mecab backend when available, otherwise fall back to pecab.
try:
    import mecab
    KSS_BACKEND = "mecab"
    print("[INFO] using mecab backend")
except ImportError:
    KSS_BACKEND = "pecab"
    print("[WARN] mecab not installed, falling back to pecab (slower)")


def count_sentences(text):
    if not isinstance(text, str) or not text.strip():
        return 0
    try:
        return len(kss.split_sentences(text, backend=KSS_BACKEND, num_workers=1))
    except Exception:
        return 0


def main():
    # 1-1. Load and clean
    print("\n[1-1] load")
    df = pd.read_csv(INPUT_CSV)

    print(f"  raw rows: {len(df)}")
    print(f"  null counts:\n{df.isnull().sum()}")
    print(f"  duplicate (isbn, order): {df.duplicated(subset=['isbn', 'order']).sum()}")

    df = df.dropna(subset=['text', 'title', '작가'])
    df = df.drop_duplicates(subset=['isbn', 'order']).reset_index(drop=True)
    print(f"  after cleaning: {len(df)}")

    # 1-2. Sentence and character counts
    print("\n[1-2] compute sentence and character counts")
    df['문장수'] = df['text'].progress_apply(count_sentences)
    df['글자수'] = df['text'].str.len()

    print("\n  [sentence count distribution]")
    print(df['문장수'].describe())
    print("  quantile(0.05, 0.95):", df['문장수'].quantile([0.05, 0.95]).to_dict())

    print("\n  [character count distribution]")
    print(df['글자수'].describe())
    print("  quantile(0.05, 0.95):", df['글자수'].quantile([0.05, 0.95]).to_dict())

    # 1-3. Edge-case sanity check
    print("\n[1-3] inspect tails")
    lower = df['문장수'].quantile(0.05)
    upper = df['문장수'].quantile(0.95)

    print(f"\n  [<= p5 sentence count: {lower}]")
    print(df[df['문장수'] <= lower][['title', '작가', '문장수', '글자수']].head(10).to_string())

    print(f"\n  [>= p95 sentence count: {upper}]")
    print(df[df['문장수'] >= upper][['title', '작가', '문장수', '글자수']].head(10).to_string())

    # 1-4. Joint p5-p95 filter on both axes
    print("\n[1-4] joint p5-p95 filter on both axes")
    q_sent_low, q_sent_high = df['문장수'].quantile([0.05, 0.95])
    q_char_low, q_char_high = df['글자수'].quantile([0.05, 0.95])

    df_filtered = df[
        (df['문장수'] >= q_sent_low) & (df['문장수'] <= q_sent_high) &
        (df['글자수'] >= q_char_low) & (df['글자수'] <= q_char_high)
    ].reset_index(drop=True)

    print(f"  sentence count range: {q_sent_low} ~ {q_sent_high}")
    print(f"  character count range: {q_char_low} ~ {q_char_high}")
    print(f"  after filter: {len(df_filtered)} (removed {len(df) - len(df_filtered)})")

    # Write
    df_filtered.to_csv(OUTPUT_CSV, index=False)
    print(f"\n[Done] wrote {OUTPUT_CSV}")


if __name__ == "__main__":
    main()

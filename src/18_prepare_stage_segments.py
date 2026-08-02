# -*- coding: utf-8 -*-
"""Stage-level scoring: build the per-condition segment file (Appendix, stage-level analysis).

Reads only summary/stage columns from data/processed (the full-text column is
excluded at load time and never read). Requires the withheld tagged CSVs; see
the Data Availability section of the README.

Output: data/processed/stage_segments.json
  {doc_id: {"title":..., "conditions": {cond_name: [seg1, ...]}}}

Conditions: D_stage(5) / E_stage(4) / D_merged4(4, adjacent falling stages merged) /
label-removed and label-shuffled variants / C_chunk_k (k=2..6, sentence-boundary
equal splits of the flat summary) / no-prefix concatenated baselines (field
convention of 06_build_db_e5.py) / single-stage ablations (gi, jeon, balttan,
jeoljeong).
"""
import json
import random
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = PROC / "stage_segments.json"

D_STAGES = ["발단", "상승", "절정", "하강", "결말"]
E_STAGES = ["기", "승", "전", "결"]
_SENT_RE = re.compile(r"(?<=[.!?…])\s+")


def sent_chunks(text: str, k: int) -> list:
    """Deterministic sentence-boundary equal split into k contiguous chunks.
    Falls back to character-equal split when fewer than k sentences."""
    text = (text or "").strip()
    sents = [s for s in _SENT_RE.split(text) if s.strip()]
    if len(sents) < k:
        n = max(1, len(text) // k)
        return [text[i * n: (i + 1) * n] if i < k - 1 else text[(k - 1) * n:] for i in range(k)]
    # contiguous grouping, sizes as equal as possible
    base, extra = divmod(len(sents), k)
    out, i = [], 0
    for j in range(k):
        size = base + (1 if j < extra else 0)
        out.append(" ".join(sents[i: i + size]))
        i += size
    return out


def main():
    key_cols = ["isbn", "order", "title"]
    d = pd.read_csv(PROC / "data_freytag_tagged.csv", usecols=key_cols + D_STAGES)
    e = pd.read_csv(PROC / "data_giseungjeongyeol_tagged.csv", usecols=key_cols + E_STAGES)
    c = pd.read_csv(PROC / "data_flat_tagged.csv", usecols=key_cols + ["flat_summary"])
    for df in (d, e, c):
        df["doc_id"] = df["isbn"].astype(str) + "_" + df["order"].astype(str)
    d, e, c = (df.set_index("doc_id") for df in (d, e, c))

    docs, skipped = {}, 0
    for doc_id in d.index:
        if doc_id not in e.index or doc_id not in c.index:
            skipped += 1
            continue
        dstages = [str(d.at[doc_id, s]).strip() for s in D_STAGES]
        estages = [str(e.at[doc_id, s]).strip() for s in E_STAGES]
        flat = str(c.at[doc_id, "flat_summary"]).strip()
        if any(x in ("", "nan") for x in dstages + estages) or flat in ("", "nan"):
            skipped += 1
            continue
        rng = random.Random(f"42|{doc_id}")
        d_perm = rng.sample(range(5), 5)
        e_perm = rng.sample(range(4), 4)
        d_labeled = [f"{n}: {t}" for n, t in zip(D_STAGES, dstages)]
        e_labeled = [f"{n}: {t}" for n, t in zip(E_STAGES, estages)]
        conds = {
            "D_stage": d_labeled,
            "E_stage": e_labeled,
            # Merge the two adjacent falling stages: vector-count-matched cultural contrast
            "D_merged4": d_labeled[:3] + [d_labeled[3] + "\n" + d_labeled[4]],
            "D_stage_nolabel": dstages,
            "E_stage_nolabel": estages,
            # Label-content reassignment (deterministic per-document seed)
            "D_shufflelabel": [f"{D_STAGES[k]}: {dstages[d_perm[k]]}" for k in range(5)],
            "E_shufflelabel": [f"{E_STAGES[k]}: {estages[e_perm[k]]}" for k in range(4)],
            # Same field convention as 06_build_db_e5.py: newline join, 2,000-char cap
            "D_noprefix": ["\n".join(d_labeled)[:2000]],
            "E_noprefix": ["\n".join(e_labeled)[:2000]],
            "jeon_only": [estages[2]],
            "jeoljeong_only": [dstages[2]],
            "gi_only": [estages[0]],
            "balttan_only": [dstages[0]],
        }
        for k in (2, 3, 4, 5, 6):
            conds[f"C_chunk{k}"] = sent_chunks(flat, k)
        docs[doc_id] = {"title": str(d.at[doc_id, "title"]), "conditions": conds}
    OUT.write_text(json.dumps(docs, ensure_ascii=False))
    n_seg = sum(len(v) for doc in docs.values() for v in doc["conditions"].values())
    print(f"docs: {len(docs)} (skipped {skipped}), total segments: {n_seg}")
    # Per-condition length distribution (length-confound reporting)
    import statistics
    for cond in sorted(next(iter(docs.values()))["conditions"]):
        lens = [sum(len(seg) for seg in doc["conditions"][cond]) for doc in docs.values()]
        print(f"  {cond:<18} total-chars mean={statistics.mean(lens):.0f} sd={statistics.pstdev(lens):.0f}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

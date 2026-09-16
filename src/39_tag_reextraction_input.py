# -*- coding: utf-8 -*-
"""Export the tagging input for the open-weight tag re-extraction: doc_id and full text of the
2,558 filtered works (withheld; transferred only to the authors' own GPU server).
Input : data/processed/data_tagged.csv (withheld)
Output: data/processed/tag_reextraction_input.csv (withheld)"""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "processed" / "data_tagged.csv", dtype=str).fillna("")
df["doc_id"] = df["isbn"] + "_" + df["order"]
out = df[["doc_id", "text"]]
pub = pd.read_csv(ROOT / "data" / "public" / "data_public.csv", dtype=str).fillna("")
assert out["doc_id"].is_unique and (out["text"].str.len() > 0).all()
assert set(out["doc_id"]) == set(pub["isbn"] + "_" + pub["order"]) and len(out) == 2558, "input does not match the released 2,558 works"
out.to_csv(ROOT / "data" / "processed" / "tag_reextraction_input.csv", index=False)
print(f"{len(out)} works exported; max chars {out['text'].str.len().max()}")

# -*- coding: utf-8 -*-
"""Input preparation for the non-Solar summarizer replication.

Selects all works with complete stage fields from BOTH schemas (the count is printed at run time; the analysis
restricts them to the analysis corpus)
and exports Solar stage metadata plus the summarizer input. Requires the
withheld tagged CSVs; see the Data Availability section of the README.

Outputs (both withheld — they contain summary/source text):
  nonsolar_meta.json — ids + Solar stage fields + one-line summary
  nonsolar_input.csv — doc_id,text for the GPU host
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
STAGES_D = ["발단", "상승", "절정", "하강", "결말"]
STAGES_E = ["기", "승", "전", "결"]


def main():
    gi = pd.read_csv(PROC / "data_giseungjeongyeol_tagged.csv")
    fr = pd.read_csv(PROC / "data_freytag_tagged.csv",
                     usecols=["isbn", "order"] + STAGES_D)
    df = gi.merge(fr, on=["isbn", "order"], validate="1:1")
    df["doc_id"] = df["isbn"].astype(str) + "_" + df["order"].astype(str)
    for c in STAGES_D + STAGES_E + ["한줄요약"]:
        df[c] = df[c].fillna("").astype(str).str.strip()
    complete = df[df[STAGES_D + STAGES_E].apply(
        lambda r: all(len(v) >= 3 for v in r), axis=1)].copy()
    print(f"stage-complete works: {len(complete)}/{len(df)}")

    meta = {r["doc_id"]: {
        "title": r["title"],
        "한줄요약": r["한줄요약"],
        "solar_D": {s: r[s] for s in STAGES_D},
        "solar_E": {s: r[s] for s in STAGES_E},
    } for _, r in complete.iterrows()}
    (PROC / "nonsolar_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    complete[["doc_id", "text"]].to_csv(PROC / "nonsolar_input.csv", index=False)
    print(f"wrote nonsolar_meta.json ({len(meta)}) and nonsolar_input.csv")


if __name__ == "__main__":
    main()

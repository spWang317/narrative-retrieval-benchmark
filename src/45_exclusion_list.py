# -*- coding: utf-8 -*-
"""Analysis corpus: works with all three generated summaries (flat C, Freytag D, giseungjeongyeol E).

A work is excluded when any of the three summaries was not generated (all of its generated fields empty).
Reads only the summary/stage columns of the withheld processed CSVs; writes work ids only.

Outputs (released; ids only):
  data/public/excluded_generation_failed.csv  doc_id,failed_field  (failed_field in {C, D, E})
  data/public/analysis_corpus_ids.txt         one doc_id per line, sorted
Checks: the corpus equals the work set of data/processed/stage_segments.json and the complete-field set used by
34_content_overlap.py and 44_field_lengths.py. Prints counts and sha256 of both outputs.

Usage: python src/45_exclusion_list.py
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
PUBDIR = ROOT / "data" / "public"
SD = ["발단", "상승", "절정", "하강", "결말"]
SE = ["기", "승", "전", "결"]


def load(name, cols):
    df = pd.read_csv(PROC / name, usecols=["isbn", "order"] + cols, dtype=str).fillna("")
    df["doc_id"] = df["isbn"] + "_" + df["order"]
    return df.set_index("doc_id")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    base = load("data_tagged.csv", ["한줄요약"])
    fl = load("data_flat_tagged.csv", ["flat_summary"])
    fr = load("data_freytag_tagged.csv", SD)
    gs = load("data_giseungjeongyeol_tagged.csv", SE)
    docs = list(base.index)
    failed = {
        "C": {d for d in docs if not fl.at[d, "flat_summary"].strip()},
        "D": {d for d in docs if not any(fr.at[d, s].strip() for s in SD)},
        "E": {d for d in docs if not any(gs.at[d, s].strip() for s in SE)},
    }
    union = set().union(*failed.values())
    corpus = sorted(set(docs) - union)
    partial_d = sum(1 for d in corpus if not all(fr.at[d, s].strip() for s in SD))
    partial_e = sum(1 for d in corpus if not all(gs.at[d, s].strip() for s in SE))
    overlaps = {f"{a}&{b}": len(failed[a] & failed[b]) for a, b in (("C", "D"), ("C", "E"), ("D", "E"))}
    print(f"works {len(docs)} | failed C {len(failed['C'])} D {len(failed['D'])} E {len(failed['E'])} | overlaps {overlaps} | "
          f"excluded {len(union)} | corpus {len(corpus)} | partial stage rows in corpus D {partial_d} E {partial_e}")

    ok = True
    if (len(failed["C"]), len(failed["D"]), len(failed["E"]), len(union)) != (25, 7, 8, 40) or any(overlaps.values()):
        print("GATE FAIL: excluded counts differ from 25/7/8 (union 40, no overlap)"); ok = False
    if partial_d or partial_e:
        print("GATE FAIL: partially generated stage rows in the corpus"); ok = False
    seg = set(json.loads((PROC / "stage_segments.json").read_text(encoding="utf-8")))
    if seg != set(corpus):
        print(f"GATE FAIL: stage_segments work set differs ({len(seg)} vs {len(corpus)})"); ok = False
    complete_34_44 = {d for d in docs if fl.at[d, "flat_summary"].strip()
                      and all(fr.at[d, s].strip() for s in SD) and all(gs.at[d, s].strip() for s in SE)}
    if complete_34_44 != set(corpus):
        print("GATE FAIL: complete-field set of 34/44 differs"); ok = False
    if not ok:
        sys.exit(1)

    PUBDIR.mkdir(parents=True, exist_ok=True)
    rows = [(d, k) for k in ("C", "D", "E") for d in sorted(failed[k])]
    out_x = PUBDIR / "excluded_generation_failed.csv"
    pd.DataFrame(rows, columns=["doc_id", "failed_field"]).to_csv(out_x, index=False)
    out_c = PUBDIR / "analysis_corpus_ids.txt"
    out_c.write_text("\n".join(corpus) + "\n", encoding="utf-8")
    print(f"GATE PASS | wrote {out_x.name} sha256 {sha256(out_x)}")
    print(f"           wrote {out_c.name} sha256 {sha256(out_c)}")


if __name__ == "__main__":
    main()

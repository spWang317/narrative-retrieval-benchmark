# -*- coding: utf-8 -*-
"""Character and mE5-token lengths of the C, D and E retrieval fields.
Reads only the summary/stage columns of the withheld CSVs; builds each field exactly as
31_label_control_retrieve.py does (one-line summary + stage prose, "passage: " prefix, 2,000-char cap)
and tokenizes with the multilingual-e5-large tokenizer. Output: results/field_lengths_<date>.txt"""
from pathlib import Path
import numpy as np, pandas as pd
from transformers import AutoTokenizer
ROOT = Path(__file__).resolve().parents[1]; PROC = ROOT / "data" / "processed"; HERE = ROOT / "results"
SD = ["발단", "상승", "절정", "하강", "결말"]; SE = ["기", "승", "전", "결"]; MAX_LEN = 2000
def load(name, cols):
    df = pd.read_csv(PROC / name, usecols=["isbn", "order"] + cols, dtype=str).fillna("")
    df["doc_id"] = df["isbn"] + "_" + df["order"]; return df.set_index("doc_id")
base = load("data_tagged.csv", ["한줄요약"]); fr = load("data_freytag_tagged.csv", SD)
gs = load("data_giseungjeongyeol_tagged.csv", SE); fl = load("data_flat_tagged.csv", ["flat_summary"])
fields = {"C": [], "D": [], "E": []}; complete = []
for d in base.index:
    ol = base.at[d, "한줄요약"].strip(); flat = fl.at[d, "flat_summary"].strip() if d in fl.index else ""
    dv = [(s, fr.at[d, s].strip()) for s in SD if d in fr.index and fr.at[d, s].strip()]
    ev = [(s, gs.at[d, s].strip()) for s in SE if d in gs.index and gs.at[d, s].strip()]
    if not (flat and dv and ev): continue
    complete.append(d)
    fields["C"].append(f"{ol}\n{flat}")
    fields["D"].append(ol + "\n" + "\n".join(f"{s}: {v}" for s, v in dv))
    fields["E"].append(ol + "\n" + "\n".join(f"{s}: {v}" for s, v in ev))
tok = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-large")
lines = [f"works with all three fields: {len(complete)}"]
for k, v in fields.items():
    chars = np.array([len(t) for t in v]); toks = np.array([len(tok(f"passage: {t[:MAX_LEN]}", add_special_tokens=True)["input_ids"]) for t in v])
    lines.append(f"{k}: chars mean {chars.mean():.0f} max {chars.max()} | mE5 tokens (with specials) mean {toks.mean():.0f} max {toks.max()} | >512: {(toks > 512).sum()}")
txt = "\n".join(lines); (HERE / "field_lengths_20261011.txt").write_text(txt, encoding="utf-8"); print(txt)

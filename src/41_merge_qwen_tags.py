# -*- coding: utf-8 -*-
"""Merge the open-weight tag re-extraction output into a released tag table.
Input : results/qwen_tags_raw_20260917.jsonl (may hold several attempts per work), data/public/data_public.csv (Solar tags)
Output: results/qwen_tags_20260917.csv — doc_id, worldview, narrative_type, emotion, one_line_summary_qwen (unused downstream),
        source (qwen, or solar_fallback for works with no valid parse after all retry rounds). No text."""
import json
from pathlib import Path
import pandas as pd
REPO = Path(__file__).resolve().parents[1]; HERE = REPO / "results"
best = {}
for line in (HERE / "qwen_tags_raw_20260917.jsonl").read_text(encoding="utf-8").splitlines():
    try: o = json.loads(line)
    except json.JSONDecodeError: continue
    if o.get("ok") and o["doc_id"] not in best: best[o["doc_id"]] = o
pub = pd.read_csv(REPO / "data" / "public" / "data_public.csv", dtype=str).fillna("")
pub["doc_id"] = pub["isbn"] + "_" + pub["order"]
norm = lambda x: [s.strip() for s in str(x).replace("[", "").replace("]", "").replace("'", "").split(",") if s.strip()]
rows = []
for _, r in pub.iterrows():
    q = best.get(r["doc_id"])
    if q: rows.append({"doc_id": r["doc_id"], "worldview": q["worldview"], "narrative_type": ",".join(q["narrative_type"]), "emotion": ",".join(q["emotion"]), "one_line_summary_qwen": q.get("one_line_summary_qwen") or "", "source": "qwen"})
    else: rows.append({"doc_id": r["doc_id"], "worldview": r["worldview"], "narrative_type": ",".join(norm(r["narrative_type"])), "emotion": ",".join(norm(r["emotion"])), "one_line_summary_qwen": "", "source": "solar_fallback"})
out = pd.DataFrame(rows); out.to_csv(HERE / "qwen_tags_20260917.csv", index=False)
nf = (out["source"] == "solar_fallback").sum()
assert nf / len(out) <= 0.05, f"fallback rate {nf / len(out):.1%} exceeds the pre-registered 5% ceiling; stop and reconsider"
print(f"{len(out)} works; qwen {len(out) - nf}; solar_fallback {nf} ({nf / len(out):.1%}); empty narrative {(out['narrative_type'] == '').sum()}; empty emotion {(out['emotion'] == '').sum()}")

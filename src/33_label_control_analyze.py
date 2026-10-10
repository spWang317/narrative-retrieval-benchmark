# -*- coding: utf-8 -*-
"""Label-removed control analysis: five pre-specified paired contrasts (judge score primary, tag-match P@3 secondary),
Holm-corrected within the family (m=5), plus uncorrected sanity contrasts that reproduce the main-analysis pattern."""
import json, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]; HERE = REPO / "results"
spec = importlib.util.spec_from_file_location("a22", REPO / "src" / "22_analyze_stage_level.py")
a22 = importlib.util.module_from_spec(spec); spec.loader.exec_module(a22)
CONTRASTS = [("D_lab", "D_prose"), ("E_lab", "E_prose"), ("D_prose", "C"), ("E_prose", "C"), ("E_prose", "D_prose")]
SANITY = [("D_lab", "C"), ("E_lab", "C"), ("E_lab", "D_lab")]

def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = [0] * m; run = 0
    for k, i in enumerate(order):
        run = max(run, ps[i] * (m - k)); adj[i] = min(run, 1.0)
    return adj

RNG = np.random.default_rng(42)
def boot_ci(diff, n=10000):
    idx = RNG.integers(0, len(diff), (n, len(diff))); bs = diff[idx]; sd = bs.std(axis=1, ddof=1); sd[sd == 0] = np.nan
    return np.nanpercentile(bs.mean(axis=1) / sd, [2.5, 97.5])

def paired(a, b, per):
    qs = sorted(set(per[a]) & set(per[b])); da = np.array([per[a][q] for q in qs]); db = np.array([per[b][q] for q in qs])
    diff = da - db; d = diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) > 0 else 0.0
    p = stats.ttest_rel(da, db).pvalue; pw = stats.wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
    return len(qs), diff.mean(), d, p, pw, boot_ci(diff)

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval", default=str(HERE / "retrieval_label_ablation_2518_20261010_235626.json"))
    ap.add_argument("--judge", default=str(HERE / "judge_label_ablation_2518_20261011_014757.json"))
    ap.add_argument("--out", default=None, help="required when --retrieval or --judge is given")
    io = ap.parse_args()
    default_in = (str(HERE / "retrieval_label_ablation_2518_20261010_235626.json"), str(HERE / "judge_label_ablation_2518_20261011_014757.json"))
    if io.out is None:
        if (io.retrieval, io.judge) != default_in:
            ap.error("--out is required with --retrieval/--judge")
        io.out = str(HERE / "analysis_label_control_2518.txt")
    print(f"files: retrieval {io.retrieval} | judge {io.judge} -> {io.out}")
    ret = json.loads(Path(io.retrieval).read_text(encoding="utf-8"))
    raw = pd.read_csv(REPO / "data" / "public" / "data_public.csv"); raw["doc_id"] = raw["isbn"].astype(str) + "_" + raw["order"].astype(str)
    meta = raw.set_index("doc_id")
    lines = [f"label ablation (mE5 exact cosine) — n_docs {ret['n_docs']}, fallback {ret['fallback']}, sanity top-3 overlap with the main-analysis index — C {ret.get('sanity_C_vs_origC_top3_overlap_mean', float('nan')):.2f}/3, D_lab {ret['sanity_Dlab_vs_origD_top3_overlap_mean']:.2f}/3, E_lab {ret.get('sanity_Elab_vs_origE_top3_overlap_mean', float('nan')):.2f}/3; " + (f"works excluded (empty giseungjeongyeol stages in archived file) {ret['n_excluded_empty_e']}" if ret.get('n_excluded_empty_e') else f"works outside the analysis corpus {ret.get('n_excluded_generation_failed', 0)}"), ""]
    # P@3 per query
    p3 = {}
    for q in ret["results"]:
        exp = q.get("expected") or {}; w = exp.get("세계관")
        narr = set(((exp.get("서사형") or {}).get("include_any")) or []); emo = set(((exp.get("정서") or {}).get("include_any")) or [])
        for c, res in q["condition_results"].items():
            hits = 0
            for d in res["top10_ids"][:3]:
                if d not in meta.index: continue
                m = meta.loc[d]; ok_w = (w is None) or (str(m["worldview"]) == w)
                ok_n = (not narr) or bool(narr & set(str(m["narrative_type"]).split(","))); ok_e = (not emo) or bool(emo & set(str(m["emotion"]).split(",")))
                hits += ok_w and ok_n and ok_e
            p3.setdefault(c, {})[q["query_id"]] = hits / 3
    lines.append("=== tag-match P@3"); lines += [f"  {c:8} {np.mean(list(v.values())):.3f}" for c, v in sorted(p3.items())]
    jf = Path(io.judge)
    per = a22.per_query_means(jf) if jf.exists() else None
    if per:
        lines.append("\n=== judge score means"); lines += [f"  {c:8} {np.mean(list(v.values())):.3f}" for c, v in sorted(per.items())]
    for label, fam, holm_on in (("pre-specified contrasts (Holm m=5)", CONTRASTS, True), ("sanity contrasts (uncorrected)", SANITY, False)):
        for metric, src in (("judge", per), ("P@3", p3)):
            if src is None: continue
            rows = [paired(a, b, src) for a, b in fam]; ps = [r[3] for r in rows]; adj = holm(ps) if holm_on else ps
            lines.append(f"\n=== {label} — {metric}")
            for (a, b), r, pa in zip(fam, rows, adj):
                lines.append(f"  {a:8}-{b:8} n={r[0]} Δ={r[1]:+.3f} d={r[2]:+.3f} [{r[5][0]:+.2f},{r[5][1]:+.2f}] p_t={r[3]:.4f} " + (f"p_holm={pa:.4f} " if holm_on else "") + f"p_w={r[4]:.4f}")
    txt = "\n".join(lines); Path(io.out).write_text(txt, encoding="utf-8"); print(txt)

if __name__ == "__main__":
    main()

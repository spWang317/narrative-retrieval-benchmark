# -*- coding: utf-8 -*-
"""Compare condition contrasts under alternative judge renderings (tags-only, full-text) against the original rendering (R1).
- Holm family: all 10 pairwise contrasts within system x rendering (m=10, as in the main paired tests); the six displayed contrasts are those reported in the paper.
- Decision statistic: paired t; Wilcoxon reported descriptively. Bootstrap 95% CI of d_z (10,000 resamples, seed 42 per contrast).
- Fair comparison: R1 and the variant are restricted to the (query, document) pairs judged under both.
- Original-rendering column (R1 in variable names): released judgments collapsed to one score per (query, document) pair by averaging the per-condition judgments.
- Attenuation test: per-query difference-in-differences (variant contrast minus R1 contrast), one-sample t, Holm m=6 within system.
"""
import json, argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy import stats
REPO = Path(__file__).resolve().parents[1]; HERE = REPO / "results"
RET = {"solar": "retrieval_full_n91_pure_20261011_010640.json", "e5": "retrieval_e5_n91_20261011_010640.json", "bm25": "retrieval_bm25_n91_20261011_010640.json"}
J1 = {"solar": "judge_judge_full_n91_20261011_013825.json", "e5": "judge_judge_full_n91_e5_20261011_013943.json", "bm25": "judge_judge_full_n91_bm25_20261011_014012.json"}
FAM10 = [("B", "A"), ("C", "A"), ("D", "A"), ("E", "A"), ("C", "B"), ("D", "B"), ("E", "B"), ("D", "C"), ("E", "C"), ("E", "D")]
SHOW = [("E", "D"), ("E", "C"), ("D", "C"), ("B", "A"), ("C", "A"), ("C", "B")]
def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = [0] * m; run = 0
    for k, i in enumerate(o): run = max(run, ps[i] * (m - k)); adj[i] = min(run, 1.0)
    return adj
def load_ret(sysname): return json.loads((HERE / RET[sysname]).read_text(encoding="utf-8"))
def universe(ret, qfilter):
    return {f"{q['query_id']}|{d}" for q in ret["results"] if not qfilter or q["query_id"] in qfilter for res in q["condition_results"].values() for d in res["top10_ids"][:3]}
def per_query_from_pairs(ret, pairscores, qfilter=None):
    out = defaultdict(dict); missing = 0
    for q in ret["results"]:
        if qfilter and q["query_id"] not in qfilter: continue
        for c, res in q["condition_results"].items():
            sc = [pairscores.get(f"{q['query_id']}|{d}") for d in res["top10_ids"][:3]]; missing += sum(s is None for s in sc); sc = [s for s in sc if s is not None]
            if sc: out[c][q["query_id"]] = float(np.mean(sc))
    return out, missing
def r1_pairs(sysname):
    acc = defaultdict(list)
    for j in json.loads((HERE / J1[sysname]).read_text(encoding="utf-8"))["judgments"]:
        if j.get("ok"): acc[f"{j['query_id']}|{j['doc_id']}"].append(j["score"])
    return {k: float(np.mean(v)) for k, v in acc.items()}
def dz(diff): sd = diff.std(ddof=1); return diff.mean() / sd if sd > 0 else float("nan")
def boot_ci(diff, n=10000, seed=42):
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(diff), (n, len(diff))); b = diff[idx]; sd = b.std(axis=1, ddof=1); sd[sd == 0] = np.nan
    return np.nanpercentile(b.mean(axis=1) / sd, [2.5, 97.5])
def contrasts(per):
    assert all(c in per and per[c] for c in "ABCDE"), "a condition has no judged queries"
    qs_all = sorted(set.intersection(*[set(per[c]) for c in "ABCDE"])); res = {}
    for a, b in FAM10:
        da = np.array([per[a][q] for q in qs_all]); db = np.array([per[b][q] for q in qs_all]); diff = da - db
        p = stats.ttest_rel(da, db).pvalue if len(qs_all) > 1 else 1.0; pw = stats.wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
        res[(a, b)] = {"n": len(qs_all), "delta": diff.mean(), "d": dz(diff), "p_t": p, "p_w": pw, "diff": diff}
    adj = holm([res[k]["p_t"] for k in FAM10])
    for k, ph in zip(FAM10, adj): res[k]["p_holm10"] = ph; res[k]["ci"] = boot_ci(res[k]["diff"])
    return res, qs_all
def fmt(r): return f"n={r['n']:2d} Δ={r['delta']:+.3f} d={r['d']:+.3f} [{r['ci'][0]:+.2f},{r['ci'][1]:+.2f}] p_t={r['p_t']:.4f} p_holm10={r['p_holm10']:.4f} p_w={r['p_w']:.4f}"

# ---- both-test significance printout (print only; the analysis above is unchanged) ----
def _holm_adj(ps):
    ps = [float(p) for p in ps]
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, ps[i] * (len(ps) - k))
        adj[i] = min(run, 1.0)
    return adj


def _stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "-"


def _both_line(label, d, p_t, p_w, h_t=None, h_w=None, zero=False):
    s = f"  {label:<36} d={d:+.3f} p_t={p_t:.6f} p_w={p_w:.6f}"
    if h_t is not None:
        s += (f" holm_t={h_t:.6f} holm_w={h_w:.6f} dagger_both={'Y' if (h_t <= 0.05 and h_w <= 0.05) else 'N'}"
              f" dagger_t_only={'Y' if h_t <= 0.05 else 'N'}")
    s += f" stars={_stars(p_t)}"
    if zero:
        s += " [Wilcoxon not computable: all paired differences are zero; p_w set to 1]"
    return s


def _both_header(title, family):
    return ([f"\n=== both-test significance: {title}", f"  family: {family}; dagger_both = Holm-adjusted p <= .05 under both the "
             "paired t and the Wilcoxon signed-rank test; stars from the raw paired-t p (* <.05, ** <.01, *** <.001)"])


def print_both_test_rendering(variant, extra):
    from scipy import stats as _st
    for s, (c1, c2, dd_all) in extra.items():
        for col, c in (("R1 (summary card)", c1), (variant, c2)):
            h_w = dict(zip(FAM10, _holm_adj([c[k]["p_w"] for k in FAM10])))
            for line in _both_header(f"{s} {col} judge score, pair-averaged d", "Holm over the 10 pairwise condition contrasts (m=10)"):
                print(line)
            for k in SHOW:
                r = c[k]; zero = not np.any(r["diff"] != 0)
                print(_both_line(f"{k[0]}-{k[1]}", r["d"], r["p_t"], r["p_w"], r["p_holm10"], h_w[k], zero))
        rows = []
        for k in SHOW:
            dd = dd_all[k]; zero = not np.any(dd != 0)
            p_t = float(_st.ttest_1samp(dd, 0).pvalue) if len(dd) > 1 else 1.0
            rows.append((f"{k[0]}-{k[1]} DiD", dz(dd), p_t, 1.0 if zero else float(_st.wilcoxon(dd).pvalue), zero))
        for line in _both_header(f"{s} attenuation (difference-in-differences, {variant} minus R1)",
                                 "Holm over the 6 displayed contrasts (m=6). The table's test is the one-sample t; the Wilcoxon "
                                 "signed-rank test on the same per-query differences is printed for the both-test rule"):
            print(line)
        h_t = _holm_adj([r[2] for r in rows]); h_w = _holm_adj([r[3] for r in rows])
        for r, ht, hw in zip(rows, h_t, h_w):
            print(_both_line(r[0], r[1], r[2], r[3], ht, hw, r[4]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("variant"); ap.add_argument("--subsample20", action="store_true"); ap.add_argument("--judge-file", default=None, help="judge file to analyze (default: results/judge_rendering_<variant>_2518.json)"); ap.add_argument("--out-prefix", default=None, help="output path prefix (default: results/analysis_rendering_<variant>_2518)")
    ap.add_argument("--retrieval", default=None, help="explicit retrieval files: solar=...,e5=...,bm25=... (names in results/)")
    ap.add_argument("--r1", default=None, help="explicit summary-card judge files: solar=...,e5=...,bm25=... (names in results/)"); a = ap.parse_args()
    if (a.retrieval or a.r1) and not (a.judge_file and a.out_prefix):
        ap.error("--judge-file and --out-prefix are required with --retrieval/--r1")
    if a.retrieval: RET.update(dict(kv.split("=", 1) for kv in a.retrieval.split(",")))
    if a.r1: J1.update(dict(kv.split("=", 1) for kv in a.r1.split(",")))
    print(f"files: retrieval {RET} | R1 {J1}")
    variant, sub = a.variant, a.subsample20; tag = f"{variant}{'_sub20' if sub else ''}"
    jf = Path(a.judge_file) if a.judge_file else HERE / f"judge_rendering_{tag}_2518.json"; op = Path(a.out_prefix) if a.out_prefix else HERE / f"analysis_rendering_{tag}_2518"
    vp_all = json.loads(jf.read_text(encoding="utf-8"))["pairs"]
    vp = {k: v["score"] for k, v in vp_all.items() if v.get("ok")}; nfail = sum(1 for v in vp_all.values() if not v.get("ok"))
    qfilter = {k.split("|")[0] for k in vp_all} if sub else None
    out = {"variant": variant, "subsample20": sub, "n_pairs_ok": len(vp), "n_pairs_failed": nfail, "systems": {}}
    lines = [f"rendering sensitivity — variant {variant}{' (20-query subsample)' if sub else ''}, ok pairs {len(vp)}, failed pairs {nfail}",
             "Holm m=10 (all pairwise, within system x rendering); decision statistic paired t; CI = bootstrap 95% of d_z; R1 = released judgments averaged per (query, doc) pair; DiD Holm m=6 within system"]
    _both_extra = {}
    for s in RET:
        ret = load_ret(s); univ = universe(ret, qfilter); r1 = r1_pairs(s); r1u, vpu = set(r1) & univ, set(vp) & univ; common = r1u & vpu
        pr1, m1 = per_query_from_pairs(ret, {k: r1[k] for k in common}, qfilter); prv, _ = per_query_from_pairs(ret, {k: vp[k] for k in common}, qfilter)
        c1, q1 = contrasts(pr1); c2, q2 = contrasts(prv); assert q1 == q2, f"{s}: query sets differ; DiD would be misaligned"
        lines.append(f"\n=== {s}  (top-3 pair universe {len(univ)}; judged in both {len(common)}; R1-only {len(r1u - vpu)}, variant-only {len(vpu - r1u)}, neither {len(univ - r1u - vpu)}; missing slots (both) {m1}; queries {len(q1)})")
        lines.append("condition means R1 -> variant (queries with all five conditions): " + ", ".join(f"{c}: {np.mean([pr1[c][q] for q in q1]):.2f}->{np.mean([prv[c][q] for q in q1]):.2f}" for c in "ABCDE"))
        lines.append("--- R1 original rendering (same queries, pair-averaged)"); lines += [f"  {a_}-{b_} " + fmt(c1[(a_, b_)]) for a_, b_ in SHOW]
        lines.append(f"--- variant {variant}"); lines += [f"  {a_}-{b_} " + fmt(c2[(a_, b_)]) for a_, b_ in SHOW]
        lines.append("--- attenuation test: DiD = (variant a-b) - (R1 a-b) per query; one-sample t; Holm m=6 within system; SD ratio of paired diffs (variant/R1)")
        did = {}; dd_all = {}
        for a_, b_ in SHOW:
            dd = c2[(a_, b_)]["diff"] - c1[(a_, b_)]["diff"]; dd_all[(a_, b_)] = dd
            sd1 = c1[(a_, b_)]["diff"].std(ddof=1); sd2 = c2[(a_, b_)]["diff"].std(ddof=1)
            did[f"{a_}-{b_}"] = {"did_mean": float(dd.mean()), "did_d": dz(dd), "p": float(stats.ttest_1samp(dd, 0).pvalue) if len(dd) > 1 else 1.0, "sd_ratio": (sd2 / sd1) if sd1 > 0 else None}
        ph6 = holm([did[f"{a_}-{b_}"]["p"] for a_, b_ in SHOW])
        for (a_, b_), ph in zip(SHOW, ph6):
            r = did[f"{a_}-{b_}"]; r["p_holm6"] = ph; sr = r["sd_ratio"]
            lines.append(f"  {a_}-{b_} DiD={r['did_mean']:+.3f} d={r['did_d']:+.3f} p={r['p']:.4f} p_holm6={ph:.4f} | SD ratio " + ("n/a" if sr is None else f"{sr:.2f}"))
        clean = lambda c: {f"{a_}-{b_}": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in c[(a_, b_)].items() if k != "diff"} for a_, b_ in FAM10}
        out["systems"][s] = {"universe": len(univ), "common_pairs": len(common), "r1_only": len(r1u - vpu), "variant_only": len(vpu - r1u), "neither": len(univ - r1u - vpu), "R1": clean(c1), variant: clean(c2), "DiD": did}
        _both_extra[s] = (c1, c2, dd_all)
    txt = "\n".join(lines); op.with_suffix(".txt").write_text(txt, encoding="utf-8"); op.with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"); print(txt)
    print_both_test_rendering(variant, _both_extra)
if __name__ == "__main__": main()

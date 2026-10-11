# -*- coding: utf-8 -*-
"""Tag-match P@3 and tag agreement under re-extracted tags.
usage: python3 src/42_tagmatch_qwen.py [--tags results/qwen_tags_20260917.csv]
(a) Agreement between the re-extracted tags and the Solar tags on all works, and of each extractor with the
    author's labels on the 60 validated works; tag-match flip rate over 91 queries x all works.
(b) Tag-match P@3 per system and condition from the released retrieval files, with the six pairwise contrasts
    (paired t, Wilcoxon, d_z, bootstrap CI, Holm m=10 within system) under the re-extracted tags and, for
    reference, under the Solar tags.
Corpus-wide statistics use the analysis corpus (data/public/analysis_corpus_ids.txt).
Outputs: results/analysis_tagmatch_qwen_2518.txt / .json"""
import json, csv, argparse, collections
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
REPO = Path(__file__).resolve().parents[1]; HERE = REPO / "results"
RET = {"solar": "retrieval_full_n91_pure_20261011_010640.json", "e5": "retrieval_e5_n91_20261011_010640.json", "bm25": "retrieval_bm25_n91_20261011_010640.json"}
FAM10 = [("E", "D"), ("E", "C"), ("D", "C"), ("B", "A"), ("C", "A"), ("C", "B"), ("D", "A"), ("E", "A"), ("D", "B"), ("E", "B")]
SHOW = FAM10[:6] + FAM10[6:8]  # the six main contrasts, then D-A and E-A
norm = lambda x: sorted({s.strip() for s in str(x).replace("[", "").replace("]", "").replace("'", "").split(",") if s.strip()})
def holm(ps):
    ps = np.asarray(ps, float); order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order): run = max(run, (m - r) * ps[i]); adj[i] = min(run, 1.0)
    return adj
def dz(diff): return diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) > 0 else 0.0
def boot_ci(diff, n=10000, seed=42):
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(diff), (n, len(diff))); b = diff[idx]; sd = b.std(axis=1, ddof=1); sd[sd == 0] = np.nan
    return np.nanpercentile(b.mean(axis=1) / sd, [2.5, 97.5])
def match(exp, wv, narr, emo):
    w = exp.get("세계관"); n_ = set(((exp.get("서사형") or {}).get("include_any")) or []); e_ = set(((exp.get("정서") or {}).get("include_any")) or [])
    return ((w is None) or wv == w) and ((not n_) or bool(n_ & set(narr))) and ((not e_) or bool(e_ & set(emo)))
def kappa(a, b):
    cats = sorted(set(a) | set(b)); n = len(a); po = np.mean([x == y for x, y in zip(a, b)]); pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")
def multi(M, H):
    # M = candidate labels, H = reference labels (src/38 convention: precision/recall of the candidate against the reference)
    # Pairs where both label sets are empty are excluded from both statistics; their count is reported.
    keep = [(h, m) for h, m in zip(H, M) if set(h) | set(m)]; n_empty = len(H) - len(keep)
    any_ = np.mean([bool(set(h) & set(m)) for h, m in keep]); jac = np.mean([len(set(h) & set(m)) / len(set(h) | set(m)) for h, m in keep])
    labs = sorted({l for x in H + M for l in x}); per = {}
    for l in labs:
        tp = sum(l in h and l in m for h, m in zip(H, M)); fp = sum(l not in h and l in m for h, m in zip(H, M)); fn = sum(l in h and l not in m for h, m in zip(H, M))
        per[l] = {"n_candidate": sum(l in m for m in M), "n_reference": sum(l in h for h in H), "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None}
    return any_, jac, n_empty, per
def agreement(tagsA, tagsB, ids, label):
    # tagsA = candidate extractor, tagsB = reference (Solar tags for the corpus-wide comparison; the author for the 60 works)
    wa = [tagsA[i]["worldview"] for i in ids]; wb = [tagsB[i]["worldview"] for i in ids]
    na, nj, ne, npl = multi([tagsA[i]["narrative"] for i in ids], [tagsB[i]["narrative"] for i in ids]); ea, ej, ee, epl = multi([tagsA[i]["emotion"] for i in ids], [tagsB[i]["emotion"] for i in ids])
    agree = float(np.mean([x == y for x, y in zip(wa, wb)]))
    return {"pair": label, "n": len(ids), "worldview_raw": agree, "worldview_kappa": kappa(wa, wb), "worldview_pabak": 2 * agree - 1, "narrative_any": na, "narrative_jaccard": nj, "narrative_both_empty": ne, "emotion_any": ea, "emotion_jaccard": ej, "emotion_both_empty": ee,
            "worldview_counts_A": dict(collections.Counter(wa)), "worldview_counts_B": dict(collections.Counter(wb)), "narrative_per_label": npl, "emotion_per_label": epl}
def fmt_agree(a): return (f"{a['pair']:32} n={a['n']:4d} | worldview raw {a['worldview_raw']:.3f} κ {a['worldview_kappa']:.3f} PABAK {a['worldview_pabak']:.3f} (A {a['worldview_counts_A']} / B {a['worldview_counts_B']}) | narrative any {a['narrative_any']:.3f} Jaccard {a['narrative_jaccard']:.3f} (both empty {a['narrative_both_empty']}) | emotion any {a['emotion_any']:.3f} Jaccard {a['emotion_jaccard']:.3f} (both empty {a['emotion_both_empty']})"
                          + f"\n{'':34}narrative per-label (precision/recall of the candidate against the reference): {json.dumps(a['narrative_per_label'], ensure_ascii=False)}\n{'':34}emotion per-label: {json.dumps(a['emotion_per_label'], ensure_ascii=False)}")
def p_at_3(ret, tags, qs):
    per = {c: {} for c in "ABCDE"}
    for q in ret["results"]:
        exp = qs[q["query_id"]]["expected"]
        for c, res in q["condition_results"].items():
            ids = res["top10_ids"][:3]
            if not ids: continue
            per[c][q["query_id"]] = np.mean([match(exp, tags[d]["worldview"], tags[d]["narrative"], tags[d]["emotion"]) if d in tags else 0.0 for d in ids])
    return per
def contrasts(per):
    qs_all = sorted(set.intersection(*[set(per[c]) for c in "ABCDE"])); res = {}
    for a, b in FAM10:
        da = np.array([per[a][q] for q in qs_all]); db = np.array([per[b][q] for q in qs_all]); diff = da - db
        p = stats.ttest_rel(da, db).pvalue; pw = stats.wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
        res[(a, b)] = {"n": len(qs_all), "delta": float(diff.mean()), "d": float(dz(diff)), "p_t": float(p), "p_w": float(pw), "diff": diff}
    for k, ph in zip(FAM10, holm([res[k]["p_t"] for k in FAM10])): res[k]["p_holm10"] = float(ph); res[k]["ci"] = [float(x) for x in boot_ci(res[k]["diff"])]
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


def print_both_test_tagmatch(out, zero_flags):
    for s, labs in out["p_at_3"].items():
        for lab, block in labs.items():
            ks = [f"{a}-{b}" for a, b in FAM10]
            h_w = dict(zip(ks, _holm_adj([block["contrasts"][k]["p_w"] for k in ks])))
            for line in _both_header(f"{s} tag-match P@3 under {lab} tags", "Holm over the 10 pairwise condition contrasts (m=10)"):
                print(line)
            for k in ks:
                r = block["contrasts"][k]
                print(_both_line(k, r["d"], r["p_t"], r["p_w"], r["p_holm10"], h_w[k], zero_flags.get((s, lab, k), False)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tags", default=str(HERE / "qwen_tags_20260917.csv"))
    ap.add_argument("--retrieval", default=None, help="explicit retrieval files: solar=...,e5=...,bm25=... (names in results/)")
    ap.add_argument("--corpus_ids", default=str(REPO / "data" / "public" / "analysis_corpus_ids.txt"), help="restrict corpus-wide statistics to these works")
    ap.add_argument("--out_prefix", default="analysis_tagmatch_qwen_2518"); a = ap.parse_args()
    if a.corpus_ids:
        print(f"corpus ids sha256 {__import__('hashlib').sha256(Path(a.corpus_ids).read_bytes()).hexdigest()}")
    if a.retrieval: RET.update(dict(kv.split("=", 1) for kv in a.retrieval.split(",")))
    print(f"files: retrieval {RET} | corpus {Path(a.corpus_ids).name if a.corpus_ids else 'all released works'}")
    pub = pd.read_csv(REPO / "data" / "public" / "data_public.csv", dtype=str).fillna(""); pub["doc_id"] = pub["isbn"] + "_" + pub["order"]
    solar = {r["doc_id"]: {"worldview": r["worldview"], "narrative": norm(r["narrative_type"]), "emotion": norm(r["emotion"])} for _, r in pub.iterrows()}
    new = pd.read_csv(a.tags, dtype=str).fillna("")
    qwen = {r["doc_id"]: {"worldview": r["worldview"], "narrative": norm(r["narrative_type"]), "emotion": norm(r["emotion"])} for _, r in new.iterrows()}
    assert set(qwen) == set(solar), "tag table must cover exactly the released works"
    src_counts = dict(collections.Counter(new["source"])) if "source" in new else {}
    author_rows = list(csv.DictReader(open(REPO / "human_tag_validation" / "author_labels_60.csv", encoding="utf-8")))
    author = {r["doc_id"]: {"worldview": r["worldview"], "narrative": norm(r["narrative"]), "emotion": norm(r["emotion"])} for r in author_rows}
    b = json.loads((REPO / "benchmark" / "benchmark_main_final.json").read_text(encoding="utf-8")); qs = {q["id"]: q for q in (b["queries"] if isinstance(b, dict) else b)}
    out = {"tags_file": Path(a.tags).name, "source_counts": src_counts, "agreement": [], "flip": {}, "p_at_3": {}}
    lines = [f"tag re-extraction — {Path(a.tags).name}; sources {src_counts}", "=== tag agreement"]
    all_ids = sorted(solar); a60 = sorted(author)
    if a.corpus_ids:  # the tag tables cover every released work (checked above); statistics use the analysis corpus
        keep = set(Path(a.corpus_ids).read_text(encoding="utf-8").split()); all_ids = [i for i in all_ids if i in keep]
    qwen_only = sorted(set(new.loc[new["source"] == "qwen", "doc_id"]) & set(all_ids)) if "source" in new else all_ids
    out["fallback_in_author60"] = len(set(a60) - set(qwen_only)); lines.append(f"author-labelled works with solar_fallback tags: {out['fallback_in_author60']} of 60")
    for lab, A, B, ids in [("qwen vs solar (all)", qwen, solar, all_ids), ("qwen vs solar (qwen-tagged only)", qwen, solar, qwen_only), ("qwen vs author (60)", qwen, author, a60), ("solar vs author (60)", solar, author, a60)]:
        if not ids: continue
        ag = agreement(A, B, ids, lab); out["agreement"].append(ag); lines.append(fmt_agree(ag))
        lines.append(f"{'':34}full precision: worldview raw {ag['worldview_raw']:.6f} κ {ag['worldview_kappa']:.6f} | narrative any {ag['narrative_any']:.6f} | emotion any {ag['emotion_any']:.6f}")
    # McNemar (exact binomial) on the paired agree/disagree outcomes of the two extractors against the author, on the 60 works
    mc = {}
    for dim, f in [("worldview", lambda t, i: t[i]["worldview"] == author[i]["worldview"]), ("narrative_any", lambda t, i: bool(set(t[i]["narrative"]) & set(author[i]["narrative"]))), ("emotion_any", lambda t, i: bool(set(t[i]["emotion"]) & set(author[i]["emotion"])))]:
        b = sum(f(qwen, i) and not f(solar, i) for i in a60); c = sum(f(solar, i) and not f(qwen, i) for i in a60)
        mc[dim] = {"qwen_only_agrees": b, "solar_only_agrees": c, "p_mcnemar_exact": float(stats.binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0}
    out["mcnemar_vs_author60"] = mc; lines.append(f"McNemar (qwen vs solar agreement with the author, 60 works): {json.dumps(mc)}")
    flip = tot = s_true = q_true = 0
    for q in qs.values():
        for d in all_ids:
            sm = match(q["expected"], solar[d]["worldview"], solar[d]["narrative"], solar[d]["emotion"]); qm = match(q["expected"], qwen[d]["worldview"], qwen[d]["narrative"], qwen[d]["emotion"])
            tot += 1; flip += (sm != qm); s_true += sm; q_true += qm
    out["flip"] = {"flips": flip, "total": tot, "rate": flip / tot, "solar_true": s_true, "qwen_true": q_true, "random_baseline_solar": s_true / tot, "random_baseline_qwen": q_true / tot}
    lines.append(f"tag-match flips over 91 queries x {len(all_ids)} works: {flip}/{tot} = {flip / tot:.3f} (solar-true {s_true}, qwen-true {q_true})")
    lines.append(f"random-tag baseline (expected P@3 of a random work): solar {s_true / tot:.3f} -> qwen {q_true / tot:.3f}")
    _zero = {}
    for s in RET:
        ret = json.loads((HERE / RET[s]).read_text(encoding="utf-8"))
        for lab, tags in [("qwen", qwen), ("solar", solar)]:
            per = p_at_3(ret, tags, qs); res, qa = contrasts(per)
            _zero.update({(s, lab, f"{x}-{y}"): not np.any(v["diff"] != 0) for (x, y), v in res.items()})
            means = {c: float(np.mean([per[c][q] for q in qa])) for c in "ABCDE"}
            out["p_at_3"].setdefault(s, {})[lab] = {"means": means, "contrasts": {f"{k[0]}-{k[1]}": {kk: vv for kk, vv in v.items() if kk != "diff"} for k, v in res.items()}}
            lines.append(f"\n=== {s} P@3 under {lab} tags (queries {len(qa)}): " + ", ".join(f"{c} {means[c]:.3f}" for c in "ABCDE"))
            lines += [f"  {x}-{y} " + fmt(res[(x, y)]) for x, y in SHOW]
    txt = "\n".join(lines); (HERE / f"{a.out_prefix}.txt").write_text(txt + "\n", encoding="utf-8")
    (HERE / f"{a.out_prefix}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"); print(txt)
    print_both_test_tagmatch(out, _zero)
if __name__ == "__main__":
    main()

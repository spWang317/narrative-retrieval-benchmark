# -*- coding: utf-8 -*-
"""Human tag validation, schema-fit, fidelity and error statistics.
Inputs: human_tag_validation/author_labels_60.csv (the author's labels and ratings for 60 stratified works) and
data/public/data_public.csv (the model tags). Reports agreement on worldview (raw, kappa, PABAK), narrative type and emotion
(any-overlap, Jaccard, per-label precision/recall), the share of tag-match decisions across the 91 queries that flip when the
model tags are replaced by the author's tags, schema fit of each work to the Freytag and giseungjeongyeol stages (means with
paired t and Wilcoxon, preference by rule and as chosen), fidelity, and summaries stating an event absent from or
contradicted by the work (per schema, either, both, of the 120 summaries, exact McNemar) with event totals."""
import csv, json, collections
from pathlib import Path
import numpy as np
from scipy import stats
REPO = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(open(REPO / "human_tag_validation" / "author_labels_60.csv", encoding="utf-8")))
pub = {f"{r['isbn']}_{r['order']}": r for r in csv.DictReader(open(REPO / "data" / "public" / "data_public.csv", encoding="utf-8"))}
norm = lambda x: sorted({s.strip() for s in str(x).replace("[", "").replace("]", "").replace("'", "").split(",") if s.strip()})
hw = [r["worldview"] for r in rows]; mw = [pub[r["doc_id"]]["worldview"] for r in rows]
agree = np.mean([a == b for a, b in zip(hw, mw)])
def kappa(a, b):
    cats = sorted(set(a) | set(b)); n = len(a); po = np.mean([x == y for x, y in zip(a, b)]); pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")
def multi(field, mfield):
    H = [norm(r[field]) for r in rows]; M = [norm(pub[r["doc_id"]][mfield]) for r in rows]
    any_ = np.mean([bool(set(h) & set(m)) for h, m in zip(H, M)]); jac = np.mean([len(set(h) & set(m)) / len(set(h) | set(m)) for h, m in zip(H, M)])
    labs = sorted({l for x in H + M for l in x}); pr = {}
    for l in labs:
        tp = sum(l in h and l in m for h, m in zip(H, M)); fp = sum(l not in h and l in m for h, m in zip(H, M)); fn = sum(l in h and l not in m for h, m in zip(H, M))
        pr[l] = {"n_author": sum(l in h for h in H), "n_model": sum(l in m for m in M), "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None}
    return any_, jac, pr
na, nj, npr = multi("narrative", "narrative_type"); ea, ej, epr = multi("emotion", "emotion")
b = json.loads((REPO / "benchmark" / "benchmark_main_final.json").read_text(encoding="utf-8")); qs = b["queries"] if isinstance(b, dict) else b
def match(exp, wv, narr, emo):
    w = exp.get("세계관"); n_ = set(((exp.get("서사형") or {}).get("include_any")) or []); e_ = set(((exp.get("정서") or {}).get("include_any")) or [])
    return ((w is None) or wv == w) and ((not n_) or bool(n_ & set(narr))) and ((not e_) or bool(e_ & set(emo)))
flip = tot = m_true = h_true = 0
for q in qs:
    for r in rows:
        k = pub[r["doc_id"]]; mm = match(q["expected"], k["worldview"], norm(k["narrative_type"]), norm(k["emotion"])); hm = match(q["expected"], r["worldview"], norm(r["narrative"]), norm(r["emotion"]))
        tot += 1; flip += (mm != hm); m_true += mm; h_true += hm
lines = []
lines.append(f"n={len(rows)} works; sampling strata: {dict(collections.Counter(r['stratum'] for r in rows))}; author-labelled fantastical {sum(w == '환상' for w in hw)}")
lines.append(f"worldview: raw agreement {agree:.3f} | kappa {kappa(hw, mw):.3f} | PABAK {2 * agree - 1:.3f}")
lines.append(f"worldview label counts (author vs model): {dict(collections.Counter(hw))} vs {dict(collections.Counter(mw))}")
lines.append(f"narrative: any-overlap {na:.3f} | Jaccard {nj:.3f} | per-label {json.dumps(npr, ensure_ascii=False)}")
n_dis = sum(not (set(norm(r["narrative"])) & set(norm(pub[r["doc_id"]]["narrative_type"]))) for r in rows)
dis = collections.Counter((",".join(norm(pub[r["doc_id"]]["narrative_type"])), ",".join(norm(r["narrative"]))) for r in rows if not (set(norm(r["narrative"])) & set(norm(pub[r["doc_id"]]["narrative_type"]))))
lines.append(f"narrative disagreements (no shared label): {n_dis}; model -> author pairs: {[(f'{m}->{h}', c) for (m, h), c in dis.most_common()]}")
lines.append(f"emotion: any-overlap {ea:.3f} | Jaccard {ej:.3f} | per-label {json.dumps(epr, ensure_ascii=False)}")
lines.append(f"tag-match flips over 91 queries x 60 works: {flip}/{tot} = {flip / tot:.3f} (model-true {m_true}, author-true {h_true})")
n = len(rows)
arr = lambda k: np.array([float(r[k]) for r in rows])
ff, gf, ffi, gfi, fe, ge = (arr(k) for k in ("freytag_fit", "gsjg_fit", "freytag_fidelity", "gsjg_fidelity", "freytag_errors", "gsjg_errors"))
rule = collections.Counter("F" if a > b else "G" if b > a else "=" for a, b in zip(ff, gf))
chosen = collections.Counter(r["better"] for r in rows)
agree_rule = sum(r["better"] == ("F" if a > b else "G" if b > a else "=") for r, a, b in zip(rows, ff, gf))
wil = lambda a, b: stats.wilcoxon(a, b).pvalue if np.any(a != b) else float("nan")
fy, gy = fe >= 1, ge >= 1
lines.append(f"schema fit: mean Freytag {ff.mean():.2f} (sd {ff.std(ddof=1):.2f}) vs giseungjeongyeol {gf.mean():.2f} "
             f"(sd {gf.std(ddof=1):.2f}), paired t p={stats.ttest_rel(gf, ff).pvalue:.4f}, Wilcoxon p={wil(gf, ff):.4f}")
lines.append(f"fit distribution Freytag {dict(sorted(collections.Counter(ff.astype(int).tolist()).items()))} | "
             f"giseungjeongyeol {dict(sorted(collections.Counter(gf.astype(int).tolist()).items()))}")
lines.append(f"preference by rule (higher fit wins, equal = tie): G {rule['G']}, F {rule['F']}, tie {rule['=']}")
lines.append(f"preference as chosen: G {chosen['G']}, F {chosen['F']}, tie {chosen['=']}; chosen = rule in {agree_rule}/{n}")
lines.append(f"fidelity: mean Freytag {ffi.mean():.2f} vs giseungjeongyeol {gfi.mean():.2f}, paired t "
             f"p={stats.ttest_rel(gfi, ffi).pvalue:.4f}, Wilcoxon p={wil(gfi, ffi):.4f}")
lines.append(f"summaries with >=1 event absent from or contradicted by the work: Freytag {fy.sum()} of {n} ({fy.mean():.0%}), "
             f"giseungjeongyeol {gy.sum()} of {n} ({gy.mean():.0%}), either {(fy | gy).sum()} of {n} works "
             f"({(fy | gy).mean():.0%}), both {(fy & gy).sum()}; {fy.sum() + gy.sum()} of {2 * n} summaries "
             f"({(fy.sum() + gy.sum()) / (2 * n):.0%}); McNemar-exact F vs G p="
             f"{stats.binomtest(int((fy & ~gy).sum()), int((fy ^ gy).sum())).pvalue if (fy ^ gy).any() else float('nan'):.3f}")
lines.append(f"event counts: total Freytag {int(fe.sum())}, giseungjeongyeol {int(ge.sum())}, all {int(fe.sum() + ge.sum())}; "
             f"per summary mean Freytag {fe.mean():.2f}, giseungjeongyeol {ge.mean():.2f}; max {int(fe.max())} / {int(ge.max())}")
lines.append("rule for the error count: a concrete event, action, or end-state absent from or contradicted by the work counts; "
             "evaluative or psychological characterizations and misplaced or reordered real events do not")
out = "\n".join(lines); (REPO / "human_tag_validation" / "stats_author60.txt").write_text(out + "\n", encoding="utf-8"); print(out)

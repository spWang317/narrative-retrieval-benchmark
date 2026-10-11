# -*- coding: utf-8 -*-
"""Reporting script for manuscript figures that are not printed by an analysis script.

--corpus   Corpus description over the analysis corpus (2,518) and the length-filtered collection
           (2,558 rows of data_public.csv): work and book counts, median length and 5th/95th percentiles (characters, sentences), worldview
           counts, share of translated works (country recorded and not Korea), one-line summary length, works without
           a narrative-type label, share of works within the 7,500-character input cap, mE5 coverage of condition A
           (characters inside the 512-token window), Freytag vs giseungjeongyeol stage-text length (sum of stage-field
           characters, labels excluded) on the corpus and on the summarizer-replication subcorpus.
           Reads the withheld processed CSVs for lengths only; prints aggregates only.
--results  Figures derived from analysis outputs over the corpus: B-A attenuation under the tags-only judge
           ("about X%"), condition-A shift and dispersion ratio under the full-text judge, share of reranked top-3 slots
           not in the first-stage top-3, dagger tables (pair-averaged d from 36 per rendering; judgment-level d from 13's
           final_summary), the difference between judgment-level and pair-averaged d, and the P@3 gate (retrieval eval
           block vs the tag-match rule of 42_tagmatch_qwen.py under the released tags), and the power of the paired t
           (queries needed for d = 0.15 and 0.20 at 80% power, detectable d at n = 91).
--gate FILE[,FILE]  Structure gate for judge files of the main lists (48, 15) and of the label-removed and
           summarizer conditions (32, 28): no work outside the analysis corpus, no duplicate (query, condition, rank),
           3 ok rows per (query, condition), 91 queries.
Output: results/report_numbers_2518.txt (--corpus) and results/report_numbers_2518_results.txt (--results).

Usage:
  python src/50_report_numbers.py --corpus
  python src/50_report_numbers.py --results --rendering tags_only=...,full_text=...,qwen_tags=...
         --reranked solar=...,e5=...,bm25=... --retrieval solar=...,e5=...,bm25=... --summary <final_summary>
  python src/50_report_numbers.py --gate results/<judge file>,results/<judge file>
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
PROC = ROOT / "data" / "processed"
PUB = ROOT / "data" / "public"
RAW = ROOT / "data" / "raw" / "data.csv"  # withheld; row count only
NONSOLAR = None  # summarizer-replication retrieval file (--nonsolar_retrieval)
SD = ["발단", "상승", "절정", "하강", "결말"]
SE = ["기", "승", "전", "결"]
FAM10 = [("B", "A"), ("C", "A"), ("D", "A"), ("E", "A"), ("C", "B"), ("D", "B"), ("E", "B"), ("D", "C"), ("E", "C"), ("E", "D")]
SHOW = [("E", "D"), ("E", "C"), ("D", "C"), ("B", "A"), ("C", "A"), ("C", "B")]


def corpus_ids():
    return set((PUB / "analysis_corpus_ids.txt").read_text(encoding="utf-8").split())


def pct(x):
    return f"{100 * x:.1f}%"


def corpus():
    keep = corpus_ids()
    lines = []
    if RAW.exists():
        lines.append(f"raw collection rows: {len(pd.read_csv(RAW, usecols=[0]))}")
    pub = pd.read_csv(PUB / "data_public.csv", dtype=str)
    pub["doc_id"] = pub["isbn"] + "_" + pub["order"]
    books = pd.read_csv(PUB.parent / "book_list_summary.csv", dtype=str)
    text = pd.read_csv(PROC / "data_filtered.csv", usecols=["isbn", "order", "text"], dtype=str).fillna("")
    text["doc_id"] = text["isbn"] + "_" + text["order"]
    tlen = dict(zip(text["doc_id"], text["text"].str.len()))
    fr = pd.read_csv(PROC / "data_freytag_tagged.csv", usecols=["isbn", "order"] + SD, dtype=str).fillna("")
    gs = pd.read_csv(PROC / "data_giseungjeongyeol_tagged.csv", usecols=["isbn", "order"] + SE, dtype=str).fillna("")
    for df in (fr, gs):
        df["doc_id"] = df["isbn"] + "_" + df["order"]
    dsum = dict(zip(fr["doc_id"], fr[SD].apply(lambda r: sum(len(v.strip()) for v in r), axis=1)))
    esum = dict(zip(gs["doc_id"], gs[SE].apply(lambda r: sum(len(v.strip()) for v in r), axis=1)))

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-large")
    full = dict(zip(text["doc_id"], text["text"]))

    for label, df in (("analysis corpus", pub[pub["doc_id"].isin(keep)]), ("length-filtered collection", pub)):
        cc = df["char_count"].astype(float)
        sc = df["sentence_count"].astype(float)
        lens = np.array([tlen[d] for d in df["doc_id"]], float)
        country = df["country"].fillna("").str.strip()
        trans = (country != "") & (country != "한국")
        ol = df["one_line_summary"].fillna("").str.len()
        wv = df["worldview"].value_counts().to_dict()
        lines.append(f"=== {label}: works {len(df)} | books {df['isbn'].nunique()} of {len(books)} listed "
                     f"({len(books) - df['isbn'].nunique()} listed books contribute no work)")
        lines.append(f"  char_count equals len(text) for {int((cc.values == lens).sum())}/{len(df)} works "
                     f"(max |diff| {np.abs(cc.values - lens).max():.0f})")
        lines.append(f"  length (len(text)) median {np.median(lens):.0f} | p5 {np.percentile(lens, 5):.0f} | p95 {np.percentile(lens, 95):.0f} "
                     f"| max {lens.max():.0f} | within 7,500 chars {pct((lens <= 7500).mean())}")
        lines.append(f"  sentences median {np.median(sc):.0f} | p5 {np.percentile(sc, 5):.0f} | p95 {np.percentile(sc, 95):.0f}")
        lines.append(f"  worldview {wv} | everyday {pct(wv.get('일상', 0) / len(df))}")
        lines.append(f"  translated (country recorded, not 한국) {int(trans.sum())}/{len(df)} = {pct(trans.mean())} "
                     f"| country not recorded {int((country == '').sum())}")
        lines.append(f"  one-line summary chars mean {ol.mean():.1f} max {ol.max()} | longer than 20: {pct((ol > 20).mean())}")
        lines.append(f"  one-line summary longer than 20 chars: {int((ol > 20).sum())}/{len(df)} = {100 * (ol > 20).mean():.4f}%")
        lines.append(f"  narrative-type label empty: {int(df['narrative_type'].isna().sum())} | emotion empty: {int(df['emotion'].isna().sum())}")
        cov = []
        for d in df["doc_id"]:
            enc = tok("passage: " + full[d][:2000], add_special_tokens=True, truncation=True, max_length=512,
                      return_offsets_mapping=True)
            ends = [e for s_, e in enc["offset_mapping"] if e > 0]
            cov.append(max(0, (max(ends) if ends else 0) - len("passage: ")))
        cov = np.array(cov, float)
        lines.append(f"  mE5 condition A: characters inside the 512-token window median {np.median(cov):.0f} "
                     f"(= {pct(np.median(cov) / np.median(lens))} of the median length, {pct(np.median(cov) / np.percentile(lens, 95))} of p95)")
        ids = [d for d in df["doc_id"] if d in keep]
        if ids:
            dm, em = np.mean([dsum[d] for d in ids]), np.mean([esum[d] for d in ids])
            lines.append(f"  stage text (sum of stage fields, labels excluded) over {len(ids)} corpus works: Freytag {dm:.2f} | "
                         f"giseungjeongyeol {em:.2f} | Freytag longer by {pct(dm / em - 1)}")

    retr = [Path(NONSOLAR)] if NONSOLAR else sorted(RES.glob("retrieval_nonsolar_2518_*.json"))
    if retr:
        sub = set(json.loads(retr[-1].read_text(encoding="utf-8"))["doc_ids"])
        meta = json.loads((PROC / "nonsolar_meta.json").read_text(encoding="utf-8"))
        q = {"D": [], "E": []}
        for line in (PROC / "qwen_summaries.jsonl").read_text(encoding="utf-8").splitlines():
            o = json.loads(line)
            if o.get("ok") and o["doc_id"] in sub:
                q[o["cond"]].append(sum(len(v) for v in o["data"].values()))
        sd = np.mean([sum(len(v) for v in meta[d]["solar_D"].values()) for d in sub])
        se = np.mean([sum(len(v) for v in meta[d]["solar_E"].values()) for d in sub])
        lines.append(f"=== summarizer-replication subcorpus ({retr[-1].name}): works {len(sub)}")
        lines.append(f"  Solar Pro 2: Freytag {sd:.2f} | giseungjeongyeol {se:.2f} | Freytag longer by {pct(sd / se - 1)}")
        lines.append(f"  Qwen: Freytag {np.mean(q['D']):.2f} (n={len(q['D'])}) | giseungjeongyeol {np.mean(q['E']):.2f} "
                     f"(n={len(q['E'])}) | Freytag longer by {pct(np.mean(q['D']) / np.mean(q['E']) - 1)}")
    scripts = sorted(p_.name for p_ in (ROOT / "src").glob("[0-9][0-9]_*.py"))
    lines.append(f"=== numbered pipeline scripts in src/: {len(scripts)} ({scripts[0]} ... {scripts[-1]})")
    raw_n = len(pd.read_csv(RAW, usecols=[0])) if RAW.exists() else None
    if raw_n:
        lines.append(f"=== reduction from the raw collection ({raw_n} rows): length-filtered {len(pub)} = -{pct(1 - len(pub) / raw_n)}; "
                     f"analysis corpus {len(keep)} = -{pct(1 - len(keep) / raw_n)}")
    qt = pd.read_csv(RES / "qwen_tags_20260917.csv", dtype=str).fillna("")
    norm = lambda x: {t.strip() for t in str(x).replace("[", "").replace("]", "").replace("'", "").split(",") if t.strip()}
    qn = dict(zip(qt["doc_id"], qt["narrative_type"]))
    sn = dict(zip(pub["doc_id"], pub["narrative_type"].fillna("")))
    ids = sorted(keep)
    lines.append(f"=== narrative-type labels per work over the analysis corpus: re-extracted {np.mean([len(norm(qn[d])) for d in ids]):.3f} | "
                 f"released {np.mean([len(norm(sn[d])) for d in ids]):.3f}")
    txt = "\n".join(lines)
    (RES / "report_numbers_2518.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)


def holm(ps):
    o = np.argsort(ps)
    m = len(ps)
    adj = [0.0] * m
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, ps[i] * (m - k))
        adj[i] = min(run, 1.0)
    return adj


def dagger(js):
    """Per system and contrast: Holm (m=10) significant under both the paired t and the Wilcoxon test."""
    out = {}
    for s, block in js["systems"].items():
        for col in [k for k in block if k not in ("universe", "common_pairs", "r1_only", "variant_only", "neither", "DiD")]:
            ph_w = holm([block[col][f"{a}-{b}"]["p_w"] for a, b in FAM10])
            for (a, b), pw in zip(FAM10, ph_w):
                r = block[col][f"{a}-{b}"]
                out[(s, col, f"{a}-{b}")] = (round(r["d"], 2), r["p_holm10"] <= 0.05 and pw <= 0.05)
    return out


def dagger_detail(js):
    """Holm-adjusted p-values (m=10) behind each dagger: paired t (from 36) and Wilcoxon (adjusted here)."""
    out = {}
    for s, block in js["systems"].items():
        for col in [k for k in block if k not in ("universe", "common_pairs", "r1_only", "variant_only", "neither", "DiD")]:
            ph_w = holm([block[col][f"{a}-{b}"]["p_w"] for a, b in FAM10])
            for (a, b), pw in zip(FAM10, ph_w):
                r = block[col][f"{a}-{b}"]
                out[(s, col, f"{a}-{b}")] = (r["p_holm10"], pw)
    return out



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


def print_both_test_table1(new, path):
    """Per rendering file (36 output): d, raw p_t / p_w, Holm p_t (36) / Holm p_w (m=10) and the both-test dagger for the
    displayed contrasts of each column. Zero-difference cases are reported in the 36 log (p_w = 1 there)."""
    for variant in sorted(new):
        js = json.loads(path(new[variant]).read_text(encoding="utf-8"))
        for s, block in js["systems"].items():
            for col in [k for k in block if k not in ("universe", "common_pairs", "r1_only", "variant_only", "neither", "DiD")]:
                ph_w = dict(zip(FAM10, holm([block[col][f"{a}-{b}"]["p_w"] for a, b in FAM10])))
                for line in _both_header(f"{variant} file, {s} {col} (pair-averaged d)", "Holm over the 10 pairwise condition contrasts (m=10)"):
                    print(line)
                for a, b in SHOW:
                    r = block[col][f"{a}-{b}"]
                    print(_both_line(f"{a}-{b}", r["d"], r["p_t"], r["p_w"], r["p_holm10"], ph_w[(a, b)]))


def results(args):
    kv = lambda arg: dict(x.split("=", 1) for x in arg.split(",")) if arg else {}
    path = lambda p: Path(p) if Path(p).is_absolute() else RES / p
    lines = []
    new = kv(args.rendering)
    if "tags_only" in new:
        tj = json.loads(path(new["tags_only"]).read_text(encoding="utf-8"))
        att = {s: 1 - b["tags_only"]["B-A"]["d"] / b["R1"]["B-A"]["d"] for s, b in tj["systems"].items()}
        x = np.mean(list(att.values()))
        lines.append(f"B-A attenuation under tags only (1 - d_tags/d_card, pair-averaged): {json.dumps({k: round(v, 3) for k, v in att.items()})} "
                     f"mean {x:.3f} | rounded to 10% {int(round(x * 10)) * 10}% | range across systems {100 * (max(att.values()) - min(att.values())):.1f} points")
    if "full_text" in new:
        txt = path(new["full_text"]).with_suffix(".txt").read_text(encoding="utf-8")
        shifts, sys_name = {}, None
        for line in txt.splitlines():
            m = re.match(r"=== (\w+) ", line)
            if m:
                sys_name = m.group(1)
            if line.startswith("condition means R1 -> variant") and sys_name:
                shifts[sys_name] = {c: float(b) - float(a) for c, a, b in re.findall(r"(\w): ([\d.]+)->([\d.]+)", line)}
        fj = json.loads(path(new["full_text"]).read_text(encoding="utf-8"))
        ratios = [r["sd_ratio"] for b in fj["systems"].values() for r in b["DiD"].values() if r.get("sd_ratio")]
        a_shift = [v["A"] for v in shifts.values()]
        lines.append(f"full-text judge: condition shifts per system {json.dumps({s: {c: round(v, 2) for c, v in d.items()} for s, d in shifts.items()})}")
        lines.append(f"  condition A shift range {min(a_shift):.2f}-{max(a_shift):.2f} | SD ratio of paired differences range {min(ratios):.2f}-{max(ratios):.2f}")
    for variant in sorted(new):
        dn = dagger(json.loads(path(new[variant]).read_text(encoding="utf-8")))
        lines.append(f"=== dagger table ({variant} file, pair-averaged): system | column | contrast | (d, dagger)")
        for k in sorted(dn):
            if k[2] in {f"{a}-{b}" for a, b in SHOW}:
                lines.append(f"  {k[0]:5} {k[1]:10} {k[2]} {dn[k]}")
        det = dagger_detail(json.loads(path(new[variant]).read_text(encoding="utf-8")))
        lines.append(f"--- Holm-adjusted p ({variant} file): system | column | contrast | p_holm t | p_holm Wilcoxon")
        for k in sorted(det):
            if k[2] in {f"{a}-{b}" for a, b in SHOW}:
                lines.append(f"  {k[0]:5} {k[1]:10} {k[2]} {det[k][0]:.6f} {det[k][1]:.6f}")
    if args.summary:
        sn = json.loads(path(args.summary).read_text(encoding="utf-8"))
        lines.append("=== dagger table (13 final_summary, judgment level): system | contrast | (d, dagger)")
        for sysname, block in sn["systems"].items():
            for desc, r in block.get("contrasts", {}).items():
                cur = (round(r["d"], 2), r["holm_survives_t"] and r["holm_survives_wilcoxon"])
                lines.append(f"  {sysname:5} {desc:22} {cur}")
    if args.summary and "tags_only" in new:
        sn = json.loads(path(args.summary).read_text(encoding="utf-8"))
        r1 = json.loads(path(new["tags_only"]).read_text(encoding="utf-8"))
        diffs = []
        for sysname, block in sn["systems"].items():
            for desc, r in block.get("contrasts", {}).items():
                key = desc.split(" ")[0]
                pa = r1["systems"][sysname]["R1"][key]["d"]
                diffs.append((abs(r["d"] - pa), sysname, key, r["d"], pa))
        mx = max(diffs)
        lines.append("=== judgment-level d (13) vs pair-averaged d (36, summary card): " + "; ".join(
            f"{s_} {k} {a:+.4f}/{b:+.4f}" for _, s_, k, a, b in sorted(diffs, key=lambda x: (x[1], x[2]))))
        lines.append(f"  max |difference| {mx[0]:.4f} at {mx[1]} {mx[2]} (judgment-level {mx[3]:+.4f}, pair-averaged {mx[4]:+.4f})")
    rr = kv(args.reranked)
    if rr:
        tot = promoted = 0
        for s, p in rr.items():
            for q in json.loads(path(p).read_text(encoding="utf-8"))["results"]:
                for res in q["condition_results"].values():
                    first = set(res["top10_ids"][:3])
                    tot += len(res["reranked_top3_ids"])
                    promoted += sum(x not in first for x in res["reranked_top3_ids"])
        lines.append(f"reranked top-3 slots not in the first-stage top-3: {promoted}/{tot} = {pct(promoted / tot)}")
    rt = kv(args.retrieval)
    if rt:
        pub = pd.read_csv(PUB / "data_public.csv", dtype=str).fillna("")
        pub["doc_id"] = pub["isbn"] + "_" + pub["order"]
        norm = lambda x: sorted({s.strip() for s in str(x).replace("[", "").replace("]", "").replace("'", "").split(",") if s.strip()})
        tags = {r.doc_id: (r.worldview, norm(r.narrative_type), norm(r.emotion)) for r in pub.itertuples()}

        def match(exp, wv, narr, emo):
            w = exp.get("세계관")
            n_ = set(((exp.get("서사형") or {}).get("include_any")) or [])
            e_ = set(((exp.get("정서") or {}).get("include_any")) or [])
            return ((w is None) or wv == w) and ((not n_) or bool(n_ & set(narr))) and ((not e_) or bool(e_ & set(emo)))
        for s, p in rt.items():
            d = json.loads(path(p).read_text(encoding="utf-8"))
            mism = sum(abs(np.mean([match(q["expected"], *tags[x]) for x in res["top10_ids"][:3]]) - res["eval"]["P@3"]) > 1e-9
                       for q in d["results"] for res in q["condition_results"].values())
            lines.append(f"P@3 gate {s}: retrieval eval block vs tag-match rule of 42, mismatching cells {mism}")
    lines += power_lines()
    txt = "\n".join(lines)
    (RES / "report_numbers_2518_results.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)
    print_both_test_table1(new, path)



def power_lines(alpha=0.05, power=0.80, n_obs=91):
    """Two-sided paired t at alpha: queries needed for d = 0.15 and 0.20 at the given power, and the d detectable with
    n_obs queries (exact noncentral t; statsmodels TTestPower if installed, otherwise scipy with an iterative solve)."""
    try:
        from statsmodels.stats.power import TTestPower
        tp = TTestPower()
        n_for = lambda d: tp.solve_power(effect_size=d, alpha=alpha, power=power, alternative="two-sided")
        d_for = lambda n: tp.solve_power(nobs=n, alpha=alpha, power=power, alternative="two-sided")
        how = "statsmodels TTestPower"
    except ImportError:
        from scipy import optimize, stats as st

        def pw(d, n):
            df, nc = n - 1, d * np.sqrt(n)
            crit = st.t.ppf(1 - alpha / 2, df)
            return st.nct.sf(crit, df, nc) + st.nct.cdf(-crit, df, nc)
        n_for = lambda d: optimize.brentq(lambda n: pw(d, n) - power, 2.0, 2000.0)
        d_for = lambda n: optimize.brentq(lambda d: pw(d, n) - power, 1e-6, 2.0)
        how = "scipy noncentral t, iterative solve"
    out = [f"=== power (two-sided paired t, alpha {alpha}, power {power:.0%}; {how})"]
    for d in (0.15, 0.20):
        n = n_for(d)
        out.append(f"  d = {d:.2f}: queries needed {n:.2f} -> {int(np.ceil(n))}")
    out.append(f"  n = {n_obs}: detectable d {d_for(n_obs):.4f}")
    return out


def gate(arg):
    keep = corpus_ids()
    bad = 0
    for p in arg.split(","):
        rows = json.loads(Path(p).read_text(encoding="utf-8"))["judgments"]
        ok = [j for j in rows if j.get("ok")]
        outside = sum(1 for j in ok if j["doc_id"] not in keep)
        keys = [(j["query_id"], j["condition"], j["rank"]) for j in ok]
        dup = len(keys) - len(set(keys))
        per = {}
        for j in ok:
            per[(j["query_id"], j["condition"])] = per.get((j["query_id"], j["condition"]), 0) + 1
        not3 = sum(1 for v in per.values() if v != 3)
        nq = len({j["query_id"] for j in ok})
        notok = len(rows) - len(ok)
        good = outside == 0 and dup == 0 and not3 == 0 and nq == 91 and notok == 0
        bad += not good
        print(f"gate {Path(p).name}: rows {len(rows)} | not ok {notok} | outside corpus {outside} | duplicate cells {dup} | "
              f"cells without exactly 3 rows {not3} | queries {nq} -> {'PASS' if good else 'FAIL'}")
    raise SystemExit(1 if bad else 0)


def main():
    global NONSOLAR
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--corpus", action="store_true")
    g.add_argument("--gate", default=None)
    g.add_argument("--results", action="store_true")
    ap.add_argument("--rendering", default=None)
    ap.add_argument("--reranked", default=None)
    ap.add_argument("--retrieval", default=None)
    ap.add_argument("--summary", default=None)
    ap.add_argument("--nonsolar_retrieval", default=None)
    a = ap.parse_args()
    NONSOLAR = a.nonsolar_retrieval
    if a.gate:
        gate(a.gate)
    corpus() if a.corpus else results(a)


if __name__ == "__main__":
    main()

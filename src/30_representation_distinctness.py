# -*- coding: utf-8 -*-
"""Representation-level schema distinctness.

Computes (1) same-work pairwise cosines between the C/D/E summary embeddings
(D-E vs. the flat-control calibration D-C / E-C, and the cross-work baseline)
by reading the vectors directly out of the Chroma indexes, and (2) the same
comparison in a purely lexical character n-gram TF-IDF space over the summary
texts, plus the D/E string-identity count.

Requires withheld artifacts (see Data Availability): the Chroma embedding
indexes for (1) and the tagged CSVs for (2). Released so the analysis is
auditable; it cannot be run from the public release alone.

Optional: --figure also renders the distinctness figure (adds a per-query D-E
top-3 overlap panel computed from the released retrieval files).
"""
import pickle
import sqlite3
from pathlib import Path

import hnswlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CORPUS = None  # analysis corpus ids (set in __main__ from --corpus_ids); None keeps every indexed work
FIGURE_RETRIEVAL = {}  # explicit retrieval files for panel (c): Solar=..., mE5=..., BM25=...
FIGURE_OUT = None  # explicit figure path (required with explicit retrieval files)
DBS = {
    "Solar": (ROOT / "chroma_db_solar", 4096),
    "mE5": (ROOT / "chroma_db_e5", 1024),
}


def load_condition(base: Path, dim: int, name: str) -> dict:
    con = sqlite3.connect(base / "chroma.sqlite3")
    colls = dict(con.execute("SELECT name, id FROM collections").fetchall())
    vecseg = {
        coll: seg
        for seg, scope, coll in con.execute("SELECT id, scope, collection FROM segments")
        if scope == "VECTOR"
    }
    cid = colls[name]
    segdir = base / vecseg[cid]
    meta = pickle.load(open(segdir / "index_metadata.pickle", "rb"))
    label_to_id = meta["label_to_id"]
    idx = hnswlib.Index(space="l2", dim=dim)
    idx.load_index(str(segdir), is_persistent_index=True)
    labels = sorted(label_to_id)
    vecs = np.array(idx.get_items(labels), dtype=np.float32)
    out = {label_to_id[l]: v for l, v in zip(labels, vecs)}
    for eid, blob in con.execute(
        "SELECT id, vector FROM embeddings_queue WHERE topic LIKE ?", (f"%{cid}%",)
    ):
        out[eid] = np.frombuffer(blob, dtype=np.float32)
    return {k: v / np.linalg.norm(v) for k, v in out.items()}


def main():
    for system, (base, dim) in DBS.items():
        data = {c: load_condition(base, dim, f"novels_{c}") for c in "CDE"}
        common = sorted(set.intersection(*[set(v) for v in data.values()]) & (CORPUS if CORPUS is not None else set.union(*[set(v) for v in data.values()])))
        M = {c: np.stack([data[c][i] for i in common]) for c in "CDE"}
        de = np.sum(M["D"] * M["E"], axis=1)
        dc = np.sum(M["D"] * M["C"], axis=1)
        ec = np.sum(M["E"] * M["C"], axis=1)
        rng = np.random.default_rng(42)
        cross = np.sum(M["D"] * M["E"][rng.permutation(len(common))], axis=1)
        closer_to_control = (de <= np.maximum(dc, ec)).mean()
        print(f"=== {system} (N={len(common)})")
        print(f"  cos(D,E) same-work  mean={de.mean():.4f} sd={de.std():.4f}")
        print(f"  cos(D,C) same-work  mean={dc.mean():.4f}")
        print(f"  cos(E,C) same-work  mean={ec.mean():.4f}")
        print(f"  cos(D_i,E_j) cross-work baseline mean={cross.mean():.4f}")
        print(f"  paired margins: DE-DC={float((de-dc).mean()):+.4f}, DE-EC={float((de-ec).mean()):+.4f}")
        print(f"  works where a schema summary is closer to flat control: {closer_to_control*100:.1f}%")
        print(f"  works where a schema summary is closer to flat control (count): {int((de <= np.maximum(dc, ec)).sum())}/{len(common)} = {closer_to_control*100:.4f}%")
        print(f"  cos(D,E) >= 0.95: {(de>=0.95).mean()*100:.1f}%   >= 0.99: {(de>=0.99).mean()*100:.1f}%")




# ---- lexical (TF-IDF) level ----
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

PROC = ROOT / "data" / "processed"
STAGES_D = ["발단", "상승", "절정", "하강", "결말"]
STAGES_E = ["기", "승", "전", "결"]

def load():
    gi = pd.read_csv(PROC / "data_giseungjeongyeol_tagged.csv",
                     usecols=["isbn", "order", "한줄요약"] + STAGES_E)
    fr = pd.read_csv(PROC / "data_freytag_tagged.csv",
                     usecols=["isbn", "order"] + STAGES_D)
    fl = pd.read_csv(PROC / "data_flat_tagged.csv",
                     usecols=["isbn", "order", "flat_summary"])
    df = gi.merge(fr, on=["isbn", "order"]).merge(fl, on=["isbn", "order"])
    for c in STAGES_D + STAGES_E + ["한줄요약", "flat_summary"]:
        df[c] = df[c].fillna("").astype(str).str.strip()
    df = df[df[STAGES_D + STAGES_E].apply(
        lambda r: all(len(v) >= 3 for v in r), axis=1)].reset_index(drop=True)
    if CORPUS is not None:
        doc = df["isbn"].astype(str) + "_" + df["order"].astype(str)
        df = df[doc.isin(CORPUS)].reset_index(drop=True)
    return df


def fields(df, with_prefix=True, with_labels=False):
    def fld(row, stages):
        parts = ([row["한줄요약"]] if with_prefix else [])
        parts += [f"{s}: {row[s]}" if with_labels else row[s] for s in stages]
        return "\n".join(parts)
    D = [fld(r, STAGES_D) for _, r in df.iterrows()]
    E = [fld(r, STAGES_E) for _, r in df.iterrows()]
    has_c = (df["flat_summary"].str.len() > 0).values
    C = [(r["한줄요약"] + "\n" + r["flat_summary"]) if with_prefix else r["flat_summary"]
         for _, r in df[has_c].iterrows()]
    return D, E, C, has_c


def cosines(D, E, C, has_c, analyzer="char", ngram=(1, 4)):
    n = len(D)
    X = normalize(TfidfVectorizer(analyzer=analyzer, ngram_range=ngram)
                  .fit_transform(D + E + C))
    XD, XE, XC = X[:n], X[n:2 * n], X[2 * n:]
    de = np.asarray(XD.multiply(XE).sum(axis=1)).ravel()
    idx = np.where(has_c)[0]
    dc = np.asarray(XD[idx].multiply(XC).sum(axis=1)).ravel()
    ec = np.asarray(XE[idx].multiply(XC).sum(axis=1)).ravel()
    rng = np.random.default_rng(42)
    cross = np.asarray(XD.multiply(XE[rng.permutation(n)]).sum(axis=1)).ravel()
    return de, dc, ec, cross



def render_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import json
    from collections import Counter

    retrieval_files = FIGURE_RETRIEVAL or {
        "Solar": ROOT / "results" / "retrieval_full_n91_pure_20261011_010640.json",
        "mE5": ROOT / "results" / "retrieval_e5_n91_20261011_010640.json",
        "BM25": ROOT / "results" / "retrieval_bm25_n91_20261011_010640.json",
    }

    def overlap_counts(fp):
        data = json.loads(Path(fp).read_text())
        counts = Counter()
        for q in data["results"]:
            d = set(q["condition_results"]["D"]["top10_ids"][:3])
            e = set(q["condition_results"]["E"]["top10_ids"][:3])
            counts[len(d & e)] += 1
        return [counts.get(k, 0) for k in range(4)]

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.6))
    bins = np.linspace(0, 1, 51)
    for ax, (system, (base, dim)) in zip(axes[:2], DBS.items()):
        data = {c: load_condition(base, dim, f"novels_{c}") for c in "CDE"}
        common = sorted(set.intersection(*[set(v) for v in data.values()]) & (CORPUS if CORPUS is not None else set.union(*[set(v) for v in data.values()])))
        M = {c: np.stack([data[c][i] for i in common]) for c in "CDE"}
        de = np.sum(M["D"] * M["E"], axis=1)
        dc = np.sum(M["D"] * M["C"], axis=1)
        ec = np.sum(M["E"] * M["C"], axis=1)
        rng = np.random.default_rng(42)
        cross = np.sum(M["D"] * M["E"][rng.permutation(len(common))], axis=1)
        ax.hist(cross, bins=bins, alpha=0.45, label="cross-work D–E", color="#999999", density=True)
        ax.hist(dc, bins=bins, alpha=0.45, label="same-work D–C", color="#7fb3d5", density=True)
        ax.hist(ec, bins=bins, alpha=0.45, label="same-work E–C", color="#76c7a5", density=True)
        ax.hist(de, bins=bins, alpha=0.55, label="same-work D–E", color="#e67e22", density=True)
        ax.set_title(f"({'ab'[list(DBS).index(system)]}) {system}", fontsize=9)
        ax.set_xlabel("cosine similarity", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_yticks([])
        if system == "Solar":
            ax.set_xlim(0.2, 1.0)
            ax.legend(fontsize=6.5, loc="upper left", frameon=False)
        else:
            ax.set_xlim(0.75, 1.0)
    ax = axes[2]
    x = np.arange(4)
    colors = {"Solar": "#e67e22", "mE5": "#7fb3d5", "BM25": "#999999"}
    for i, sysname in enumerate(retrieval_files):
        ax.bar(x + (i - 1) * 0.25, overlap_counts(retrieval_files[sysname]), 0.25,
               label=sysname, color=colors[sysname], alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["0/3", "1/3", "2/3", "3/3"], fontsize=8)
    ax.set_xlabel("shared docs in D vs. E top-3", fontsize=8)
    ax.set_ylabel("queries", fontsize=8)
    ax.set_title("(c) per-query D–E overlap", fontsize=9)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    out = FIGURE_OUT or ROOT / "fig_distinctness.pdf"
    fig.savefig(out, bbox_inches="tight")
    print(f"wrote {out.name}")


def lexical_level():
    df = load()
    print(f"stage-complete works: {len(df)}")
    D, E, C, has_c = fields(df)
    de, dc, ec, cross = cosines(D, E, C, has_c)
    ident = sum(1 for a, b in zip(D, E) if a == b)
    print("=== lexical (char 1-4 gram TF-IDF, schema labels excluded)")
    print(f"  same-work D-E {de.mean():.3f}  D-C {dc.mean():.3f}  E-C {ec.mean():.3f}  "
          f"cross-work {cross.mean():.3f}  string-identical {ident}/{len(D)}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true")
    ap.add_argument("--corpus_ids", default=str(ROOT / "data" / "public" / "analysis_corpus_ids.txt"),
                    help="restrict to these works ('' = all indexed works)")
    ap.add_argument("--figure_retrieval", default=None, help="panel (c) files: Solar=...,mE5=...,BM25=...")
    ap.add_argument("--figure_out", default=None, help="figure path; required with --figure_retrieval")
    args = ap.parse_args()
    if args.figure_retrieval and not args.figure_out:
        ap.error("--figure_out is required with --figure_retrieval")
    if args.figure_out:
        FIGURE_OUT = Path(args.figure_out)
    if args.corpus_ids:
        CORPUS = set(Path(args.corpus_ids).read_text(encoding="utf-8").split())
        print(f"corpus restricted to {len(CORPUS)} works ({Path(args.corpus_ids).name}, sha256 "
              f"{__import__('hashlib').sha256(Path(args.corpus_ids).read_bytes()).hexdigest()})")
    if args.figure_retrieval:
        FIGURE_RETRIEVAL.update({k: Path(v) for k, v in (kv.split("=", 1) for kv in args.figure_retrieval.split(","))})
    main()
    lexical_level()
    if args.figure:
        render_figure()

# -*- coding: utf-8 -*-
"""Summary-card judgments for the main top-3 over the analysis corpus, per system.

Each (query, condition, document) slot of the top-3 is judged once, as in 11_llm_judge.py:
  - a slot judged (ok) in the first-stage judge file (11 run on the 08/09/10 lists) keeps that row
    (rank updated to its position in the analysis-corpus list);
  - every other slot (not in the first-stage top-3, or without an ok judgment there) is judged with
    11_llm_judge.judge_with_claude and the card of 11_llm_judge.load_doc_metadata.
No judgment is reused across conditions. Output rows: kept rows in their stored file order, then all rows made by
this step (including rows carried over with --resume) in slot order, query (retrieval file order) -> condition -> rank.
The response model id of each new call is recorded. Requires the withheld first-stage judgments.

Restart-safe: --resume <output file> keeps its ok rows and calls only the missing slots.
Usage:
  python src/48_judge_main_2518.py --system solar --retrieval results/retrieval_full_n91_pure_<ts>.json --dry
  python src/48_judge_main_2518.py --system solar --retrieval ... --budget-usd 0.45 [--resume results/<interrupted output>]
"""
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CONDITIONS = ["A", "B", "C", "D", "E"]
STORED_JUDGE = {
    "solar": "judge_judge_full_n91_20260429_183152.json",
    "e5": "judge_judge_full_n91_e5_20260429_190036.json",
    "bm25": "judge_judge_full_n91_bm25_20260429_192644.json",
}
STORED_RETRIEVAL = {
    "solar": "retrieval_full_n91_pure_20260429_175845.json",
    "e5": "retrieval_e5_n91_20260429_175903.json",
    "bm25": "retrieval_bm25_n91_20260429_175910.json",
}
OUT_PREFIX = {"solar": "judge_judge_full_n91_", "e5": "judge_judge_full_n91_e5_", "bm25": "judge_judge_full_n91_bm25_"}
PROMPT_MD5 = "b316ac7391d462942cacfa5d88b74621"
PRICE_IN, PRICE_OUT = 3.0 / 1e6, 15.0 / 1e6


def res_path(name):
    return RES / name


def load_11():
    spec = importlib.util.spec_from_file_location("llm_judge_11", ROOT / "src" / "11_llm_judge.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert hashlib.md5(mod.JUDGE_PROMPT.encode()).hexdigest() == PROMPT_MD5
    return mod


class Recorder:
    """Wraps the Anthropic client of 11 to record the response model id and token usage per call."""

    def __init__(self, client):
        self._client = client
        self.local = threading.local()
        self.lock = threading.Lock()
        self.tokens_in = self.tokens_out = 0
        outer = self

        class Messages:
            def create(self_inner, **kw):
                r = outer._client.messages.create(**kw)
                outer.local.model = getattr(r, "model", None)
                with outer.lock:
                    outer.tokens_in += r.usage.input_tokens
                    outer.tokens_out += r.usage.output_tokens
                return r
        self.messages = Messages()

    def cost(self):
        return self.tokens_in * PRICE_IN + self.tokens_out * PRICE_OUT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=list(STORED_JUDGE))
    ap.add_argument("--retrieval", required=True, help="main retrieval file over the analysis corpus (47 --mode main)")
    ap.add_argument("--stored_judge", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--budget-usd", dest="budget", type=float, default=1.3)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    os.chdir(ROOT)

    m11 = load_11()
    retrieval = json.loads((ROOT / a.retrieval).read_text(encoding="utf-8")) if not Path(a.retrieval).is_absolute() \
        else json.loads(Path(a.retrieval).read_text(encoding="utf-8"))
    stored_path = res_path(a.stored_judge or STORED_JUDGE[a.system])
    stored = json.loads(stored_path.read_text(encoding="utf-8"))["judgments"]

    slots = []  # (qid, query, cond, rank, doc)
    for q in retrieval["results"]:
        for c in CONDITIONS:
            for r, d in enumerate(q["condition_results"][c]["top10_ids"][:3]):
                slots.append((q["query_id"], q["query"], c, r + 1, d))
    slot_rank = {(s[0], s[2], s[4]): s[3] for s in slots}

    kept, seen = [], set()
    for j in stored:
        key = (j.get("query_id"), j.get("condition"), j.get("doc_id"))
        if j.get("ok") and key in slot_rank and key not in seen:
            row = dict(j)
            row["rank"] = slot_rank[key]
            kept.append(row)
            seen.add(key)
    resumed = []
    if a.resume:
        for j in json.loads(Path(a.resume).read_text(encoding="utf-8"))["judgments"]:
            key = (j["query_id"], j["condition"], j["doc_id"])
            if j.get("ok") and j.get("source") == "new_api_call" and key in slot_rank and key not in seen:
                resumed.append(j)
                seen.add(key)
    todo = [s for s in slots if (s[0], s[2], s[4]) not in seen]
    first_stage_top3 = {(q["query_id"], c, d) for q in json.loads(res_path(STORED_RETRIEVAL[a.system]).read_text(encoding="utf-8"))["results"]
                for c in CONDITIONS for d in q["condition_results"][c]["top10_ids"][:3]}
    n_new_slots = sum(1 for s in todo if (s[0], s[2], s[4]) not in first_stage_top3)
    print(f"[{a.system}] slots {len(slots)} | kept stored rows {len(kept)} | resumed rows {len(resumed)} | "
          f"to call {len(todo)} (new in top-3 {n_new_slots}, stored slot without ok judgment {len(todo) - n_new_slots})", flush=True)
    est = len(todo) * 0.0034
    print(f"[{a.system}] estimated cost ${est:.2f} | budget stop ${a.budget:.2f}", flush=True)
    if a.dry:
        return
    if not todo:
        write(a, stored_path, kept, resumed, [], None, slots)
        return

    doc_meta = m11.load_doc_metadata()
    rec = Recorder(m11.get_claude())
    m11._claude_client = rec
    stop = threading.Event()

    def work(s):
        if stop.is_set():
            return s, None, None
        res = m11.judge_single_task((s[1], {**doc_meta[s[4]], "_id": s[4]}, s[0], s[2], s[3]))
        return s, res, getattr(rec.local, "model", None)

    new_rows = {}
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(work, s) for s in todo]
        for i, f in enumerate(as_completed(futs), 1):
            s, res, model = f.result()
            if res is None:
                continue
            res["source"] = "new_api_call"
            res["response_model"] = model
            new_rows[(s[0], s[2], s[4])] = res
            if rec.cost() > a.budget and not stop.is_set():
                stop.set()
                print(f"BUDGET STOP at ${rec.cost():.2f}: pausing; resume with --resume after review", flush=True)
            if i % 50 == 0:
                print(f"  {i}/{len(todo)} cost ${rec.cost():.2f}", flush=True)
    ordered = [new_rows[(s[0], s[2], s[4])] for s in todo if (s[0], s[2], s[4]) in new_rows]
    write(a, stored_path, kept, resumed, ordered, rec, slots)


def write(a, stored_path, kept, resumed, new_rows, rec, slots):
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    n_slots = len(slots)
    pos = {(s[0], s[2], s[4]): i for i, s in enumerate(slots)}
    made = sorted(resumed + new_rows, key=lambda j: pos[(j["query_id"], j["condition"], j["doc_id"])])
    rows = kept + made
    fails = [j for j in rows if not j.get("ok")]
    models = sorted({j.get("response_model") for j in rows if j.get("source") == "new_api_call"} - {None})
    out = {"tag": f"judge_main_2518_{a.system}", "timestamp": ts, "source_retrieval": str(a.retrieval),
           "stored_judge": stored_path.name, "model": "claude-sonnet-4-5", "response_models_new_calls": models,
           "n_judgments": sum(1 for j in rows if j.get("ok")), "n_failures": len(fails),
           "n_slots": n_slots, "n_kept_stored": len(kept), "n_new_api": len(resumed) + len(new_rows),
           "cost_usd_this_run": round(rec.cost(), 4) if rec else 0.0,
           "judgments": [j for j in rows if j.get("ok")], "failures": fails}
    path = RES / f"{OUT_PREFIX[a.system]}{ts}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    complete = out["n_judgments"] == n_slots
    print(f"[{a.system}] ok {out['n_judgments']}/{n_slots} | failures {out['n_failures']} | response models {models} -> {path.name}"
          + ("" if complete else f" | INCOMPLETE: re-run with --resume results/{path.name}"), flush=True)
    if not complete:
        sys.exit(2)


if __name__ == "__main__":
    main()

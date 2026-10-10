# -*- coding: utf-8 -*-
"""Judge top-3 of the five label-ablation conditions with claude-sonnet-4-5 (judge prompt of 11_llm_judge.py).
(query_id, doc_id) pairs already judged in the mE5-family files are reused; only fresh pairs are called.
Requires the withheld first-stage judgments.
Cost guard: aborts if fresh pairs > MAX_NEW unless --force."""
import json, time, sys, datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO
HERE = REPO / "results"
PUB = REPO / "data" / "public" / "data_public.csv"
# Reuse: the first file that holds a (query, doc) pair supplies its score (setdefault).
# Only judgment files produced with the prompt string of 11_llm_judge.py (md5 asserted) are reused.
REUSE = [REPO / "results" / "judge_judge_full_n91_e5_20260429_190036.json"]
REUSE += sorted(HERE.glob("judge_stagelevel_me5_202610*.json"))
MODEL = "claude-sonnet-4-5"; TOP_K = 3; MAX_NEW = 800; WORKERS = 4

PROMPT = None
for line in (REPO / "src" / "11_llm_judge.py").read_text(encoding="utf-8").split('JUDGE_PROMPT = """')[1:2]:
    PROMPT = line.split('"""')[0]
assert PROMPT and "{query}" in PROMPT
assert __import__("hashlib").md5(PROMPT.encode()).hexdigest() == "b316ac7391d462942cacfa5d88b74621"  # same string as 11_llm_judge.py

SPENT = [0.0]


def call(client, qtext, m):
    prompt = PROMPT.format(query=qtext, title=m["title"], author=m["author"], summary=m["one_line_summary"],
                           emotion=m["emotion"], worldview=m["worldview"], narrative=m["narrative_type"])
    for attempt in range(3):
        try:
            msg = client.messages.create(model=MODEL, max_tokens=300, messages=[{"role": "user", "content": prompt}])
            SPENT[0] += msg.usage.input_tokens * 3e-6 + msg.usage.output_tokens * 15e-6
            text = msg.content[0].text.strip()
            if text.startswith("```"):
                text = "\n".join(l for l in text.split("\n") if not l.startswith("```"))
            s, e = text.find("{"), text.rfind("}")
            data = json.loads(text[s:e + 1])
            return {"ok": True, "score": int(data["score"]), "reasoning": data.get("reasoning", ""), "confidence": data.get("confidence", "medium"),
                    "response_model": getattr(msg, "model", None)}
        except Exception as ex:
            if attempt < 2: time.sleep(2 ** attempt); continue
            return {"ok": False, "error": str(ex)[:200]}
    return {"ok": False, "error": "parse failed"}

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval", default=str(HERE / "retrieval_label_ablation_2518_20261010_235626.json"))
    ap.add_argument("--prior", default=None, help="comma-separated outputs of an interrupted run of this step; rows of current slots are kept in their order")
    ap.add_argument("--reuse_extra", default=None, help="comma-separated judge files reused after all other sources")
    ap.add_argument("--out", default=None, help="output file (default: results/judge_label_ablation_2518_<ts>.json)")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--budget-usd", dest="budget", type=float, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out_path = Path(a.out) if a.out else HERE / f"judge_label_ablation_2518_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    import anthropic
    client = None if a.dry else anthropic.Anthropic()
    raw = pd.read_csv(PUB).fillna(""); raw["doc_id"] = raw["isbn"].astype(str) + "_" + raw["order"].astype(str)
    meta = raw.set_index("doc_id")
    ret = json.loads(Path(a.retrieval).read_text(encoding="utf-8"))
    print(f"retrieval {a.retrieval}", flush=True)
    reuse = {}
    for fp in REUSE:
        for j in json.loads(fp.read_text(encoding="utf-8"))["judgments"]:
            if j.get("ok"): reuse.setdefault((j["query_id"], j["doc_id"]), j["score"])
    prior_all = []  # (row, index of the --prior file); rows of the first file keep their order in the output
    for fi, fp in enumerate([Path(x) for x in a.prior.split(",")] if a.prior else []):
        if not fp.exists():
            sys.exit(f"prior file missing: {fp}")
        prior_all += [(j, fi) for j in json.loads(fp.read_text(encoding="utf-8"))["judgments"] if j.get("ok")]  # failed rows are retried
    for j, _ in prior_all:
        reuse.setdefault((j["query_id"], j["doc_id"]), j["score"])
    for fp in [Path(x) for x in a.reuse_extra.split(",")] if a.reuse_extra else []:
        for j in json.loads(fp.read_text(encoding="utf-8"))["judgments"]:
            if j.get("ok"): reuse.setdefault((j["query_id"], j["doc_id"]), j["score"])
    slots = [(q["query_id"], q["query"], c, r, d) for q in ret["results"] for c, res in q["condition_results"].items()
             for r, d in enumerate(res["top10_ids"][:TOP_K])]
    slot_rank = {(t[0], t[2], t[4]): t[3] for t in slots}
    slot_pos = {(t[0], t[2], t[4]): i for i, t in enumerate(slots)}
    prior, carried, seen = [], [], set()
    for j, fi in prior_all:  # rows of current slots; rank follows the current list
        key = (j["query_id"], j["condition"], j["doc_id"])
        if key in slot_rank and key not in seen:
            (prior if fi == 0 else carried).append({**j, "rank": slot_rank[key]}); seen.add(key)
    todo = [t for t in slots if (t[0], t[2], t[4]) not in seen]
    fresh = {(t[0], t[4]): t[1] for t in todo if (t[0], t[4]) not in reuse}
    print(f"slots {len(slots)} | kept prior rows {len(prior)} | carried rows {len(carried)} | rows {len(todo)} | reused pairs {len(reuse)} | fresh API pairs {len(fresh)} "
          f"| estimated cost ${len(fresh) * 0.0034:.2f} -> {out_path.name}", flush=True)
    if a.dry:
        return
    if len(fresh) > MAX_NEW and not a.force:
        print("ABORT: exceeds MAX_NEW; report, then re-run with --force"); sys.exit(2)
    scores = dict(reuse); models = {}; stopped = False
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(call, client, qt, meta.loc[d]): (q, d) for (q, d), qt in fresh.items()}
        done = 0
        for f in as_completed(futs):
            if f.cancelled(): continue
            q, d = futs[f]; r = f.result(); done += 1
            if r["ok"]: scores[(q, d)] = r["score"]; models[(q, d)] = r.get("response_model")
            else: scores[(q, d)] = None; print("fail", q, d, r.get("error"), flush=True)
            if a.budget and SPENT[0] > a.budget and not stopped:
                stopped = True; print(f"BUDGET STOP at ${SPENT[0]:.2f}: pausing", flush=True)
                for ff in futs: ff.cancel()
            if done % 50 == 0: print(f"api {done}/{len(fresh)} {datetime.datetime.now():%H:%M:%S}", flush=True)
    judg = []
    for q, qt, c, r, d in todo:
        s = scores.get((q, d))
        row = {"query_id": q, "condition": c, "rank": r, "doc_id": d, "ok": s is not None, "score": s,
               "reused": (q, d) in reuse}
        if (q, d) in models: row["response_model"] = models[(q, d)]
        judg.append(row)
    judg = prior + sorted(carried + judg, key=lambda j: slot_pos[(j["query_id"], j["condition"], j["doc_id"])])
    out_path.write_text(json.dumps({"model": MODEL, "prompt_source": "src/11_llm_judge.py", "n_fresh_calls": len(fresh),
                                    "source_retrieval": str(a.retrieval), "judgments": judg}, ensure_ascii=False), encoding="utf-8")
    ok = sum(1 for j in judg if j["ok"]); print(f"done {ok}/{len(judg)} ok of {len(slots)} slots -> {out_path.name} | cost ${SPENT[0]:.2f}", flush=True)
    if ok != len(slots):
        resume = f"{a.prior},{out_path}" if a.prior else str(out_path)
        print(f"INCOMPLETE: re-run with --prior {resume}", flush=True); sys.exit(2)

if __name__ == "__main__":
    main()

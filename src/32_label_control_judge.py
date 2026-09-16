# -*- coding: utf-8 -*-
"""Judge top-3 of the five label-ablation conditions with claude-sonnet-4-5 (App. E prompt).
(query_id, doc_id) pairs already judged in the mE5-family files are reused; only fresh pairs are called.
Cost guard: aborts if fresh pairs > MAX_NEW unless --force."""
import json, time, sys, datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO
HERE = REPO / "results"
PUB = REPO / "data" / "public" / "data_public.csv"
REUSE = [REPO / "results" / f for f in [
    "judge_judge_full_n91_e5_20260429_190036.json", "judge_stagelevel_me5_20260802.json",
    "judge_reranked_e5_20260429_210332.json", "judge_nonsolar_20260803.json"]]
MODEL = "claude-sonnet-4-5"; TOP_K = 3; MAX_NEW = 800; WORKERS = 4
OUT = HERE / "judge_label_ablation_20260916.json"

PROMPT = None
for line in (REPO / "src" / "11_llm_judge.py").read_text(encoding="utf-8").split('JUDGE_PROMPT = """')[1:2]:
    PROMPT = line.split('"""')[0]
assert PROMPT and "{query}" in PROMPT

def call(client, qtext, m):
    prompt = PROMPT.format(query=qtext, title=m["title"], author=m["author"], summary=m["one_line_summary"],
                           emotion=m["emotion"], worldview=m["worldview"], narrative=m["narrative_type"])
    for attempt in range(3):
        try:
            msg = client.messages.create(model=MODEL, max_tokens=300, messages=[{"role": "user", "content": prompt}])
            text = msg.content[0].text.strip()
            if text.startswith("```"):
                text = "\n".join(l for l in text.split("\n") if not l.startswith("```"))
            s, e = text.find("{"), text.rfind("}")
            data = json.loads(text[s:e + 1])
            return {"ok": True, "score": int(data["score"]), "reasoning": data.get("reasoning", ""), "confidence": data.get("confidence", "medium")}
        except Exception as ex:
            if attempt < 2: time.sleep(2 ** attempt); continue
            return {"ok": False, "error": str(ex)[:200]}
    return {"ok": False, "error": "parse failed"}

def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    import anthropic
    client = anthropic.Anthropic()
    raw = pd.read_csv(PUB); raw["doc_id"] = raw["isbn"].astype(str) + "_" + raw["order"].astype(str)
    meta = raw.set_index("doc_id")
    ret = json.loads((HERE / "retrieval_label_ablation_20260916.json").read_text(encoding="utf-8"))
    reuse = {}
    for fp in REUSE:
        for j in json.loads(fp.read_text(encoding="utf-8"))["judgments"]:
            if j.get("ok"): reuse.setdefault((j["query_id"], j["doc_id"]), j["score"])
    prior = json.loads(OUT.read_text(encoding="utf-8"))["judgments"] if OUT.exists() else []
    for j in prior:
        if j.get("ok"): reuse.setdefault((j["query_id"], j["doc_id"]), j["score"])
    seen = {(j["query_id"], j["condition"], j["doc_id"]) for j in prior}
    todo = [(q["query_id"], q["query"], c, r, d) for q in ret["results"] for c, res in q["condition_results"].items()
            for r, d in enumerate(res["top10_ids"][:TOP_K]) if (q["query_id"], c, d) not in seen]
    fresh = {(t[0], t[4]): t[1] for t in todo if (t[0], t[4]) not in reuse}
    print(f"rows {len(todo)} | reused pairs {len(reuse)} | fresh API pairs {len(fresh)}", flush=True)
    if len(fresh) > MAX_NEW and "--force" not in sys.argv:
        print("ABORT: exceeds MAX_NEW"); return
    scores = dict(reuse)
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(call, client, qt, meta.loc[d]): (q, d) for (q, d), qt in fresh.items()}
        done = 0
        for f in as_completed(futs):
            q, d = futs[f]; r = f.result(); done += 1
            if r["ok"]: scores[(q, d)] = r["score"]
            else: scores[(q, d)] = None; print("fail", q, d, r.get("error"), flush=True)
            if done % 50 == 0: print(f"api {done}/{len(fresh)} {datetime.datetime.now():%H:%M:%S}", flush=True)
    judg = list(prior)
    for q, qt, c, r, d in todo:
        s = scores.get((q, d))
        judg.append({"query_id": q, "condition": c, "rank": r, "doc_id": d, "ok": s is not None, "score": s,
                     "reused": (q, d) in reuse})
    OUT.write_text(json.dumps({"model": MODEL, "prompt_source": "src/11_llm_judge.py", "n_fresh_calls": len(fresh),
                               "judgments": judg}, ensure_ascii=False), encoding="utf-8")
    ok = sum(1 for j in judg if j["ok"]); print(f"done {ok}/{len(judg)} ok -> {OUT.name}", flush=True)

if __name__ == "__main__":
    main()

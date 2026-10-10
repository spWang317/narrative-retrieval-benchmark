# -*- coding: utf-8 -*-
"""Re-judge released top-3 pairs under an alternative candidate rendering.
usage: python3 src/35_judge_rendering.py --variant tags_only|full_text [--subsample20] [--systems solar,e5,bm25] [--max-new N] [--dry]
Pairs are unique (query_id, doc_id); scores are condition-invariant so each pair is judged once per variant."""
import json, time, argparse, datetime, os, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd

REPO = Path(__file__).resolve().parents[1]; ROOT = REPO; HERE = REPO / "results"
RET = {"solar": "retrieval_full_n91_pure_20261011_010640.json", "e5": "retrieval_e5_n91_20261011_010640.json", "bm25": "retrieval_bm25_n91_20261011_010640.json"}
MODEL = "claude-sonnet-4-5"; TOP_K = 3; RUN_TS = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
src = (REPO / "src" / "11_llm_judge.py").read_text(encoding="utf-8")
BASE = src.split('JUDGE_PROMPT = """')[1].split('"""')[0]
assert __import__("hashlib").md5(BASE.encode()).hexdigest() == "b316ac7391d462942cacfa5d88b74621"  # same string as 11_llm_judge.py
CARD_R1 = "제목: {title}\n작가: {author}\n한줄요약: {summary}\n정서 태그: {emotion}\n세계관: {worldview}\n서사형 태그: {narrative}"
assert CARD_R1 in BASE
CARD = {"tags_only": "제목: {title}\n작가: {author}\n정서 태그: {emotion}\n세계관: {worldview}\n서사형 태그: {narrative}",
        "full_text": "제목: {title}\n작가: {author}\n본문:\n{text}"}

def call(client, prompt):
    for attempt in range(5):
        try:
            msg = client.messages.create(model=MODEL, max_tokens=300, messages=[{"role": "user", "content": prompt}])
            usage = {"in": msg.usage.input_tokens, "out": msg.usage.output_tokens, "model": msg.model}
            t = msg.content[0].text.strip()
            if t.startswith("```"): t = "\n".join(l for l in t.split("\n") if not l.startswith("```"))
            s, e = t.find("{"), t.rfind("}"); data = json.loads(t[s:e + 1])
            return {"ok": True, "score": int(data["score"]), "reasoning": data.get("reasoning", ""), "confidence": data.get("confidence", "medium"), "usage": usage}
        except Exception as ex:
            if attempt < 4: time.sleep(5 * (2 ** attempt)); continue
            return {"ok": False, "error": str(ex)[:200]}
    return {"ok": False, "error": "parse failed"}

def atomic_write(path, obj):
    tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8"); os.replace(tmp, path)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--variant", required=True, choices=list(CARD)); ap.add_argument("--subsample20", action="store_true")
    ap.add_argument("--systems", default="solar,e5,bm25"); ap.add_argument("--max-new", type=int, default=3000); ap.add_argument("--dry", action="store_true"); ap.add_argument("--workers", type=int, default=3); ap.add_argument("--budget-usd", type=float, default=28.0)
    ap.add_argument("--retrieval", default=None, help="explicit retrieval files: solar=...,e5=...,bm25=... (names in results/)")
    ap.add_argument("--prior", default=None, help="judgment file of this variant whose pairs are kept, e.g. from an interrupted run (default: the output file)")
    ap.add_argument("--out", default=None, help="output file name in results/")
    a = ap.parse_args(); prompt_tpl = BASE.replace(CARD_R1, CARD[a.variant])
    if a.retrieval and not a.out:
        ap.error("--out is required with --retrieval")
    if a.retrieval: RET.update(dict(kv.split("=", 1) for kv in a.retrieval.split(",")))
    raw = pd.read_csv(REPO / "data" / "public" / "data_public.csv").fillna(""); raw["doc_id"] = raw["isbn"].astype(str) + "_" + raw["order"].astype(str); meta = raw.set_index("doc_id")
    text = None
    if a.variant == "full_text":
        t = pd.read_csv(ROOT / "data" / "processed" / "data_tagged.csv"  # withheld full texts (not released); outputs are released
            , usecols=["isbn", "order", "text"], dtype=str).fillna("")
        t["doc_id"] = t["isbn"] + "_" + t["order"]; text = t.set_index("doc_id")["text"]
    sub = None
    if a.subsample20:
        ann = json.loads((REPO / "human_annotation_3sys_2518" / "annotation_tasks_2518.json").read_text(encoding="utf-8"))
        sub = {(x["query_id"]) for x in (ann if isinstance(ann, list) else ann.get("tasks", []))}
        print("subsample query ids:", len(sub))
    pairs = {}
    for s in a.systems.split(","):
        ret = json.loads((HERE / RET[s]).read_text(encoding="utf-8"))
        for q in ret["results"]:
            if sub is not None and q["query_id"] not in sub: continue
            for c, res in q["condition_results"].items():
                for d in res["top10_ids"][:TOP_K]: pairs.setdefault((q["query_id"], d), q["query"])
    out = HERE / (a.out or f"judge_rendering_{a.variant}{'_sub20' if a.subsample20 else ''}_2518.json")
    if a.prior:
        pp = Path(a.prior)
        prior_path = pp if (pp.exists() or "/" in a.prior) else HERE / a.prior
    else:
        prior_path = out
    prior = json.loads(prior_path.read_text(encoding="utf-8"))["pairs"] if prior_path.exists() else {}
    print(f"retrieval {RET} | prior {prior_path} | out {out.name}", flush=True)
    todo = {k: v for k, v in pairs.items() if not prior.get(f"{k[0]}|{k[1]}", {}).get("ok")}
    print(f"variant {a.variant} | unique pairs {len(pairs)} | already done {len(prior)} | to call {len(todo)}", flush=True)
    cur = {f"{q}|{d}" for (q, d) in pairs}
    print(f"prior pairs kept (in the current top-3) {sum(1 for k in prior if k in cur)} of {len(prior)}", flush=True)
    if a.dry: return
    if len(todo) > a.max_new: print("ABORT: exceeds --max-new; report, then re-run with a larger --max-new"); raise SystemExit(2)
    if not todo:
        kept = {k: prior[k] for k in prior if k in cur}
        atomic_write(out, {"variant": a.variant, "model": MODEL, "run_started": RUN_TS, "pairs": kept})
        print("done", len(kept), "pairs, no new calls ->", out.name, flush=True); return
    from dotenv import load_dotenv; load_dotenv(ROOT / ".env"); import anthropic; client = anthropic.Anthropic(timeout=120.0, max_retries=3)
    def build(q, d, qt):
        m = meta.loc[d]; f = dict(query=qt, title=m["title"], author=m["author"], summary=m["one_line_summary"], emotion=m["emotion"], worldview=m["worldview"], narrative=m["narrative_type"])
        if a.variant == "full_text":
            assert d in text.index, f"missing text for {d}"
            f["text"] = text[d][:7500]
        return prompt_tpl.format(**f)
    results = dict(prior); done = 0; tin = tout = 0; stop = threading.Event(); nfail = 0
    def cost(): return tin / 1e6 * 3.0 + tout / 1e6 * 15.0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(call, client, build(q, d, qt)): (q, d) for (q, d), qt in todo.items()}
        for f in as_completed(futs):
            if f.cancelled(): continue
            q, d = futs[f]; r = f.result(); done += 1
            if r.get("ok"): tin += r["usage"]["in"]; tout += r["usage"]["out"]
            else: nfail += 1
            # Released outputs keep only the score and confidence label: the rationale sentence paraphrases the work
            # under the full-text rendering and is therefore not written to the results file.
            results[f"{q}|{d}"] = {k: v for k, v in r.items() if k not in ("reasoning", "usage")}
            if r.get("ok"): results[f"{q}|{d}"]["response_model"] = r["usage"]["model"]
            if done % 50 == 0 or done == len(todo):
                atomic_write(out, {"variant": a.variant, "model": MODEL, "run_started": RUN_TS, "pairs": results})
                print(f"{done}/{len(todo)} fail={nfail} in_tok={tin} out_tok={tout} est_cost=${cost():.2f} {datetime.datetime.now():%H:%M:%S}", flush=True)
            if cost() > a.budget_usd and not stop.is_set():
                stop.set(); print(f"BUDGET STOP at ${cost():.2f}; cancelling pending", flush=True)
                for ff in futs: ff.cancel()
    # only pairs of the current top-3: kept pairs in their order, then new pairs in walk order
    order = [k for k in prior if k in cur] + [f"{q}|{d}" for (q, d) in todo if f"{q}|{d}" not in prior]
    results = {k: results[k] for k in order if k in results}
    atomic_write(out, {"variant": a.variant, "model": MODEL, "run_started": RUN_TS, "pairs": results})
    print("done", sum(1 for r in results.values() if r.get("ok")), "ok /", len(results), f"| fails this run {nfail} | est_cost ${cost():.2f} | ->", out.name, flush=True)
    missing = [k for k in cur if not results.get(k, {}).get("ok")]
    if missing:
        print(f"INCOMPLETE: {len(missing)} of {len(cur)} pairs without an ok judgment; re-run with --prior {out} --out {out.name}", flush=True)
        raise SystemExit(2)

if __name__ == "__main__":
    main()

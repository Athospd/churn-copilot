"""Part 7: monitoring an LLM feature without labels, and scoring the guardrails and monitors against labels I do have.

    uv run --group llm python llm/monitor.py guardrails            # replay guard.check over every recorded eval run
    uv run --group llm python llm/monitor.py distance              # top-1 retrieval distance: threshold on dev, tested on gate
    uv run --group llm python llm/monitor.py serve --traffic week1 --tag w1     # answer unlabelled traffic, log the signals
    uv run --group llm python llm/monitor.py week w1 w2            # the weekly signals, side by side
    uv run --group llm python llm/monitor.py label w2              # grade the hand-labelled sample of a week
"""
import argparse, json, statistics as st, time
from pathlib import Path

import psycopg

from rag import DSN, SYSTEM, Answer, embed, post
from guard import REFUSAL, apply, check

HERE = Path(__file__).parent
RUNS, TRAFFIC = HERE / "runs", HERE / "traffic"
# every eval run recorded so far (parts 5 and 6), answered against the same chunks table
EVAL_RUNS = ["dev-champ-a", "dev-local-c", "dev-haiku-a", "dev-sonnet-a", "gate-champ-a", "gate-champ-b", "gate-local-c", "gate-local-d",
             "gate-haiku-a", "gate-haiku-b", "gate-sonnet-a", "gate-sonnet-b", "gate-reworded", "gate-k1", "gate-no-way-out"]


def read(tag, prefix="eval"):
    return [json.loads(l) for l in (RUNS / f"{prefix}-{tag}.jsonl").open(encoding="utf-8")]


def bodies(db, ids):
    rows = dict(db.execute("SELECT id, body FROM chunks WHERE id = ANY(%s)", (ids,)).fetchall())
    return {i: rows[i] for i in ids if i in rows}


def nearest(db, q, k=4):
    (e,), _ = embed([q], "search_query: ")
    return db.execute("SELECT id, body, embedding <=> %s::vector AS d FROM chunks ORDER BY d LIMIT %s", (str(e), k)).fetchall()


def guardrails(a):
    champ = {r["q"]: r["pass"] for r in read("gate-champ-a")}
    caught = {"good": 0, "bad": 0}
    total = {"good": 0, "bad": 0}
    by_flag = {}
    with psycopg.connect(DSN) as db:
        for tag in EVAL_RUNS:
            for r in read(tag):
                ans = Answer(**r["answer"])
                flags = check(ans, bodies(db, r["retrieved"]))
                kind = "good" if r["pass"] else "bad"
                total[kind] += 1
                caught[kind] += bool(flags)
                for f in flags:
                    by_flag.setdefault(f, {"good": 0, "bad": 0})[kind] += 1
                if flags and (kind == "good" or tag == "gate-no-way-out"):
                    print(f"  {tag:15} {kind:4} {flags}  {r['q'][:55]}  | {ans.answer[:90]}")
        print(f"\nreplayed {total['good'] + total['bad']} recorded answers from {len(EVAL_RUNS)} runs")
        print(f"  failing answers flagged: {caught['bad']}/{total['bad']}   passing answers flagged (would become refusals): {caught['good']}/{total['good']}")
        for f, c in by_flag.items():
            print(f"  {f:24} on failing {c['bad']:3}  on passing {c['good']:3}")
        broke = [r for r in read("gate-no-way-out") if champ[r["q"]] and not r["pass"]]
        hit = [r for r in broke if check(Answer(**r["answer"]), bodies(db, r["retrieved"]))]
        print(f"  the {len(broke)} answers the no-way-out prompt broke in part 5: guardrails catch {len(hit)}")


def distance(a):
    sets = {s: json.loads((HERE / "evalsets" / f"{s}.json").read_text(encoding="utf-8")) for s in ["dev-v1", "gate-v1"]}
    with psycopg.connect(DSN) as db:
        d = {s: [(nearest(db, q["q"], 1)[0][2], bool(q["expect"])) for q in qs] for s, qs in sets.items()}
    for s, xs in d.items():
        ans = sorted(x for x, y in xs if y)
        un = sorted(x for x, y in xs if not y)
        print(f"{s}: top-1 distance, answerable n={len(ans)} median {st.median(ans):.3f} max {max(ans):.3f}; "
              f"unanswerable n={len(un)} median {st.median(un):.3f} min {min(un):.3f}")
    # the threshold: the largest dev distance of an answerable question, so no answerable dev question is refused
    thr = max(x for x, y in d["dev-v1"] if y)
    for s, xs in d.items():
        print(f"  threshold {thr:.3f} on {s}: unanswerable refused before the model {sum(x > thr for x, y in xs if not y)}/{sum(not y for _, y in xs)}, "
              f"answerable wrongly refused {sum(x > thr for x, y in xs if y)}/{sum(y for _, y in xs)}")
    json.dump({s: [[x, y] for x, y in xs] for s, xs in d.items()} | {"threshold": thr},
              (RUNS / "distances-eval.json").open("w"), indent=1)


def serve(a):
    """Answer unlabelled traffic as the deployed assistant would, guardrails on, and log what monitoring can see."""
    qs = json.loads((TRAFFIC / f"{a.traffic}.json").read_text(encoding="utf-8"))
    thr = json.loads((RUNS / "distances-eval.json").read_text())["threshold"]
    out = RUNS / f"traffic-{a.tag}.jsonl"
    assert not out.exists(), f"{out} exists: every run gets a new tag"
    with psycopg.connect(DSN) as db, out.open("w", encoding="utf-8") as f:
        for q in qs:
            t0 = time.perf_counter()
            near = nearest(db, q, 4)
            rec = {"q": q, "retrieved": [i for i, _, _ in near], "d1": near[0][2], "d4": near[-1][2]}
            if near[0][2] > thr:  # input guardrail: nothing close enough, so don't spend a model call
                ans, raw, r = None, None, {}
                rec["flags"] = ["too far from the docs"]
            else:
                ctx = "\n\n".join(f"[{i}]\n{b}" for i, b, _ in near)
                r = post("/api/chat", {"model": a.model, "stream": False, "think": False, "keep_alive": "10m",
                                       "options": {"temperature": 0, "num_predict": 1024, "num_ctx": 8192},
                                       "format": Answer.model_json_schema(),
                                       "messages": [{"role": "system", "content": SYSTEM},
                                                    {"role": "user", "content": f"Excerpts:\n\n{ctx}\n\nQuestion: {q}"}]})
                raw = Answer.model_validate_json(r["message"]["content"])
                rec["flags"] = check(raw, {i: b for i, b, _ in near})
                ans = apply(raw, rec["flags"])
            rec.update(raw=raw.model_dump() if raw else None, answer=(ans or REFUSAL).model_dump(), total_s=round(time.perf_counter() - t0, 2), output_tokens=r.get("eval_count"))
            f.write(json.dumps(rec) + "\n"); f.flush()
    week(argparse.Namespace(tags=[a.tag]))


def week(a):
    print(f"{'signal':34}" + "".join(f"{t:>12}" for t in a.tags))
    R = {t: read(t, "traffic") for t in a.tags}
    def row(name, fn):
        print(f"{name:34}" + "".join(f"{fn(rs):>12}" for rs in R.values()))
    row("questions", lambda rs: len(rs))
    row("top-1 distance, median", lambda rs: f"{st.median(r['d1'] for r in rs):.3f}")
    row("refused (final answer)", lambda rs: f"{sum(r['answer']['not_in_docs'] for r in rs) / len(rs):.0%}")
    row("  refused before the model", lambda rs: sum(r["flags"] == ["too far from the docs"] for r in rs))
    row("  model refused", lambda rs: sum(bool(r["raw"]) and r["raw"]["not_in_docs"] for r in rs))
    row("  guardrail turned into refusal", lambda rs: sum(bool(r["raw"]) and bool(r["flags"]) for r in rs))
    row("latency p50 (s)", lambda rs: f"{st.median(r['total_s'] for r in rs):.2f}")
    row("output tokens p50", lambda rs: st.median(r["output_tokens"] for r in rs if r["output_tokens"]) if any(r["output_tokens"] for r in rs) else "-")


def label(a):
    """Grade the week's hand-labelled sample: facts written for these questions before any run."""
    labels = {x["q"]: x["facts"] for x in json.loads((TRAFFIC / f"{a.labels}.json").read_text(encoding="utf-8"))}
    rs = [r for r in read(a.tag, "traffic") if r["q"] in labels]
    ok = 0
    for r in rs:
        t = r["answer"]["answer"].lower()
        good = not r["answer"]["not_in_docs"] and all(any(x.lower() in t for x in alts) for alts in labels[r["q"]])
        ok += good
        print(f"  {'PASS' if good else 'fail'}  {r['q'][:60]:60}  | {r['answer']['answer'][:80]}")
    print(f"{a.tag}: labelled sample {ok}/{len(rs)} correct")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("guardrails"); sub.add_parser("distance")
    p = sub.add_parser("serve"); p.add_argument("--traffic", required=True); p.add_argument("--tag", required=True); p.add_argument("--model", default="qwen3.5:4b")
    p = sub.add_parser("week"); p.add_argument("tags", nargs="+")
    p = sub.add_parser("label"); p.add_argument("tag"); p.add_argument("--labels", required=True)
    a = ap.parse_args()
    {"guardrails": guardrails, "distance": distance, "serve": serve, "week": week, "label": label}[a.cmd](a)

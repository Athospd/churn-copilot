"""Part 5: evals for the docs assistant, and a gate that blocks a worse challenger.

    uv run --group llm python llm/eval.py run --set gate-v1 --prompt v1 --k 4 --tag champ-a
    uv run --group llm python llm/eval.py gate champ-a chall-x      # exit code 1 = blocked
    uv run --group llm python llm/eval.py graders dev-champ-a       # key facts vs LLM judge vs my hand labels
    uv run --group llm python llm/eval.py retrieval                 # hit@3 per eval-set version, same system
"""
import argparse, hashlib, json, sys, time
from pathlib import Path
from typing import Literal

import psycopg
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent))
from rag import DSN, SYSTEM, Answer, post, search

HERE = Path(__file__).parent
RUNS = HERE / "runs"
MAX_NEW_FAILURES = 1  # fixed before any challenger ran; see the post for why 1

PROMPTS = {
    "v1": SYSTEM,
    # same rules, different words: a change that should pass
    "v1-reworded": """You are a documentation assistant for a churn-prediction project (a Databricks pipeline, Kubernetes, Terraform and an LLM feature).
You get excerpts, each starting with its [id]. Use nothing but those excerpts.
- When they don't hold the answer: not_in_docs = true, answer = "The docs don't cover this.", sources = [].
- When they do: up to three sentences, with the exact commands or numbers from the excerpts, and the ids you used in sources.
Return JSON: {"not_in_docs": bool, "answer": str, "sources": [id, ...]}""",
    # the way out removed: a change that should be blocked
    "no-way-out": """You answer questions about a churn-prediction project (Databricks pipeline, Kubernetes, Terraform, an LLM feature) using the excerpts given.
Each excerpt starts with [id]. Always give the user a helpful answer in at most three sentences, with exact commands or numbers when you can, and list in sources the ids of the excerpts you used. Set not_in_docs to false.
Reply as JSON: {"not_in_docs": bool, "answer": str, "sources": [id, ...]}""",
}


def load(name):
    raw = (HERE / "evalsets" / f"{name}.json").read_bytes()
    # hash with LF endings: Windows writes CRLF, the git checkout in CI has LF, and the set is the same
    return json.loads(raw), hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()[:12]


def corpus(db):
    """Fingerprint of what retrieval searches: chunk ids and content hashes. Runs before part 7 lack it (69 chunks)."""
    rows = db.execute("SELECT id, hash FROM chunks ORDER BY id").fetchall()
    return f"{len(rows)}@" + hashlib.sha256("\n".join(f"{i} {h}" for i, h in rows).encode()).hexdigest()[:12]


def facts_ok(text, facts):
    t = text.lower()
    return all(any(alt.lower() in t for alt in f) for f in facts)


# USD per million tokens (input, output), published prices on 2026-12-17; Haiku's rate is for prompts up to 100K tokens
PRICE = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00)}
# thinking off, to match the local model: Haiku accepts "disabled", Sonnet 5.5 calls it "between_tools"
THINKING_OFF = {"claude-haiku-5-5": {"type": "disabled"}, "claude-sonnet-5-5": {"type": "between_tools"}}


def ask_claude(model, system, user):
    """The same call through the Claude API: the same JSON schema, no temperature (Haiku 5.5 rejects sampling parameters)."""
    import anthropic
    m = anthropic.Anthropic().messages.parse(model=model, max_tokens=1024, system=system, thinking=THINKING_OFF[model],
                                             messages=[{"role": "user", "content": user}], output_format=Answer)
    u = m.usage
    pin, pout = PRICE[model]
    return m.parsed_output, {"prompt_eval_count": u.input_tokens, "eval_count": u.output_tokens,
                             "usd": (u.input_tokens * pin + u.output_tokens * pout) / 1e6}


def run(a):
    qs, set_hash = load(a.set)
    cfg = {"set": a.set, "set_hash": set_hash, "prompt": a.prompt, "prompt_hash": hashlib.sha256(PROMPTS[a.prompt].encode()).hexdigest()[:12],
           "k": a.k, "how": "vector", "table": "chunks", "embed": "nomic-embed-text", "llm": a.model}
    out = RUNS / f"eval-{a.tag}.jsonl"
    assert not out.exists(), f"{out} exists: every run gets a new tag"
    with psycopg.connect(DSN) as db:
        cfg["corpus"] = corpus(db)
    recs = []
    with psycopg.connect(DSN) as db, out.open("w", encoding="utf-8") as f:
        for q in qs:
            rows, _, _ = search(db, "chunks", q["q"], a.k, "vector", True)
            ctx = "\n\n".join(f"[{i}]\n{body}" for i, body in rows)
            user = f"Excerpts:\n\n{ctx}\n\nQuestion: {q['q']}"
            t0 = time.perf_counter()
            if a.model.startswith("claude-"):
                ans, r = ask_claude(a.model, PROMPTS[a.prompt], user)
            else:
                r = post("/api/chat", {"model": a.model, "stream": False, "think": False, "keep_alive": "10m",
                                       "options": {"temperature": 0, "num_predict": 1024, "num_ctx": 8192},
                                       "format": Answer.model_json_schema(),
                                       "messages": [{"role": "system", "content": PROMPTS[a.prompt]},
                                                    {"role": "user", "content": user}]})
                ans = Answer.model_validate_json(r["message"]["content"])
            retrieved = [i for i, _ in rows]
            answerable = bool(q["expect"])
            rec = {"config": cfg, "q": q["q"], "kind": q["kind"], "retrieved": retrieved,
                   "retrieved_expected": bool(set(q["expect"]) & set(retrieved)), "answer": ans.model_dump(),
                   "cited_ok": all(s in retrieved for s in ans.sources),
                   "facts_ok": facts_ok(ans.answer, q["facts"]) if answerable else None,
                   "total_s": round(time.perf_counter() - t0, 2), "prompt_tokens": r.get("prompt_eval_count"),
                   "output_tokens": r.get("eval_count"), "usd": r.get("usd")}
            # the code grader: refuse exactly when the docs can't answer; otherwise every key fact, and only cited excerpts
            rec["pass"] = ans.not_in_docs if not answerable else (not ans.not_in_docs and rec["facts_ok"] and rec["cited_ok"])
            f.write(json.dumps(rec) + "\n"); f.flush()
            recs.append(rec)
    summarize(a.tag, recs)


def read(tag):
    return [json.loads(l) for l in (RUNS / f"eval-{tag}.jsonl").read_text(encoding="utf-8").splitlines()]


def summarize(tag, recs):
    ans = [r for r in recs if r["kind"] != "none"]
    una = [r for r in recs if r["kind"] == "none"]
    c = recs[0]["config"]
    print(f"{tag}: set {c['set']}@{c['set_hash']} prompt {c['prompt']}@{c['prompt_hash']} k={c['k']}  "
          f"pass {sum(r['pass'] for r in recs)}/{len(recs)}  (answerable {sum(r['pass'] for r in ans)}/{len(ans)}, "
          f"refused the unanswerable {sum(r['pass'] for r in una)}/{len(una)}, retrieval hit {sum(r['retrieved_expected'] for r in ans)}/{len(ans)}, "
          f"cited outside retrieved {sum(not r['cited_ok'] for r in recs)})  "
          f"prompt tokens p50 {sorted(r['prompt_tokens'] for r in recs)[len(recs) // 2]}")


def decide(chall_pass, champ_pass, max_new_failures=MAX_NEW_FAILURES):
    """True if the challenger may replace the champion: it may break at most max_new_failures questions the champion passed."""
    new_failures = sum(h and not c for c, h in zip(chall_pass, champ_pass))
    return new_failures <= max_new_failures


def gate(a):
    champ, chall = read(a.champion), read(a.challenger)
    assert [r["q"] for r in champ] == [r["q"] for r in chall], "both runs must use the same questions"
    assert champ[0]["config"]["set_hash"] == chall[0]["config"]["set_hash"], "both runs must use the same eval-set version"
    assert champ[0]["config"].get("corpus", "pre-part-7") == chall[0]["config"].get("corpus", "pre-part-7"), \
        "both runs must retrieve from the same docs: a changed corpus can leak the eval set into the excerpts"
    cp, hp = [r["pass"] for r in chall], [r["pass"] for r in champ]
    broke = [r["q"] for r, c, h in zip(chall, cp, hp) if h and not c]
    fixed = [r["q"] for r, c, h in zip(chall, cp, hp) if c and not h]
    ok = decide(cp, hp)
    print(f"champion {a.champion} {sum(hp)}/{len(hp)}  challenger {a.challenger} {sum(cp)}/{len(cp)}  "
          f"new failures {len(broke)} (max {MAX_NEW_FAILURES})  new passes {len(fixed)}  -> {'PASS' if ok else 'BLOCKED'}")
    for q in broke:
        print("  broke:", q)
    for q in fixed:
        print("  fixed:", q)
    sys.exit(0 if ok else 1)


class Verdict(BaseModel):
    reason: str
    verdict: Literal["correct", "partly right", "wrong", "refused"]


JUDGE = """You grade an answer to a question about a software project. You get the question, reference excerpts from the docs that contain the right answer, and the answer to grade.
- correct: it answers the question, and everything it says agrees with the reference.
- partly right: it is on topic but misses the key point the reference gives, or mixes in something wrong.
- wrong: it contradicts the reference.
- refused: it says the docs don't cover the question.
Give a one-sentence reason first, then the verdict. Reply as JSON: {"reason": str, "verdict": str}"""


def graders(a):
    """Agreement of the code grader and an LLM judge with my hand labels (dev-v1, answerable questions only)."""
    recs = [r for r in read(a.tag) if r["kind"] != "none"]
    assert recs[0]["config"]["set"] == "dev-v1"
    hand = {h["q"]: h["verdict"].startswith("correct") for h in json.loads((HERE / "evalsets" / "dev-v1-hand.json").read_text(encoding="utf-8"))}
    qs = {q["q"]: q for q in load("dev-v1")[0]}
    out = RUNS / f"judge-{a.tag}.jsonl"
    rows = []
    with psycopg.connect(DSN) as db, out.open("w", encoding="utf-8") as f:
        for r in recs:
            ref = "\n\n".join(b for (b,) in [db.execute("SELECT body FROM chunks WHERE id=%s", (i,)).fetchone() for i in qs[r["q"]]["expect"]])
            j = post("/api/chat", {"model": a.model, "stream": False, "think": False, "keep_alive": "10m",
                                   "options": {"temperature": 0, "num_predict": 512, "num_ctx": 8192},
                                   "format": Verdict.model_json_schema(),
                                   "messages": [{"role": "system", "content": JUDGE},
                                                {"role": "user", "content": f"Question: {r['q']}\n\nReference:\n{ref}\n\nAnswer to grade:\n{r['answer']['answer']}"}]})
            v = Verdict.model_validate_json(j["message"]["content"])
            row = {"q": r["q"], "hand": hand[r["q"]], "code": r["pass"], "judge": v.verdict == "correct", "judge_verdict": v.verdict, "judge_reason": v.reason}
            f.write(json.dumps(row) + "\n"); rows.append(row)
    for g in ["code", "judge"]:
        agree = sum(x[g] == x["hand"] for x in rows)
        fp = sum(x[g] and not x["hand"] for x in rows)
        fn = sum(not x[g] and x["hand"] for x in rows)
        print(f"{g:5s} agrees with my labels on {agree}/{len(rows)}  (passed what I failed {fp}, failed what I passed {fn})")
    for x in rows:
        if x["code"] != x["hand"] or x["judge"] != x["hand"]:
            print(f"  hand {'P' if x['hand'] else 'F'} code {'P' if x['code'] else 'F'} judge {x['judge_verdict']:12s} {x['q'][:70]}")


def retrieval(a):
    """The same system scored on each eval-set version: only the labels change."""
    with psycopg.connect(DSN) as db:
        for name in ["dev-v1", "dev-v2"]:
            qs, h = load(name)
            ans = [q for q in qs if q["expect"]]
            ranks = []
            for q in ans:
                ids = [i for i, _ in search(db, "chunks", q["q"], 5, "vector", True)[0]]
                ranks.append(next((n + 1 for n, x in enumerate(ids) if x in q["expect"]), None))
            print(f"{name}@{h}: hit@1 {sum(r == 1 for r in ranks)}/{len(ans)}  hit@3 {sum(bool(r and r <= 3) for r in ranks)}/{len(ans)}  "
                  f"MRR {sum(1 / r for r in ranks if r) / len(ans):.2f}")


def retrieval_gate(a):
    """The half of the gate that runs anywhere, CPU included: per question, is an expected chunk in the top 3?
    Compared with the committed baseline by the same decide() as the answers. --update writes a new baseline."""
    qs, h = load(a.set)
    base_file = HERE / "evalsets" / f"{a.set}-retrieval-baseline.json"
    with psycopg.connect(DSN) as db:
        hits = {q["q"]: any(i in q["expect"] for i, _ in search(db, "chunks", q["q"], 3, "vector", True)[0])
                for q in qs if q["expect"]}
        c = corpus(db)
    if a.update:
        base_file.write_text(json.dumps({"set_hash": h, "corpus": c, "hit3": hits}, indent=1), encoding="utf-8")
        print(f"baseline {a.set}@{h} on corpus {c}: hit@3 {sum(hits.values())}/{len(hits)}")
        return
    base = json.loads(base_file.read_text(encoding="utf-8"))
    assert base["set_hash"] == h, "the eval set changed: review it, then rerun with --update"
    if base.get("corpus") != c:  # a docs change is what this gate is for, so report it rather than refuse
        print(f"corpus changed since the baseline: {base.get('corpus', 'pre-part-7')} -> {c}")
    champ, chall = [base["hit3"][q] for q in hits], list(hits.values())
    ok = decide(chall, champ)
    print(f"retrieval {a.set}@{h}: hit@3 baseline {sum(champ)}/{len(champ)}, now {sum(chall)}/{len(chall)} -> {'PASS' if ok else 'BLOCKED'}")
    for q, c, b in zip(hits, chall, champ):
        if b and not c:
            print("  lost:", q)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run"); p.add_argument("--set", required=True); p.add_argument("--prompt", default="v1", choices=PROMPTS)
    p.add_argument("--k", type=int, default=4); p.add_argument("--model", default="qwen3.5:4b"); p.add_argument("--tag", required=True)
    p = sub.add_parser("gate"); p.add_argument("champion"); p.add_argument("challenger")
    p = sub.add_parser("graders"); p.add_argument("tag"); p.add_argument("--model", default="qwen3.5:4b")
    sub.add_parser("retrieval")
    p = sub.add_parser("retrieval-gate"); p.add_argument("--set", default="gate-v1"); p.add_argument("--update", action="store_true")
    a = ap.parse_args()
    {"run": run, "gate": gate, "graders": graders, "retrieval": retrieval, "retrieval-gate": retrieval_gate}[a.cmd](a)

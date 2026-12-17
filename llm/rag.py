"""Part 4: retrieval over the project's own docs, with checks on what goes in and what comes out.

    docker compose up -d --wait                       # Postgres 17 + pgvector on 127.0.0.1:5433
    uv run --group llm python llm/rag.py ingest       # chunk docs/corpus, embed, upsert, check
    uv run --group llm python llm/rag.py ingest --no-prefix
    uv run --group llm python llm/rag.py retrieve     # hit@k / MRR on llm/questions.json, vector vs full-text
    uv run --group llm python llm/rag.py answer       # qwen3.5:4b answers from the top chunks, with checks
"""
import argparse, hashlib, json, re, statistics, time
from pathlib import Path

import urllib.request

import psycopg
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "docs" / "corpus"
QUESTIONS = Path(__file__).with_name("questions.json")
OLLAMA = "http://127.0.0.1:11434"
DSN = "postgresql://postgres:churn@127.0.0.1:5433/copilot"
EMBED_MODEL = "nomic-embed-text"
MAX_WORDS = 350  # sections longer than this are split at paragraph breaks; well under the 2,048-token context


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def chunks_of(path):
    """Split a markdown file at '## ' headings, then long sections at blank lines outside code fences."""
    text = path.read_text(encoding="utf-8")
    title = path.stem
    if text.startswith("---"):  # Quarto front matter: keep the title, drop the rest
        fm, text = text[3:].split("\n---", 1)
        m = re.search(r'^title:\s*"?(.*?)"?\s*$', fm, re.M)
        title = m.group(1) if m else title
    else:
        m = re.match(r"#\s+(.*)", text)
        title = m.group(1) if m else title
    sections, head, buf = [], "intro", []
    for line in text.splitlines():
        if line.startswith("## "):
            sections.append((head, buf)); head, buf = line[3:].strip(), []
        else:
            buf.append(line)
    sections.append((head, buf))
    out = []
    for head, lines in sections:
        paras, cur, fence = [], [], False
        for line in lines:
            if line.startswith("```"):
                fence = not fence
            if not line.strip() and not fence and cur:
                paras.append("\n".join(cur)); cur = []
            elif line.strip() or fence:
                cur.append(line)
        if cur:
            paras.append("\n".join(cur))
        parts, cur = [], []
        for p in paras:
            if cur and len(" ".join(cur + [p]).split()) > MAX_WORDS:
                parts.append(cur); cur = []
            cur.append(p)
        if cur:
            parts.append(cur)
        for i, ps in enumerate(parts):
            body = "\n\n".join(ps).strip()
            if body:
                cid = f"{path.stem}#{slug(head)}" + (f"-{i + 1}" if len(parts) > 1 else "")
                # the title and heading go into the text, so a chunk still says what it is about once cut out
                out.append({"id": cid, "doc": path.stem, "heading": head, "text": f"{title} > {head}\n\n{body}"})
    return out


def post(path, body, timeout=900):
    req = urllib.request.Request(OLLAMA + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def embed(texts, prefix):
    d = post("/api/embed", {"model": EMBED_MODEL, "truncate": False,  # error, not a silent cut
                            "input": [prefix + t for t in texts]})
    return d["embeddings"], d.get("prompt_eval_count")


def table(a):
    return "chunks" if a.prefix else "chunks_noprefix"


def ingest(a):
    chunks = [c for p in sorted(CORPUS.glob("*.md")) for c in chunks_of(p)]
    for c in chunks:
        c["hash"] = hashlib.sha256((EMBED_MODEL + c["text"]).encode()).hexdigest()[:16]
    ids = [c["id"] for c in chunks]
    assert len(ids) == len(set(ids)), f"duplicate chunk ids: {sorted(i for i in ids if ids.count(i) > 1)}"
    words = [len(c["text"].split()) for c in chunks]
    assert min(words) >= 15, f"tiny chunk: {chunks[words.index(min(words))]['id']} ({min(words)} words)"
    t = table(a)
    with psycopg.connect(DSN, autocommit=True) as db:
        db.execute("CREATE EXTENSION IF NOT EXISTS vector")
        db.execute(f"""CREATE TABLE IF NOT EXISTS {t} (
            id text PRIMARY KEY, doc text, heading text, body text, hash text, model text,
            tokens int, embedding vector(768),
            tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', body)) STORED)""")
        have = dict(db.execute(f"SELECT id, hash FROM {t}").fetchall())
        todo = [c for c in chunks if have.get(c["id"]) != c["hash"]]
        gone = sorted(set(have) - set(ids))
        t0 = time.perf_counter()
        tokens = []
        for c in todo:  # one call per chunk, so each chunk's token count is logged
            (e,), n = embed([c["text"]], "search_document: " if a.prefix else "")
            assert len(e) == 768, len(e)
            tokens.append(n)
            db.execute(f"""INSERT INTO {t} (id, doc, heading, body, hash, model, tokens, embedding)
                           VALUES (%s,%s,%s,%s,%s,%s,%s,%s::vector)
                           ON CONFLICT (id) DO UPDATE SET doc=excluded.doc, heading=excluded.heading,
                             body=excluded.body, hash=excluded.hash, model=excluded.model,
                             tokens=excluded.tokens, embedding=excluded.embedding""",
                       (c["id"], c["doc"], c["heading"], c["text"], c["hash"], EMBED_MODEL, n, str(e)))
        secs = time.perf_counter() - t0
        if gone:
            db.execute(f"DELETE FROM {t} WHERE id = ANY(%s)", (gone,))
        n_rows, models, max_tok = db.execute(f"SELECT count(*), count(DISTINCT model), max(tokens) FROM {t}").fetchone()
    assert n_rows == len(chunks) and models == 1
    print(f"table {t}: {len(list(CORPUS.glob('*.md')))} files, "
          f"{len(chunks)} chunks, words min/median/max {min(words)}/{statistics.median(words):.0f}/{max(words)}")
    print(f"embedded {len(todo)} (unchanged {len(chunks) - len(todo)}, deleted {len(gone)}) in {secs:.1f} s"
          + (f", tokens per chunk median {statistics.median(tokens):.0f} max {max(tokens)}" if tokens else "")
          + f"; largest stored chunk {max_tok} tokens")


def search(db, t, q, k, how, prefix):
    t0 = time.perf_counter()
    if how == "vector":
        (e,), _ = embed([q], "search_query: " if prefix else "")
        t1 = time.perf_counter()
        rows = db.execute(f"SELECT id, body FROM {t} ORDER BY embedding <=> %s::vector LIMIT %s", (str(e), k)).fetchall()
    elif how == "hybrid":  # reciprocal rank fusion of the two lists: no scores to calibrate, only ranks
        v, te, _ = search(db, t, q, 20, "vector", prefix)
        f, _, _ = search(db, t, q, 20, "fulltext", prefix)
        t1 = time.perf_counter() - te
        score, body = {}, {}
        for lst in (v, f):
            for rank, (i, b) in enumerate(lst):
                score[i] = score.get(i, 0) + 1 / (60 + rank + 1); body[i] = b
        rows = [(i, body[i]) for i in sorted(score, key=score.get, reverse=True)[:k]]
        return rows, te, time.perf_counter() - t0 - te
    else:  # Postgres full-text search, the baseline that needs no model
        t1 = time.perf_counter()
        rows = db.execute(f"""SELECT id, body FROM {t}, websearch_to_tsquery('english', %s) q
                              WHERE tsv @@ q ORDER BY ts_rank_cd(tsv, q) DESC LIMIT %s""", (q, k)).fetchall()
        if not rows:  # websearch ANDs every word; fall back to OR so long questions still match something
            words = re.findall(r"\w+", q)
            rows = db.execute(f"""SELECT id, body FROM {t}, to_tsquery('english', %s) q
                                  WHERE tsv @@ q ORDER BY ts_rank_cd(tsv, q) DESC LIMIT %s""",
                              (" | ".join(words), k)).fetchall()
    return rows, t1 - t0, time.perf_counter() - t1


def retrieve(a):
    qs = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    t = table(a)
    log = []
    with psycopg.connect(DSN) as db:
        for how in ["vector", "fulltext", "hybrid"]:
            hits1 = hits3 = hits5 = rr = 0
            n = 0
            emb_ms, db_ms = [], []
            for q in qs:
                if not q["expect"]:
                    continue
                rows, te, td = search(db, t, q["q"], 5, how, a.prefix)
                ids = [r[0] for r in rows]
                rank = next((i + 1 for i, x in enumerate(ids) if x in q["expect"]), None)
                n += 1; hits1 += rank == 1; hits3 += bool(rank and rank <= 3); hits5 += bool(rank); rr += 1 / rank if rank else 0
                emb_ms.append(te * 1000); db_ms.append(td * 1000)
                log.append({"how": how, "table": t, "q": q["q"], "kind": q["kind"], "expect": q["expect"], "got": ids, "rank": rank})
            by_kind = {}
            for r in log:
                if r["how"] == how:
                    k = by_kind.setdefault(r["kind"], [0, 0]); k[0] += bool(r["rank"] and r["rank"] <= 3); k[1] += 1
            print(f"{t:16s} {how:8s} n={n} hit@1 {hits1}/{n}  hit@3 {hits3}/{n}  hit@5 {hits5}/{n}  MRR {rr / n:.2f}  "
                  f"embed ms p50 {statistics.median(emb_ms):.0f}  query ms p50 {statistics.median(db_ms):.1f}  "
                  + "  ".join(f"{k} hit@3 {v[0]}/{v[1]}" for k, v in sorted(by_kind.items())))
    out = Path(__file__).with_name("runs") / f"retrieve-{t}.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in log), encoding="utf-8")


class Answer(BaseModel):
    not_in_docs: bool
    answer: str
    sources: list[str]


SYSTEM = """You answer questions about a churn-prediction project (Databricks pipeline, Kubernetes, Terraform, an LLM feature) using ONLY the excerpts given.
Each excerpt starts with [id]. Rules:
- If the excerpts do not contain the answer, set not_in_docs to true, answer "The docs don't cover this.", and sources to [].
- Otherwise answer in at most three sentences, include exact commands or numbers when the excerpts have them, and list in sources the ids of the excerpts you used.
- Never use knowledge that is not in the excerpts.
Reply as JSON: {"not_in_docs": bool, "answer": str, "sources": [id, ...]}"""


def answer(a):
    qs = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    t = table(a)
    tag = a.tag or f"answer-{t}-{a.how}-k{a.k}"
    out = Path(__file__).with_name("runs") / f"{tag}.jsonl"
    rows_out = []
    with psycopg.connect(DSN) as db, out.open("w", encoding="utf-8") as f:
        for q in qs:
            rows, te, td = search(db, t, q["q"], a.k, a.how, a.prefix)
            ctx = "\n\n".join(f"[{i}]\n{body}" for i, body in rows)
            body = {"model": a.model, "stream": False, "think": False, "keep_alive": "10m",
                    "options": {"temperature": 0, "num_predict": 1024, "num_ctx": 8192},
                    "format": Answer.model_json_schema(),
                    "messages": [{"role": "system", "content": SYSTEM},
                                 {"role": "user", "content": f"Excerpts:\n\n{ctx}\n\nQuestion: {q['q']}"}]}
            t0 = time.perf_counter()
            r = post("/api/chat", body)
            total = time.perf_counter() - t0
            rec = {"q": q["q"], "kind": q["kind"], "expect": q["expect"], "retrieved": [i for i, _ in rows],
                   "embed_ms": round(te * 1000), "query_ms": round(td * 1000, 1), "total_s": round(total, 2),
                   "prompt_tokens": r.get("prompt_eval_count"), "output_tokens": r.get("eval_count"),
                   "done_reason": r.get("done_reason")}
            try:
                ans = Answer.model_validate_json(r["message"]["content"])
                rec["answer"] = ans.model_dump()
                rec["valid"] = True
                rec["cited_not_retrieved"] = [s for s in ans.sources if s not in rec["retrieved"]]
                rec["retrieved_expected"] = bool(set(q["expect"]) & set(rec["retrieved"]))
                rec["refusal_right"] = ans.not_in_docs == (not q["expect"])
            except Exception as e:
                rec.update(valid=False, error=str(e)[:200], raw=r.get("message", {}).get("content", "")[:500])
            f.write(json.dumps(rec) + "\n"); f.flush()
            rows_out.append(rec)
            print(f"{rec['total_s']:6.1f}s in {rec['prompt_tokens']} out {rec['output_tokens']} "
                  f"{'ok ' if rec.get('refusal_right') else 'BAD'} {q['q'][:60]}")
    v = [r for r in rows_out if r["valid"]]
    print(f"\n{tag}: valid {len(v)}/{len(rows_out)}; refusal right {sum(r['refusal_right'] for r in v)}/{len(v)}; "
          f"answered when it should refuse {sum(r['answer']['not_in_docs'] is False and not r['expect'] for r in v)}; "
          f"refused when answerable {sum(r['answer']['not_in_docs'] and bool(r['expect']) for r in v)}; "
          f"cited a source not retrieved {sum(bool(r['cited_not_retrieved']) for r in v)}")
    for key in ["prompt_tokens", "output_tokens", "total_s"]:
        xs = [r[key] for r in rows_out if r[key] is not None]
        print(f"{key}: p50 {statistics.median(xs)} max {max(xs)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ingest", "retrieve", "answer"])
    ap.add_argument("--no-prefix", dest="prefix", action="store_false", help="embed without nomic's task prefixes")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--how", default="vector", choices=["vector", "fulltext", "hybrid"])
    ap.add_argument("--model", default="qwen3.5:4b")
    ap.add_argument("--tag")
    a = ap.parse_args()
    {"ingest": ingest, "retrieve": retrieve, "answer": answer}[a.cmd](a)

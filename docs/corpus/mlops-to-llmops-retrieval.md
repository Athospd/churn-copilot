---
title: "From MLOps to LLMOps, part 4: retrieval, with checks"
description: "An assistant that answers questions about the churn project from its own docs: 69 chunks in Postgres with pgvector, an ingest that only re-embeds what changed, 26 labelled questions to measure retrieval, and a local 4B model that has to say when the docs don't cover something."
date: 2026-12-17T20:00:00
author: "Athos Damiani"
categories: ["mlops", "llm", "ai"]
image: thumbnail.png
---

![](thumbnail.png)

[Part 3](../2026-12-17-mlops-to-llmops-llm-basics/) sent an LLM a churn score and nothing else. This part gives it documents. The second feature of the capstone (see [the plan](../2026-12-15-mlops-to-llmops-twins/)) is an assistant that answers questions about the churn project from its own documentation: "how do I roll back the API?", "why are the schedules paused?". The answer has to come from the docs, cite them, and say so when the docs don't cover the question.

That is retrieval-augmented generation (RAG): find the passages that answer the question, paste them into the prompt, and let the model answer from them. The code is [`llm/rag.py`](https://github.com/Athospd/churn-copilot/blob/main/llm/rag.py) in churn-copilot. It runs locally like part 3: Postgres 17 with [pgvector](https://github.com/pgvector/pgvector) in Docker, `nomic-embed-text` for embeddings and `qwen3.5:4b` for answers, both through Ollama. Every number below is from the logs in `llm/logs/`.

## The twin: a feature pipeline for text

| Churn pipeline (MLOps) | Docs assistant (LLMOps) |
|---|---|
| Ingest raw files with Auto Loader | Read the docs and cut them into chunks |
| A feature table, one row per customer | A vector table, one row per chunk |
| Feature code version | The embedding model's name, stored on every row |
| Checks on silver and gold | Checks on the chunks: size, duplicates, dimension |
| Only new files are read | Only changed chunks are embedded again |
| Validation AUC | Hit rate on questions with known answers |

The row about the model name is the one that bites. Vectors from two embedding models aren't comparable, so changing the model means embedding everything again, just as a changed feature definition means rebuilding the feature table. Each row records the model that made it, and ingest asserts that the table holds only one.

## The documents

The corpus is the project's own writing: the five posts of this series so far (the Databricks post and parts 0 to 3) and the READMEs of the two repos. That's 7 files and about 13,700 words, copied into `docs/corpus/` so the run can be repeated.

Chunking is the first decision, and it is a plain function. I split each file at its `##` headings, then split any section longer than 350 words at blank lines, never inside a code block. The ops questions need the commands, so code blocks stay whole. Each chunk starts with its document title and heading, so it still says what it's about once it's cut out:

```text
From MLOps to LLMOps, part 1: Kubernetes, from a Databricks
person's view > Break it, three ways

The warning is worth reading. `rollout undo` fixes the cluster
but not the YAML file, so the next `kubectl apply` would bring
the bad version back. ...
```

The chunk's id comes from the file and the heading, like `mlops-to-llmops-kubernetes#break-it-three-ways-1`. That gave 69 chunks with a median of 186 words and a maximum of 373.

## Ingest, and what it checks

The table holds the text, a hash, the model name, the token count Ollama reports, the vector, and a full-text index that Postgres computes itself:

```sql
CREATE TABLE chunks (
  id text PRIMARY KEY, doc text, heading text, body text, hash text, model text,
  tokens int, embedding vector(768),
  tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', body)) STORED)
```

Ingest compares each chunk's hash with the stored one, embeds only what's new or changed, deletes chunks that no longer exist, and asserts the rest:

- No duplicate ids and no chunk under 15 words.
- Every vector has 768 dimensions.
- After the run, the table holds exactly the current chunks, from exactly one model.
- No chunk was cut off. `ollama show` lists a context of 2,048 tokens for this model. I sent a 3,000-word input: by default, Ollama returned a vector built from the first 2,048 tokens, with no warning. With `truncate: false`, the same call fails with `the input length exceeds the context length`, so ingest sends that. The largest chunk here is 861 tokens.

From the log of a run on an empty database:

```text
table chunks: 7 files, 69 chunks, words min/median/max 44/186/373
embedded 69 (unchanged 0, deleted 0) in 2.3 s, tokens per chunk median 388 max 861
--- second run
embedded 0 (unchanged 69, deleted 0) in 0.0 s
--- after editing one heading and one sentence in the twins post
embedded 2 (unchanged 67, deleted 1) in 0.2 s
```

The second run embeds nothing, which is the property Auto Loader's checkpoint gives the churn pipeline. The edit shows the catch with ids built from headings. Renaming a heading changes the id, so the old chunk is deleted and a new one is inserted. Anything that points at the old id breaks, and that includes the eval questions below.

The embedding model asks for one more thing. The [model card for nomic-embed-text](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) says documents should be embedded as `search_document: <text>` and queries as `search_query: <text>`. Ollama's page doesn't mention it. I built the table both ways to see what the prefixes are worth.

## Measuring retrieval before trusting any answer

An answer can only be as good as what was retrieved, so retrieval gets its own metric, measured before any LLM call. I wrote 31 questions in `llm/questions.json` before running a single search:

- **17 paraphrases** that share few words with the answer: "A new pod keeps getting killed right after it starts. What was the cause?"
- **9 that name an identifier:** "What is MAX_AUC_DROP?", "What does 127.0.0.1 have to do with latency?"
- **5 the docs can't answer:** "How do I rotate the Databricks personal access token?"

Each answerable question has a needle, a phrase from the answer such as `rollout undo deployment/churn-api`. Its expected chunks are every chunk that contains it, and the script asserts that at least one does. The metric is simple: is an expected chunk among the top 3 results?

I compared three searches, all in the same Postgres table:

- **Vector:** embed the question and sort by cosine distance (`ORDER BY embedding <=> $1 LIMIT k`).
- **Full-text:** Postgres's own `websearch_to_tsquery` and `ts_rank_cd`. It needs no model. That query requires every word of the question, so I fall back to any word when nothing matches. A query that matches one weak chunk never falls back: the "same file twice" question matched a single wrong chunk and stopped there.
- **Hybrid:** reciprocal rank fusion of the two top-20 lists. Each chunk scores the sum of 1/(60 + rank) over the lists it appears in.

![Hit rate in the top 3, by search method and question kind, from llm/logs/retrieve.txt.](retrieval.png)

| Search | Right chunk first | In the top 3 | In the top 5 | MRR |
|---|---:|---:|---:|---:|
| Vector, with nomic's prefixes | 15/26 | 22/26 | 22/26 | 0.69 |
| Vector, without prefixes | 15/26 | 21/26 | 21/26 | 0.69 |
| Full-text | 11/26 | 18/26 | 20/26 | 0.56 |
| Hybrid | 14/26 | 21/26 | 23/26 | 0.67 |

MRR is the mean of 1/rank of the first right chunk, counting 0 when it isn't in the top 5.

What I take from it:

- **Vectors win on paraphrases (16 of 17 against 11).** The question about a pod "getting killed right after it starts" finds the `OOMKilled` chunk, though it never mentions memory.
- **Full-text holds its own on exact names (7 of 9 against 6).** A string like `maxSurge` is a strong keyword and a weak meaning.
- **Hybrid didn't beat vectors in the top 3.** I expected it to, and it gained only one question in the top 5. On 26 questions, one question is a swing of about 4 points, so the differences between vector, hybrid and the prefixes are within noise. The gap between vector and full-text on paraphrases is not.
- **Speed doesn't matter at this size.** Embedding the question took a median of 27–39 ms. The search itself took 2 ms over 69 rows, scanning every vector without an index. An HNSW index is for when the table has many thousands of rows. Here it would only add a setting to explain.

One correction, made openly: after the first run, I found that one "miss" was my label's fault. The readiness question was also answered, correctly, by the Kubernetes post's "What I can answer now" section, which my needle didn't match. I added a second needle and marked it in the file as added after the run. Labels are data, and they have bugs too. That is part 5's problem in miniature.

## The answer, and the checks code can do

The answer step takes the top 4 chunks from vector search, labels each with its id, and asks `qwen3.5:4b` (thinking off, temperature 0) for JSON:

```python
class Answer(BaseModel):
    not_in_docs: bool
    answer: str
    sources: list[str]   # chunk ids
```

The system prompt says to answer only from the excerpts, to cite their ids, and to set `not_in_docs` when they don't contain the answer. Two checks are plain code: every cited id must be one of the retrieved chunks, and `not_in_docs` must be true exactly for the 5 questions the docs can't answer.

Over the 31 questions:

- **Valid JSON:** 31 of 31.
- **Cited a chunk it wasn't given:** 0.
- **Unanswerable questions:** 5 of 5 answered "the docs don't cover this", including "Which vector database does part 4 use?", a fair trap, since this post wasn't in the corpus.
- **Answerable questions:** 3 of 26 refused.

Then I read all 26 answers to the answerable questions. My verdict for each one is in [`hand_review.json`](https://github.com/Athospd/athosdamiani/blob/main/posts/2026-12-17-mlops-to-llmops-retrieval/_rag_log/hand_review.json), in the site's repo:

| Outcome | Count |
|---|---:|
| Correct, with the command or number from the docs | 20 |
| Partly right | 3 |
| Refused: retrieval missed the chunk (`pred_contrib`, `maxSurge`) | 2 |
| Refused although the answer was in the first chunk it was given | 1 |

The correct ones look like this:

> **Q:** How do I go back to the previous version of the API after a bad deploy on Kubernetes?
>
> **A:** You can revert the deployment using the command `kubectl rollout undo deployment/churn-api`. Note that this fixes the cluster state but does not update the YAML file itself.

The failures say more:

- **When retrieval missed, the model didn't invent.** For 4 answerable questions, no labelled chunk was among the 4 retrieved. Two were refused (`pred_contrib`, `maxSurge`). One got the vague answer below. One (`num_predict`) was answered correctly, from a code block my label didn't count. That's the readiness bug again, and I left it as a miss rather than relabel after seeing results. A wrong "not covered" is a visible failure; a confident wrong command would not be.
- **One refusal was the model's fault.** For "How fast is the serving endpoint under load?", the first chunk it got held the latency table (p50 30 ms, p95 60 ms), and it still said the docs don't cover it. The question said "how fast", and the chunk said "latency".
- **The partial answers sat next to weak retrieval.** For "When does a new model replace the one in production?", the promotion-gate chunk wasn't retrieved, and the answer was a vague "after it passes validation" with a detail about timeouts from a neighbouring chunk. That's true but not the rule: within 0.005 AUC of the champion.

None of these checks needs a judge model, and they already separate the two failure modes: retrieval that misses, and a model that misreads what it got. Grading answers automatically is part 5.

## What retrieval costs

The prompt is where retrieval shows up in the bill. Part 3's explanation call read a median of 671 tokens. With four chunks pasted in, the median was **1,779 input tokens** (up to 2,661), for a median of 79 output tokens. On a hosted API, input is the cheaper side, but it's now most of the tokens, and the number of chunks (`k`) is the dial: a chunk is a median of 388 tokens, by the embedding model's count.

On the laptop, a median answer took **1.9 s**. The first call took 6.3 s, most likely loading the model, but this script doesn't log Ollama's load time, so I can't confirm it. That's much faster than part 3's 15.6 s. The answers are about a third as long, and the GPU wasn't throttled: even counting the prompt time, the median call produced 35 tokens/s, against 16 in part 3's hot run. I didn't log the clock this time.

## What I can answer now

- **How do you know retrieval works?** Write questions with known answers before you look at any result, label the chunks that answer them, and measure hit rate in the top k. Here that was 22 of 26 in the top 3 for vector search and 18 for full-text.
- **Vector, keyword or hybrid?** Measure it on your own questions. Here vectors won on paraphrases and keywords held their own on exact identifiers. Hybrid didn't help on 26 questions, which is too few to settle it.
- **What does an ingest pipeline for documents need?** The same things a data pipeline needs: idempotent loads (a second run embedded 0 chunks), deletes for what disappeared, a version on every row (the embedding model), and checks that fail loudly, including against silent truncation.
- **How do you stop the model making things up?** Give it a way out (`not_in_docs`), and check the cited sources against what was retrieved. That doesn't make every answer right, but here no retrieval miss turned into an invented answer.

Next in the series: [evals](../2026-12-17-mlops-to-llmops-evals/). Part 5 turns these 31 questions into a gate that blocks a bad prompt, chunker or model, like the AUC gate blocks a bad churn model.

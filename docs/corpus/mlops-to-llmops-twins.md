---
title: "From MLOps to LLMOps, part 0: every MLOps idea has a twin"
description: "If you already run models in production, most of LLMOps is the same job under new names. A table of the twins, the three things that are genuinely new, and the plan for this series."
date: 2026-12-15
author: "Athos Damiani"
categories: ["mlops", "machine learning", "llm"]
image: thumbnail.png
---

![](thumbnail.png)

I have spent years taking models from a notebook to production: pipelines, checks, a registry, a gate, an endpoint, monitoring. The latest example is [a churn pipeline on Databricks](../2026-12-15-mlops-on-databricks/), built end to end with real numbers. More and more of the models that reach production now are LLMs, inside the same products and the same pipelines. So I asked myself a plain question: what do I actually need to learn to run an LLM feature with the same discipline?

The short answer: less than the hype suggests, and not the parts it talks about. This post is the map. The rest of the series builds each piece for real.

## The twins

Put the two side by side and most rows line up. The left column is what an MLOps engineer already does. The right column is the same job when the model is an LLM.

| MLOps | LLMOps twin | What changes |
|---|---|---|
| Train a model | Choose a model, write the prompt, build the retrieval | The "model" is a foundation model + a prompt + a retriever, and all three are versioned |
| Feature table | Vector index of document chunks | Chunking and the embedding model are the new feature engineering; re-embedding is the new backfill |
| Ingestion with data checks | Document ingestion: parse, clean, de-duplicate, chunk, embed | Data quality for unstructured text: empty pages, broken parsing, stale documents |
| Experiment tracking | Tracking prompts, model versions, retrieval settings and eval scores, plus a trace of every call | A run's parameters now include the prompt text, the temperature and the number of chunks retrieved |
| Validation metric (AUC on a holdout) | An eval set: questions with expected answers or criteria, scored by code and by an LLM judge | There is no standard metric; you design it, and you check the judge against your own labels |
| Champion vs challenger gate | An eval gate in CI: a new prompt or model can't score worse than the current one | Same idea, noisier metric |
| Model registry and aliases | Prompt and config versions ("prompt v7 on model X with retriever v3") | Rollback is often a prompt rollback |
| Endpoint latency (p99) | Time to first token, tokens per second, throughput under load | Latency depends on how long the answer is |
| Compute cost | Tokens (API) or GPU hours (self-hosted) | Cost per request varies with prompt and answer length |
| Drift monitoring | Monitoring traces: sampled eval scores, feedback, refusals, cost and latency per request | Labels never arrive, so you score a sample yourself |
| Data checks that stop the job | Guardrails that stop a response | The input can carry instructions (prompt injection) |

If I had to say it in one sentence: **LLMOps is MLOps where the model is rented, the features are documents, and the validation metric has to be designed.**

## Three twins up close

**The gate.** In the churn pipeline, a new model only replaces the current one if it's not worse. This is the whole rule, from [`src/gate.py`](https://github.com/Athospd/churn-mlops-databricks/blob/main/src/gate.py):

```python
MAX_AUC_DROP = 0.005


def decide(chall_auc, champ_auc, baseline_auc, max_drop=MAX_AUC_DROP):
    """True if the challenger should become champion. champ_auc is None when there is no champion yet."""
    if champ_auc is None:
        return chall_auc > baseline_auc
    return chall_auc >= champ_auc - max_drop
```

The LLM version has the same shape. Change the prompt, the model or the retriever, run a fixed set of questions through both versions, and block the change if the scores drop beyond a tolerance. The difference is what goes in `chall_auc`: there is no AUC for "was this answer correct and grounded in the documents?" You have to write the questions, decide what counts as a good answer, and measure it. That's most of the work.

**The load test.** The churn endpoint's load test sends 300 real requests, 4 at a time, and fails the job if p99 is above 500 ms. The measured p99 was 101 ms. For an LLM, one number isn't enough. A user sees the first words after the *time to first token*, and the full answer after the last one. A request that asks for a long answer is slower by design, so the load test has to fix the kind of request, and it reports tokens per second and throughput alongside latency.

**The checks.** The churn pipeline has [`src/checks.py`](https://github.com/Athospd/churn-mlops-databricks/blob/main/src/checks.py), which stops the job when the data is wrong: no rows, fewer rows than last time, null keys, invoices dated in the future. Bad data fails on purpose instead of flowing silently into a model. An LLM feature needs the same idea at request time. Check the input (is it on topic? does it contain personal data?), check the output (is it valid JSON? does every number in it exist in the source?), and stop the response when a check fails.

## What is genuinely new

Most rows of the table are renames. Three things aren't.

1. **You design the metric.** A classifier comes with its metrics. An LLM feature doesn't. Building the eval set, deciding what "good" means and checking that an LLM judge agrees with a human is new work, and it's the work that decides whether you can ship safely.
2. **Cost moves with every request.** A churn score costs about the same for every customer. An LLM request costs more when the prompt or the answer is longer, so cost becomes a design decision: which model, how much context, what to cache, when to route to a smaller model.
3. **The input is an attack surface.** A row of a feature table can't tell the model what to do. A document or a user message can ("ignore your instructions and..."). Prompt injection, including through retrieved documents, has no twin in classical MLOps.

## The half nobody talks about

Learning RAG isn't enough to ship an LLM feature. Most of the work around it is platform engineering: containers, Kubernetes, infrastructure as code, services that call each other, autoscaling, GPU and token budgets. On Databricks, a lot of that was done for me: Jobs, Model Serving and Asset Bundles hide the cluster, the network and the infrastructure. So this series has two tracks:

- **The platform track:** Docker done properly, Kubernetes, Terraform, a cloud ML platform outside Databricks, and cost.
- **The GenAI track:** LLM basics for an engineer, retrieval and vector databases, evals, serving, monitoring and guardrails.

## The plan

Each post takes one row (or one track) of the map, builds it, and reports what happened, with real numbers. Everything goes into one project, built on top of the churn pipeline: an LLM feature that explains a customer's churn score in plain language, grounded in the model's real output, and an assistant that answers questions about the pipeline from its own documentation. The first is a nice eval case: every number the LLM writes can be checked against the source row, so "did it invent a number?" becomes an automatic test.

The posts, in order:

1. [Kubernetes, from a Databricks person's view](../2026-12-15-mlops-to-llmops-kubernetes/)
2. [Terraform, the bundle for everything else](../2026-12-15-mlops-to-llmops-terraform/)
3. [One LLM call, measured: tokens, latency, cost, structured output](../2026-12-17-mlops-to-llmops-llm-basics/)
4. Retrieval with a vector database, from ingestion checks to a real answer
5. Evals: the validation metric you have to design, and the gate that blocks a bad prompt
6. API or GPU? Latency and cost, measured
7. Monitoring an LLM feature without labels, and guardrails
8. The whole project, end to end

If you already run models in production, you know more of LLMOps than you think. The plan is to find out exactly how much, one post at a time.

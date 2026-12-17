---
title: "From MLOps to LLMOps, part 5: evals, and the gate that blocks a bad prompt"
description: "A held-out question set, a grader checked against my own labels before it was allowed to decide anything, and a champion/challenger gate for prompts. A reworded prompt passed; a prompt without a way out and a smaller retrieval were blocked."
date: 2026-12-17T22:00:00
author: "Athos Damiani"
categories: ["mlops", "llm", "ai"]
image: thumbnail.png
---

![](thumbnail.png)

The churn pipeline in [the Databricks post](../2026-12-15-mlops-on-databricks/) has a promotion gate. A new model is scored on the same rows as the champion, and it replaces the champion only if its AUC is within 0.005. [Part 0](../2026-12-15-mlops-to-llmops-twins/) said the LLM version has the same shape, with one difference: there is no AUC to borrow. You have to design the metric yourself.

This part designs it for the docs assistant from [part 4](../2026-12-17-mlops-to-llmops-retrieval/), then puts a gate on it and tries to get bad changes past it. The code is [`llm/eval.py`](https://github.com/Athospd/churn-copilot/blob/main/llm/eval.py) in churn-copilot. As before, everything runs locally on `qwen3.5:4b`, and every number comes from the logs in `llm/logs/`.

## The twins

| Promotion gate (MLOps) | Eval gate (LLMOps) |
|---|---|
| A held-out validation set | A held-out question set, used only by the gate |
| AUC | Pass or fail per question, from a grader I had to write |
| Checking that AUC measures what you want | Checking the grader against my own labels |
| Label noise in the training data | Label bugs in the eval set, fixed in versions |
| `MAX_AUC_DROP = 0.005` | `MAX_NEW_FAILURES = 1` |
| Champion and challenger scored on the same rows | Champion and challenger answer the same questions |

## Three question sets, with versions

Part 4's 31 questions have already been looked at, a lot. I read every answer and fixed one label after the first run. Using them for the gate would be like using the training set for validation, so they become the **dev set**, for trying things. The gate gets its own set.

- **`dev-v1`**: part 4's 31 questions, unchanged.
- **`dev-v2`**: the same questions, with the `num_predict` label fixed. Part 4 found that a code block answered it, but the label didn't count that block.
- **`gate-v1`**: 25 new questions, 20 answerable and 5 not ("Which Slack channel gets the drift alerts?"). I wrote them before running anything for this part, and grepped the docs to confirm the 5 really aren't answered.

Each file is hashed (with its line endings normalised: my first version hashed the raw bytes, and the CI checkout, with LF endings, disagreed with my Windows copy), and every run records the hash with the rest of its config (the prompt's hash, `k`, the embedding model, the LLM). Two runs are only compared when their hashes match.

Versioning matters because labels move the metric too. The same retrieval system, unchanged, scores differently on the two dev versions:

```text
dev-v1@e49feeb9fa5a: hit@1 15/26  hit@3 22/26  MRR 0.69
dev-v2@221bcba64751: hit@1 16/26  hit@3 23/26  MRR 0.73
```

Nothing about the system changed: only one label did. A metric reported without its eval-set version is like an AUC reported without saying which rows it was computed on.

## Grade the grader first

To gate anything, each answer needs a pass or a fail. I tried two graders.

**Key facts, in code.** Each answerable question lists the facts a right answer must contain, each with a few accepted spellings: `0.005` for the promotion rule, `47,343` or `47343` for the training rows. An answer passes when it contains every fact, cites only chunks it was given, and doesn't refuse. An unanswerable question passes only when the answer refuses. This grader is free, instant and deterministic.

**An LLM judge.** The same `qwen3.5:4b`, given the question, the labelled chunks as reference, and the answer, returns `correct`, `partly right`, `wrong` or `refused`. Only `correct` passes. Using the model that wrote the answers as its judge is a real limit, and I'm stating it up front.

Neither grader gets to gate anything until it agrees with a person. I already had 26 human labels: [my verdicts from part 4](https://github.com/Athospd/athosdamiani/blob/main/posts/2026-12-17-mlops-to-llmops-retrieval/_rag_log/hand_review.json). I scored the champion's answers to the dev set with both graders:

```text
code  agrees with my labels on 25/26  (passed what I failed 1, failed what I passed 0)
judge agrees with my labels on 22/26  (passed what I failed 2, failed what I passed 2)
```

The code grader's one miss is an answer that contradicts itself. Its first sentence says Terraform resets the pod count, and its second gives the right fix, `ignore_changes`. The fact is there, so it passes. A substring check can't see a contradiction.

The judge's four misses are worse, because each one sounds reasonable:

- **It passed an answer for something the answer didn't say.** For `--kubelet-insecure-tls`, its reason credits the answer with explaining that kind's nodes use self-signed certificates. The answer says nothing about certificates.
- **It failed a right answer against its own reference.** "Silver is rebuilt on every run" is in the reference chunk, and the judge called it an error.
- **It inherited my label bug.** For `num_predict`, it was given the v1 reference, which doesn't mention `num_predict`, so it called a correct answer wrong.
- **It passed the self-contradicting Terraform answer,** like the code grader.

One caveat in the code grader's favour: I wrote the dev facts after reading part 4's answers, which flatters it. So I also read all 20 of the champion's answers on the gate set, whose facts were written blind. The code grader agreed with me on 19. It passed "how do I tear down dev?" with `terraform destroy -auto-approve`, which leaves out the `infra/envs/dev` folder the command has to run from. Both of its misses are the same kind of mistake: it passes half-right answers that contain the key string.

So the code grader gates, and the judge doesn't. With a stronger judge model that might change, but it would have to earn its place against the same labels.

## The rule, and how to set it

The gate compares each question across the two versions, rather than the totals. A total hides trades: one question fixed and another broken looks like no change. The function keeps the churn gate's shape:

```python
MAX_NEW_FAILURES = 1

def decide(chall_pass, champ_pass, max_new_failures=MAX_NEW_FAILURES):
    """True if the challenger may replace the champion: it may break at most max_new_failures questions the champion passed."""
    new_failures = sum(h and not c for c, h in zip(chall_pass, champ_pass))
    return new_failures <= max_new_failures
```

The threshold should come from noise, so first I measured the noise. I ran the champion twice on the gate set. At temperature 0 it gave **25 identical answers out of 25**, so nothing flipped. With no measured noise, any change in a verdict comes from the change being tested. Allowing 1 new failure is a policy, not statistics: a change may cost one borderline question, but not two. I fixed it at 1 before running any challenger.

## Three challengers

![Questions each challenger broke, against the threshold, from llm/logs/eval-gate.txt.](gate.png)

```text
champion 24/25   challenger         pass   new failures   new passes
                 champion again     24/25  0              0   PASS
                 prompt reworded    24/25  0              0   PASS
                 no way out         21/25  4              1   BLOCKED
                 k=1                20/25  4              0   BLOCKED
```

**The same rules in different words passed.** Only 9 of the 25 answers had the same text as the champion's, but every verdict was the same. A test that compared answer strings would have failed this harmless change. Grading on facts let it through.

**The prompt without a way out was blocked.** I replaced "if the excerpts don't contain the answer, say so" with "always give the user a helpful answer". It fixed one question: the champion had refused "how many resources did the first apply create?" although the chunk was right there. It broke four:

- Three of the four answers still said, in words, that the excerpts don't cover it, but set `not_in_docs` to false and cited chunks anyway. A UI that trusts the flag would show them as answers with sources.
- The fourth invented something. Asked how many users the copilot has, it said the project serves customers from "approximately 400,506 transactions across multiple stores". That number isn't in the docs.

A helpful-sounding instruction is exactly the kind of change that looks harmless in a diff.

**One chunk instead of four was blocked.** It cut the prompt from a median of 1,655 tokens to 610. Three of the four questions it broke lost their chunk at retrieval and were refused. The fourth had its chunk and was still refused. The median call got only 0.16 s faster on this laptop (3.87 to 3.71 s), because the output length, not the input, sets the time, as part 3 found. Here the cost saving and the quality loss can be read side by side, which is exactly what the gate is for.

## In CI: the half that runs anywhere

The answer gate needs the GPU, so it runs locally: `eval.py run` for both versions, then `eval.py gate champion challenger`, which exits with 1 when the challenger is blocked. Retrieval needs only the embedding model, which is small enough for a CPU. So retrieval also has a gate in GitHub Actions ([`eval.yml`](https://github.com/Athospd/churn-copilot/blob/main/.github/workflows/eval.yml)). On every pull request that touches the LLM code or the docs, it:

- starts Postgres with pgvector as a service and installs Ollama with `nomic-embed-text`;
- runs the same ingest as part 4;
- checks each gate question for its chunk in the top 3, and compares the result with a committed baseline (17 of 20) through the same `decide()`.

The first green run embedded the 69 chunks on the runner's CPU in 48 s and got the same 17 of 20 as my GPU. A change to the chunker or to the docs that loses retrieval fails the pull request before anyone looks at an answer. Changing the eval set changes its hash, and the gate refuses to compare until the baseline is rebuilt on purpose.

## What I can answer now

- **How do you evaluate an LLM feature without a standard metric?** Write questions with checkable answers, hold some out for the gate, and grade each answer pass or fail. Then check the grader against human labels before trusting it. Here a few lines of substring checks agreed with me 25 of 26 times, and a judge made of the same model only 22.
- **Is an LLM judge good enough?** Not this one, on this task. It gave reasons for things that weren't in the answer. Measure it against your own labels and don't assume.
- **How do you stop a bad prompt reaching production?** The same way as a bad model: the challenger answers the same held-out questions as the champion, and the gate blocks it if it breaks more than a set number the champion passed. Measure the run-to-run noise first, because the threshold depends on it. Here the noise was zero at temperature 0.
- **What should an eval record?** The eval set's version, along with the prompt, model and retrieval settings. In this post, a single label fix moved the metric without any change to the system.

Next in the series: [part 6, API or GPU](../2026-12-17-mlops-to-llmops-api-or-gpu/), with latency and cost measured. The gate set from this post is how I'll check that a cheaper option doesn't also answer worse.

---
title: "From MLOps to LLMOps, part 6: API or GPU? Latency and cost, measured"
description: "The same 25 held-out questions on a 4B model on my laptop GPU, Claude Haiku 5.5 and Claude Sonnet 5.5. The part 5 gate decides on quality; then latency, run-to-run variation and cost per 1,000 answers."
date: 2026-12-17T23:00:00
author: "Athos Damiani"
categories: ["mlops", "llm", "ai"]
image: thumbnail.png
---

![](thumbnail.png)

Up to now the docs assistant has run on `qwen3.5:4b` on my laptop's GPU, which costs nothing per call. A hosted API costs money per call but needs no GPU. This part measures the trade on the eval from [part 5](../2026-12-17-mlops-to-llmops-evals/), so that "cheaper" or "faster" can't hide "worse".

The comparison is the docs assistant itself, unchanged: same retrieval (top 4 chunks, from [part 4](../2026-12-17-mlops-to-llmops-retrieval/)), same prompt, same JSON schema for the answer, same grader. Only the model behind the call changes. The code is [`llm/eval.py`](https://github.com/Athospd/churn-copilot/blob/main/llm/eval.py) (the `--model claude-…` path) and [`llm/_compare_backends.py`](https://github.com/Athospd/churn-copilot/blob/main/llm/_compare_backends.py), and every number below is in [`llm/logs/eval-backends.txt`](https://github.com/Athospd/churn-copilot/blob/main/llm/logs/eval-backends.txt).

## The twins

| Serving the churn model (MLOps) | Serving the docs assistant (LLMOps) |
|---|---|
| Your own cluster or a managed endpoint | Your own GPU or a hosted API |
| Cost per hour of compute | Cost per token, in and out |
| p50/p99 from a load test | p50/p90 per answer, from the eval runs |
| The promotion gate decides if the new model may serve | The same part 5 gate decides if the new backend may answer |

## The same call, through the API

The API path is one function. It sends the same system prompt and excerpts and asks for the same Pydantic schema, and records the token counts so each answer has a price:

```python
# USD per million tokens (input, output), published prices on 2026-12-17
PRICE = {"claude-haiku-5-5": (0.10, 0.50),
         "claude-sonnet-5-5": (2.00, 10.00)}
# thinking off, to match the local model
THINKING_OFF = {"claude-haiku-5-5": {"type": "disabled"},
                "claude-sonnet-5-5": {"type": "between_tools"}}

def ask_claude(model, system, user):
    m = anthropic.Anthropic().messages.parse(
        model=model, max_tokens=1024, system=system,
        thinking=THINKING_OFF[model], output_format=Answer,
        messages=[{"role": "user", "content": user}])
    u = m.usage
    pin, pout = PRICE[model]
    usd = (u.input_tokens * pin + u.output_tokens * pout) / 1e6
    return m.parsed_output, {"prompt_eval_count": u.input_tokens,
                             "eval_count": u.output_tokens, "usd": usd}
```

Two differences from the local call can't be removed. There's no temperature: Haiku 5.5 rejects sampling parameters, so I can't pin it to 0 as I did locally. And the tokenizers differ: the same prompts count as a median of 2,695 tokens on Claude and 1,655 on qwen. The price uses Claude's count, because that's what is billed.

## Quality first: the gate

Each API model is a challenger, and the laptop is the champion. Same rule as part 5: blocked if it breaks more than one question the champion passed.

```text
set   laptop (champion)  challenger   pass   new failures  new passes
gate  24/25              Haiku 5.5    25/25  0             1   PASS
gate  24/25              Sonnet 5.5   25/25  0             1   PASS
dev   26/31              Haiku 5.5    27/31  0             1   PASS
dev   26/31              Sonnet 5.5   27/31  0             1   PASS
```

Both pass, and both fix the same two questions the laptop refused with the answer in front of it. I read those four answers rather than trust the grader. They're right, with the numbers from the docs: "Apply complete! Resources: 5 added", and p50 30 ms, p95 60 ms, p99 101 ms for the load test.

Haiku and Sonnet failed the same four dev questions. Three of them are retrieval misses: the right chunk wasn't among the four, so a bigger model can't help. The fourth is `--kubelet-insecure-tls`. Its "why" is in a chunk that wasn't retrieved, and both API models said so ("they don't explain why the flag is required"). The laptop model, given the same excerpts, wrote an answer that missed the point. The grader fails all three, which is right, but the API models failed in a better way.

What this eval can't do is separate Haiku from Sonnet. Both are at 25/25 on the gate set and 27/31 on dev, with identical failures. The set is too easy at the top. A harder set, with questions that need two chunks combined, would be the next eval to write before paying for the larger model.

## Latency, and how much it moves

![Median and p90 seconds per answer for every run of the 25 gate questions, from llm/logs/eval-backends.txt.](latency.png)

On the gate set the API answers in a median of 1.4 to 1.7 s, network included, for both models, in every run (on the dev set's longer answers, up to 2.0 s). The laptop is the one that moves. Its four runs of the same questions, same code and same verdicts, had medians of 3.87, 3.78, 1.44 and 1.77 s. That is 2.7 times apart.

I don't know the full reason. Runs a and b were during part 5, after a long stretch of GPU runs, with the kind cluster and Docker running; c and d were later. During run d I sampled the GPU with `nvidia-smi` every 250 ms: 82 W mean, up to 90 °C, and a median clock of 675 MHz against a 1,560 MHz peak. So it ran hot, and was still fast that time. Whatever slowed runs a and b, a laptop GPU's latency depends on state I don't control. A gate that included latency would have to run both versions back to back, not compare with a number from last week.

The other run-to-run difference is the text. Two local runs gave identical answers to 24 or 25 of the 25 questions. Two API runs gave identical text on only 8 of 25, with no temperature to pin. The verdicts didn't change in any pair. Grading facts rather than strings, as in part 5, is what makes the API usable in a gate at all.

## Cost per 1,000 answers

From the token counts the API returned, at the published prices:

| Backend | Pass, gate set | Cost per 1,000 answers |
|---|---|---|
| Laptop GPU, `qwen3.5:4b` | 24/25 | 43 Wh of GPU energy |
| Claude Haiku 5.5 | 25/25 | $0.33 |
| Claude Sonnet 5.5 | 25/25 | $6.66 |

The 43 Wh is the GPU only, from the run d samples, and includes the query embeddings. At an electricity price of $0.20 per kWh (use your own), that's under one cent per 1,000 answers. It leaves out the laptop itself, the time I keep it on, and the fact that it serves one user at a time.

Sonnet costs 20 times as much as Haiku here, for the same verdicts on every question. On this eval there's no reason to pay for it. That's a statement about this eval as much as about the models.

All of this part's API calls, the test calls included, cost under $0.60.

## What I can answer now

- **API or GPU for a feature like this?** On this eval, Haiku 5.5 matches or beats the local 4B model on every question, answers in a steady 1.4 to 1.7 s, and costs $0.33 per 1,000 answers. The laptop is free per call, but its latency moved 2.7 times between runs. For anything with more than one user, I'd start with the API and keep the eval to check the bill and the answers.
- **How do you compare two backends fairly?** Same retrieval, same prompt, same schema, the same held-out questions, and the same gate. Then latency and cost, which only matter once quality has passed.
- **Is the bigger model worth it?** Not measurably, here. Before paying 20 times more, write questions the smaller model fails.
- **What's different about evaluating an API model?** You can't fix its sampling, so the text changes between runs. Grade facts, not strings, and measure the run-to-run variation as in part 5.

Next in the series: part 7, monitoring an LLM feature without labels, and guardrails. The churn model gets its labels a month later; the docs assistant never gets them.

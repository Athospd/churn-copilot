---
title: "From MLOps to LLMOps, part 3: one LLM call, measured"
description: "An LLM explains each churn score as JSON. I ran it 330 times on a 4B open model on my laptop GPU and measured tokens, latency, energy and how often the valid JSON was wrong. Then I looked at what temperature, thinking and caching change."
date: 2026-12-17
author: "Athos Damiani"
categories: ["mlops", "llm", "ai"]
image: thumbnail.png
---

![](thumbnail.png)

[Part 0](../2026-12-15-mlops-to-llmops-twins/) of this series said that most MLOps ideas have an LLMOps twin. Parts [1](../2026-12-15-mlops-to-llmops-kubernetes/) and [2](../2026-12-15-mlops-to-llmops-terraform/) covered the platform side. This part covers the model itself, from an engineer's point of view: what one call costs, how long it takes, why the time varies, and how to get JSON out of it that a program can trust.

The feature is the first one in the capstone: a customer-success manager sees a churn score and wants to know why. The churn model from part 1 already produces the score and each feature's push on it. An LLM turns that into two or three sentences and one suggested action. The code is [`llm/explain.py`](https://github.com/Athospd/churn-copilot/blob/main/llm/explain.py) in churn-copilot.

I ran it on a small open model on my own laptop: `qwen3.5:4b` (4.2 billion parameters, 4-bit) through [Ollama](https://ollama.com), on an RTX 3070 Laptop GPU with 8 GB. Every number below comes from those runs. The raw logs are in the repo, in `llm/logs/` and `llm/runs/`. A hosted API comes in part 6, which compares the two.

## The twin: `model.predict()` becomes a prompt

| Churn model (MLOps) | The explanation (LLMOps) |
|---|---|
| A feature row | A JSON payload: the score, each feature's value, the median over all customers, and its contribution to the score |
| `model.predict(row)` | One chat call with a fixed system prompt |
| The output is a number | The output is text, constrained to a JSON schema |
| The cost per score is about the same for everyone | The cost grows with the tokens in and the tokens out |
| AUC on a validation set | Nothing yet. Part 5 builds the eval. This part only counts what code can check |

The payload for one customer looks like this. Features are sorted by how hard they push, and the contributions are LightGBM's own (`pred_contrib=True`), in log-odds:

```json
{"customer_id": 12753, "p_churn": 0.476, "average_p_churn_all_customers": 0.6,
 "features": {
   "orders_365d":     {"value": 5.0,  "median": 2.0,   "contribution": -0.653},
   "avg_basket_365d": {"value": 3324.182,
                       "median": 288.705, "contribution": 0.608},
   "recency_days":    {"value": 36.0, "median": 112.0, "contribution": -0.401},
   ...}}
```

The call sends that payload, a 1,300-character system prompt, and a JSON schema built from a Pydantic model:

```python
class Reason(BaseModel):
    feature: Literal["recency_days", "tenure_days", "orders_90d", "orders_365d",
                     "spend_365d", "avg_basket_365d", "return_line_share_365d"]
    direction: Literal["towards churn", "away from churn"]
    evidence: str

class Explanation(BaseModel):
    headline: str
    reasons: list[Reason]
    suggested_action: str

body = {"model": "qwen3.5:4b", "stream": True, "think": False,
        "options": {"temperature": 0, "num_predict": 4096},
        "format": Explanation.model_json_schema(),
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": json.dumps(payload)}]}
```

## Tokens: what goes in and what comes out

Over 100 customers, the median call read **671 tokens** and wrote **236**. The input barely moves, from 664 to 675, because it is the same prompt with different numbers. The output varies much more, from 150 to 531 tokens, because the model decides how long to talk.

That difference matters for both cost and latency. Reading the prompt happens in parallel. In this run it took a median 0.95 s for all 671 tokens. Writing happens one token at a time, and each token is a full pass through the model's 4.2 billion weights. The same calls spent a median 14.5 s writing. Across the 100 calls, total time and output tokens had a correlation of **0.996**. **For this feature, latency is the length of the answer.**

## Why the same request is sometimes much slower

![Where one call's time goes, from the logged runs.](latency.png)

I found four causes, all in the logs.

1. **The model isn't loaded yet.** The first call after Ollama unloads the model spends 6.1 s loading 5 GB into the GPU before it reads a single token. Ollama keeps a model loaded for a while after each call (5 minutes by default; the script asks for 10), so this happens after an idle period and after every restart. That is the twin of a serving endpoint scaled to zero.
2. **A longer answer.** The median answer took 15.6 s and the longest (531 tokens) took 34.1 s, at the same writing speed.
3. **Heat.** This one I didn't expect. Over the first five calls, the GPU clock fell from 1,414 to 489 MHz, and writing speed fell from 83 to 40 tokens/s. By the 100-customer run the GPU sat at 90 °C and about 220 MHz, writing 16 tokens/s. A laptop's cooling can't sustain this load. A server GPU with proper cooling wouldn't throttle like this, which is one of the reasons part 6 compares against rented hardware.
4. **The client, not the model.** My first version took 2.3 s to show the first word, while Ollama reported 0.4 s for the whole call. The URL was `localhost`. On Windows that tries IPv6 first and falls back after about 2 seconds. Changing it to `127.0.0.1` brought the first word to 0.2 s. Ollama's own timings (`load_duration`, `prompt_eval_duration`, `eval_duration`) are what showed the gap. The lesson is to measure the server's time and the client's time separately.

Time to the first word stayed between 0.2 and 1.3 s once the model was loaded, even on the hot GPU. With streaming, that is the wait a user actually feels.

## Getting JSON out: valid is not the same as right

I ran the same 100 customers twice: once with the schema passed as `format`, and once with the JSON shape only described in the prompt.

- **With the schema:** 100 out of 100 answers parsed and validated.
- **Without it:** also 100 out of 100. At temperature 0 the two runs gave identical explanations for 84 of the 100 customers.

So in this sample the schema didn't make the output better. It made it guaranteed. Ollama constrains generation to the schema, so a token that would break it can't be chosen. On a different model, a longer answer or a higher temperature, the prompt-only version would eventually break, and the schema version wouldn't. It is the cheap part, and it belongs in every call.

What the schema can't check is whether the content is right. Because each reason carries a `direction` field, a few lines of code can compare it with the sign of the contribution the model was given:

```python
sign = "towards churn" if feats[r.feature]["contribution"] > 0 else "away from churn"
if r.direction != sign:
    errs.append(f"{r.feature}: said {r.direction}")
```

In the schema run:

- **20 of the 100 answers** had at least one reason pointing the wrong way. That is 24 of 291 reasons, and only 2 of those 24 were on features with a contribution smaller than 0.05, where the sign hardly matters.
- **28 answers** put a feature outside the top three among their first three reasons. The prompt says to pick the largest contributions.
- **17 answers** gave four or more reasons, against "two or three". The schema has no length limit, so nothing stopped them.

Customer 12753 above is a typical case. The model was given `orders_365d` with a value of 5, a median of 2 and a contribution of −0.653. It answered:

> "They have placed far fewer orders in the last year (5) compared to the typical customer (2), indicating a drop in purchase frequency." (direction: `towards churn`)

The answer is valid JSON, the field name is from the list, and the numbers are right, but the reasoning is backwards. A customer-success manager would act on it. Without the `direction` field, this error would be prose, and only a person or another model could catch it. With the field, an assert catches it.

The number check was less useful. It flags any number in the text that isn't in the input, after allowing for rounding and percentages. It flagged 23 answers, and I read all 23:

- 15 were correct roundings or conversions the checker doesn't understand: "over £3,000" for 3,185.98, or "nearly 10 months" for 297 days. One of them also quoted a raw contribution as "0.23 points", which is the jargon the prompt bans.
- 7 were deadlines in the suggested action ("within the next 30 days"). They aren't facts about the customer, but nothing in the input supports them either.
- 1 was a real error: "Spending £1,563 in the last year is lower than the median of £642". Both numbers are right, and the comparison is wrong.

So among the numbers, there were no invented facts, a lot of noise, and one real error the check found by accident. Checks like these are the start of part 5. They are fast, free and run in CI, but they only cover what is structured. The rest needs a graded eval.

## Temperature

Temperature controls how much randomness goes into choosing each token. I explained customer 17463 ten times at temperature 0 and ten times at temperature 1.

- **Temperature 0:** ten identical answers, with the same wrong direction in all ten.
- **Temperature 1:** ten different answers, and 8 of the 10 had a wrong direction.

Randomness didn't fix the error. It made it unpredictable. For a feature like this I'd keep temperature at 0: a bad answer can be reproduced, and a test can pin it. (Anthropic's newest models no longer accept a temperature at all, which is one more reason not to depend on it.)

## Thinking: what it costs on a small model

`qwen3.5:4b` can think before it answers: it writes reasoning tokens that aren't part of the answer, and those cost time like any other token. With thinking on, I capped the output at 4,096 tokens. My first try had no cap, and one call was still going after five minutes.

All 5 calls used the whole budget on thinking, about 14,600 characters each, and **none produced an answer**. Each took about 255 s and used 3.7 Wh on the GPU, 17 times as much as a normal call. Thinking is a real cost lever. Hosted models expose it as an effort setting. Whether it helps has to be measured per task, and on this task, with this model, it didn't.

## Prompt caching

Ollama keeps the work it did on a prompt's beginning (the KV cache) and reuses it when the next prompt starts the same way. The logs show it:

- **Ten repeats of the same customer:** 667 of 671 tokens came from the cache, and reading the prompt took 0.13 s instead of 0.95 s.
- **Different customers:** only 163 tokens were reused, even though the 1,300-character system prompt is identical. I haven't looked into why it stops there.

Hosted APIs do the same thing and price it: Anthropic, for example, charges cache reads at a tenth of the input price or less. The design rule is the same in both places. Put what never changes first (instructions, schema, examples) and what changes last (this customer's numbers), and don't put a timestamp at the top of the prompt.

## Cost

Self-hosted, the cost is GPU time and energy, not tokens. On this laptop, at the throttled speed, the median explanation took **15.6 s of GPU time** and **0.22 Wh** measured by `nvidia-smi`. About half of that is what the laptop GPU draws when idle, which in a laptop also isn't free.

Explaining every one of the 4,335 customers once would take about 18.8 hours and about 1 kWh on this machine. That is fine for a nightly batch and unusable for someone waiting at a screen.

For a hosted API, the monthly cost is arithmetic on the token counts above: calls × (input tokens × input price + output tokens × output price), with cached input at the cache price. Two cautions. Token counts depend on the tokenizer, so qwen's 671 and 236 don't transfer exactly to another model. And output tokens usually cost several times as much as input tokens, so the cheapest lever is the one the latency section already found: shorter answers. Part 6 puts real API numbers next to these.

## What I can answer now

- **Why is the same request sometimes 3× slower?** A cold model, a longer answer, a throttled GPU, or the client itself. Here each one was logged, with Ollama's own timings next to the client's.
- **How do you get reliable JSON out of an LLM?** Constrain decoding to a schema (`format` in Ollama, structured outputs in hosted APIs), validate it with the same Pydantic model, and design the fields so a program can check them. Validity is guaranteed. Correctness has to be checked, and here 20 of 100 valid answers were wrong in a checkable way.
- **How do you estimate the monthly cost of a feature?** Measure tokens in and out per call on real inputs, multiply by calls per month and the price, and remember that latency and cost both follow the output length.

Next in the series: retrieval. The explanation above only knows the numbers it is given. Part 4 adds documents through a vector database, with checks on what gets ingested and what gets retrieved.

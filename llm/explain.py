"""Feature 1, simplest form: one LLM call explains one churn score, as JSON, from the numbers we give it.

The model runs locally with Ollama (qwen3.5:4b on an 8 GB laptop GPU):

    ollama pull qwen3.5:4b
    uv run --group llm python llm/explain.py --n 100                 # JSON schema enforced, thinking off
    uv run --group llm python llm/explain.py --n 100 --no-format     # same prompt, JSON asked for in words only
    uv run --group llm python llm/explain.py --n 20 --think          # thinking on
    uv run --group llm python llm/explain.py --customer 16903 --repeat 10 --temperature 1

For each call it records time to first token, total latency, Ollama's own timings (model load,
prompt processing, generation), token counts, GPU energy from nvidia-smi, whether the JSON validated,
and whether every number the model wrote appears in the input (a crude grounding check).
Rows go to llm/runs/<tag>.jsonl and a summary is printed.
"""
import argparse
import json
import pathlib
import re
import statistics
import subprocess
import threading
import time
import urllib.request
from typing import Literal

import lightgbm as lgb
import pandas as pd
from pydantic import BaseModel, Field

ROOT = pathlib.Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
OLLAMA = "http://127.0.0.1:11434/api/chat"  # not "localhost": on Windows it tries IPv6 first and adds ~2 s per call

Feature = Literal["recency_days", "tenure_days", "orders_90d", "orders_365d",
                  "spend_365d", "avg_basket_365d", "return_line_share_365d"]


class Reason(BaseModel):
    feature: Feature
    direction: Literal["towards churn", "away from churn"]
    evidence: str = Field(description="One sentence that quotes this customer's value and the typical value")


class Explanation(BaseModel):
    headline: str = Field(description="One sentence a customer-success manager can read in five seconds")
    reasons: list[Reason] = Field(description="The two or three features that push the score most, strongest first")
    suggested_action: str


SYSTEM = """You explain churn scores to customer-success managers at an online gift retailer.
A customer has churned if they place no order in the 90 days after the snapshot date.

You get one customer as JSON: the model's churn probability, its average over all customers,
each feature with this customer's value and the median over all customers, and each feature's
contribution to the score in log-odds (positive pushes towards churn).

Features:
- recency_days: days since the last order
- tenure_days: days since the first order
- orders_90d, orders_365d: orders in the last 90 and 365 days
- spend_365d: spend in the last 365 days, in pounds
- avg_basket_365d: spend per order in the last 365 days, in pounds
- return_line_share_365d: share of order lines that were returns

Rules:
- Use only the numbers in the input. Never invent a number, a date, a product or an event.
- Pick the reasons from the largest contributions in absolute value, and say which way each one pushes.
- Plain English, no jargon such as "log-odds" or "SHAP".
- The suggested action is one concrete step, and it must follow from the reasons.

Answer with JSON only, in this shape:
{"headline": "...", "reasons": [{"feature": "<feature name>", "direction": "towards churn" or "away from churn", "evidence": "..."}], "suggested_action": "..."}"""


def customer_payload(fid, feats, model, med, avg_p):
    row = feats.loc[[fid], model.feature_name()]
    p = float(model.predict(row)[0])
    contrib = model.predict(row, pred_contrib=True)[0][:-1]  # last column is the bias
    return {
        "customer_id": int(fid),
        "p_churn": round(p, 3),
        "average_p_churn_all_customers": round(avg_p, 3),
        "features": {f: {"value": round(float(row[f].iloc[0]), 3), "median": round(float(med[f]), 3),
                         "contribution": round(float(c), 3)}
                     for f, c in sorted(zip(model.feature_name(), contrib), key=lambda t: -abs(t[1]))},
    }


NUM = re.compile(r"\d[\d,]*\.?\d*")


def ungrounded_numbers(expl: Explanation, payload) -> list[str]:
    """Numbers in the text that are not in the input (allowing rounding and percentages)."""
    known = {float(payload["customer_id"]), payload["p_churn"], payload["average_p_churn_all_customers"]}
    for v in payload["features"].values():
        known |= {v["value"], v["median"]}
    known |= {k * 100 for k in list(known)}  # 0.42 may be written as 42%
    text = " ".join([expl.headline, expl.suggested_action] + [r.evidence for r in expl.reasons])
    bad = []
    for tok in NUM.findall(text):
        x = float(tok.replace(",", "").rstrip("."))
        if x in (1, 2, 3, 90, 365):  # counts and window lengths that the prompt itself defines
            continue
        if not any(abs(x - k) <= (0.51 if abs(k) >= 10 else max(0.0051, 0.01 * abs(k))) for k in known):  # rounding only
            bad.append(tok)
    return bad


def reason_errors(expl: Explanation, payload) -> list[str]:
    """Checks the fields a program can check: each reason's direction, and that it is a top-3 feature."""
    feats = payload["features"]
    top3 = list(feats)[:3]  # the payload is sorted by |contribution|
    errs = []
    for r in expl.reasons:
        sign = "towards churn" if feats[r.feature]["contribution"] > 0 else "away from churn"
        if r.direction != sign:
            errs.append(f"{r.feature}: said {r.direction}")
        if r.feature not in top3:
            errs.append(f"{r.feature}: not in top 3")
    return errs


class GpuPower:
    """Samples the GPU's power draw, temperature and clock every 100 ms with nvidia-smi."""

    def __init__(self):
        self.samples = []  # (perf_counter, watts, celsius, sm_mhz)
        self.proc = subprocess.Popen(["nvidia-smi", "--query-gpu=power.draw,temperature.gpu,clocks.sm",
                                      "--format=csv,noheader,nounits",
                                      "-lms", "100"], stdout=subprocess.PIPE, text=True)
        threading.Thread(target=self._read, daemon=True).start()
        time.sleep(3)  # idle baseline: a laptop GPU draws power even when nothing runs
        self.idle_w = statistics.mean(s[1] for s in self.samples)

    def _read(self):
        for line in self.proc.stdout:
            try:
                self.samples.append((time.perf_counter(), *map(float, line.split(","))))
            except ValueError:
                pass

    def window(self, t0, t1):
        """Energy in joules, mean temperature and mean SM clock between t0 and t1."""
        s = [x for x in self.samples if t0 <= x[0] <= t1]
        if not s:
            return None, None, None
        return (statistics.mean(x[1] for x in s) * (t1 - t0), round(statistics.mean(x[2] for x in s)),
                round(statistics.mean(x[3] for x in s)))


def explain_one(payload, a, gpu):
    options = {"temperature": a.temperature, "num_predict": a.max_tokens}  # without a cap, thinking can run on for minutes
    if a.seed_llm is not None:
        options["seed"] = a.seed_llm
    body = {"model": a.model, "stream": True, "think": a.think, "keep_alive": "10m", "options": options,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": json.dumps(payload)}]}
    if not a.no_format:
        body["format"] = Explanation.model_json_schema()
    req = urllib.request.Request(OLLAMA, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_think = t_answer = None
    text, thinking, final = [], [], {}
    with urllib.request.urlopen(req, timeout=600) as resp:
        for line in resp:
            chunk = json.loads(line)
            msg = chunk.get("message", {})
            if t_think is None and msg.get("thinking"):
                t_think = time.perf_counter() - t0
            if t_answer is None and msg.get("content"):
                t_answer = time.perf_counter() - t0  # what the reader waits for
            text.append(msg.get("content", ""))
            thinking.append(msg.get("thinking", ""))
            if chunk.get("done"):
                final = chunk
    t1 = time.perf_counter()
    text = "".join(text)
    try:
        expl, err = Explanation.model_validate_json(text), None
    except ValueError as e:
        expl, err = None, str(e).splitlines()[0][:200]
    ns = 1e9
    j, temp_c, sm_mhz = gpu.window(t0, t1)
    return {"customer_id": payload["customer_id"], "p_churn": payload["p_churn"],
            "ttft_s": round(t_answer, 3) if t_answer else None,
            "ttft_thinking_s": round(t_think, 3) if t_think else None, "thinking_chars": len("".join(thinking)),
            "total_s": round(t1 - t0, 3), "done_reason": final.get("done_reason"),
            "load_s": round(final.get("load_duration", 0) / ns, 3),
            "prompt_tokens": final.get("prompt_eval_count"), "cached_tokens": final.get("prompt_eval_cached_count"), "prompt_s": round(final.get("prompt_eval_duration", 0) / ns, 3),
            "output_tokens": final.get("eval_count"), "gen_s": round(final.get("eval_duration", 0) / ns, 3),
            "gpu_wh": round(j / 3600, 5) if j else None,
            "gpu_wh_above_idle": round((j - gpu.idle_w * (t1 - t0)) / 3600, 5) if j else None,
            "gpu_temp_c": temp_c, "sm_mhz": sm_mhz,
            "valid_json": expl is not None, "error": err,
            "ungrounded": ungrounded_numbers(expl, payload) if expl else None,
            "reason_errors": reason_errors(expl, payload) if expl else None,
            "explanation": expl.model_dump() if expl else text}


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.5:4b")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7, help="which customers")
    ap.add_argument("--customer", type=int, help="explain this customer only, --repeat times")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--no-format", action="store_true", help="ask for JSON in the prompt only, no schema")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed-llm", type=int, help="sampling seed")
    ap.add_argument("--tag", help="name of the output file")
    ap.add_argument("--max-tokens", type=int, default=4096, help="cap on generated tokens, thinking included")
    a = ap.parse_args()

    model = lgb.Booster(model_file=str(ART / "model.txt"))
    feats = pd.read_parquet(ART / "features.parquet").set_index("customer_id")
    med = feats.median()
    avg_p = float(model.predict(feats[model.feature_name()]).mean())
    ids = [a.customer] * a.repeat if a.customer else list(feats.sample(a.n, random_state=a.seed).index)

    tag = a.tag or "-".join([a.model.replace(":", "_"), "think" if a.think else "nothink",
                             "noformat" if a.no_format else "schema", f"t{a.temperature:g}"]
                             + ([f"repeat-{a.customer}"] if a.customer else []))  # a repeat run must not overwrite the 100
    out = ROOT / "llm" / "runs" / f"{tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    gpu = GpuPower()
    rows = []
    with out.open("w", encoding="utf-8") as f:
        for i, fid in enumerate(ids, 1):
            r = explain_one(customer_payload(fid, feats, model, med, avg_p), a, gpu)
            rows.append(r)
            f.write(json.dumps(r) + "\n")
            print(f"{i:3d} {r['customer_id']:>6} p={r['p_churn']:.2f} ttft={r['ttft_s']}s total={r['total_s']}s "
                  f"load={r['load_s']}s in={r['prompt_tokens']} out={r['output_tokens']} {r['gpu_temp_c']}C {r['sm_mhz']}MHz "
                  f"ok={r['valid_json']} ungrounded={r['ungrounded']} reasons={r['reason_errors']}", flush=True)
    gpu.proc.terminate()

    ok = [r for r in rows if r["valid_json"]]
    print(f"\n{tag}: {len(rows)} calls -> {out.relative_to(ROOT).as_posix()}")
    print(f"valid JSON {len(ok)}/{len(rows)}; with a number not in the input {sum(bool(r['ungrounded']) for r in ok)}; "
          f"with a wrong direction {sum(any('said' in e for e in r['reason_errors']) for r in ok)}; "
          f"with a reason outside the top 3 {sum(any('top 3' in e for e in r['reason_errors']) for r in ok)}")
    print(f"GPU idle draw {gpu.idle_w:.1f} W")
    for k in ("ttft_s", "ttft_thinking_s", "thinking_chars", "total_s", "load_s", "prompt_tokens", "cached_tokens",
              "prompt_s", "output_tokens", "gen_s", "gpu_wh", "gpu_wh_above_idle", "gpu_temp_c", "sm_mhz"):
        xs = [r[k] for r in rows if r[k] is not None]
        if xs:
            print(f"{k:14s} p50 {pct(xs, .5)}  p95 {pct(xs, .95)}  max {max(xs)}  sum {round(sum(xs), 4)}")
    gen = [r["output_tokens"] / r["gen_s"] for r in rows if r["gen_s"]]
    pre = [r["prompt_tokens"] / r["prompt_s"] for r in rows if r["prompt_s"]]
    print(f"generation {statistics.median(gen):.0f} tokens/s, prompt processing {statistics.median(pre):.0f} tokens/s (medians)")


if __name__ == "__main__":
    main()

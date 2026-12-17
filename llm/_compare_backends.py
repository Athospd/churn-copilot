"""Part 6: the laptop GPU against the Claude API, from the run files in llm/runs/.

    uv run --group llm python llm/_compare_backends.py > llm/logs/eval-backends.txt

Reads only recorded runs (no calls). GPU energy comes from llm/logs/gpu-power-gate-local-d.csv,
sampled every 250 ms with nvidia-smi during the gate-local-d run.
"""
import csv, json, statistics as st
from pathlib import Path

RUNS = Path(__file__).parent / "runs"
LOGS = Path(__file__).parent / "logs"
GATE = {"laptop qwen3.5:4b": ["gate-champ-a", "gate-champ-b", "gate-local-c", "gate-local-d"],
        "claude-haiku-5-5": ["gate-haiku-a", "gate-haiku-b"],
        "claude-sonnet-5-5": ["gate-sonnet-a", "gate-sonnet-b"]}
DEV = {"laptop qwen3.5:4b": "dev-local-c", "claude-haiku-5-5": "dev-haiku-a", "claude-sonnet-5-5": "dev-sonnet-a"}


def read(tag):
    return [json.loads(l) for l in (RUNS / f"eval-{tag}.jsonl").open(encoding="utf-8")]


def p90(xs):
    xs = sorted(xs)
    return xs[int(0.9 * len(xs)) - 1]


print("gate-v1, 25 questions, prompt v1, k=4; latency is the whole call, seen from the laptop (the API's includes the network)")
for name, tags in GATE.items():
    for t in tags:
        R = read(t)
        assert len(R) == 25
        ts = [x["total_s"] for x in R]
        usd = sum(x.get("usd") or 0 for x in R)
        print(f"  {name:18} {t:14} pass {sum(x['pass'] for x in R)}/25  p50 {st.median(ts):.2f} s  p90 {p90(ts):.2f} s  "
              f"prompt tok p50 {st.median(x['prompt_tokens'] for x in R):.0f}  output tok p50 {st.median(x['output_tokens'] for x in R):.0f}  "
              f"usd {usd:.4f} ({usd / 25 * 1000:.2f} per 1,000 answers)")

print("\nrun to run: identical answers between two runs of the same model")
for a, b in [("gate-champ-a", "gate-champ-b"), ("gate-local-c", "gate-local-d"), ("gate-haiku-a", "gate-haiku-b"), ("gate-sonnet-a", "gate-sonnet-b")]:
    A, B = read(a), read(b)
    print(f"  {a} vs {b}: same text {sum(x['answer'] == y['answer'] for x, y in zip(A, B))}/25, same verdict {sum(x['pass'] == y['pass'] for x, y in zip(A, B))}/25")

print("\ndev-v1, 31 questions")
for name, t in DEV.items():
    R = read(t)
    fails = [x for x in R if not x["pass"]]
    print(f"  {name:18} pass {len(R) - len(fails)}/31  usd {sum(x.get('usd') or 0 for x in R):.4f}")
    for x in fails:
        print(f"    fail: {x['q'][:60]:60}  chunk retrieved {x['retrieved_expected']}  refused {x['answer']['not_in_docs']}")

rows = [r for r in csv.reader((LOGS / "gpu-power-gate-local-d.csv").open()) if len(r) == 4]
w = [float(r[1]) for r in rows]
wh = sum(w) * 0.25 / 3600
print(f"\nlaptop GPU during gate-local-d: {len(w)} samples, mean {st.mean(w):.1f} W, max {max(w):.1f} W, "
      f"max {max(float(r[2]) for r in rows):.0f} C, SM clock median {st.median(float(r[3]) for r in rows):.0f} MHz (max {max(float(r[3]) for r in rows):.0f}); "
      f"{wh:.2f} Wh for 25 answers = {wh / 25 * 1000:.0f} Wh per 1,000 answers (GPU only, includes the query embeddings)")

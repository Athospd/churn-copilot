"""Builds the eval sets in llm/evalsets/ from the corpus. Run after `rag.py ingest`:  python llm/_make_evalsets.py
- dev-v1:  part 4's 31 questions (llm/questions.json), unchanged labels, plus key facts for grading answers.
- dev-v2:  the same, with the num_predict label fixed (part 4 found the answer in a chunk the needle missed).
- gate-v1: 25 new questions, written before any part 5 run, used only by the gate.
A question's expected chunks are every chunk containing one of its needles. A fact is a list of strings, one of
which must appear in the answer (lowercased); an answer passes when every fact matches."""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from rag import CORPUS, chunks_of

HERE = pathlib.Path(__file__).parent
DEV_FACTS = {  # by the start of the question; written from the docs, after part 4's answers had been read
    "How do I go back": [["rollout undo"]],
    "A new pod keeps": [["oomkilled", "memory"]],
    "Why does a pod need": [["traffic"], ["restart"]],
    "How long did the autoscaler": [["five minutes", "5 minutes"]],
    "What stops two people": [["lock"]],
    "Someone changed the cluster": [["-refresh-only"]],
    "Why doesn't Terraform keep": [["ignore_changes"]],
    "Where is the infrastructure state": [["secret"], ["lease"]],
    "When does a new model": [["0.005"]],
    "How does the pipeline avoid": [["point-in-time", "point in time"]],
    "How fast is the serving": [["30 ms", "60 ms", "101 ms"]],
    "What does the pipeline do when": [["checkpoint", "skip"]],
    "Why are the job schedules": [["free edition", "quota"]],
    "Why was the explanation": [["load"], ["heat", "throttl", "clock", "temperature"]],
    "Does raising the randomness": [["unpredictable", "8 of", "8 out of"]],
    "How often were the explanations": [["20"]],
    "What does it cost in energy": [["0.22"]],
    "What does 127.0.0.1": [["ipv6"]],
    "What is MAX_AUC_DROP": [["0.005"]],
    "What does pred_contrib": [["contribution"]],
    "What are maxSurge": [["1"], ["0"]],
    "What does --kubelet-insecure-tls": [["certificate", "cert"]],
    "What does num_predict": [["4,096", "4096"]],
    "What is in .terraform.lock.hcl": [["checksum"]],
    "How many Optuna": [["30"]],
    "What does if: always()": [["even if", "regardless", "fail"]],
}
GATE = [  # (question, kind, needles, facts); kind "none" = the docs don't answer it
    ("What AUC does the churn model reach on validation, and what does recency alone get?", "paraphrase",
     ["| recency alone (days since last order) | 0.744 |"], [["0.803"], ["0.744"]]),
    ("How many rows are used for training and for validation?", "paraphrase", ["47,343 training rows"], [["47,343", "47343"], ["12,996", "12996"]]),
    ("When does the load test fail the deploy?", "paraphrase", ["fails the task if the 99th percentile is above"], [["500"]]),
    ("How long does the first request to the serving endpoint take?", "paraphrase", ["| first request | 169 ms |"], [["169"]]),
    ("At what CPU usage does the autoscaler add pods, and up to how many?", "paraphrase", ["above 60% of the request, between 2 and 6 pods"], [["60"], ["6"]]),
    ("How much CPU and memory does each API pod request?", "exact", ["requests: {cpu: 100m, memory: 256Mi}"], [["100m"], ["256"]]),
    ("How do I reach the API from my laptop once it runs on kind?", "paraphrase", ["kubectl port-forward service/churn-api 8000:80"], [["port-forward"]]),
    ("How many prompt tokens were reused across different customers?", "paraphrase", ["only 163 tokens were reused"], [["163"]]),
    ("How long would it take to explain every customer on the laptop?", "paraphrase", ["about 18.8 hours"], [["18.8"]]),
    ("How much energy did a call with thinking switched on use?", "paraphrase", ["used 3.7 Wh on the GPU"], [["3.7"]]),
    ("When does the weekly training job run?", "paraphrase", ["Sunday 03:00 UTC"], [["sunday"]]),
    ("Where does the data check get the previous row count from?", "paraphrase", ["The previous count comes from `silver.load_counts`"], [["load_counts"]]),
    ("Does the pipeline quarantine rows that break the contract?", "paraphrase", ["Not built: a failed check stops the whole job"], [["stop"]]),
    ("Which workflow file checks the Terraform code on pull requests?", "exact", ["`.github/workflows/terraform.yml`"], [["terraform.yml"]]),
    ("How do I tear down the dev environment?", "paraphrase", ["(cd infra/envs/dev && terraform destroy)"], [["terraform destroy"]]),
    ("How many resources did the first terraform apply create?", "exact", ["Apply complete! Resources: 5 added"], [["5", "five"]]),
    ("Why did the average predicted churn fall every month?", "paraphrase", ["customers order more often before Christmas"], [["christmas"]]),
    ("What does the change data feed do for the online feature store?", "exact", ["The change data feed lets each publish copy only what changed"], [["chang"]]),
    ("How much did each thinking call write before it was cut off?", "paraphrase", ["about 14,600 characters each"], [["14,600", "14600", "4,096", "4096"]]),
    ("What does monitor.py set up?", "exact", ["Data profiling (drift) on the predictions table"], [["profiling"]]),
    ("Which cloud region is prod deployed in?", "none", [], []),
    ("What uptime SLA does the serving endpoint promise?", "none", [], []),
    ("How many users does the churn copilot have?", "none", [], []),
    ("Which Slack channel gets the drift alerts?", "none", [], []),
    ("Who is on call when the daily job fails?", "none", [], []),
]

chunks = [c for p in sorted(CORPUS.glob("*.md")) for c in chunks_of(p)]


def expect(needles):
    return [c["id"] for c in chunks if any(n in c["text"] for n in needles)]


def write(name, qs):
    for q in qs:
        assert q["kind"] == "none" or (q["expect"] and q["facts"]), q["q"]
    (HERE / "evalsets" / f"{name}.json").write_text(json.dumps(qs, indent=1), encoding="utf-8")
    print(name, len(qs), "questions,", sum(not q["expect"] for q in qs), "unanswerable")


dev = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
for q in dev:
    k = [k for k in DEV_FACTS if q["q"].startswith(k)]
    q["facts"] = DEV_FACTS[k[0]] if k else []
write("dev-v1", dev)
for q in dev:
    if q["q"].startswith("What does num_predict"):
        q["needle"] = [q["needle"], '"num_predict": 4096']
        q["expect"] = expect(q["needle"])  # v2: the code block with num_predict also answers it
write("dev-v2", dev)
gate = [{"q": q, "kind": k, "needle": n, "expect": expect(n), "facts": f} for q, k, n, f in GATE]
write("gate-v1", gate)

"""Builds llm/questions.json: each question's expected chunks are every chunk whose text contains its needle.
Run after `rag.py ingest`; review the printed labels before trusting them.  python llm/_make_questions.py"""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from rag import CORPUS, chunks_of

# kind: "paraphrase" = few words shared with the answer; "exact" = names an identifier; "none" = not in the docs
Q = [
 ("How do I go back to the previous version of the API after a bad deploy on Kubernetes?", "paraphrase", "rollout undo deployment/churn-api"),
 ("A new pod keeps getting killed right after it starts. What was the cause?", "paraphrase", "OOMKilled"),
 ("Why does a pod need a readiness check separate from the liveness check?", "paraphrase", ("readiness decides whether the Service sends the pod traffic",
  "Readiness controls traffic")),  # second needle added after the first retrieval run: my label was too narrow
 ("How long did the autoscaler wait before removing pods after load stopped?", "paraphrase", "waited about five minutes"),
 ("What stops two people from changing the infrastructure at the same moment?", "paraphrase", "Error acquiring the state lock"),
 ("Someone changed the cluster by hand. How do I see only what changed outside the code?", "paraphrase", "plan -refresh-only"),
 ("Why doesn't Terraform keep resetting the number of pods the autoscaler chose?", "paraphrase", "ignore_changes = [spec[0].replicas]"),
 ("Where is the infrastructure state stored, and how is it locked?", "paraphrase", "stores each root's state in a Secret"),
 ("When does a new model replace the one in production?", "paraphrase", "return chall_auc >= champ_auc - max_drop"),
 ("How does the pipeline avoid using information from the future when building training data?", "paraphrase", "point-in-time lookup only uses what was known"),
 ("How fast is the serving endpoint under load?", "paraphrase", "p95"),
 ("What does the pipeline do when a partner sends the same file twice?", "paraphrase", "Receiving the same file twice changes nothing"),
 ("Why are the job schedules switched off by default?", "paraphrase", "ship paused, because the Free Edition quota"),
 ("Why was the explanation sometimes several times slower?", "paraphrase", "The model isn't loaded yet"),
 ("Does raising the randomness fix wrong explanations?", "paraphrase", "Randomness didn't fix the error"),
 ("How often were the explanations wrong even though the JSON was valid?", "paraphrase", "20 of the 100 answers"),
 ("What does it cost in energy to explain one customer on the laptop?", "paraphrase", "0.22 Wh"),
 ("What does 127.0.0.1 have to do with latency?", "exact", "Changing it to `127.0.0.1`"),
 ("What is MAX_AUC_DROP?", "exact", "MAX_AUC_DROP = 0.005"),
 ("What does pred_contrib=True give?", "exact", "pred_contrib=True"),
 ("What are maxSurge and maxUnavailable set to?", "exact", "maxSurge: 1, maxUnavailable: 0"),
 ("What does --kubelet-insecure-tls fix on kind?", "exact", "kubelet-insecure-tls"),
 ("What does num_predict do in the explanation call?", "exact", "capped the output at 4,096 tokens"),
 ("What is in .terraform.lock.hcl?", "exact", ".terraform.lock.hcl"),
 ("How many Optuna trials does training run?", "exact", "Optuna runs 30 trials"),
 ("What does if: always() do in the CI workflow?", "exact", "if: always()"),
 ("How do I deploy this on AWS EKS?", "none", None),
 ("Which vector database does part 4 use and how many documents does it hold?", "none", None),
 ("What GPU does the Databricks serving endpoint run on?", "none", None),
 ("How do I rotate the Databricks personal access token?", "none", None),
 ("What was the churn model's precision at a 0.5 threshold?", "none", None),
]
chunks = [c for p in sorted(CORPUS.glob("*.md")) for c in chunks_of(p)]
out = []
for q, kind, needle in Q:
    needles = needle if isinstance(needle, tuple) else (needle,) if needle else ()
    exp = [c["id"] for c in chunks if any(n in c["text"] for n in needles)]
    assert kind == "none" or exp, f"needle not found: {needle}"
    out.append({"q": q, "kind": kind, "needle": needle, "expect": exp})
    print(f"{kind:10s} {len(exp)} {q[:55]:55s} {exp}")
pathlib.Path(__file__).with_name("questions.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

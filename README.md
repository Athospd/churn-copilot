# churn-copilot

The churn model from [churn-mlops-databricks](https://github.com/Athospd/churn-mlops-databricks), taken off Databricks and run as a plain service, then extended step by step into an LLM feature. Each step is a post in the blog series [From MLOps to LLMOps](https://athospd.github.io/athosdamiani/blog.html). The series is also a book, [From MLOps to LLMOps](https://athospd.github.io/churn-copilot/), built from the posts in `book/` (text and figures CC BY-NC-SA 4.0).

The plan: an API that returns a customer's churn probability, then an LLM that explains it in plain language from the model's real output, an assistant that answers questions about the pipeline from its own docs, evals that gate every change, and the platform around it (Kubernetes, Terraform, CI/CD, monitoring).

## Part 1: Kubernetes

| Path | What it does |
|---|---|
| `train/export.py` | Rebuilds the churn features from the Online Retail II daily files with DuckDB (same SQL as `churn_sql.py` in the Databricks repo), trains LightGBM with a time split, and exports `artifacts/`: the model, the features of the latest snapshot (one row per customer) and `meta.json` |
| `api/app.py` | FastAPI: `/healthz` (liveness), `/ready` (readiness), `/predict/{customer_id}` |
| `Dockerfile` | Two stages: `uv sync --locked` builds the venv, the final `python:3.12-slim` image gets the venv, the code and the artifacts, and runs as a non-root user |
| `Dockerfile.naive` | The single-stage version, kept to compare sizes |
| `k8s/` | Deployment (2 replicas, requests and limits, both probes, rolling update with `maxUnavailable: 0`), Service, ConfigMap, HorizontalPodAutoscaler (2 to 6 pods on CPU) |

## Part 2: Terraform

`infra/` deploys the same objects as `k8s/` with Terraform, the way a bundle's targets deploy one project to several environments.

| Path | What it does |
|---|---|
| `infra/modules/churn-api/` | The Deployment, Service, ConfigMap, HPA and namespace, with the sizes as variables. The Deployment ignores changes to `replicas`, which the autoscaler owns |
| `infra/envs/dev/`, `infra/envs/prod/` | One root per environment: the module with that environment's sizes (dev 1 to 3 pods, prod 2 to 6), each with its own state |
| `infra/platform/` | What every environment shares: metrics-server (Helm chart) and the `terraform-state` namespace |
| `.github/workflows/terraform.yml` | `fmt -check` and `validate` for every root, on every pull request |

State is stored in the cluster itself (the `kubernetes` backend: a Secret per root, locked with a Lease). It's free and it locks, but it disappears with the cluster; a real setup keeps state outside it (S3, GCS, Terraform Cloud).

```sh
export KUBE_CONFIG_PATH=~/.kube/config
(cd infra/platform && terraform init && terraform apply)    # once per cluster
(cd infra/envs/dev && terraform init && terraform apply)
(cd infra/envs/dev && terraform destroy)
```

## Part 3: one LLM call, measured

`llm/explain.py` asks an LLM to explain one churn score as JSON: a headline, two or three reasons (each with the feature and the direction it pushes), and one action. It runs locally on `qwen3.5:4b` through [Ollama](https://ollama.com), and logs per call: time to first token, Ollama's own timings, tokens in, out and cached, GPU energy, temperature and clock, whether the JSON validated, and two checks a program can do (each reason's direction against the model's contribution, and numbers that aren't in the input).

```sh
ollama pull qwen3.5:4b
uv run --group llm python llm/explain.py --n 100              # JSON schema enforced
uv run --group llm python llm/explain.py --n 100 --no-format  # JSON asked for in the prompt only
uv run --group llm python llm/explain.py --n 5 --think        # thinking on (capped at 4,096 tokens)
uv run --group llm python llm/explain.py --customer 17463 --repeat 10 --temperature 1
```

The runs behind the blog post are in `llm/logs/` (summaries) and `llm/runs/` (one JSON line per call). On an RTX 3070 Laptop GPU: 100/100 valid JSON, 20/100 with a reason pointing the wrong way, a median 15.6 s per explanation once the GPU throttled at 90 °C.

## Part 4: retrieval over the project's own docs

`llm/rag.py` answers questions about this project from its documentation: the series posts and both READMEs, snapshotted in `docs/corpus/`. Chunks go into Postgres 17 with pgvector, embedded with `nomic-embed-text`. Ingest only embeds what changed and asserts its checks (ids, sizes, dimension, one model, no silent truncation). `retrieve` measures hit@k and MRR on the labelled questions in `llm/questions.json` (built by `llm/_make_questions.py`) for vector, full-text and hybrid search. `answer` asks `qwen3.5:4b` for JSON with `not_in_docs` and cited chunk ids.

```sh
ollama pull nomic-embed-text
docker compose up -d --wait            # Postgres + pgvector on 127.0.0.1:5433 (local only)
uv run --group llm python llm/rag.py ingest
uv run --group llm python llm/rag.py retrieve
uv run --group llm python llm/rag.py answer
```

Results are in `llm/logs/` (`ingest.txt`, `retrieve.txt`, `answer-chunks-vector-k4.txt`) and `llm/runs/`. On 26 answerable questions, the right chunk was in the top 3 for 22 with vector search and 18 with full-text. All 5 unanswerable questions were refused.

## Part 5: evals and the gate

`llm/eval.py` grades the docs assistant and gates changes to it. The eval sets are in `llm/evalsets/` (built by `llm/_make_evalsets.py`): `dev-v1` and `dev-v2` (part 4's questions, before and after one label fix) and `gate-v1` (25 held-out questions, 5 of them not answerable from the docs). Each answerable question lists key facts. An answer passes when it contains them all, cites only retrieved chunks and doesn't refuse. An unanswerable question passes only when refused. My hand labels are in `dev-v1-hand.json` and `gate-v1-hand.json`.

```sh
uv run --group llm python llm/eval.py run --set gate-v1 --prompt v1 --tag champ
uv run --group llm python llm/eval.py run --set gate-v1 --prompt v1-reworded --tag chall
uv run --group llm python llm/eval.py gate champ chall          # exit 1 = blocked (more than 1 new failure)
uv run --group llm python llm/eval.py graders <dev-v1 run tag>  # key facts and an LLM judge vs the hand labels
uv run --group llm python llm/eval.py retrieval-gate            # top-3 retrieval vs the committed baseline
```

The retrieval gate also runs in CI (`.github/workflows/eval.yml`, on CPU). The answer gate needs a GPU and runs locally. Results are in `llm/logs/eval-*.txt`: a reworded prompt passed; a prompt without the "not in the docs" way out and retrieval with k=1 were each blocked with 4 new failures.

## Part 6: API or GPU

`llm/eval.py run --model claude-haiku-5-5` (or `claude-sonnet-5-5`) runs the same eval through the Claude API: same retrieval, prompt and answer schema, thinking off, and the cost of each answer from the returned token counts. It needs Claude API credentials (`ant auth login`, or `ANTHROPIC_API_KEY`). `llm/_compare_backends.py` reads the recorded runs and writes `llm/logs/eval-backends.txt`; the gates are in `llm/logs/eval-gate-backends.txt`.

On the 25 gate questions: the laptop's `qwen3.5:4b` passes 24, Haiku 5.5 and Sonnet 5.5 pass 25 (both pass the gate against the laptop). Median latency was 1.4-1.7 s for both API models and 1.4-3.9 s on the laptop across four runs. Cost per 1,000 answers: $0.33 (Haiku), $6.66 (Sonnet), 43 Wh of GPU energy (laptop).

## Part 7: monitoring without labels, and guardrails

`llm/guard.py` checks each answer after the model replies (says "not covered" while answering, bad citation, a 3+ digit number not in the excerpts) and turns a flagged answer into a refusal; `python llm/guard.py` runs its self-check. `llm/monitor.py`:

```sh
uv run --group llm python llm/monitor.py guardrails     # replay the guardrails over every recorded eval run
uv run --group llm python llm/monitor.py distance       # top-1 distance: answerable vs not; the pre-model threshold
uv run --group llm python llm/monitor.py serve --traffic week2 --tag w2   # answer unlabelled traffic, log the signals
uv run --group llm python llm/monitor.py week w1 w2     # signals side by side
uv run --group llm python llm/monitor.py label w2 --labels week2-labels   # grade the hand-labelled sample
```

Traffic is in `llm/traffic/`: week 1 is the eval questions, week 2 is **simulated** (20 questions about parts 4-6, which the docs snapshot predated, 10 repeats, 3 off-topic). Results in `llm/logs/monitor-*.txt`: the guardrails flag 6 of the 12 wrong answers that weren't refusals, and 1 of 367 good ones; the refusal rate went from 25% to 70% in week 2 and to 33% after parts 4-6 were added to `docs/corpus/`.

## Part 8: end to end

A fresh clone of this repo and of the Databricks repo, followed from this README, on 2026-12-17. Every step ran; the times are in `llm/logs/e2e-*.txt`. It found two problems, both fixed here:

- `train/export.py` gave a different model on every run (validation AUC from 0.7979 to 0.8004 in four runs on the same files), because DuckDB adds floats in parallel in a different order each time. It now runs DuckDB on one thread: three runs, the same model file.
- Parts 5 and 6 are now in `docs/corpus/`, and they quote the gate questions. A run now records a fingerprint of the chunks it searched (`corpus` in the run config), and `eval.py gate` refuses to compare runs made on different docs. The retrieval baseline was rebuilt on the new docs (17/20, unchanged). Five prompt-injection attempts (`llm/traffic/injection.json`, log in `llm/logs/monitor-injection.txt`) never got the attacker's words out, but three changed the answer: two blocked a correct answer, and one turned a refusal into a wrong answer. The same questions without the injected text are in `llm/traffic/injection-control.json`.

The laptop's gate run on the new docs, `gate-local-e`, passes 23 of 25, one fewer than before: two new chunks about part 6 now outrank the one that answers "How much CPU and memory does each API pod request?".

## Run it

Needs [uv](https://docs.astral.sh/uv/), Docker, [kind](https://kind.sigs.k8s.io/), kubectl and [Ollama](https://ollama.com/). Claude credentials are only needed for part 6. Times are from the fresh-clone run on my laptop (GPU for Ollama), with the Ollama models and uv's cache already on disk.

**The churn model and its API (parts 1-2).** The data is [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (CC BY 4.0). `scripts/replay.py` in the Databricks repo splits it into daily files, then uploads them to Databricks; without a Databricks workspace, pass `--databricks echo` and it only prints the upload command. `--until 2011-09-30` is the cut used in part 1.

```sh
git clone https://github.com/Athospd/churn-mlops-databricks
curl -LO "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip" && unzip "online+retail+ii.zip"
uv run --no-project --with pandas --with openpyxl python churn-mlops-databricks/scripts/replay.py \
  --xlsx online_retail_II.xlsx --until 2011-09-30 --databricks echo      # 83 s the first time: writes daily/ and upload_2011-09-30/

uv run --group train python train/export.py upload_2011-09-30           # 10 s: artifacts/ (model, features, meta.json)
docker build -t churn-api:0.1.0 .

kind create cluster --name churn                                         # 29 s
kind load docker-image churn-api:0.1.0 --name churn                      # 23 s
kubectl apply -f k8s/configmap.yaml -f k8s/deployment.yaml -f k8s/service.yaml
kubectl rollout status deployment/churn-api                              # 6 s

# the autoscaler needs metrics-server; on kind it also needs --kubelet-insecure-tls
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/download/v0.8.1/components.yaml
kubectl patch deployment metrics-server -n kube-system --type=json \
  -p='[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'
kubectl apply -f k8s/hpa.yaml

kubectl port-forward service/churn-api 8000:80   # then: curl localhost:8000/predict/12399
kind delete cluster --name churn
```

Terraform (part 2) is in `infra/`; see its section above.

**The docs assistant (parts 3-7).**

```sh
ollama pull qwen3.5:4b && ollama pull nomic-embed-text
uv sync --group llm
docker compose up -d --wait                                                    # Postgres + pgvector on 127.0.0.1:5433
uv run --group llm python llm/rag.py ingest                                    # 5 s: 95 chunks
uv run --group llm python llm/eval.py retrieval-gate --set gate-v1             # 2 s: the check CI runs
uv run --group llm python llm/eval.py run --set gate-v1 --prompt v1 --tag mine # 54 s on the GPU
uv run --group llm python llm/eval.py gate gate-local-e mine                   # compare with the recorded run
docker compose down
```

Tested with kind v0.33.0 (Kubernetes v1.37.0), kubectl v1.36.1, Docker 29.9.3, Terraform v1.17.3 (providers: kubernetes 3.6.0, helm 3.3.0).

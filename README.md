# churn-copilot

The churn model from [churn-mlops-databricks](https://github.com/Athospd/churn-mlops-databricks), taken off Databricks and run as a plain service, then extended step by step into an LLM feature. Each step is a post in the blog series [From MLOps to LLMOps](https://athospd.github.io/athosdamiani/blog.html).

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

## Run it

Needs [uv](https://docs.astral.sh/uv/), Docker, [kind](https://kind.sigs.k8s.io/) and kubectl, plus the daily CSV files made by `scripts/replay.py` in the Databricks repo (from the [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) data, CC BY 4.0).

```sh
uv run --group train python train/export.py <folder with invoices_*.csv>
docker build -t churn-api:0.1.0 .

kind create cluster --name churn
kind load docker-image churn-api:0.1.0 --name churn
kubectl apply -f k8s/configmap.yaml -f k8s/deployment.yaml -f k8s/service.yaml
kubectl rollout status deployment/churn-api

# the autoscaler needs metrics-server; on kind it also needs --kubelet-insecure-tls
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/download/v0.8.1/components.yaml
kubectl patch deployment metrics-server -n kube-system --type=json \
  -p='[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'
kubectl apply -f k8s/hpa.yaml

kubectl port-forward service/churn-api 8000:80   # then: curl localhost:8000/predict/12399
kind delete cluster --name churn
```

Tested with kind v0.33.0 (Kubernetes v1.37.0), kubectl v1.36.1, Docker 29.9.3, Terraform v1.17.3 (providers: kubernetes 3.6.0, helm 3.3.0).

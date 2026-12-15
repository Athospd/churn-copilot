# churn-copilot

The churn model from [churn-mlops-databricks](https://github.com/Athospd/churn-mlops-databricks), taken off Databricks and run as a plain service, then extended step by step into an LLM feature. Each step is a post in the blog series [From MLOps to LLMOps](https://athospd.github.io/athosdamiani/blog.html).

The plan: an API that returns a customer's churn probability, then an LLM that explains it in plain language from the model's real output, an assistant that answers questions about the pipeline from its own docs, evals that gate every change, and the platform around it (Kubernetes, Terraform, CI/CD, monitoring).

## What is here now (part 1: Kubernetes)

| Path | What it does |
|---|---|
| `train/export.py` | Rebuilds the churn features from the Online Retail II daily files with DuckDB (same SQL as `churn_sql.py` in the Databricks repo), trains LightGBM with a time split, and exports `artifacts/`: the model, the features of the latest snapshot (one row per customer) and `meta.json` |
| `api/app.py` | FastAPI: `/healthz` (liveness), `/ready` (readiness), `/predict/{customer_id}` |
| `Dockerfile` | Two stages: `uv sync --locked` builds the venv, the final `python:3.12-slim` image gets the venv, the code and the artifacts, and runs as a non-root user |
| `Dockerfile.naive` | The single-stage version, kept to compare sizes |
| `k8s/` | Deployment (2 replicas, requests and limits, both probes, rolling update with `maxUnavailable: 0`), Service, ConfigMap, HorizontalPodAutoscaler (2 to 6 pods on CPU) |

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

Tested with kind v0.33.0 (Kubernetes v1.37.0), kubectl v1.36.1, Docker 29.9.3.

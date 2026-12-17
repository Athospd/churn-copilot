# Churn MLOps on Databricks

An end-to-end MLOps project on Databricks: raw event files to a churn model served by a REST API,
with tests, CI/CD and monitoring. Built alongside the video
[MLOps on Databricks, end to end](https://www.youtube.com/watch?v=MWecQK2ygQQ), with a written companion
[on my blog](https://athospd.github.io/athosdamiani/posts/2026-12-15-mlops-on-databricks/).

Deployed to dev, staging and prod as two Lakeflow Jobs in one Asset Bundle. The training job (weekly):

```
ingest (Auto Loader) -> check silver -> features (point-in-time) -> check gold
  -> train (LightGBM + Optuna, MLflow) -> validate (champion/challenger gate)
  -> serve (Model Serving + online feature store) -> load test
```

The daily job:

```
ingest -> check silver -> features -> check gold
  -> score (champion, batch) -> monitor (data profiling on the predictions table)
```

The schedules are paused by default, because the Free Edition quota is small.

| Result | Value |
|---|---|
| Validation AUC, last 3 labelled months | 0.803 (recency-only baseline: 0.744) |
| Endpoint latency, 300 requests, 4 concurrent | p50 30 ms, p95 60 ms, p99 101 ms |

CI/CD: a pull request runs the unit tests, then deploys and runs the bundle in staging; a merge to `main` does the same in prod (`.github/workflows/ci.yml`, service-principal auth).

Data: [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (CC BY 4.0), real invoices from a UK online retailer, 2009-2011. Churn = no order in the next 90 days. `scripts/replay.py` uploads it as daily files to imitate data arriving over time.

## Run it

Needs a Databricks workspace (Free Edition works) and the Databricks CLI logged in.

```sh
# catalogs churn_dev / churn_staging / churn_prod with schemas bronze, silver, gold, ml and volume bronze.landing
python scripts/replay.py --xlsx path/to/online_retail_II.xlsx --until 2011-09-30 --target dev
databricks bundle deploy
databricks bundle run churn_pipeline
pytest tests   # local, needs pyspark and Java
```

## Layout

| Path | What |
|---|---|
| `databricks.yml` | Asset Bundle: jobs, pipeline, experiment, endpoint; targets `dev`, `staging`, `prod` |
| `src/ingest.py` | Bronze: Auto Loader reads only the new CSVs in the `bronze/landing` volume into `bronze.invoices`, keeping each row's source file and load time. Silver (`silver.invoice_lines`): typed columns, rows without a customer dropped, duplicate lines removed, returns flagged (invoices starting with `C`), line amount added. Gold is built by `features.py` |
| `src/features.py`, `src/churn_sql.py` | Feature table with point-in-time lookups |
| `src/train.py` | LightGBM + Optuna, tracked in MLflow, registered in Unity Catalog |
| `src/checks.py` | Data checks between layers; a failed check stops the job |
| `src/validate.py`, `src/gate.py` | Champion vs challenger gate: valid probabilities, then AUC within 0.005 of the champion (rule in `gate.py`) |
| `src/serve.py`, `src/load_test.py` | Serving endpoint config and load test (fails if p99 > 500 ms) |
| `src/score.py` | Daily batch scoring with the champion into `gold.churn_predictions` |
| `src/monitor.py` | Data profiling (drift) on the predictions table, by snapshot month |
| `tests/` | Unit tests for the churn SQL and the promotion rule |
| `.github/workflows/` | PR: tests + deploy to staging; main: deploy to prod |

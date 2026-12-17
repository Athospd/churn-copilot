---
title: "MLOps on Databricks, end to end: a churn model from raw files to an API"
description: "A real churn pipeline on Databricks Free Edition: Auto Loader, data checks, a feature table with point-in-time lookups, LightGBM and MLflow, a promotion gate, CI/CD with Asset Bundles, a measured endpoint and drift monitoring. The written companion to my video."
date: 2026-12-15
author: "Athos Damiani"
categories: ["machine learning", "mlops", "databricks", "python"]
image: thumbnail.png
---

![](thumbnail.png)

I made a [30-minute video](https://www.youtube.com/watch?v=MWecQK2ygQQ) that builds an MLOps pipeline on Databricks from start to finish, and I built the pipeline for real so that every number in it comes from a run. The code is on GitHub: [Athospd/churn-mlops-databricks](https://github.com/Athospd/churn-mlops-databricks). This post is the written version: one short section per stage, with the file that does the work and the number it produced. Each section links to its chapter in the video.

{{< video https://www.youtube.com/watch?v=MWecQK2ygQQ >}}

## The example

An online retailer wants to know which customers are about to stop buying. Churn here means no order in the next 90 days, so it's a yes-or-no classification.

The data is [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (CC BY 4.0): 1,067,371 invoice lines from a UK online shop, 5,942 customers, December 2009 to December 2011. `scripts/replay.py` uploads it to a Unity Catalog volume as one CSV per day, the way an export job would drop them. Every customer gets one row per monthly snapshot: features computed from what happened before the snapshot date, and a label from the 90 days after it.

Everything runs on Databricks Free Edition, with one catalog per environment: `churn_dev`, `churn_staging` and `churn_prod`.

## The map

[▶ Chapter 1](https://www.youtube.com/watch?v=MWecQK2ygQQ&t=0s)

The road: ingest the data, check it, turn it into features, train and track models, register the best one, promote it, serve it, watch it. Monitoring feeds back into training, so it's a loop, not a line.

In the repo, the road is two Lakeflow Jobs declared in `databricks.yml`, a Databricks Asset Bundle: a weekly job that trains, and a daily job that scores.

![](map_jobs.png){fig-alt="Diagram of the two jobs in databricks.yml. Both start with ingest, check_silver, features and check_gold. The weekly churn_pipeline job (Sunday 03:00 UTC) continues with train, validate, serve and load_test; the daily churn_daily job (02:00 UTC) continues with score and monitor. Each task runs one file in src/."}

Each task is a plain Python file. This is how the bundle chains two of them:

```yaml
- task_key: train
  depends_on: [{task_key: check_gold}]
  environment_key: default
  spark_python_task:
    python_file: src/train.py
    parameters: ["${var.catalog}"]
```

A few details do the work:

- `depends_on` sets the order. A task starts only when the one before it succeeded, so a failed check stops everything after it.
- Both jobs start with the same four tasks. The daily job doesn't wait for the weekly one: it ingests, checks and rebuilds the features itself, so the morning scores include yesterday's files.
- `environment_key: default` points to a serverless environment declared once per job, with its pip packages (`databricks-feature-engineering`, `lightgbm`, `mlflow>=3`, `optuna`...). There is no cluster to configure: Free Edition is serverless only.
- The catalog is a variable, and the bundle's targets (`dev`, `staging`, `prod`) set it. The same files run in every environment, each on its own catalog.
- The schedules are variables too, and they ship paused, because the Free Edition quota is small.

## Data in, and making bad data fail

[▶ Chapter 2](https://www.youtube.com/watch?v=MWecQK2ygQQ&t=87s)

`src/ingest.py` does the first two layers.

![](ingest_bronze.png){fig-alt="Diagram of the bronze step of ingest.py. Auto Loader skips daily files already in its checkpoint and reads only the new one into bronze.invoices, keeping the 8 CSV columns as text plus the source file and load time."}

Bronze is Auto Loader (the `cloudFiles` source) reading the daily CSVs from the landing volume:

```python
(spark.readStream.format("cloudFiles")
 .option("cloudFiles.format", "csv").option("header", "true")
 .option("cloudFiles.schemaLocation", f"{landing}/_checkpoints/bronze")
 .load(f"{landing}/invoices")
 .select(*[F.col(f"`{k}`").alias(v) for k, v in cols.items()],
         F.col("_metadata.file_path").alias("_file"),
         F.current_timestamp().alias("_ingested_at"))
 .writeStream.option("checkpointLocation", f"{landing}/_checkpoints/bronze")
 .trigger(availableNow=True).toTable(f"{cat}.bronze.invoices")
 .awaitTermination())
```

Three details do most of the work:

- The checkpoint records which files were already read, so each run picks up only the new ones, and a file that arrives twice under the same name isn't read twice.
- `trigger(availableNow=True)` makes a streaming read behave like a batch: it processes whatever is new, then stops, so a scheduled job can run it and finish.
- Every row keeps the file it came from (`_metadata.file_path`) and when it was loaded. When a number looks wrong in gold, you can trace it back to one daily file.

The columns are renamed to snake_case on the way in, and nothing else changes: bronze is the raw data, exactly as it came.

Silver (`silver.invoice_lines`) is plain Spark. It keeps the columns later steps use (the description and bronze's two tracking columns stay behind), casts them to their types, drops rows without a customer ID (the model is about customers), removes exact duplicate lines, flags returns (in this dataset, invoice numbers that start with `C`) and adds the line amount, quantity times price. It rebuilds the whole table on each run, which is simple and fast enough here (the raw data is about a million lines); a bigger table would merge only the new rows instead.

Here is one real return line from the last day of data, followed column by column:

![](ingest_silver.png){fig-alt="One real return line, invoice C581490 from invoices_2011-12-09.csv, shown column by column: the text values in bronze become typed values in silver.invoice_lines, the description and the two tracking columns are not kept, and is_return (true) and amount (-23.4) are added."}

A crash is the easy failure: the task turns red and everything downstream is skipped. The dangerous failure is bad data that doesn't crash: an empty file, a column renamed upstream, the same day delivered twice. So `src/checks.py` runs between the layers and makes bad data fail on purpose:

```python
check(f"silver has rows ({n})", n > 0)
check(f"silver did not shrink ({prev} -> {n})", n >= (prev or 0))
nulls = spark.sql(f"SELECT count_if(customer_id IS NULL OR invoice IS NULL "
                  f"OR invoice_ts IS NULL) FROM {t}").first()[0]
check(f"no null keys or timestamps ({nulls})", nulls == 0)
future = spark.sql(f"SELECT count_if(invoice_ts > current_timestamp()) "
                   f"FROM {t}").first()[0]
check(f"no invoices dated in the future ({future})", future == 0)
```

The previous count comes from `silver.load_counts`, a small table the check appends to after every successful run. A second check after the features makes sure the gold table has exactly one row per customer and snapshot. One false check, and the job stops before gold. These checks test the data on every run. Unit tests, which test the code, come later.

**Where dbt fits.** dbt is good at one thing: SQL transformations with tests, documentation and lineage, versioned in Git. If a team already works in dbt, it can keep it for the silver-to-gold step and run it as one more task in the same job. On a new Databricks project it isn't needed: declarative pipelines and Unity Catalog lineage cover the same ground. This repo uses plain SQL in `churn_sql.py`, run from the `features` task.

**Adding a new data source.** The repo has one source. A second one, say a wholesale partner sending a JSON file of orders every night, would need more than a new folder. [Chapter 2 of the video](https://www.youtube.com/watch?v=MWecQK2ygQQ&t=87s) walks through it; here is the checklist, with what this repo already has for each step:

| Step | What it means | In this repo |
|---|---|---|
| Data contract | An agreement with the team that sends the data: schema, types, keys, file names, which fields are personal data, and when files arrive | Nothing written down; the silver checks enforce part of it (keys present, no future dates) |
| Landing zone | The partner's own folder in a volume, with credentials that can write there and nowhere else; Auto Loader lands it in its own append-only bronze table | The same pattern for the one source: `landing/invoices`, bronze with `_file` and `_ingested_at` |
| Idempotent loads | Receiving the same file twice changes nothing: a merge on the order key updates rows instead of adding them | Auto Loader skips files it already read; silver is rebuilt from bronze on every run; the feature table is written with `mode="merge"`; `score.py` deletes a snapshot before writing it again |
| Quarantine | Rows that break the contract go to a separate table the partner can see and fix, instead of being dropped | Not built: a failed check stops the whole job. Rows without a customer ID are left out of silver but kept in bronze, so they can still be inspected |
| Backfill | The partner's history, loaded once, through the same code as the daily files | `scripts/replay.py` uploads every day up to `--until` in one go; a later run with a later date adds the days after it |
| Reconciliation | Row counts and order totals match the control totals the partner sends | Not built; the nearest thing is the check that silver never shrinks, against `silver.load_counts` |

The video ends this part with a rule I'd keep: a source is integrated when the contract is agreed, the backfill reconciles, the daily files have arrived on time for a couple of weeks, the checks are green, freshness alerts are on and someone owns it when it breaks. Only then does its data feed the features.

## Features, correct in time

[▶ Chapter 3](https://www.youtube.com/watch?v=MWecQK2ygQQ&t=428s)

A model doesn't eat raw events. It eats features: days since the last order, orders in the last 90 days, average basket, share of lines returned. The classic bug is computing a feature one way for training and another way for serving.

`src/features.py` writes one feature table that training and serving both read. A Delta table becomes a feature table when it has a primary key in Unity Catalog. Here the key is the customer and the snapshot date, marked as a time series:

```python
fe.create_table(
    name=table,
    primary_keys=["customer_id", "snapshot_date"],
    timeseries_column="snapshot_date",
    df=features,
    description="Customer purchase behaviour at monthly snapshots (Online Retail II).")
```

Databricks records that key but doesn't enforce it, which is why the gold check fails the job if a customer appears twice on the same date. The first run creates the table; later runs write to it with `mode="merge"`, so a recomputed snapshot replaces its rows instead of adding new ones.

The definitions themselves live in `src/churn_sql.py`, as three SQL queries over `silver.invoice_lines`:

- **Snapshots:** the first day of every month, starting three months after the first invoice, so the first snapshot already has some history behind it.
- **Features:** for each snapshot, the customer's invoices in the 365 days strictly before it. Returns don't count as orders: they're left out of recency, orders and spend, and counted on their own as the share of returned lines. A customer with no real order in that year gets no row.
- **Labels:** churn is 1 when the customer places no order in the 90 days starting on the snapshot date. Only snapshots whose 90 days are fully inside the data get a label.

The point-in-time rule is one line of the join:

```sql
FROM {snapshots} s
JOIN {lines} l
  ON l.invoice_ts < s.snapshot_date AND l.invoice_ts >= s.snapshot_date - INTERVAL 365 DAYS
```

The strict `<` means nothing from the snapshot day or after can reach a feature. The SQL sits in its own file, apart from the job scripts, so `tests/test_churn_sql.py` can run it on a local Spark session with a few hand-made rows:

```python
def test_features_ignore_the_future(spark):
    feats, _ = run(spark, [line("A", "2011-05-01", 1), line("B", "2011-06-15", 1, amount=999.0), END])
    assert feats[1].recency_days == 31
    assert feats[1].orders_365d == 1 and feats[1].spend_365d == 10.0  # June order is after the snapshot
```

The time series column is what makes the training set honest. A point-in-time lookup only uses what was known on each snapshot date. Here is one real customer from `churn_dev.gold.customer_features`:

| snapshot | days since last order | orders in last 90 days | avg basket (£) | churn |
|---|---:|---:|---:|---:|
| 2011-01-01 | 43 | 1 | 284.5 | 0 |
| 2011-02-01 | 74 | 1 | 284.5 | 0 |
| 2011-03-01 | 102 | 0 | 284.5 | 0 |
| 2011-04-01 | 9 | 1 | 311.9 | 0 |

On March 1 this customer had gone 102 days without an order, yet the label is 0: they ordered again on March 23. The features look back and the label looks forward. A join that ignored time would let April's order leak into March's features. Here is the March 1 row on the customer's real order history:

![](features_timeline.png){fig-alt="Timeline of customer 12399's orders from 2010 to 2011 with the snapshot of 2011-03-01 marked. The 365 days before it hold 3 orders; the last 90 days hold none; the last order was 102 days before (2010-11-19). In the 90 days after the snapshot there is an order on 2011-03-23, so churn is 0. Below, the resulting row: recency_days 102, orders_90d 0, orders_365d 3, avg_basket_365d 284.55, tenure_days 361, churn 0."}

To draw it, I reran the same SQL locally with DuckDB on the daily files uploaded to dev. It reproduces the Databricks table: this customer's rows, and the training and validation row counts below.

I built a feature table, the older of the two options. The [Databricks docs](https://docs.databricks.com/aws/en/machine-learning/feature-store/) now recommend Feature Views for new use cases, where you declare the feature and Databricks computes and publishes it.

## Train, tune, track

[▶ Chapter 4](https://www.youtube.com/watch?v=MWecQK2ygQQ&t=640s)

`src/train.py` builds the training set from the labels and a list of feature lookups, and the feature store does the point-in-time join:

```python
training_set = fe.create_training_set(
    df=spark.table(f"{cat}.gold.churn_labels"),
    feature_lookups=[FeatureLookup(
        table_name=f"{cat}.gold.customer_features",
        lookup_key="customer_id",
        timestamp_lookup_key="snapshot_date",
        feature_names=FEATURES)],
    label="churn")
```

`load_df()` runs that join in Spark. The result, about 60,000 rows, is small enough for pandas, so only that is converted.

![](train_split.png){fig-alt="Bar chart of labelled rows per monthly snapshot, from 2010-03 to 2011-07, growing from about 1,700 to about 4,300. The first 14 months (47,343 rows) are training; the last 3 (12,996 rows, 62% churn) are validation. Below, the steps: 30 Optuna trials, each an MLflow child run; refit the best (validation AUC 0.803, recency alone 0.744); fe.log_model with the feature lookups; registered in Unity Catalog with the alias challenger."}

The split is by time: train on the older months, validate on the last three.

```python
months = sorted(df.snapshot_date.unique())
valid_from = months[-3]
train, valid = df[df.snapshot_date < valid_from], df[df.snapshot_date >= valid_from]
```

A random split would put the same customer's neighbouring months, which share most of their history, on both sides, and the validation score would look better than it is. A time split asks the question production asks: trained on the past, how well does it do on the months after?

The rest of `train.py`:

- **Tuning:** Optuna runs 30 trials of LightGBM (trees, learning rate, leaves, minimum leaf size, row and column sampling). Each trial is a child run in MLflow with its parameters and validation AUC, under one parent run.
- **A baseline on the same rows:** the AUC of recency alone, logged next to the model's, so every run shows what the model adds over the simplest rule.
- **The logged model returns a probability:** a small `mlflow.pyfunc` wrapper calls `predict_proba` and keeps the positive class, so nobody downstream gets a 0/1 with a threshold baked in.
- **Registration:** the refit winner is logged with `fe.log_model`, so the model carries its feature lookups and can fetch its own features at scoring time. It's registered in Unity Catalog, and the script finds the new version by its run ID and gives it the `challenger` alias.

Validation AUC on the last three labelled months, from the dev experiment (queried 2026-12-11):

| model | validation AUC |
|---|---:|
| recency alone (days since last order) | 0.744 |
| LightGBM, default settings | 0.797 |
| LightGBM, 30 Optuna trials | 0.803 |

That's 47,343 training rows and 12,996 validation rows, with 62% churners in validation. Most of the gain comes from the model, not from the tuning.

The model returns a probability, not a decision. Where to cut is a business question: a missed churner costs a customer, a false alarm costs a discount.

## The promotion gate

[▶ Chapter 5](https://www.youtube.com/watch?v=MWecQK2ygQQ&t=1023s)

Everything downstream asks the registry for the `champion` alias, never for a version number. Promoting is moving the alias, and rolling back is moving it back.

![](gate_flow.png){fig-alt="Diagram of the promotion gate. The last 3 labelled months of churn_labels are scored by both the challenger and the champion with score_batch. A sanity check fails the task unless every row gets a probability. Then decide() in gate.py: with no champion yet, the challenger must beat the recency-alone AUC; otherwise its AUC must be at least the champion's minus 0.005. If yes, the champion alias moves to the challenger's version; if not, the old champion keeps serving."}

`src/validate.py` scores the challenger and the champion on the same rows (the last three labelled months) through `score_batch`, the same path as batch scoring:

```python
def score(alias):
    s = fe.score_batch(model_uri=f"models:/{MODEL}@{alias}", df=recent, result_type="double").toPandas()
    assert s.prediction.notna().all() and s.prediction.between(0, 1).all(), f"{alias}: bad probabilities"
    return roc_auc_score(s.churn, s.prediction), roc_auc_score(s.churn, s.recency_days)
```

Three details:

- `models:/<name>@<alias>` loads whatever version the alias points to, so the script never needs a version number.
- `df=recent` holds only keys and labels. `score_batch` fetches the features through the lookups saved with each model, so both models see exactly the features they were trained with.
- A model that returns a missing value or anything outside [0, 1] fails the task before any AUC is computed. A broken model never reaches the comparison.

The decision itself is a ten-line file, `src/gate.py`:

```python
MAX_AUC_DROP = 0.005


def decide(chall_auc, champ_auc, baseline_auc, max_drop=MAX_AUC_DROP):
    """True if the challenger should become champion. champ_auc is None when there is no champion yet."""
    if champ_auc is None:
        return chall_auc > baseline_auc
    return chall_auc >= champ_auc - max_drop
```

It has no Spark and no MLflow, so `tests/test_gate.py` checks it in milliseconds on every pull request. That matters because a buggy gate fails quietly: flip the comparison and the job still ends green, promoting a worse model on schedule. A staging run can't catch that; a unit test can:

```python
def test_drop_beyond_tolerance_keeps_champion():
    assert not decide(0.80 - 2 * MAX_AUC_DROP, 0.80, 0.74)
```

Databricks recommends promoting code, not models: the same training code moves from dev to staging to prod, and prod trains its own model on prod data.

## Git and CI/CD

[▶ Chapter 6](https://www.youtube.com/watch?v=MWecQK2ygQQ&t=1266s)

`.github/workflows/ci.yml` has two jobs. A pull request runs the unit tests, then deploys the bundle to staging and runs both jobs end to end there. A merge to `main` does the same in prod:

```yaml
- run: databricks bundle validate -t "$TARGET"
- run: databricks bundle deploy -t "$TARGET"
- run: databricks bundle run churn_pipeline -t "$TARGET"
- run: databricks bundle run churn_daily -t "$TARGET"
```

![](cicd_flow.png){fig-alt="Diagram of ci.yml. A pull request runs the test job (Python 3.12, Java 17, local Spark 3.5, pytest), then deploys to staging (bundle validate, bundle deploy, bundle run churn_pipeline, bundle run churn_daily), then always deletes the staging endpoint. A push to main runs the same test job and deploys to prod with the same four commands."}

The details:

- **Tests run real Spark, locally.** The test job installs Java 17 and PySpark 3.5 on the GitHub runner, so the churn SQL is tested by Spark itself, without a Databricks workspace.
- **One bundle, two targets.** The deploy job runs the same four commands for both triggers; only `TARGET` changes, and with it the catalog. What runs in prod is exactly what passed in staging.
- **No overlapping deploys.** The workflow has a concurrency group per branch with `cancel-in-progress: false`: a new run waits for the running one, and a deploy is never cancelled halfway.
- **Cleanup always runs.** After a staging run, the last step deletes the staging endpoint even if something failed (`if: always()`), because Free Edition allows few serving endpoints at once.

GitHub logs in as a service principal, with its client ID and secret stored in GitHub's encrypted secrets, never in the code. The repo has had four pull requests so far. All eight runs end green, but three of them failed on the first attempt and passed when rerun.

One of those failures was the first deploy to prod: the pipeline trained and validated fine, then the `serve` task timed out after five minutes. Nothing broke, because the endpoint is only touched after the model is validated, and the old champion keeps answering until the new one is ready. To undo a bad model, move the alias back and rerun the serve step. To undo bad code, revert the commit.

## Serve it, measure it

[▶ Chapter 7](https://www.youtube.com/watch?v=MWecQK2ygQQ&t=1445s)

If the retention team works from a list every morning, a nightly batch is cheaper than an API. `src/score.py` asks the registry for the champion and passes only the keys; the features are joined with the same lookups used in training:

```python
scored = FeatureEngineeringClient().score_batch(
    model_uri=f"models:/{MODEL}/{version}", df=keys, result_type="double")
```

![](serving_paths.png){fig-alt="Diagram of the two ways to use the champion. Batch, every day (score.py): the registry gives the champion's version, only the keys of the latest snapshot are passed, score_batch joins the features as in training, and the rows go to churn_predictions with model_version and scored_at; a rerun deletes that snapshot first. Real time (serve.py): customer_features with change data feed is published to an online store, a Small endpoint that scales to zero serves the champion's version, and a caller sends customer_id and snapshot_date and gets P(churn). Below: load_test.py sends 300 real customer IDs, 4 at a time, and fails if p99 is above 500 ms."}

Each row records the model version that produced it, and the main features next to the probability, which is what the monitor reads later. A rerun deletes that snapshot first, then appends, so it never doubles the rows. The same script backfills: pass a list of dates and it scores those snapshots instead of the latest.

For real-time answers, `src/serve.py` publishes the feature table to an online store and points a Model Serving endpoint at the champion version:

```python
store = fe.get_online_store(name=STORE) or fe.create_online_store(name=STORE, capacity="CU_1")
spark.sql(f"ALTER TABLE {FEATURES} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")
fe.publish_table(online_store=store, source_table_name=FEATURES,
                 online_table_name=f"{FEATURES}_online", publish_mode="TRIGGERED")
```

The change data feed lets each publish copy only what changed, and `TRIGGERED` means it syncs when the job runs, not continuously. Then the endpoint: created the first time, updated after that, always with the version the `champion` alias points to, on a Small size that scales to zero when idle. The caller sends a customer ID and an as-of date, and the endpoint fetches the features itself, through the same lookups the model was trained with.

`src/load_test.py` runs right after the endpoint is updated. It sends 300 real customer IDs, 4 at a time, after a few warm-up calls, and fails the task if the 99th percentile is above 500 ms. The warm-up keeps a cold start (an endpoint waking up from zero) out of the percentiles; the very first request is recorded on its own instead. Every run appends a row to `ml.latency_checks`, so latency has a history per model version. The dev endpoint, serving version 3:

| | latency |
|---|---:|
| first request | 169 ms |
| p50 | 30 ms |
| p95 | 60 ms |
| p99 | 101 ms |

## Watch it, close the loop

[▶ Chapter 8](https://www.youtube.com/watch?v=MWecQK2ygQQ&t=1646s)

`src/monitor.py` sets up data profiling (formerly Lakehouse Monitoring) on the predictions table, by snapshot month.

![](monitor_flow.png){fig-alt="Diagram of monitor.py. The churn_predictions table, one row per customer and snapshot, feeds a data profiling monitor (time series on snapshot_date, 1-month granularity), created once and refreshed after each scoring run. It writes a _profile_metrics table, a _drift_metrics table and a dashboard. Below, dashed: 90 days after a snapshot, the real outcome is known and can be joined to measure the model in production, which this dataset never reaches. Then: weekly retraining, and a new model goes through the same gate."}

The monitor is created with one call to the data-quality API, through the Databricks SDK's API client:

```python
w.api_client.do("POST", base, body={
    "object_type": "table", "object_id": table.table_id,
    "data_profiling_config": {
        "output_schema_id": schema.schema_id,
        "assets_dir": f"/Workspace/Shared/churn-monitoring/{cat}",  # where its dashboard goes
        "time_series": {"timestamp_column": "snapshot_date", "granularities": ["AGGREGATION_GRANULARITY_1_MONTH"]},
    }})
```

The first run creates it, and creating it also runs the first refresh. Every later run of the daily job asks for its status: if it's active, it starts a refresh with the new predictions; if it failed, the task fails, so a broken monitor doesn't go unnoticed. The results land next to the predictions, in `churn_predictions_profile_metrics` and `churn_predictions_drift_metrics`.

These are the champion's monthly averages from `churn_dev.gold.churn_predictions`:

| snapshot | customers | mean P(churn) | days since last order | orders in last 90 days |
|---|---:|---:|---:|---:|
| 2011-09-01 | 4,335 | 0.586 | 144.5 | 0.91 |
| 2011-10-01 | 4,370 | 0.579 | 134.2 | 0.99 |
| 2011-11-01 | 4,349 | 0.568 | 116.5 | 1.12 |
| 2011-12-01 | 4,298 | 0.544 | 91.5 | 1.46 |

The inputs drift (customers order more often before Christmas), and the predictions follow: the average predicted churn falls every month. That is data drift and prediction drift.

The real test is the labels. Ninety days after a snapshot, we know who actually stopped buying, and we can measure the model in production instead of on old validation data. The dataset ends in December 2011, so for these snapshots that day never comes. In a live system, it's the check that matters most.

Retraining here is simply weekly. Either way, a new model is a challenger and goes through the same gate.

## Free Edition limits

Everything above ran on Databricks Free Edition. Its limits shaped a few choices:

- Compute is serverless only.
- Few serving endpoints can be active at once. That timed-out prod deploy was trying to create a third one, so now only prod keeps an endpoint; staging creates one for its load test and CI deletes it afterwards.
- Monitoring reads the batch predictions table rather than a log of the endpoint's requests.

## What carries over

Swap the model and the rest stays the same. A PyTorch model is tracked and registered the same way. A survival model fits in a small custom class, and the gate checks a concordance index instead of AUC.

None of these pieces is hard on its own. MLOps is making them run together, every day, without anyone clicking. The [video](https://www.youtube.com/watch?v=MWecQK2ygQQ) walks through each of them, and the [repo](https://github.com/Athospd/churn-mlops-databricks) has all the code and every number above. It draws on my own study notes and my work on fraud models, plus [Databricks MLOps Stacks](https://github.com/databricks/mlops-stacks) and the [Databricks](https://docs.databricks.com/) and [MLflow](https://mlflow.org/docs/latest/) documentation.

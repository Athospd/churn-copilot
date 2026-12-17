"""Rebuild the churn features from the Online Retail II daily files, train the model, export what the API serves.

The SQL follows src/churn_sql.py in churn-mlops-databricks (same snapshots, features and 90-day label), run with DuckDB
instead of Spark. Outputs, in artifacts/ (baked into the image):
  model.txt          LightGBM booster
  features.parquet   one row per customer: the features at the latest snapshot (the "online store")
  meta.json          snapshot date, AUCs, row counts

  uv run --group train python train/export.py <folder with invoices_*.csv>
"""
import json
import pathlib
import sys

import duckdb
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

FEATURES = ["recency_days", "tenure_days", "orders_90d", "orders_365d", "spend_365d", "avg_basket_365d",
            "return_line_share_365d"]
OUT = pathlib.Path(__file__).parents[1] / "artifacts"

files = pathlib.Path(sys.argv[1]).as_posix()
db = duckdb.connect()
db.execute("SET threads = 1")  # parallel float sums change order run to run, and LightGBM's splits with them
db.execute(f"""
CREATE TABLE lines AS
SELECT *, starts_with(invoice, 'C') AS is_return, quantity * price AS amount FROM (
  SELECT DISTINCT "Invoice" AS invoice, CAST("Quantity" AS INT) AS quantity, "StockCode" AS stock_code,
         CAST("InvoiceDate" AS TIMESTAMP) AS invoice_ts, CAST("Price" AS DOUBLE) AS price,
         CAST(CAST("Customer ID" AS DOUBLE) AS INT) AS customer_id, "Country" AS country
  FROM read_csv('{files}/invoices_*.csv', all_varchar = true, header = true)
  WHERE "Customer ID" IS NOT NULL)""")
db.execute("""
CREATE TABLE snapshots AS
SELECT CAST(unnest(generate_series(date_trunc('month', min(invoice_ts)) + INTERVAL 3 MONTH,
                                   date_trunc('month', max(invoice_ts)), INTERVAL 1 MONTH)) AS DATE) AS snapshot_date
FROM lines""")
db.execute("""
CREATE TABLE features AS
SELECT l.customer_id, s.snapshot_date,
  datediff('day', max(CASE WHEN NOT is_return THEN invoice_ts END)::DATE, s.snapshot_date) AS recency_days,
  datediff('day', min(invoice_ts)::DATE, s.snapshot_date) AS tenure_days,
  count(DISTINCT CASE WHEN NOT is_return AND invoice_ts >= s.snapshot_date - INTERVAL 90 DAY THEN invoice END) AS orders_90d,
  count(DISTINCT CASE WHEN NOT is_return THEN invoice END) AS orders_365d,
  coalesce(sum(CASE WHEN NOT is_return THEN amount END), 0) AS spend_365d,
  coalesce(sum(CASE WHEN NOT is_return THEN amount END), 0)
    / greatest(count(DISTINCT CASE WHEN NOT is_return THEN invoice END), 1) AS avg_basket_365d,
  avg(CAST(is_return AS INT)) AS return_line_share_365d
FROM snapshots s JOIN lines l
  ON l.invoice_ts < s.snapshot_date AND l.invoice_ts >= s.snapshot_date - INTERVAL 365 DAY
GROUP BY l.customer_id, s.snapshot_date
HAVING max(CASE WHEN NOT is_return THEN invoice_ts END) IS NOT NULL""")
df = db.execute("""
SELECT f.*, CASE WHEN count(l.invoice) = 0 THEN 1 ELSE 0 END AS churn
FROM features f LEFT JOIN lines l
  ON l.customer_id = f.customer_id AND NOT l.is_return
 AND l.invoice_ts >= f.snapshot_date AND l.invoice_ts < f.snapshot_date + INTERVAL 90 DAY
WHERE f.snapshot_date + INTERVAL 90 DAY <= (SELECT max(invoice_ts) FROM lines)
GROUP BY ALL""").df()

# time split, as in train.py: validate on the last three labelled months
months = sorted(df.snapshot_date.unique())
train, valid = df[df.snapshot_date < months[-3]], df[df.snapshot_date >= months[-3]]
model = lgb.LGBMClassifier(random_state=42, verbose=-1).fit(train[FEATURES], train.churn)
auc = roc_auc_score(valid.churn, model.predict_proba(valid[FEATURES])[:, 1])
auc_recency = roc_auc_score(valid.churn, valid.recency_days)
assert auc > auc_recency, (auc, auc_recency)  # same floor as the promotion gate

# refit on every labelled month, serve the latest snapshot
final = lgb.LGBMClassifier(random_state=42, verbose=-1).fit(df[FEATURES], df.churn)
latest = db.execute("SELECT max(snapshot_date) FROM features").fetchone()[0]
online = db.execute(f"SELECT customer_id, {', '.join(FEATURES)} FROM features WHERE snapshot_date = DATE '{latest}'").df()
OUT.mkdir(exist_ok=True)
final.booster_.save_model(OUT / "model.txt")
online.to_parquet(OUT / "features.parquet", index=False)
meta = {"snapshot_date": str(latest), "n_train": len(train), "n_valid": len(valid), "valid_auc": round(auc, 4),
        "valid_auc_recency": round(auc_recency, 4), "n_customers_served": len(online)}
(OUT / "meta.json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))

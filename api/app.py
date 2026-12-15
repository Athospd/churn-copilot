"""The churn API: P(churn) for a customer, from the model and the features baked into the image."""
import json
import os
import pathlib
from contextlib import asynccontextmanager

import lightgbm as lgb
import pandas as pd
from fastapi import FastAPI, HTTPException

ART = pathlib.Path(os.environ.get("ARTIFACTS_DIR", "/app/artifacts"))
state = {}


@asynccontextmanager
async def lifespan(app):
    state["model"] = lgb.Booster(model_file=str(ART / "model.txt"))
    state["meta"] = json.loads((ART / "meta.json").read_text())
    state["features"] = pd.read_parquet(ART / "features.parquet").set_index("customer_id")
    yield


app = FastAPI(title="churn-copilot api", lifespan=lifespan)


@app.get("/healthz")  # liveness: the process answers
def healthz():
    return {"ok": True}


@app.get("/ready")  # readiness: the model and the features are loaded
def ready():
    if "features" not in state:
        raise HTTPException(503, "loading")
    return {"model_snapshot": state["meta"]["snapshot_date"], "customers": len(state["features"]),
            "pod": os.environ.get("HOSTNAME")}


@app.get("/predict/{customer_id}")
def predict(customer_id: int):
    feats = state["features"]
    if customer_id not in feats.index:
        raise HTTPException(404, f"no features for customer {customer_id}")
    row = feats.loc[[customer_id], state["model"].feature_name()]
    return {"customer_id": customer_id, "snapshot_date": state["meta"]["snapshot_date"],
            "p_churn": round(float(state["model"].predict(row)[0]), 4), "pod": os.environ.get("HOSTNAME")}

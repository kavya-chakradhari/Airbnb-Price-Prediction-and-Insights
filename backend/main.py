from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from backend.parsers import (
    extract_text_from_docx,
    extract_text_from_pdf,
    parse_listing_text,
)
from backend.schemas import FormPredictRequest, PredictionResponse, TextPredictRequest

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
PIPELINE_PATH = ARTIFACTS_DIR / "airbnb_pipeline.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
FRONTEND_HTML = ROOT_DIR / "frontend" / "index.html"

state: Dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not PIPELINE_PATH.exists() or not METADATA_PATH.exists():
        raise RuntimeError(
            f"Model artifacts not found in {ARTIFACTS_DIR}. Run `python -m ml.train_pipeline` first."
        )
    state["pipeline"] = joblib.load(PIPELINE_PATH)
    with open(METADATA_PATH, encoding="utf-8") as f:
        state["metadata"] = json.load(f)
    yield
    state.clear()


app = FastAPI(
    title="Airbnb Price Prediction & Insights",
    version="1.0.0",
    lifespan=lifespan,
)


def _run_prediction(features: Dict[str, Any]) -> tuple[float, float]:
    pipeline = state["pipeline"]
    df = pd.DataFrame([features])
    log_price = float(pipeline.predict(df)[0])
    price = round(float(np.exp(log_price)), 2)
    return price, round(log_price, 4)


@app.get("/", include_in_schema=False)
def serve_ui():
    return FileResponse(FRONTEND_HTML)


@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": "pipeline" in state}


@app.get("/api/metadata")
def get_metadata():
    return state["metadata"]


@app.post("/api/predict/form", response_model=PredictionResponse)
def predict_from_form(payload: FormPredictRequest):
    data = payload.model_dump()
    metadata = state["metadata"]
    city_geo = metadata.get("city_geo", {}).get(
        data["city"], {"latitude": 40.7128, "longitude": -74.006, "zipcode": "10001"}
    )
    imputed = []
    if data.get("latitude") is None:
        data["latitude"] = city_geo["latitude"]
        imputed.append("latitude")
    if data.get("longitude") is None:
        data["longitude"] = city_geo["longitude"]
        imputed.append("longitude")
    if not data.get("zipcode"):
        data["zipcode"] = city_geo["zipcode"]
        imputed.append("zipcode")

    price, log_price = _run_prediction(data)
    recognized = [k for k in data.keys() if k not in imputed]
    return PredictionResponse(
        predicted_price=price,
        log_price=log_price,
        source_type="form",
        features_used=data,
        recognized_fields=recognized,
        imputed_fields=imputed,
    )


@app.post("/api/predict/text", response_model=PredictionResponse)
def predict_from_text(payload: TextPredictRequest):
    features, recognized, imputed = parse_listing_text(payload.text, state["metadata"])
    price, log_price = _run_prediction(features)
    return PredictionResponse(
        predicted_price=price,
        log_price=log_price,
        source_type="text",
        features_used=features,
        recognized_fields=recognized,
        imputed_fields=imputed,
        extracted_text_preview=payload.text[:1000],
    )


@app.post("/api/predict/document", response_model=PredictionResponse)
async def predict_from_document(file: UploadFile = File(...)):
    filename = (file.filename or "").lower()
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if filename.endswith(".docx"):
        extracted_text = extract_text_from_docx(raw_bytes)
        source_type = "docx"
    elif filename.endswith(".pdf"):
        extracted_text = extract_text_from_pdf(raw_bytes)
        source_type = "pdf"
    elif filename.endswith(".txt"):
        extracted_text = raw_bytes.decode("utf-8", errors="ignore")
        source_type = "text"
    else:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload a .docx, .pdf, or .txt file.",
        )

    if not extracted_text.strip():
        raise HTTPException(
            status_code=422,
            detail="Could not extract readable text from the uploaded document.",
        )

    features, recognized, imputed = parse_listing_text(extracted_text, state["metadata"])
    price, log_price = _run_prediction(features)
    return PredictionResponse(
        predicted_price=price,
        log_price=log_price,
        source_type=source_type,
        features_used=features,
        recognized_fields=recognized,
        imputed_fields=imputed,
        extracted_text_preview=extracted_text[:1000],
    )

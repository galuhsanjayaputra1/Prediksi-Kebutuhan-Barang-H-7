"""API backend H+7. Run uvicorn api_h7:app --host 127.0.0.1 --port 8000."""
from functools import lru_cache
from pathlib import Path
import json
import joblib
import pandas as pd
from xgboost.core import XGBoostError
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import RedirectResponse, Response
from pydantic import BaseModel, Field, ConfigDict
from forecast_pipeline_h7 import FEATURES, predict_new, recommended_additional_stock

ROOT=Path(__file__).resolve().parent
MODEL=ROOT/"outputs"/"model_h7.joblib"
RF_FALLBACK=ROOT/"outputs"/"research_random_forest.joblib"
MAX_UPLOAD=30*1024*1024
app=FastAPI(title="Demand Forecast H+7 API",version="2.0")

@lru_cache(maxsize=2)
def _load(path:str,mtime:int):
    return joblib.load(path)  # trusted local artifact, never user-uploaded.

def model():
    if not MODEL.exists():
        raise HTTPException(503,"Model belum tersedia. Jalankan notebook sampai tahap 6.")
    try:
        return _load(str(MODEL),MODEL.stat().st_mtime_ns)
    except XGBoostError as exc:
        if not RF_FALLBACK.exists():
            raise HTTPException(503,"Model XGBoost rusak dan fallback Random Forest tidak tersedia.") from exc
        return {
            "pipeline":_load(str(RF_FALLBACK),RF_FALLBACK.stat().st_mtime_ns),
            "features":FEATURES,"name":"Random Forest","training_cutoff":"2015-12-31",
            "horizon":7,"origin_weekday":6,"min_history":56,"active_window":90,
            "validation_wape_pct":70.23360938248794,
            "test_wape_pct":72.31675032574309,
            "test_baseline_wape_pct":72.86474912008255,
            "fallback_from_corrupt_xgboost":True,
        }

@app.get("/health")
def health():
    return {"status":"ok","model_available":MODEL.exists(),"horizon":7}

@app.get("/predict",include_in_schema=False)
def predict_help():
    return RedirectResponse("/docs",status_code=307)

@app.get("/favicon.ico",include_in_schema=False)
def favicon():
    return Response(status_code=204)

@app.post("/predict")
def forecast(file:UploadFile=File(...),origin:str=Form(...),complete:bool=Form(...)):
    if not complete:
        raise HTTPException(400,"Konfirmasi bahwa riwayat lengkap sampai origin.")
    if not file.filename or not file.filename.lower().endswith((".zip",".csv")):
        raise HTTPException(400,"Unggah CSV atau ZIP.")
    payload=file.file.read(MAX_UPLOAD+1)
    if len(payload)>MAX_UPLOAD:
        raise HTTPException(413,"Ukuran file maksimum 30 MiB.")
    if not payload:
        raise HTTPException(400,"File kosong.")
    b=model()
    try:
        origin=pd.Timestamp(origin)
        if pd.isna(origin):
            raise ValueError("Origin tidak valid.")
        result,audit=predict_new(payload,b,origin)
    except (ValueError,TypeError,UnicodeError,KeyError,OverflowError) as exc:
        raise HTTPException(400,str(exc)) from exc
    return {"model":b["name"],"origin":str(origin.date()),"horizon":7,
            "eligible_pairs":len(result),"audit":audit,
            "validation_wape_pct":float(b["validation_wape_pct"]),
            "test_wape_pct":float(b["test_wape_pct"]),
            "test_baseline_wape_pct":float(b["test_baseline_wape_pct"]),
            "research_prototype":True,
            "data":json.loads(result.to_json(orient="records",date_format="iso"))}

class StockRequest(BaseModel):
    model_config=ConfigDict(allow_inf_nan=False,extra="forbid")
    demand:float=Field(ge=0)
    stock:float=Field(ge=0)
    incoming:float=Field(ge=0)
    safety:float=Field(ge=0)

@app.post("/recommend")
def recommend(req:StockRequest):
    try:
        units=recommended_additional_stock(req.demand,req.stock,req.incoming,req.safety)
    except ValueError as exc:
        raise HTTPException(400,str(exc)) from exc
    return {"recommended_additional_units":units,"assumption":"Barang masuk tiba tepat waktu; bukan prediksi stok aktual."}

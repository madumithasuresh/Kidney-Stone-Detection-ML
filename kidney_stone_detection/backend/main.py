from pathlib import Path
import json
import uuid
import base64

import cv2
import joblib
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.preprocessing import preprocess_image, extract_features, extract_features_from_image

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "kidney_stone_model.joblib"
METRICS = ROOT / "models" / "metrics.json"
UPLOADS = ROOT / "uploads"
UPLOADS.mkdir(exist_ok=True)

app = FastAPI(title="Kidney Stone Detection")

app.mount("/static", StaticFiles(directory=str(ROOT / "frontend")), name="static")

history = []

@app.get("/")
def home():
    return FileResponse(ROOT / "frontend" / "index.html")

@app.get("/api/status")
def status():
    return {
        "model_ready": MODEL.exists(),
        "metrics_ready": METRICS.exists()
    }

@app.get("/api/metrics")
def metrics():
    if not METRICS.exists():
        raise HTTPException(404, "Model metrics are not available. Train the model first.")
    return json.loads(METRICS.read_text())

@app.get("/api/history")
def get_history():
    return history[-30:][::-1]

@app.delete("/api/history")
def clear_history():
    history.clear()
    return {"ok": True}

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    if not MODEL.exists():
        raise HTTPException(
            503,
            "Model is not trained yet. Run: python backend/train.py"
        )

    content = await file.read()
    if not content:
        raise HTTPException(400, "Empty file.")

    arr = np.frombuffer(content, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Invalid image file.")

    processed, feature_vector = extract_features_from_image(img)
    features = feature_vector.reshape(1, -1)

    model = joblib.load(MODEL)
    pred = int(model.predict(features)[0])
    probs = model.predict_proba(features)[0]

    # Classes are expected to be 0=No Stone, 1=Stone.
    confidence = float(probs[pred])
    label = "Stone Detected" if pred == 1 else "No Stone Detected"

    token = uuid.uuid4().hex[:12]
    original_path = UPLOADS / f"{token}_original.jpg"
    enhanced_path = UPLOADS / f"{token}_processed.jpg"

    cv2.imwrite(str(original_path), img)
    cv2.imwrite(str(enhanced_path), processed)
    
    item = {
        "id": token,
        "filename": file.filename,
        "prediction": label,
        "confidence": round(confidence * 100, 2),
        "stone_probability": round(float(probs[1]) * 100, 2),
        "no_stone_probability": round(float(probs[0]) * 100, 2),
        "original_url": f"/uploads/{original_path.name}",
        "processed_url": f"/uploads/{enhanced_path.name}"
    }
    history.append(item)
    return item

app.mount("/uploads", StaticFiles(directory=str(UPLOADS)), name="uploads")

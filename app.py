# app.py
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import os

app = FastAPI(title="Ticket Classifier API")

MODEL_PATH = "models/ticket_classifier.joblib"
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run training first.")

vectorizer, model = joblib.load(MODEL_PATH)

class Ticket(BaseModel):
    text: str

@app.get("/")
def root():
    return {"status": "ok", "note": "POST /predict with {text}"}

@app.post("/predict")
def predict(ticket: Ticket):
    text = ticket.text
    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    # also provide a crude confidence via predict_proba if available
    out = {"prediction": pred}
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(vec)[0]
        idx = list(model.classes_).index(pred)
        out["confidence"] = float(probs[idx])
    return out

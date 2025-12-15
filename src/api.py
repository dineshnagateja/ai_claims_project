# src/api.py
from fastapi import FastAPI
from pydantic import BaseModel

from .inference_claim_state import ClaimStatePredictor
from .inference_next_best_action import NextBestActionPredictor

app = FastAPI(
    title="Claims State & Next Best Action API",
    version="0.1.0",
    description="Predicts claim state and recommends next best action from claim text."
)

# Load models at startup
claim_state_predictor = ClaimStatePredictor(model_dir="models/bert_claim_state")
next_best_action_predictor = NextBestActionPredictor(
    model_path="models/next_best_action/tfidf_logreg_next_best_action.joblib"
)

class ClaimInput(BaseModel):
    claim_text: str
    diagnosis_code: str | None = None
    procedure_code: str | None = None
    provider_type: str | None = None
    billed_amount: float | None = None

class PredictionOutput(BaseModel):
    claim_state: str
    claim_state_confidence: float
    next_best_action: str
    next_best_action_confidence: float | None = None

@app.get("/")
def read_root():
    return {"message": "Claims API is running. Use POST /predict."}

@app.post("/predict", response_model=PredictionOutput)
def predict_claim(input_data: ClaimInput):
    # Currently using only claim_text for both models
    state_result = claim_state_predictor.predict(input_data.claim_text)
    nba_result = next_best_action_predictor.predict(input_data.claim_text)

    return PredictionOutput(
        claim_state=state_result["predicted_state"],
        claim_state_confidence=state_result["confidence"],
        next_best_action=nba_result["next_best_action"],
        next_best_action_confidence=nba_result["confidence"],
    )
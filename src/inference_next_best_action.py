# src/inference_next_best_action.py
import joblib

class NextBestActionPredictor:
    def __init__(self, model_path="models/next_best_action/tfidf_logreg_next_best_action.joblib"):
        self.model = joblib.load(model_path)

    def predict(self, claim_text: str):
        action = self.model.predict([claim_text])[0]
        confidence = None
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba([claim_text])[0]
            confidence = float(max(probs))

        return {
            "next_best_action": action,
            "confidence": confidence
        }

if __name__ == "__main__":
    predictor = NextBestActionPredictor()

    example_text = (
        "Claim under review for cardiologist. Payer requested additional documentation "
        "for procedure 93000 and diagnosis I10."
    )
    result = predictor.predict(example_text)
    print(result)
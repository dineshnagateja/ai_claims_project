import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class ClaimStatePredictor:
    def __init__(self, model_dir="models/bert_claim_state", device=None):
        # Force local loading
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model.to(self.device)
        self.model.eval()

        # Get id2label and normalize to index->string if needed
        id2label = self.model.config.id2label

        # Debug print to understand structure
        print("Loaded id2label from config:", id2label)

        # Normalize to dict[int, str]
        if isinstance(id2label, dict):
            # keys may be strings or ints; convert to int keys
            self.id2label = {int(k): v for k, v in id2label.items()}
        else:
            # if for some reason it's not a dict, construct from num_labels
            num_labels = self.model.config.num_labels
            self.id2label = {i: str(i) for i in range(num_labels)}

        print("Normalized id2label:", self.id2label)

    def predict(self, claim_text: str):
        inputs = self.tokenizer(
            claim_text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=128
        )

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
            pred_id = torch.argmax(probs, dim=-1).item()
            confidence = probs[0, pred_id].item()

        # Now id2label keys are guaranteed to be ints
        pred_label = self.id2label[pred_id]

        return {
            "predicted_state": pred_label,
            "confidence": confidence
        }

if __name__ == "__main__":
    predictor = ClaimStatePredictor()

    example_text = (
        "Claim denied by payer for radiologist visit. Reason for denial: missing prior authorization. "
        "Diagnosis E11.9, procedure 70450."
    )
    result = predictor.predict(example_text)
    print(result)
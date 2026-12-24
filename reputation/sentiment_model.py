"""Loads the final fine-tuned XLM-RoBERTa and predicts sentiment (MI). Same cleaning and 30% rule as the project results."""
import os
import re
from pathlib import Path

from sentiment_alerts import NEG_THRESHOLD

LABELS = ["negative", "neutral", "positive"]
HERE = Path(__file__).resolve().parent


def model_dir():
    """The model (1.1 GB) is not on GitHub. Put the folder xlmr_final in a folder called models, or set SENTIMENT_MODEL."""
    places = [os.environ.get("SENTIMENT_MODEL"), *(p / "models" / "xlmr_final" for p in list(HERE.parents)[:2] + [HERE])]
    return next((Path(p) for p in places if p and (Path(p) / "model.safetensors").exists()), None)


def clean_light(t):
    t = re.sub(r"http\S+|www\.\S+", "http", str(t))
    t = re.sub(r"@\w+", "@user", t)
    return re.sub(r"\s+", " ", t).strip()


def final_label(probs):
    """probs = [negative, neutral, positive]"""
    return "negative" if round(float(probs[0]), 3) >= NEG_THRESHOLD else LABELS[int(max(range(3), key=lambda i: probs[i]))]


class SentimentModel:
    def __init__(self, path):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()

    def predict(self, texts):
        import torch
        enc = self.tokenizer([clean_light(t) for t in texts], truncation=True, max_length=160, padding=True, return_tensors="pt")
        with torch.no_grad():
            return torch.softmax(self.model(**enc).logits.float(), -1).numpy()

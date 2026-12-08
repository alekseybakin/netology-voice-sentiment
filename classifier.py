"""Загрузка доверенного экспорта и инференс текстового классификатора."""

import json
from pathlib import Path

import joblib


class Classifier:
    def __init__(self, metadata, model, encoder=None):
        self.metadata = metadata
        self.model = model
        self.encoder = encoder

    def predict(self, text: str) -> int:
        kind = self.metadata["model"]
        if kind == "logreg":
            return int(self.model.predict([text])[0])
        import torch

        max_length = self.metadata["max_length"]
        with torch.inference_mode():
            if kind == "cnn":
                from models import encode_cnn

                logits = self.model(encode_cnn([text], self.encoder, max_length))
            else:
                batch = self.encoder(
                    text, return_tensors="pt", truncation=True, max_length=max_length
                )
                logits = self.model(**batch).logits
        return int(logits.argmax(dim=1).item())


def load_classifier(path: Path) -> Classifier:
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    kind = metadata["model"]
    if kind == "logreg":
        return Classifier(metadata, joblib.load(path / "model.joblib"))
    if kind == "cnn":
        import torch

        from models import TextCNN

        vocab = json.loads((path / "vocab.json").read_text(encoding="utf-8"))
        net = TextCNN(len(vocab) + 2, len(metadata["labels"]))
        net.load_state_dict(torch.load(path / "model.pt", map_location="cpu", weights_only=True))
        return Classifier(metadata, net.eval(), vocab)
    if kind == "transformer":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        return Classifier(
            metadata,
            AutoModelForSequenceClassification.from_pretrained(
                path / "transformer", local_files_only=True
            ).eval(),
            AutoTokenizer.from_pretrained(path / "transformer", local_files_only=True),
        )
    raise ValueError(f"Неизвестный тип модели: {kind}")

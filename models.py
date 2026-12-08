"""Общие определения моделей для эксперимента и сервера."""

from collections import Counter
from pathlib import Path
import json
import re

import joblib
import torch
from torch import nn
from torch.nn import functional as F

TOKENS = re.compile(r"[^\W_]+|[^\w\s]", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return TOKENS.findall(text.casefold())


def vocabulary(train_texts, max_size: int = 30_000) -> dict[str, int]:
    counts = Counter(token for text in train_texts for token in tokenize(text))
    return {token: index for index, (token, _) in enumerate(counts.most_common(max_size), 2)}


def encode_cnn(texts, vocab, max_length: int):
    ids = torch.zeros((len(texts), max_length), dtype=torch.long)
    for row, text in enumerate(texts):
        tokens = [vocab.get(token, 1) for token in tokenize(text)[:max_length]]
        if tokens:
            ids[row, :len(tokens)] = torch.tensor(tokens)
    return ids


class TextCNN(nn.Module):
    def __init__(self, vocab_size: int, n_classes: int, embedding: int = 64, channels: int = 64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(embedding, channels, kernel_size=kernel, padding=kernel // 2)
            for kernel in (1, 3, 5)
        ])
        self.head = nn.Sequential(nn.Dropout(0.35), nn.Linear(channels * 3, n_classes))

    def forward(self, ids):
        mask = ids.ne(0).unsqueeze(1)
        features = self.embedding(ids).transpose(1, 2)
        pooled = []
        for conv in self.convs:
            scores = F.relu(conv(features)).masked_fill(~mask, -torch.inf).amax(dim=2)
            pooled.append(torch.where(mask.any(dim=2), scores, 0.0))
        return self.head(torch.cat(pooled, dim=1))


class Classifier:
    def __init__(self, metadata, model, encoder=None):
        self.metadata = metadata
        self.model = model
        self.encoder = encoder

    def predict(self, text: str) -> int:
        kind = self.metadata["model"]
        if kind == "logreg":
            return int(self.model.predict([text])[0])
        max_length = self.metadata["max_length"]
        with torch.inference_mode():
            if kind == "cnn":
                logits = self.model(encode_cnn([text], self.encoder, max_length))
            else:
                batch = self.encoder(text, return_tensors="pt", truncation=True, max_length=max_length)
                logits = self.model(**batch).logits
        return int(logits.argmax(dim=1).item())


def load_classifier(path: Path) -> Classifier:
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    kind = metadata["model"]
    if kind == "logreg":
        return Classifier(metadata, joblib.load(path / "model.joblib"))
    if kind == "cnn":
        vocab = json.loads((path / "vocab.json").read_text(encoding="utf-8"))
        net = TextCNN(len(vocab) + 2, len(metadata["labels"]))
        net.load_state_dict(torch.load(path / "model.pt", map_location="cpu", weights_only=True))
        return Classifier(metadata, net.eval(), vocab)
    if kind == "transformer":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        return Classifier(
            metadata,
            AutoModelForSequenceClassification.from_pretrained(path / "transformer", local_files_only=True).eval(),
            AutoTokenizer.from_pretrained(path / "transformer", local_files_only=True),
        )
    raise ValueError(f"Неизвестный тип модели: {kind}")

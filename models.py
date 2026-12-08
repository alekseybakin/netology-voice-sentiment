"""TextCNN и обработка текста для экспериментов с нейросетями."""

import re
from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F

from classifier import Classifier as Classifier
from classifier import load_classifier as load_classifier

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
            ids[row, : len(tokens)] = torch.tensor(tokens)
    return ids


class TextCNN(nn.Module):
    def __init__(self, vocab_size: int, n_classes: int, embedding: int = 64, channels: int = 64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding, padding_idx=0)
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(embedding, channels, kernel_size=kernel, padding=kernel // 2)
                for kernel in (1, 3, 5)
            ]
        )
        self.head = nn.Sequential(nn.Dropout(0.35), nn.Linear(channels * 3, n_classes))

    def forward(self, ids):
        mask = ids.ne(0).unsqueeze(1)
        features = self.embedding(ids).transpose(1, 2)
        pooled = []
        for conv in self.convs:
            scores = F.relu(conv(features)).masked_fill(~mask, -torch.inf).amax(dim=2)
            pooled.append(torch.where(mask.any(dim=2), scores, 0.0))
        return self.head(torch.cat(pooled, dim=1))

"""Metrics, bag-of-words baseline, and attention inspection."""
from __future__ import annotations

import numpy as np

from .data import TOPICS, Vocabulary
from .model import TransformerClassifier, softmax


def per_class_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        topic: round(float((y_pred[y_true == i] == i).mean()), 4)
        for i, topic in enumerate(TOPICS)
    }


class BagOfWordsBaseline:
    """Multinomial logistic regression on token counts."""

    def __init__(self, vocab: Vocabulary, n_classes: int = 4) -> None:
        self.vocab = vocab
        self.n_classes = n_classes
        self.w: np.ndarray | None = None
        self.b: np.ndarray | None = None

    def _counts(self, docs: list[list[str]]) -> np.ndarray:
        X = np.zeros((len(docs), len(self.vocab)))
        for i, doc in enumerate(docs):
            for tok in doc:
                X[i, self.vocab.token_to_id.get(tok, 1)] += 1
        return X

    def fit(self, docs: list[list[str]], y: np.ndarray, epochs: int = 300,
            lr: float = 0.5) -> "BagOfWordsBaseline":
        X = self._counts(docs)
        X = X / np.maximum(X.sum(axis=1, keepdims=True), 1)
        rng = np.random.default_rng(0)
        self.w = rng.normal(0, 0.01, size=(X.shape[1], self.n_classes))
        self.b = np.zeros(self.n_classes)
        one_hot = np.eye(self.n_classes)[y]
        for _ in range(epochs):
            probs = softmax(X @ self.w + self.b, axis=1)
            grad = (probs - one_hot) / len(y)
            self.w -= lr * (X.T @ grad + 1e-4 * self.w)
            self.b -= lr * grad.sum(axis=0)
        return self

    def accuracy(self, docs: list[list[str]], y: np.ndarray) -> float:
        X = self._counts(docs)
        X = X / np.maximum(X.sum(axis=1, keepdims=True), 1)
        preds = (X @ self.w + self.b).argmax(axis=1)  # type: ignore[operator]
        return float((preds == y).mean())


def top_attended_pairs(
    model: TransformerClassifier,
    vocab: Vocabulary,
    document: list[str],
    top_n: int = 5,
) -> list[dict]:
    """Strongest [CLS]-to-token attention links in the final layer.

    With random-init weights these links carry no linguistic meaning;
    the function exists to demonstrate how attention would be
    inspected in a trained model, and the README says so.
    """
    ids, mask = vocab.encode_batch([document])
    _, all_weights = model.encode(ids, mask)
    final = all_weights[-1][0]              # (heads, T, T)
    cls_attention = final.mean(axis=0)[0]   # [CLS] row, averaged heads
    tokens = ["[CLS]"] + document
    order = np.argsort(-cls_attention)[:top_n]
    return [
        {"token": tokens[i], "attention_from_cls": round(float(cls_attention[i]), 4)}
        for i in order
    ]

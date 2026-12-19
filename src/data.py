"""Synthetic topic-classification texts.

Each document mixes topic keywords (sports / technology / cooking /
finance) with shared filler words, in loose template sentences.
Topic vocabularies are disjoint, so the task is easy by design --
the point is to exercise the transformer encoder mechanics
(embeddings, attention, pooling) end-to-end, not to benchmark
text classification.  Real BERT fine-tuning uses a pretrained
checkpoint and a real labelled corpus (see README).
"""
from __future__ import annotations

import numpy as np

TOPICS = ["sports", "technology", "cooking", "finance"]

TOPIC_WORDS = {
    "sports": ["goal", "match", "player", "league", "tournament",
               "coach", "stadium", "score", "championship", "athlete"],
    "technology": ["software", "computer", "algorithm", "data", "server",
                   "code", "network", "device", "program", "database"],
    "cooking": ["recipe", "oven", "flavour", "ingredients", "chef",
                "bake", "sauce", "kitchen", "taste", "dish"],
    "finance": ["market", "stocks", "investment", "bank", "profit",
                "shares", "economy", "trading", "budget", "revenue"],
}

FILLER = ["the", "a", "new", "report", "about", "and", "with", "for",
          "this", "week", "people", "said", "more", "after", "today"]


def _make_document(rng: np.random.Generator, topic: str) -> list[str]:
    keywords = TOPIC_WORDS[topic]
    n_tokens = int(rng.integers(8, 15))
    tokens = []
    for _ in range(n_tokens):
        if rng.random() < 0.55:
            tokens.append(str(rng.choice(keywords)))
        else:
            tokens.append(str(rng.choice(FILLER)))
    return tokens


def generate_documents(
    n_per_class: int = 500, seed: int = 42
) -> tuple[list[list[str]], np.ndarray]:
    rng = np.random.default_rng(seed)
    docs, labels = [], []
    for label, topic in enumerate(TOPICS):
        for _ in range(n_per_class):
            docs.append(_make_document(rng, topic))
            labels.append(label)
    order = rng.permutation(len(labels))
    return [docs[i] for i in order], np.array(labels)[order]


class Vocabulary:
    """Word-level vocab with [PAD]=0, [UNK]=1, [CLS]=2 (BERT-style)."""

    def __init__(self, documents: list[list[str]]) -> None:
        tokens = sorted({tok for doc in documents for tok in doc})
        self.token_to_id = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2}
        self.token_to_id.update({tok: i + 3 for i, tok in enumerate(tokens)})
        self.id_to_token = {i: t for t, i in self.token_to_id.items()}

    def __len__(self) -> int:
        return len(self.token_to_id)

    def encode_batch(
        self, documents: list[list[str]]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Prepend [CLS], pad with [PAD]; return ids and attention mask."""
        encoded = [[2] + [self.token_to_id.get(t, 1) for t in doc]
                   for doc in documents]
        max_len = max(len(e) for e in encoded)
        ids = np.zeros((len(encoded), max_len), dtype=int)
        mask = np.zeros((len(encoded), max_len), dtype=float)
        for i, e in enumerate(encoded):
            ids[i, : len(e)] = e
            mask[i, : len(e)] = 1.0
        return ids, mask


def train_test_split(
    docs: list[list[str]],
    labels: np.ndarray,
    test_fraction: float = 0.25,
    seed: int = 3,
) -> tuple[list[list[str]], np.ndarray, list[list[str]], np.ndarray]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(labels))
    n_test = int(len(labels) * test_fraction)
    test_idx, train_idx = order[:n_test], order[n_test:]
    return (
        [docs[i] for i in train_idx], labels[train_idx],
        [docs[i] for i in test_idx], labels[test_idx],
    )

"""Transformer encoder from scratch in numpy (BERT architecture).

Implemented faithfully: token + sinusoidal positional embeddings,
multi-head scaled dot-product self-attention with padding mask,
residual connections, layer normalisation, position-wise feed-forward
network, and mean pooling + a linear classifier head.

What is *not* BERT: the encoder weights are randomly initialised and
frozen -- there is no masked-language-model pretraining on a large
corpus, which is where BERT's power comes from.  Only the classifier
head is trained (a linear probe on random-init contextual features),
and the README states this plainly.  src/finetune_hf.py shows the
real HuggingFace fine-tuning route (guarded, not run here).
"""
from __future__ import annotations

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - x.max(axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=axis, keepdims=True)


def sinusoidal_positions(max_len: int, d_model: int) -> np.ndarray:
    """Classic Vaswani et al. positional encoding table."""
    positions = np.arange(max_len)[:, None]
    div = np.exp(np.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
    table = np.zeros((max_len, d_model))
    table[:, 0::2] = np.sin(positions * div)
    table[:, 1::2] = np.cos(positions * div[: table[:, 1::2].shape[1]])
    return table


def scaled_dot_product_attention(
    Q: np.ndarray, K: np.ndarray, V: np.ndarray, mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) V, with pad masking."""
    d_k = Q.shape[-1]
    scores = Q @ K.transpose(0, 1, 3, 2) / np.sqrt(d_k)  # (N, heads, T, T)
    if mask is not None:
        scores = scores + (1.0 - mask[:, None, None, :]) * -1e9
    weights = softmax(scores, axis=-1)
    return weights @ V, weights


def layer_norm(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)


class EncoderLayer:
    """One transformer encoder block with random-init frozen weights."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int,
                 rng: np.random.Generator) -> None:
        assert d_model % n_heads == 0
        self.d_model, self.n_heads = d_model, n_heads
        self.d_head = d_model // n_heads
        scale = 1.0 / np.sqrt(d_model)
        w = lambda a, b: rng.normal(0, scale, size=(a, b))  # noqa: E731
        self.Wq, self.Wk, self.Wv, self.Wo = (w(d_model, d_model) for _ in range(4))
        self.W1, self.b1 = w(d_model, d_ff), np.zeros(d_ff)
        self.W2, self.b2 = rng.normal(0, 1 / np.sqrt(d_ff), (d_ff, d_model)), np.zeros(d_model)

    def _split_heads(self, x: np.ndarray) -> np.ndarray:
        n, t, _ = x.shape
        return x.reshape(n, t, self.n_heads, self.d_head).transpose(0, 2, 1, 3)

    def forward(
        self, x: np.ndarray, mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        Q = self._split_heads(x @ self.Wq)
        K = self._split_heads(x @ self.Wk)
        V = self._split_heads(x @ self.Wv)
        attended, weights = scaled_dot_product_attention(Q, K, V, mask)
        n, t, _ = x.shape
        concat = attended.transpose(0, 2, 1, 3).reshape(n, t, self.d_model)
        x = layer_norm(x + concat @ self.Wo)                    # residual + norm
        ff = np.maximum(x @ self.W1 + self.b1, 0.0) @ self.W2 + self.b2
        x = layer_norm(x + ff)                                  # residual + norm
        return x, weights


class TransformerClassifier:
    """Random-init encoder (frozen) + trained linear classifier head."""

    def __init__(
        self,
        vocab_size: int,
        n_classes: int = 4,
        d_model: int = 32,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 64,
        max_len: int = 32,
        seed: int = 0,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.d_model = d_model
        self.n_classes = n_classes
        self.token_embedding = rng.normal(0, 0.5, size=(vocab_size, d_model))
        self.position_table = sinusoidal_positions(max_len, d_model)
        self.layers = [
            EncoderLayer(d_model, n_heads, d_ff, rng) for _ in range(n_layers)
        ]
        self.head_w: np.ndarray | None = None
        self.head_b: np.ndarray | None = None
        self.loss_history: list[float] = []

    def encode(
        self, ids: np.ndarray, mask: np.ndarray
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """Return pooled document vectors and per-layer attention weights."""
        x = self.token_embedding[ids] + self.position_table[: ids.shape[1]]
        all_weights = []
        for layer in self.layers:
            x, weights = layer.forward(x, mask)
            all_weights.append(weights)
        # Masked mean pooling over real tokens (incl. [CLS]).
        pooled = (x * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        return pooled, all_weights

    def fit_head(
        self, ids: np.ndarray, mask: np.ndarray, y: np.ndarray,
        epochs: int = 300, lr: float = 0.5, l2: float = 1e-4,
    ) -> "TransformerClassifier":
        feats, _ = self.encode(ids, mask)
        mean, std = feats.mean(axis=0), feats.std(axis=0) + 1e-8
        Z = (feats - mean) / std
        rng = np.random.default_rng(0)
        W = rng.normal(0, 0.01, size=(self.d_model, self.n_classes))
        b = np.zeros(self.n_classes)
        one_hot = np.eye(self.n_classes)[y]
        self.loss_history = []
        for _ in range(epochs):
            probs = softmax(Z @ W + b, axis=1)
            self.loss_history.append(
                float(-np.log(probs[np.arange(len(y)), y] + 1e-12).mean())
            )
            grad = (probs - one_hot) / len(y)
            W -= lr * (Z.T @ grad + l2 * W)
            b -= lr * grad.sum(axis=0)
        self.head_w = W / std[:, None]
        self.head_b = b - (mean / std) @ W
        return self

    def predict(self, ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
        feats, _ = self.encode(ids, mask)
        return (feats @ self.head_w + self.head_b).argmax(axis=1)  # type: ignore[operator]

    def accuracy(self, ids: np.ndarray, mask: np.ndarray, y: np.ndarray) -> float:
        return float((self.predict(ids, mask) == y).mean())

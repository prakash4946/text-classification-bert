"""Train the classifier head on encoder features; write results.json.

Reminder: the encoder is random-init and frozen (no pretraining);
only the linear head is trained.  See README.md.
"""
from __future__ import annotations

import json
from pathlib import Path

from src.data import TOPICS, Vocabulary, generate_documents, train_test_split
from src.evaluate import BagOfWordsBaseline, per_class_accuracy, top_attended_pairs
from src.model import TransformerClassifier

EXAMPLE_DOC = "the chef shared a new recipe with sauce and flavour".split()


def main() -> dict:
    docs, labels = generate_documents(n_per_class=500, seed=42)
    train_docs, y_train, test_docs, y_test = train_test_split(docs, labels)
    # Vocabulary from the training split only (no test-set leakage).
    vocab = Vocabulary(train_docs)
    train_ids, train_mask = vocab.encode_batch(train_docs)
    test_ids, test_mask = vocab.encode_batch(test_docs)

    model = TransformerClassifier(len(vocab), d_model=64).fit_head(
        train_ids, train_mask, y_train
    )
    test_pred = model.predict(test_ids, test_mask)
    baseline = BagOfWordsBaseline(vocab).fit(train_docs, y_train)

    example_ids, example_mask = vocab.encode_batch([EXAMPLE_DOC])
    example_pred = TOPICS[int(model.predict(example_ids, example_mask)[0])]

    results = {
        "data": "synthetic topic documents (sports/technology/cooking/finance), seed=42",
        "vocab_size": len(vocab),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "model": (
            "transformer encoder from scratch (d_model=64, 4 heads, 2 layers), "
            "RANDOM-INIT FROZEN encoder (no pretraining), linear head trained"
        ),
        "encoder_head_test_accuracy": round(
            float((test_pred == y_test).mean()), 4
        ),
        "per_class_accuracy": per_class_accuracy(y_test, test_pred),
        "bag_of_words_baseline_test_accuracy": round(
            baseline.accuracy(test_docs, y_test), 4
        ),
        "final_training_loss": round(model.loss_history[-1], 4),
        "example_document": " ".join(EXAMPLE_DOC),
        "example_prediction": example_pred,
        "example_cls_attention_top_tokens": top_attended_pairs(
            model, vocab, EXAMPLE_DOC
        ),
        "note": (
            "NOT pretrained BERT; no BERT accuracy claimed. "
            "src/finetune_hf.py is optional and was NOT run."
        ),
    }
    Path("results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()

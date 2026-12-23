"""OPTIONAL real BERT fine-tuning with HuggingFace -- NOT run here.

Neither `transformers` nor `torch` is installed in this environment,
and no pretrained checkpoint was downloaded, so this file is guarded
and importing it is always safe.  It sketches what genuine BERT
fine-tuning requires:

  1. a pretrained checkpoint (e.g. bert-base-uncased, ~110M params,
     pretrained with masked-language modelling on a large corpus),
  2. its WordPiece tokenizer,
  3. a real labelled dataset,
  4. torch + ideally a GPU, training all encoder weights (not just
     a head) for a few epochs at a small learning rate (~2e-5).

No result in this repository comes from this file, and no pretrained
BERT accuracy is claimed anywhere in the project.
"""
from __future__ import annotations

try:
    import torch  # noqa: F401
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    HAS_HF = True
except ImportError:  # pragma: no cover - not installed in this env
    HAS_HF = False


def finetune_bert(
    train_texts: list[str],
    train_labels: list[int],
    checkpoint: str = "bert-base-uncased",
    *,
    revision: str,
    epochs: int = 3,
    learning_rate: float = 2e-5,
) -> None:
    """Fine-tune a pretrained BERT checkpoint (requires transformers+torch).

    ``revision`` is required and must pin an immutable commit SHA: an
    unpinned checkpoint can change (or be compromised) upstream, and
    ``trust_remote_code`` stays off so loading never executes repo code.
    """
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("revision must be a non-empty pinned commit SHA")
    if not HAS_HF:
        raise ImportError(
            "transformers/torch are not installed; this optional script "
            "was not run. Install them (ideally with GPU access) and "
            "supply a real labelled dataset to fine-tune BERT."
        )
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, revision=revision, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, num_labels=len(set(train_labels)),
        revision=revision, trust_remote_code=False,
    )
    encodings = tokenizer(
        train_texts, truncation=True, padding=True, return_tensors="pt"
    )
    labels = torch.tensor(train_labels)
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    model.train()
    for _epoch in range(epochs):
        optimiser.zero_grad()
        outputs = model(**encodings, labels=labels)
        outputs.loss.backward()
        optimiser.step()
    # A production version would add batching, a validation split,
    # early stopping, and checkpoint saving via transformers.Trainer.

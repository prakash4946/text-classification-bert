# Text Classification — Transformer Encoder from Scratch

A BERT-style transformer encoder implemented in numpy — token +
positional embeddings, multi-head self-attention, residual
connections, layer normalisation, feed-forward blocks, pooling and a
classifier head — applied to synthetic topic classification.

> **This is not pretrained BERT, and no BERT accuracy is claimed.**
> The encoder weights are randomly initialised and frozen; there is
> no masked-language-model pretraining, which is where BERT's power
> comes from. Only the linear classifier head is trained (a linear
> probe on random-init contextual features). This project
> demonstrates the architecture's mechanics faithfully; it does not
> reproduce BERT's results.

## Problem

Classify short documents into topics (sports / technology / cooking /
finance), exercising the full encoder stack end-to-end: embeddings,
masked multi-head attention, pooling, and a classification head.

## Approach

- **Data (synthetic, honestly labelled):** 2,000 documents mixing
  topic keywords with shared filler words; vocabulary 58 words,
  with BERT-style `[PAD]`/`[UNK]`/`[CLS]` special tokens.
- **Model:** d_model 64, 4 attention heads, 2 encoder layers,
  position-wise feed-forward blocks, sinusoidal positional
  encodings, padding-masked scaled dot-product attention, masked
  mean pooling, softmax head trained by gradient descent. Encoder
  frozen (random init).
- **Baseline:** bag-of-words logistic regression. Topic vocabularies
  are disjoint in this synthetic data, so BoW is expected to be
  near-perfect — it is included to keep the encoder result honest.
- **Real BERT route:** `src/finetune_hf.py` sketches genuine
  HuggingFace fine-tuning, guarded by try/except. **It was not run**
  (neither `transformers` nor `torch` is installed here, and no
  pretrained checkpoint was downloaded).

## How to run

```bash
pip install -r requirements.txt
python3 train.py                          # writes results.json
python3 -m unittest discover -s tests
```

## Results (actual run, seed 42 — see `results.json`)

| Model | Test accuracy (500 documents) |
|---|---|
| Transformer encoder (random-init, frozen) + trained head | **0.986** |
| Bag-of-words baseline | 1.000 |

Per-class encoder accuracy: sports 1.000, technology 0.977, cooking
0.992, finance 0.976. The example document "the chef shared a new
recipe with sauce and flavour" is classified as cooking. Note the
bag-of-words baseline *beats* the encoder here: with disjoint topic
vocabularies, token counts already contain the full signal, and the
random-init encoder only adds noise. Attention weights from random
weights (also in `results.json`) carry no linguistic meaning and are
shown only to demonstrate how they would be inspected.

## What real BERT fine-tuning requires

1. A pretrained checkpoint (e.g. `bert-base-uncased`, ~110M
   parameters, pretrained with masked-language modelling + next-
   sentence prediction on a large corpus) — this pretraining is the
   essential ingredient missing here.
2. Its WordPiece tokenizer and vocabulary.
3. A real labelled dataset (e.g. AG News, SST-2, IMDB).
4. PyTorch + `transformers`, ideally a GPU, fine-tuning *all*
   encoder weights for a few epochs at a small learning rate
   (~2e-5) with validation-based early stopping.

## Limitations

- Random-init frozen encoder: features are contextual mixtures of
  random embeddings, not learned language representations.
- Synthetic documents with disjoint topic vocabularies make the task
  far easier than real text classification; word-level tokenisation
  with a 58-word vocabulary does not handle unseen words beyond
  `[UNK]`.
- No pretraining, no fine-tuning of encoder weights, single seed.

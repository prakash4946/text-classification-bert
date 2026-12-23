import unittest

import numpy as np

from src.data import Vocabulary, generate_documents, train_test_split
from src.finetune_hf import HAS_HF
from src.model import (
    TransformerClassifier,
    layer_norm,
    scaled_dot_product_attention,
    sinusoidal_positions,
    softmax,
)


class TestComponents(unittest.TestCase):
    def test_softmax_sums_to_one(self):
        probs = softmax(np.random.default_rng(0).normal(size=(3, 5)), axis=1)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-10)

    def test_positional_encoding_shape_and_first_row(self):
        table = sinusoidal_positions(16, 32)
        self.assertEqual(table.shape, (16, 32))
        # Position 0: sin(0)=0 on even dims, cos(0)=1 on odd dims.
        np.testing.assert_allclose(table[0, 0::2], 0.0, atol=1e-12)
        np.testing.assert_allclose(table[0, 1::2], 1.0, atol=1e-12)

    def test_attention_weights_sum_to_one_and_mask_padding(self):
        rng = np.random.default_rng(0)
        Q, K, V = (rng.normal(size=(2, 4, 6, 8)) for _ in range(3))
        mask = np.array([[1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0]], dtype=float)
        out, weights = scaled_dot_product_attention(Q, K, V, mask)
        self.assertEqual(out.shape, (2, 4, 6, 8))
        np.testing.assert_allclose(weights.sum(axis=-1), 1.0, atol=1e-9)
        # No attention mass on padded positions.
        self.assertLess(weights[0, :, :, 4:].max(), 1e-6)
        self.assertLess(weights[1, :, :, 3:].max(), 1e-6)

    def test_layer_norm_standardises(self):
        x = np.random.default_rng(1).normal(5, 3, size=(4, 32))
        y = layer_norm(x)
        np.testing.assert_allclose(y.mean(axis=-1), 0.0, atol=1e-9)
        np.testing.assert_allclose(y.var(axis=-1), 1.0, atol=1e-4)


class TestClassifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        docs, labels = generate_documents(n_per_class=250, seed=5)
        train_docs, cls.y_train, test_docs, cls.y_test = train_test_split(docs, labels)
        cls.vocab = Vocabulary(train_docs)
        train_ids, train_mask = cls.vocab.encode_batch(train_docs)
        cls.test_ids, cls.test_mask = cls.vocab.encode_batch(test_docs)
        cls.model = TransformerClassifier(len(cls.vocab)).fit_head(
            train_ids, train_mask, cls.y_train, epochs=200
        )

    def test_cls_token_prepended(self):
        ids, mask = self.vocab.encode_batch([["goal", "match"]])
        self.assertEqual(ids[0, 0], 2)  # [CLS]
        self.assertEqual(mask.sum(), 3)

    def test_pooled_feature_shape(self):
        pooled, weights = self.model.encode(self.test_ids[:4], self.test_mask[:4])
        self.assertEqual(pooled.shape, (4, 32))
        self.assertEqual(len(weights), 2)  # two encoder layers

    def test_accuracy_well_above_chance(self):
        acc = self.model.accuracy(self.test_ids, self.test_mask, self.y_test)
        self.assertGreater(acc, 0.80)

    def test_loss_decreases(self):
        self.assertLess(self.model.loss_history[-1], self.model.loss_history[0])

    def test_hf_module_import_is_safe(self):
        self.assertIsInstance(HAS_HF, bool)



class TestSecurityBounds(unittest.TestCase):
    def test_finetune_requires_pinned_revision(self):
        import inspect
        from src.finetune_hf import finetune_bert
        param = inspect.signature(finetune_bert).parameters["revision"]
        self.assertIs(param.default, inspect.Parameter.empty)
        with self.assertRaises(TypeError):
            finetune_bert(["x"], [0])  # type: ignore[call-arg]
        with self.assertRaises(ValueError):
            finetune_bert(["x"], [0], revision="  ")

    def test_finetune_disables_remote_code(self):
        from pathlib import Path
        source = Path("src/finetune_hf.py").read_text()
        self.assertGreaterEqual(source.count("trust_remote_code=False"), 2)
        self.assertGreaterEqual(source.count("revision=revision"), 2)

    def test_vocabulary_built_from_train_only(self):
        from pathlib import Path
        self.assertIn("Vocabulary(train_docs)", Path("train.py").read_text())
        vocab = Vocabulary([["goal", "match"]])
        self.assertNotIn("testonlytoken", vocab.token_to_id)
        ids, _ = vocab.encode_batch([["testonlytoken"]])
        self.assertEqual(ids[0, 1], 1)  # [UNK]

if __name__ == "__main__":
    unittest.main()

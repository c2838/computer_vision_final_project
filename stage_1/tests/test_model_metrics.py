import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model import ScratchCNN
from src.metrics import classification_metrics


class ModelAndMetricTests(unittest.TestCase):
    def test_cnn_shape_and_dropout(self):
        base = ScratchCNN(dropout=False)
        improved = ScratchCNN(dropout=True)
        self.assertEqual(tuple(base(torch.zeros(2, 1, 200, 200)).shape), (2, 6))
        self.assertEqual(tuple(improved(torch.zeros(2, 1, 200, 200)).shape), (2, 6))
        self.assertFalse(any(isinstance(m, torch.nn.Dropout) for m in base.modules()))
        self.assertEqual([m.p for m in improved.modules() if isinstance(m, torch.nn.Dropout)], [0.3])
        self.assertEqual(sum(p.numel() for p in base.parameters()),
                         sum(p.numel() for p in improved.parameters()))

    def test_metrics_use_macro_average_and_fixed_six_classes(self):
        result = classification_metrics([0, 1, 2, 3, 4, 5], [0, 0, 2, 3, 4, 5])
        self.assertEqual(result["samples"], 6)
        self.assertEqual(len(result["confusion_matrix"]), 6)
        self.assertAlmostEqual(result["accuracy"], 5 / 6)
        self.assertAlmostEqual(result["macro_recall"], 5 / 6)


if __name__ == "__main__":
    unittest.main()

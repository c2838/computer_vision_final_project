import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model import ScratchCNN
from src.train import EXPERIMENTS, better_checkpoint, save_checkpoint
from src.evaluate import load_checkpoint


class TrainingContractTests(unittest.TestCase):
    def test_ablation_switches(self):
        self.assertEqual(EXPERIMENTS, {
            "S1-E1": (False, False),
            "S1-E2": (True, False),
            "S1-E3": (False, True),
            "S1-E4": (True, True),
        })

    def test_earlier_epoch_wins_tie(self):
        self.assertTrue(better_checkpoint(0.5, 1, -1, -1))
        self.assertFalse(better_checkpoint(0.5, 2, 0.5, 1))
        self.assertTrue(better_checkpoint(0.6, 3, 0.5, 1))

    def test_checkpoint_reload_is_exact(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pth"
            model = ScratchCNN(dropout=True)
            save_checkpoint(path, model, "S1-E4", 2, 0.4, True, True)
            loaded, metadata = load_checkpoint(path, torch.device("cpu"))
            self.assertEqual(metadata["run_id"], "S1-E4")
            self.assertEqual(metadata["epoch"], 2)
            for key, tensor in model.state_dict().items():
                self.assertTrue(torch.equal(tensor, loaded.state_dict()[key]))


if __name__ == "__main__":
    unittest.main()

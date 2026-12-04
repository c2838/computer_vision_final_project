import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import CLASS_ORDER, ClassificationData, discover_split


class DataContractTests(unittest.TestCase):
    def test_class_order_is_fixed(self):
        self.assertEqual(CLASS_ORDER, (
            "crazing", "inclusion", "patches", "pitted_surface",
            "rolled_in_scale", "scratches",
        ))

    def test_split_counts_and_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split, prefix, count in (("train", "TRN", 210), ("validation", "VAL", 45)):
                for class_index, label in enumerate(CLASS_ORDER):
                    folder = root / split / label
                    folder.mkdir(parents=True)
                    for i in range(count):
                        (folder / f"{prefix}_{class_index * count + i:04d}.png").touch()
            self.assertEqual(len(discover_split(root, "train")), 1260)
            self.assertEqual(len(discover_split(root, "validation")), 270)
            (root / "validation" / CLASS_ORDER[0] / "TRN_9999.png").touch()
            with self.assertRaisesRegex(ValueError, "validation"):
                discover_split(root, "validation")

    def test_validation_transform_is_repeatable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split, prefix, count in (("train", "TRN", 210), ("validation", "VAL", 45)):
                for class_index, label in enumerate(CLASS_ORDER):
                    folder = root / split / label
                    folder.mkdir(parents=True)
                    for i in range(count):
                        Image.new("L", (200, 200), 80).save(folder / f"{prefix}_{class_index * count + i:04d}.png")
            data = ClassificationData(root, "validation", augment=True)
            first, label = data[0]
            second, _ = data[0]
            self.assertEqual(label, 0)
            self.assertTrue(torch.equal(first, second))


if __name__ == "__main__":
    unittest.main()

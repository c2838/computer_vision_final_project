"""Fixed-split, classification-only dataset contract."""

from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

CLASS_ORDER = (
    "crazing", "inclusion", "patches", "pitted_surface",
    "rolled_in_scale", "scratches",
)
MEAN = (0.5,)
STD = (0.5,)


def discover_split(root: Path, split: str) -> list[tuple[Path, int]]:
    root = Path(root)
    if split not in ("train", "validation"):
        raise ValueError(f"Unknown split: {split}")
    split_dir = root / split
    if not split_dir.is_dir():
        raise ValueError(f"Missing {split} directory: {split_dir}")
    actual_dirs = {p.name for p in split_dir.iterdir() if p.is_dir()}
    if actual_dirs != set(CLASS_ORDER):
        raise ValueError(f"Unexpected {split} class directories: {actual_dirs}")
    expected = 210 if split == "train" else 45
    prefix = "TRN_" if split == "train" else "VAL_"
    samples = []
    seen = set()
    for index, class_name in enumerate(CLASS_ORDER):
        files = sorted((split_dir / class_name).glob("*.png"))
        if len(files) != expected:
            raise ValueError(f"{split}/{class_name}: expected {expected}, found {len(files)}")
        for path in files:
            if not path.stem.startswith(prefix):
                raise ValueError(f"Invalid {split} ID: {path.name}")
            if path.stem in seen:
                raise ValueError(f"Duplicate {split} ID: {path.stem}")
            seen.add(path.stem)
            samples.append((path, index))
    return samples


def build_transform(split: str, augment: bool):
    steps = [transforms.Resize((200, 200))]
    if split == "train" and augment:
        steps += [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
        ]
    steps += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(steps)


class ClassificationData(Dataset):
    def __init__(self, root: Path, split: str, augment: bool = False):
        self.samples = discover_split(Path(root), split)
        self.transform = build_transform(split, augment)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("L"))
        return tensor, label

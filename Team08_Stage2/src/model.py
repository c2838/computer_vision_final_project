"""DenseNet121 / ResNet18 共用的資料、前處理與兩種遷移學習策略。"""

from pathlib import Path
import random

import torch
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.models import DenseNet121_Weights, ResNet18_Weights, densenet121, resnet18

CLASSES = ("crazing", "inclusion", "patches", "pitted_surface", "rolled_in_scale", "scratches")
STRATEGIES = ("feature_extraction", "full_finetuning")
ARCHITECTURES = ("DenseNet121", "ResNet18")
WEIGHTS = DenseNet121_Weights.IMAGENET1K_V1
WEIGHT_SOURCE = f"Torchvision DenseNet121_Weights.IMAGENET1K_V1 ({WEIGHTS.url})"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
SIZE = 224
SMOKE_COUNTS = {"train": 4, "validation": 2}


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def classification_dataset(root, split, smoke=False):
    # ImageFolder 使用 RGB 載入圖片，並依資料夾名稱建立類別 ID。
    transform = transforms.Compose([
        transforms.Resize((SIZE, SIZE), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    dataset = ImageFolder(Path(root) / split, transform=transform)
    expected_count = 210 if split == "train" else 45
    if tuple(dataset.classes) != CLASSES or any(dataset.targets.count(index) != expected_count
                                               for index in range(len(CLASSES))):
        raise ValueError(f"{split} 的六類名稱或每類影像數不符助教的固定切分")
    if smoke:
        # 每類都取固定數量，讓兩種策略用相同的小樣本試跑。
        indices = [index for class_id in range(len(CLASSES))
                   for index in [i for i, label in enumerate(dataset.targets)
                                 if label == class_id][:SMOKE_COUNTS[split]]]
        return torch.utils.data.Subset(dataset, indices)
    return dataset


def weight_source(architecture):
    weights = {"DenseNet121": WEIGHTS, "ResNet18": ResNet18_Weights.IMAGENET1K_V1}[architecture]
    return f"Torchvision {type(weights).__name__}.{weights.name} ({weights.url})"


def classification_head(model):
    return model.fc if hasattr(model, "fc") else model.classifier


def backbone_weight(model):
    return model.conv1.weight if hasattr(model, "fc") else model.features.conv0.weight


def build_model(strategy, pretrained, architecture="DenseNet121"):
    if architecture not in ARCHITECTURES or strategy not in STRATEGIES:
        raise ValueError("不支援的 architecture 或 strategy")
    if architecture == "ResNet18":
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = resnet18(weights=weights)
        model.fc = torch.nn.Linear(model.fc.in_features, len(CLASSES))
    else:
        model = densenet121(weights=WEIGHTS if pretrained else None)
        model.classifier = torch.nn.Linear(model.classifier.in_features, len(CLASSES))
    # 新分類頭從隨機初始化開始，兩組訓練在建模前各自重設相同 seed。
    if strategy == "feature_extraction":
        model.requires_grad_(False)
        classification_head(model).requires_grad_(True)
    return model


def set_training_mode(model, strategy):
    model.train()
    if strategy == "feature_extraction":
        # requires_grad 只凍結參數。eval() 另外防止 BatchNorm 更新統計量。
        head = classification_head(model)
        for child in model.children():
            if child is not head:
                child.eval()

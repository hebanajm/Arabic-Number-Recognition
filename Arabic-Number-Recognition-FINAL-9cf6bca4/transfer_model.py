"""Person 4 - ResNet18 transfer learning for Arabic-Indic digits.

Same contract as Person 3's custom CNN:
    build_transfer_resnet18()  -> nn.Module taking (B,3,224,224) and returning (B,10) logits
    class index == the digit value (0-9)

The 3x224x224 conversion and the ImageNet normalisation live in transfer_transform.py,
NOT in the shared preprocessing, so Person 1's and Person 2's code stays untouched and
both models are fed by exactly the same 28x28 crops.
"""
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

MODEL_NAME = "ResNet18 (transfer learning)"
INPUT_SIZE = 224


def build_transfer_resnet18(num_classes=10, pretrained=True, freeze_backbone=False):
    """ResNet18 with the classifier replaced by a 10-way head.

    pretrained=True downloads the ImageNet weights (needs internet once); the training
    script falls back to pretrained=False with a warning when the download is not possible.
    freeze_backbone=True trains only the new head - useful for a quick first pass, but the
    comparison in the report should use the fine-tuned version (freeze_backbone=False).
    """
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

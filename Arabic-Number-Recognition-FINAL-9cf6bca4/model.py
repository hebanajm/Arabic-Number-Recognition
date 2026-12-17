import torch.nn as nn


def conv_block(c_in, c_out, drop=0.0):
    layers = [
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    ]
    if drop > 0:
        layers.append(nn.Dropout2d(drop))
    return nn.Sequential(*layers)


class CustomCNN(nn.Module):
    """Input (B,1,28,28) -> logits (B,10). Roughly 0.5M parameters."""

    def __init__(self, num_classes=10, widths=(32, 64, 128), drop=0.1, fc_drop=0.4):
        super().__init__()
        w1, w2, w3 = widths
        self.features = nn.Sequential(
            conv_block(1, w1, drop),    # 28 -> 14
            conv_block(w1, w2, drop),   # 14 -> 7
            conv_block(w2, w3, drop),   # 7  -> 3
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(w3 * 3 * 3, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(fc_drop),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

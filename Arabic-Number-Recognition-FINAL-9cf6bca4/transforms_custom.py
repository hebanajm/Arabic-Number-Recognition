"""transform_custom_cnn(): the single place that defines how an image becomes a CNN input.

Input  : uint8 numpy (28,28) or (28,28,1) with values 0-255 (exactly what
         preprocess_digit_crop() returns), or a float array / torch tensor that is
         already scaled to 0-1, or a float array still holding 0-255 values.
         Black background / white ink.
Output : float32 tensor (1,28,28), normalised with the MADBase-train mean/std.

SCALING RULE (fixed 2026-12-17): the image is divided by 255 AT MOST ONCE, and only
while its values are still on the 0-255 scale. A 0-1 float image is never divided
again, so it no longer collapses to an all-black tensor.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms import v2

MEAN, STD = 0.1015, 0.2744   # computed on X_train / 255


class ToUnitTensor:
    """Anything (uint8 0-255, float 0-255, float 0-1, tensor) -> float32 (1,28,28) in [0,1]."""

    @staticmethod
    def _to_float(img):
        if isinstance(img, torch.Tensor):
            return img.detach().to(torch.float32)
        a = np.asarray(img)
        if a.ndim == 3:                      # (28,28,1) or (28,28,C) -> take the first channel
            a = a[..., 0]
        if a.ndim != 2:
            raise ValueError(f"expected a 2-D grayscale image, got shape {np.shape(img)}")
        if a.dtype == np.bool_:
            return torch.from_numpy(a.astype(np.float32))
        return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))

    def __call__(self, img):
        t = self._to_float(img)
        if t.numel() == 0:
            raise ValueError("ToUnitTensor got an empty image")
        # One rule for every input type: divide only while the data is still 0-255.
        # (a 0/1 mask stays as it is, a 0-1 float image stays as it is, uint8 gets /255)
        if float(t.max()) > 1.0 + 1e-6:
            t = t / 255.0
        t = t.clamp_(0.0, 1.0)
        if t.ndim == 2:
            t = t.unsqueeze(0)
        return t


class RandomThickness:
    """Simulates thicker/thinner pen strokes (dilation / erosion)."""

    def __init__(self, p=0.4):
        self.p = p

    def __call__(self, x):
        if torch.rand(1).item() > self.p:
            return x
        b = x.unsqueeze(0)
        if torch.rand(1).item() < 0.5:
            b = F.max_pool2d(b, 3, 1, 1)        # dilate
        else:
            b = -F.max_pool2d(-b, 3, 1, 1)      # erode
        return b.squeeze(0)


class RandomBlur:
    def __init__(self, p=0.3):
        self.blur = v2.GaussianBlur(3, sigma=(0.3, 1.0))
        self.p = p

    def __call__(self, x):
        return self.blur(x) if torch.rand(1).item() < self.p else x


def transform_custom_cnn(train=False):
    steps = [ToUnitTensor()]
    if train:
        # NO flips: 7 and 8 are vertical mirrors of each other. Small rotations only.
        steps += [
            v2.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.85, 1.1), shear=8),
            RandomThickness(0.4),
            RandomBlur(0.3),
        ]
    steps.append(v2.Normalize([MEAN], [STD]))
    return v2.Compose(steps)

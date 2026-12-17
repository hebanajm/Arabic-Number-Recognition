"""Person 3's predictor: the interface Person 2's predict_number(image, predictor) and the
Streamlit app use.

    predict_digit(img)        -> int
    predict_digits(imgs)      -> list[int]
    predict_digit_conf(img)   -> (int, float)
    predict_digits_conf(imgs) -> list[(int, float)]

img = 28x28 uint8 numpy array, black background / white ink (output of
preprocess_digit_crop). A float array already scaled to 0-1 is accepted too.

Usage with Person 2's pipeline:
    from predict_custom import CustomCNNPredictor
    predictor = CustomCNNPredictor()          # finds models/ next to this file
    text = predict_number(image, predictor, batch=True)

Two guards, added 2026-12-17:
  * the checkpoint path is built from this file's folder, so the app works when it is
    started from the project root instead of from deliver/;
  * a crop with no ink raises BlankCropError instead of being fed to the network, and a
    crop that is not 28x28 is resized with a warning instead of crashing on the shape.
"""
import os
import warnings

import numpy as np
import torch
import torch.nn.functional as F

from model import CustomCNN
from transforms_custom import transform_custom_cnn

MODEL_NAME = "Custom CNN (from scratch)"
INPUT_SIZE = 28
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CKPT = os.path.join(HERE, "models", "custom_cnn_best.pt")
MIN_INK = 8          # a crop whose brightest pixel is below this has no ink at all


class BlankCropError(ValueError):
    """The crop is empty, so there is nothing to predict."""


def prepare_crop(img, allow_resize=True):
    """Validate one crop and return a 28x28 uint8 array (black bg, white ink)."""
    a = np.asarray(img)
    if a.ndim == 3:
        if a.shape[2] == 1:
            a = a[..., 0]
        else:
            raise ValueError(
                f"expected a single-channel 28x28 crop, got shape {a.shape}; "
                "convert to grayscale before calling the predictor")
    if a.ndim != 2:
        raise ValueError(f"expected a 2-D 28x28 crop, got shape {a.shape}")
    if a.size == 0:
        raise ValueError("empty crop")

    if a.dtype == np.bool_:
        a8 = a.astype(np.uint8) * 255
    elif np.issubdtype(a.dtype, np.floating):
        peak = float(np.nanmax(a)) if a.size else 0.0
        a8 = np.clip(a * (255.0 if peak <= 1.0 else 1.0), 0, 255).round().astype(np.uint8)
    else:
        a8 = np.clip(a, 0, 255).astype(np.uint8)

    if int(a8.max()) < MIN_INK:
        raise BlankCropError(
            "this crop has no ink (every pixel is near black), so it cannot be classified; "
            "drop it in segmentation instead of predicting on it")

    if a8.shape != (INPUT_SIZE, INPUT_SIZE):
        if not allow_resize:
            raise ValueError(
                f"expected {INPUT_SIZE}x{INPUT_SIZE}, got {a8.shape}; "
                "crops must come out of preprocess_digit_crop already at 28x28")
        warnings.warn(f"crop is {a8.shape}, resizing to {INPUT_SIZE}x{INPUT_SIZE}",
                      RuntimeWarning, stacklevel=3)
        t = torch.from_numpy(a8.astype(np.float32))[None, None]
        a8 = (F.interpolate(t, size=(INPUT_SIZE, INPUT_SIZE), mode="bilinear",
                            align_corners=False, antialias=True)[0, 0]
              .round().clamp(0, 255).byte().numpy())
    return a8


class CustomCNNPredictor:
    def __init__(self, ckpt=None, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.ckpt = ckpt or DEFAULT_CKPT
        if not os.path.isfile(self.ckpt):
            raise FileNotFoundError(f"checkpoint not found: {self.ckpt}")
        self.model = CustomCNN().to(self.device)
        state = torch.load(self.ckpt, map_location=self.device)
        self.model.load_state_dict(state["model_state"] if "model_state" in state else state)
        self.model.eval()
        self.tf = transform_custom_cnn(train=False)
        self.name = MODEL_NAME

    @torch.no_grad()
    def _run(self, imgs):
        if len(imgs) == 0:
            return []
        crops = [prepare_crop(i) for i in imgs]
        batch = torch.stack([self.tf(c) for c in crops]).to(self.device)
        probs = torch.softmax(self.model(batch), dim=1)
        conf, idx = probs.max(1)
        return [(int(i), float(c)) for i, c in zip(idx.cpu(), conf.cpu())]

    def predict_digit_conf(self, img):
        return self._run([img])[0]

    def predict_digits_conf(self, imgs):
        return self._run(imgs)

    def predict_digit(self, img):
        return self._run([img])[0][0]

    def predict_digits(self, imgs):
        return [d for d, _ in self._run(imgs)]


# ---- module-level functions (the names the app and Person 2's code call) ----
_pred = None


def set_checkpoint(path):
    global _pred
    _pred = CustomCNNPredictor(path)


def _get():
    global _pred
    if _pred is None:
        _pred = CustomCNNPredictor()
    return _pred


def predict_digit(img):
    return _get().predict_digit(img)


def predict_digits(imgs):
    return _get().predict_digits(imgs)


def predict_digit_conf(img):
    return _get().predict_digit_conf(img)


def predict_digits_conf(imgs):
    return _get().predict_digits_conf(imgs)

"""Person 4 - predictor for the ResNet18 transfer-learning model.

Identical contract to Person 3's predict_custom.py, so Person 2's
predict_number(image, predictor) and the app's model dropdown accept either model
without a single change:
    predict_digit(img)        -> int
    predict_digits(imgs)      -> list[int]
    predict_digit_conf(img)   -> (int, float)
    predict_digits_conf(imgs) -> list[(int, float)]

img = 28x28 uint8 numpy array, black background / white ink.
The checkpoint is a PLAIN state_dict (torch.save(model.state_dict(), path)), not a dict
with extra keys, so the file size in the comparison table is directly comparable to
Person 3's checkpoint.
"""
import os

import torch

from predict_custom import BlankCropError, prepare_crop          # same input guards
from transfer_model import MODEL_NAME, build_transfer_resnet18
from transfer_transform import transform_transfer_learning

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CKPT = os.path.join(HERE, "models", "transfer_resnet18_best.pt")

__all__ = ["TransferResNet18Predictor", "MODEL_NAME", "BlankCropError",
           "predict_digit", "predict_digits", "predict_digit_conf", "predict_digits_conf"]


class TransferResNet18Predictor:
    def __init__(self, ckpt=None, device=None, pretrained=False):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.ckpt = ckpt or DEFAULT_CKPT
        if not os.path.isfile(self.ckpt):
            raise FileNotFoundError(
                f"checkpoint not found: {self.ckpt}\n"
                "Person 4 must run transfer_train.py first - this file is not trained yet.")
        self.model = build_transfer_resnet18(pretrained=pretrained).to(self.device)
        state = torch.load(self.ckpt, map_location=self.device)
        if isinstance(state, dict) and "model_state" in state:
            state = state["model_state"]
        self.model.load_state_dict(state)
        self.model.eval()
        self.tf = transform_transfer_learning(train=False)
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


_pred = None


def set_checkpoint(path):
    global _pred
    _pred = TransferResNet18Predictor(path)


def _get():
    global _pred
    if _pred is None:
        _pred = TransferResNet18Predictor()
    return _pred


def predict_digit(img):
    return _get().predict_digit(img)


def predict_digits(imgs):
    return _get().predict_digits(imgs)


def predict_digit_conf(img):
    return _get().predict_digit_conf(img)


def predict_digits_conf(imgs):
    return _get().predict_digits_conf(imgs)

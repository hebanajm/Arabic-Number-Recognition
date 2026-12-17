"""One place the app asks for a predictor, so the model dropdown is a two-line change.

    from predictors import available_models, make_predictor
    names = available_models()                     # only the ones with weights on disk
    predictor = make_predictor(names[0])
    text = predict_number(image, predictor, batch=True)
"""
import os

from predict_custom import MODEL_NAME as CUSTOM_NAME, CustomCNNPredictor

HERE = os.path.dirname(os.path.abspath(__file__))
CUSTOM_CKPT = os.path.join(HERE, "models", "custom_cnn_best.pt")
TRANSFER_CKPT = os.path.join(HERE, "models", "transfer_resnet18_best.pt")


def available_models():
    """Labels for the dropdown, in display order. A model appears only when its file exists."""
    out = []
    if os.path.isfile(CUSTOM_CKPT):
        out.append(CUSTOM_NAME)
    if os.path.isfile(TRANSFER_CKPT):
        from transfer_predict import MODEL_NAME as TRANSFER_NAME
        out.append(TRANSFER_NAME)
    return out


def make_predictor(name):
    if name == CUSTOM_NAME:
        return CustomCNNPredictor(CUSTOM_CKPT)
    from transfer_predict import MODEL_NAME as TRANSFER_NAME, TransferResNet18Predictor
    if name == TRANSFER_NAME:
        return TransferResNet18Predictor(TRANSFER_CKPT)
    raise KeyError(f"unknown model {name!r}; available: {available_models()}")

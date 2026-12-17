"""Person 4 - the input transform for the ResNet18 model.

28x28 uint8, black background / white ink (Person 1's preprocess_digit_crop output)
    -> float 0-1            (the shared ToUnitTensor, the same /255-once rule as Person 3)
    -> 3 x 224 x 224        (grayscale repeated over 3 channels, then resized)
    -> ImageNet mean/std    (what the pre-trained weights expect)

Everything about the 224 size and the ImageNet statistics is HERE. The shared
preprocessing and Person 2's segmentation are not modified: both models keep receiving
the same 28x28 crop, which is what makes the comparison fair.
"""
from torchvision.transforms import v2

from transforms_custom import ToUnitTensor

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
INPUT_SIZE = 224


def transform_transfer_learning(train=False):
    steps = [
        ToUnitTensor(),                                  # -> float32 (1,28,28) in [0,1]
        v2.Grayscale(num_output_channels=3),             # -> (3,28,28)
        v2.Resize((INPUT_SIZE, INPUT_SIZE), antialias=True),
    ]
    if train:
        steps.append(v2.RandomAffine(degrees=10, translate=(0.05, 0.05),
                                     scale=(0.9, 1.1), shear=5))
    steps.append(v2.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return v2.Compose(steps)

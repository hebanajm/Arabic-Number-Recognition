import numpy as np
import torch
from torch.utils.data import Dataset


class DigitDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.x, self.y, self.transform = images, labels, transform

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        img = self.x[i]
        img = self.transform(img) if self.transform else torch.from_numpy(img)
        return img, int(self.y[i])


def load_split(npz_path, split):
    """split in {'train','val','test'} from final_dataset.npz"""
    d = np.load(npz_path)
    return d[f"X_{split}"], d[f"y_{split}"]


def load_volunteer(npz_path):
    d = np.load(npz_path)
    return d["images"], d["labels"]

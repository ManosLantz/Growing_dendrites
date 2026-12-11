"""CIFAR-10 and the splits every script uses.

train     training images 0 to 19,999      growth, readouts and fine-tuning
holdout   training images 20,000 to 23,999 choosing the epoch and the ridge strength
test      the official 10,000 test images  reported numbers only
"""
import numpy as np
import torch
from torchvision.datasets import CIFAR10

N_CLASSES = 10
SPLITS = dict(train=slice(0, 20000), holdout=slice(20000, 24000))


def load_cifar10(root="data"):
    """{split: (images, labels)} with float32 images (N, 3, 32, 32) in [0, 1]. Downloads the data if needed."""
    train, test = CIFAR10(root, train=True, download=True), CIFAR10(root, train=False, download=True)

    def tensors(d, part=slice(None)):
        images = torch.from_numpy(d.data[part]).permute(0, 3, 1, 2).contiguous().float() / 255.0
        return images, torch.tensor(d.targets[part])

    return dict({name: tensors(train, part) for name, part in SPLITS.items()}, test=tensors(test))


def one_hot(labels):
    return np.eye(N_CLASSES)[np.asarray(labels)]

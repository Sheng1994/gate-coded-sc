"""The CIFAR-10 VGG16-BN (ReLU) used as a distillation teacher: chenyaofo/pytorch-cifar-models, 94.0% top-1,
rebuilt here so only its weight tensors are loaded (no hub code runs).  python_scnn/import_fp.py fetched the file
into ~/.cache/torch/hub/checkpoints/cifar10_vgg16_bn-6ee7ea24.pt.  It was trained on all 50k training images, so
it has seen the validation split (not the test set).

The module takes the gate network's input (bipolar pixels, (p - 0.5)/0.5) and applies its own normalisation.
"""
import os
import torch
import torch.nn as nn

CFG = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"]
MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
DEFAULT_PATH = "~/.cache/torch/hub/checkpoints/cifar10_vgg16_bn-6ee7ea24.pt"


class CifarVGG16BN(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        layers, c = [], 3
        for v in CFG:
            if v == "M":
                layers.append(nn.MaxPool2d(2, 2))
            else:
                layers += [nn.Conv2d(c, v, 3, padding=1), nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
                c = v
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.Linear(512, 512), nn.ReLU(True), nn.Dropout(),
                                        nn.Linear(512, 512), nn.ReLU(True), nn.Dropout(), nn.Linear(512, n_classes))
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        x = ((x + 1) / 2 - self.mean) / self.std
        return self.classifier(self.features(x).flatten(1))


def load_cifar_vgg16_bn(path=DEFAULT_PATH):
    m = CifarVGG16BN()
    sd = torch.load(os.path.expanduser(path), map_location="cpu", weights_only=True)
    m.load_state_dict({**sd, "mean": m.mean, "std": m.std})
    return m


import os  # noqa: E402  (used by load_cifar_vgg16_bn)

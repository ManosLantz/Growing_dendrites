"""The fixed front end: wavelet scattering features, and the ten views of an image.

Scattering applies oriented Morlet wavelets, takes the modulus, averages, and repeats once. It has no learned
weights. A 32x32 colour image becomes a feature map of 243 channels on an 8x8 grid, 15,552 numbers, which are
log compressed and standardised with the mean and standard deviation of the training images.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from kymatio.torch import Scattering2D
except ImportError:         # kymatio's 3D module does not import with recent SciPy, the 2D transform still works
    from kymatio.scattering2d.frontend.torch_frontend import ScatteringTorch2D as Scattering2D

SHAPE = (243, 8, 8)
DIM = 243 * 8 * 8
CHUNK = 2000

# a view is an optional horizontal flip followed by a 2 pixel shift with reflect padding
SHIFTS = dict(none=(2, 2), up=(4, 2), down=(0, 2), left=(2, 4), right=(2, 0))
VIEWS = [(flip, shift) for flip in (False, True) for shift in SHIFTS]
N_VIEWS = len(VIEWS)        # view 0 is the image itself


def view(images, v):
    """View number ``v`` of a batch of images (N, 3, 32, 32)."""
    flip, shift = VIEWS[v]
    if flip:
        images = torch.flip(images, [-1])
    if shift != "none":
        y, x = SHIFTS[shift]
        images = F.pad(images, (2, 2, 2, 2), mode="reflect")[:, :, y:y + 32, x:x + 32]
    return images


class WaveletFeatures(nn.Module):
    """images (N, 3, 32, 32) -> standardised features (N, 15552)."""

    def __init__(self):
        super().__init__()
        self.scattering = Scattering2D(J=2, shape=(32, 32), L=8, max_order=2)
        self.register_buffer("mean", torch.zeros(DIM))
        self.register_buffer("std", torch.ones(DIM))

    def raw(self, images):
        return torch.log(self.scattering(images.contiguous()).reshape(len(images), DIM) + 1e-3)

    def forward(self, images):
        return (self.raw(images) - self.mean) / self.std

    @torch.no_grad()
    def fit(self, images):
        """Estimate the standardisation on training images."""
        total = torch.zeros(DIM, dtype=torch.float64, device=self.mean.device)
        squares = torch.zeros_like(total)
        for batch in images.split(CHUNK):
            x = self.raw(batch.to(total.device)).double()
            total += x.sum(0)
            squares += (x ** 2).sum(0)
        mean = total / len(images)
        self.mean.copy_(mean)
        self.std.copy_((squares / len(images) - mean ** 2).clamp(min=0).sqrt() + 1e-3)
        return self

    @torch.no_grad()
    def transform(self, images, views=None):
        """Features of many images. ``views`` gives every image its own view number (default: the image itself)."""
        device = self.mean.device
        out = torch.empty(len(images), DIM, device=device)
        for v in range(N_VIEWS) if views is not None else [0]:
            rows = torch.arange(len(images)) if views is None else torch.nonzero(views == v)[:, 0]
            for r in rows.split(CHUNK):
                out[r.to(device)] = self(view(images[r].to(device), v))
        return out

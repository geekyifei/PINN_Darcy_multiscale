"""
transmissivity.py — the frozen network representation of ln T used by all four PINNs.

`LogTNet.logT(xy)` returns the NORMALISED field y_n = (ln T - y_min)/y_scale
when it is trained on normalised targets (as all scripts here do); the
strong-form model (`darcy.py`) receives y_min / y_scale via `norm_params`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from training_utils import RESULTS, bbox_normalize, register_bbox


class LogTNet(nn.Module):
    """y_n(x, y) = net(normalised x, y)."""

    def __init__(self, net: nn.Module, mesh) -> None:
        super().__init__()
        self.logTnet = net
        register_bbox(self, mesh.bbox)

    def normalize(self, xy: torch.Tensor) -> torch.Tensor:
        return bbox_normalize(self, xy)

    def logT(self, xy: torch.Tensor) -> torch.Tensor:
        return self.logTnet(self.normalize(xy)).reshape(*xy.shape[:-1], 1)

    def grad_logT(self, xy: torch.Tensor, create_graph: bool = False) -> torch.Tensor:
        """d y_n / d(x, y) in physical coordinates, (N, 2)."""
        with torch.enable_grad():
            xy = xy.detach().requires_grad_(True)
            y = self.logT(xy)
            return torch.autograd.grad(y, xy, torch.ones_like(y), create_graph=create_graph)[0]

    def freeze(self) -> None:
        for p in self.logTnet.parameters():
            p.requires_grad_(False)
        self.eval()


def make_logT_net(mesh, device="cpu", dtype=torch.float32) -> LogTNet:
    """The ln T network: 3-branch learnable Fourier features (sigma = 0.1, 1, 10),
    branches concatenated."""
    from neural_networks import make_multiscale_net
    inner = make_multiscale_net("concat", None, device=device, dtype=dtype)
    return LogTNet(inner, mesh).to(device=device, dtype=dtype)


LOGT_NET = RESULTS / "logTnet"          # logTnet.pth + logTnet_meta.npz, written by train_logT.py


def load_logT_net(mesh, device="cpu", dtype=torch.float32):
    """Trained, frozen ln T network -> (net, y_min, y_scale), with net.logT(xy)
    the normalised field (lnT - y_min)/y_scale."""
    import numpy as np
    p = LOGT_NET
    net = make_logT_net(mesh, device, dtype)
    net.load_state_dict(torch.load(f"{p}.pth", map_location=device))
    meta = np.load(f"{p}_meta.npz")
    net.freeze()
    return net, float(meta["Y_MIN"]), float(meta["Y_SCALE"])

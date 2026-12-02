"""
training_utils.py
=================

Small pieces shared by the four Case-3 trainers: file locations, the command
line, seeding, device choice, head normalisation, bbox normalisation of
coordinates and optimiser parameter groups.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


# ----------------------------------------------------------------------------
#  Files (run every script from the package folder)
# ----------------------------------------------------------------------------
DATA = Path("data")
RESULTS = Path("results")
MESH_FILE = ("hanford_gp", "16x")          # data/hanford_gp_16x.h5: 16x mesh, GP-interpolated ln T, TPFA head
FEM_REF = DATA / "fem_ref_1e-06.npz"       # P2-FEM reference head at the 16x centroids (fem_reference.py)


def load_case3_mesh(device="cpu", dtype=torch.float32):
    from irregular_mesh_loader import load_mesh
    return load_mesh(DATA, MESH_FILE[1], prefix=MESH_FILE[0], device=device, dtype=dtype)


def load_fem_ref() -> np.ndarray:
    return np.load(FEM_REF)["u16"]


def common_args(parser):
    """--device and --seed for every trainer."""
    parser.add_argument("--device", default=None, help="cuda | cuda:N | cpu | mps (default: best available)")
    parser.add_argument("--seed", type=int, default=0)
    return parser


def results_dir() -> Path:
    RESULTS.mkdir(exist_ok=True)
    return RESULTS


# ----------------------------------------------------------------------------
#  Reproducibility / device
# ----------------------------------------------------------------------------
def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(prefer: Optional[str] = None) -> torch.device:
    """'cuda' > 'mps' > 'cpu' unless `prefer` is given.  All models here run in
    float32 on the device; float64 work (TPFA assembly) is done on the CPU."""
    if prefer is not None:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ----------------------------------------------------------------------------
#  Normalisation
# ----------------------------------------------------------------------------
def head_norm_params(mesh) -> Dict[str, float]:
    """u_min / u_scale from the Dirichlet heads (the network predicts
    u_n = (u - u_min) / u_scale)."""
    u_dir = mesh.faces.bnd_values["dirichlet"]
    u_min, u_max = float(u_dir.min()), float(u_dir.max())
    return {"u_min": u_min, "u_scale": u_max - u_min}


def register_bbox(module: nn.Module, bbox: Tuple[float, float, float, float]) -> None:
    """Register xmin/xmax/ymin/ymax buffers (same names as before, so existing
    state_dicts still load)."""
    for name, v in zip(("xmin", "xmax", "ymin", "ymax"), bbox):
        module.register_buffer(name, torch.tensor(float(v)))


def bbox_normalize(module: nn.Module, xy: torch.Tensor) -> torch.Tensor:
    """Map physical (x, y) to [-1, 1]^2 using buffers set by `register_bbox`."""
    x = 2.0 * (xy[..., 0:1] - module.xmin) / (module.xmax - module.xmin) - 1.0
    y = 2.0 * (xy[..., 1:2] - module.ymin) / (module.ymax - module.ymin) - 1.0
    return torch.cat([x, y], dim=-1)


# ----------------------------------------------------------------------------
#  Optimisers
# ----------------------------------------------------------------------------
def param_groups(net: nn.Module, lr: float):
    """Use the network's Fourier LR groups when it defines them."""
    if hasattr(net, "fourier_param_groups"):
        return net.fourier_param_groups(lr)
    return [p for p in net.parameters() if p.requires_grad]

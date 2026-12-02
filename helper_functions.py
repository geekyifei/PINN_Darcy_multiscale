"""Utility library: metrics, plotting, spectra, and the shared experiment setup.

Sections
    metrics     ``rl2e`` / ``infe`` and the normalisation lambdas
    plotting    structured-grid figures, irregular-mesh figures, training curves
    spectra     power spectral densities and radial averages
    setup       device selection, the backbone factory, and the archived KLE
                log-conductivity field

The setup section is shared by the field-regression and PINN scripts.  "Same field" and "same network" are one
definition here rather than two copies kept in step by hand, so the regression
benchmark and the PINN cannot drift apart.

Backbone kinds (``build_backbone``)
    vanilla                  tanh MLP, ``2 -> width x depth -> out``
    fourier                  fixed random Fourier map in front of that trunk
    learnable_sigma_fourier  ``B = diag(alpha) B0``: fixed spectrum, learnable
                             per-frequency row scales
    multiscale               parallel branches, one spectral scale each,
                             concatenated into a head (optionally gated)

The data
    ``data/outputs_logT/kle_gamma_<g>.npz`` holds the separable-KLE basis;
    ``data/outputs_logT/logT_gamma_<g>_realization_<r>_N<n>.npz`` holds one
    ``Y = ln K`` field per draw (``data/generate_logT_fields.py``), and
    ``data/output_head/head_gamma_...`` the MODFLOW head it drives
    (``data/generate_head_modflow.py``).  The three share the ``(gamma, realization)`` index,
    so an experiment just reads the pair for the draw it wants.
"""

import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# The mesh-based plot helpers (plot_field / plot_comparison / plot_pinn_setup)
# need MeshData, but the grid-based helpers and metrics do not.  Keep the import
# optional so this module is usable without the irregular-mesh stack installed.
try:
    from irregular_mesh_loader import MeshData
except ImportError:
    MeshData = "MeshData"  # forward-reference placeholder for type annotations

import tempfile

import numpy as np
import numpy.linalg as npl
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.interpolate import griddata
import torch
import torch.nn as nn

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
if str(DATA_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_DIR))

from kle_lognormal_gaussian_separable import (      # noqa: E402
    GAMMAS, OUTPUT_DIR, SeparableGaussianField,
)
from neural_networks_backbones import (             # noqa: E402
    FourierFeatureMLP, ParallelLearnableFourierFeatureMLP, VanillaMLP,
)

ArrayLike = Union[np.ndarray, torch.Tensor]


# --- reporting helpers shared by the runners and the data generators --- #
def utc_now() -> str:
    """Timestamp for the JSON summaries."""
    return datetime.now(timezone.utc).isoformat()


def save_network_state(network: torch.nn.Module, path,  # noqa: ANN001
                       meta: Dict[str, Any]) -> str:
    """Write a trained network (``state_dict`` + ``meta``) atomically.

    Tensors are moved to the CPU, so the file loads anywhere regardless of the
    device it was trained on.  ``meta`` should carry everything needed to
    interpret the weights: the seed above all, plus the architecture and the
    data split.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": {k: v.detach().cpu()
                       for k, v in network.state_dict().items()},
        "meta": meta,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    return str(path)


def save_json_atomic(payload: Dict[str, Any], path) -> None:  # noqa: ANN001
    """Write JSON via a temporary file, so a crash cannot leave half a summary."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    temporary.replace(path)

# --- helper functions --- 
rl2e = lambda uest, uref : npl.norm(uest - uref, 2) / npl.norm(uref , 2) # Relative L^2 error
infe = lambda uest, uref : npl.norm(uest - uref, np.inf) # Absolute point error
normalize = lambda u, umax, umin: 2*(u - umin)/ (umax - umin) - 1 # Scale data to range [-1, 1]
back_normalize = lambda u, umax, umin: (u + 1)*(umax - umin)/2 + umin # scale data back
standardize = lambda u, mean, std: (u - mean) / std # Standardize data
back_standardize = lambda z, mean, std: z * std + mean

# --- Global plotting constants ---
LABEL_SIZE: int = 12
FONT_SIZE: int = 12
DPI: int = 300

def to_np(ts: torch.Tensor) -> np.ndarray:
    return ts.detach().cpu().numpy()

# ==========================================================================
# Setup shared by the experiments: device, backbones, archived field
# ==========================================================================

#: Aliases accepted on the command line, mapped to the four kinds above.  The
#: ``*_dnn`` names are the ones the regression archives already contain.
BACKBONE_ALIASES = {
    "vanilla": "vanilla", "mlp": "vanilla", "vanilla_dnn": "vanilla",
    "fourier": "fourier", "ffnn": "fourier", "fourier_dnn": "fourier",
    "learnable_sigma_fourier": "learnable_sigma_fourier",
    "learnable_sigma_fourier_dnn": "learnable_sigma_fourier",
    "multiscale": "multiscale", "msff": "multiscale",
    "multiscale_learnable_fourier": "multiscale",
    "multiscale_learnable_fourier_dnn": "multiscale",
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(name: str, dtype: torch.dtype) -> torch.device:
    """Resolve "auto" to the best available backend.

    MPS has no float64 kernels, so a float64 run falls back to the CPU.
    """
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        if dtype == torch.float64:
            print("[device] float64 requested; MPS lacks float64 -> using cpu")
            return torch.device("cpu")
        return torch.device("mps")
    return torch.device("cpu")


def resolve_kind(name: str) -> str:
    try:
        return BACKBONE_ALIASES[str(name).lower()]
    except KeyError:
        raise ValueError(f"unknown backbone {name!r}; choose from "
                         f"{sorted(BACKBONE_ALIASES)}") from None


def build_backbone(
    kind: str,
    *,
    width: int,
    depth: int,
    out_dim: int = 1,
    ff_dim: int = 128,
    fourier_sigma: float = 1.0,
    multiscale_sigmas: tuple[float, ...] | list[float] = (0.1, 1.0, 10.0),
    lff_hidden: int = 128,
    lff_output: int = 128,
    branch_layer_sizes: tuple[int, ...] | list[int] = (128, 128, 64),
    head_hidden_sizes: tuple[int, ...] | list[int] = (64,),
    fourier_lr_scale: float = 1.0,
    use_branch_gates: bool = True,
    include_2pi: bool = True,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> nn.Module:
    """The backbone named by ``kind``: normalized (N, 2) -> (N, out_dim).

    Inputs are expected in ``[-1, 1]^2``; every caller normalizes coordinates
    from the physical box first (``LogTNet`` / ``PinnDarcy2D`` do it for the
    regression and PINN paths respectively).
    """
    kind = resolve_kind(kind)
    layers = [2] + [int(width)] * int(depth) + [int(out_dim)]
    kw: Dict[str, Any] = {"device": device, "dtype": dtype}

    if kind == "vanilla":
        return VanillaMLP(layer_sizes=layers, **kw)

    if kind == "fourier":
        return FourierFeatureMLP(
            layer_sizes=layers, ff_dim=int(ff_dim), if_train=False,
            fourier_sigma=float(fourier_sigma), include_2pi=include_2pi, **kw)

    if kind == "learnable_sigma_fourier":
        return FourierFeatureMLP(
            layer_sizes=layers, ff_dim=int(ff_dim), if_train=True,
            scaled_base=True, fourier_sigma=float(fourier_sigma),
            fourier_lr_scale=float(fourier_lr_scale), include_2pi=include_2pi,
            **kw)

    if kind == "multiscale":
        return ParallelLearnableFourierFeatureMLP(
            in_dim=2, out_dim=int(out_dim),
            num_branches=len(multiscale_sigmas), ff_dim=int(ff_dim),
            lff_mlp_hidden_dim=int(lff_hidden), lff_mlp_output_dim=int(lff_output),
            branch_layer_sizes=tuple(int(v) for v in branch_layer_sizes),
            head_hidden_sizes=[int(v) for v in head_hidden_sizes],
            fourier_sigma=[float(v) for v in multiscale_sigmas],
            fourier_lr_scale=float(fourier_lr_scale),
            use_branch_gates=bool(use_branch_gates),
            include_2pi=include_2pi, **kw)

    raise ValueError(f"unhandled backbone kind {kind!r}")


# ==========================================================================
# Archived fields: one Y = ln K per realization, and the MODFLOW head it drives
# ==========================================================================
#
# data/outputs_logT/
#     kle_gamma_<g>.npz                        separable-KLE basis + metadata
#     logT_gamma_<g>_realization_<r>_N<n>.npz  one Y = ln K field per draw
#     kle_manifest.json, logT_manifest.json
# data/output_head/
#     head_gamma_<g>_realization_<r>_N<n>.npz  the head that field produces
#
# Both per-realization files are keyed by (gamma, realization, n) and both store
# **row 0 = top** (MODFLOW node order), so ``logT`` and ``head`` line up
# elementwise: the pair is one drawing of the field and the flow it drives.
# ``load_logT_field`` hands back the stored orientation,
# ``load_head_field`` hands back the y-ascending layout the PINN scores on, and
# both are views of the same pairing.

LOG_DIR = DATA_DIR / OUTPUT_DIR


def kle_archive_path(gamma: float):
    """The archived KLE basis/metadata for one correlation length."""
    return LOG_DIR / f"kle_gamma_{gamma:g}.npz"


def logT_field_path(gamma: float, realization: int = 0, n: int = 128,
                    base_dir=None):  # noqa: ANN001
    """The stored ``Y = ln K`` field for ``(gamma, realization, n)``."""
    return Path(base_dir or LOG_DIR) / (
        f"logT_gamma_{gamma:g}_realization_{realization}_N{n}.npz")


def load_kle_archive(gamma: float) -> Dict[str, Any]:
    """Metadata of the archived KLE basis (domain, grid, draws, seed)."""
    path = kle_archive_path(gamma)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found -- build the KLE bases first with\n"
            f"    python data/kle_lognormal_gaussian_separable.py --ensemble")
    with np.load(path) as archive:
        names = ("mean_y", "var_y", "Lx", "Ly", "Nx", "Ny", "n_real", "seed")
        meta = {k: archive[k] for k in names}
    return {k: (float(v) if k not in ("n_real", "seed") else int(v))
            for k, v in meta.items()} | {"path": path, "gamma": float(gamma)}


def make_field_ensemble(gamma: float):
    """The re-evaluable KLE field plus its whole coefficient block.

    Generation only: this is what turns the archived basis back into fields.
    ``coefficients`` has shape ``(n_real, my, mx)``; drawing it is the expensive
    part, so ``generate_logT_fields.py`` builds it once per gamma and slices.
    """
    meta = load_kle_archive(gamma)
    field = SeparableGaussianField(
        gamma, Lx=meta["Lx"], Ly=meta["Ly"], Nx=meta["Nx"], Ny=meta["Ny"],
        mean_y=meta["mean_y"], var_y=meta["var_y"])
    coefficients = field.draw_coefficients(meta["n_real"], meta["seed"])
    return field, coefficients, meta


def save_logT_field(result: Dict[str, Any], path) -> None:  # noqa: ANN001
    """Write one ``Y = ln K`` field in MODFLOW order, with its metadata."""
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, logT=result["logT"], x=result["x"],
                        y_top=result["y_top"],
                        meta=json.dumps(result["meta"], sort_keys=True))


def load_logT_field(gamma: float, realization: int = 0, n: int = 128,
                    base_dir=None) -> Dict[str, Any]:  # noqa: ANN001
    """Load one stored ``Y = ln K`` field (row 0 = top, as MODFLOW orders it)."""
    path = logT_field_path(gamma, realization, n, base_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found -- generate it with\n"
            f"    python data/generate_logT_fields.py --gamma {gamma:g} "
            f"--realizations {realization} --grid {n}")
    with np.load(path) as archive:
        logT = np.asarray(archive["logT"], dtype=np.float64)
        x = np.asarray(archive["x"], dtype=np.float64)
        y_top = np.asarray(archive["y_top"], dtype=np.float64)
        meta = json.loads(str(archive["meta"]))
    _check_meta(meta, path, gamma, realization)
    if logT.shape != (n, n):
        raise ValueError(f"{path.name} holds a {logT.shape} field, expected "
                         f"({n}, {n})")
    return dict(logT=logT, logT_ascending=logT[::-1], x=x, y_top=y_top,
                meta=meta, source=str(path))


def _check_meta(meta: Dict[str, Any], path, gamma: float,  # noqa: ANN001
                realization: int) -> None:
    """Guard against a file that was generated for a different draw."""
    if "gamma" in meta and abs(float(meta["gamma"]) - float(gamma)) > 1e-12:
        raise ValueError(f"{path.name} belongs to gamma={meta['gamma']}, not "
                         f"{gamma}")
    if "realization" in meta and int(meta["realization"]) != int(realization):
        raise ValueError(f"{path.name} is realization {meta['realization']}, "
                         f"not {realization}")


def build_field(gamma: float, realization: int = 0,
                grid: int | None = None) -> Dict[str, Any]:
    """One realization laid out for the regression sweep.

    Reads the stored field and returns it **y-ascending**, flattened so that
    ``x_ref`` and ``y_ref`` share the index order ``iy * n + ix``.
    """
    meta = load_kle_archive(gamma)
    n = int(grid) if grid else int(meta["Nx"])
    stored = load_logT_field(gamma, realization, n)
    x1 = stored["x"]
    x2 = stored["y_top"][::-1]                 # ascending
    XX1, XX2 = np.meshgrid(x1, x2, indexing="xy")   # both (n, n), row = y
    y_ascending = stored["logT"][::-1]
    return dict(gamma=float(gamma), XX1=XX1, XX2=XX2, nx=n, ny=n,
                Lx=meta["Lx"], Ly=meta["Ly"], mean_y=meta["mean_y"],
                var_y=meta["var_y"], n_real=meta["n_real"],
                field_seed=meta["seed"], realization=int(realization),
                x_ref=np.stack([XX1.ravel(), XX2.ravel()], axis=1),
                y_ref=y_ascending.reshape(-1),
                bbox=(0.0, meta["Lx"], 0.0, meta["Ly"]))


# ==========================================================================
# Reference head field (MODFLOW-2005), archived under data/output_head
# ==========================================================================
#
# The steady-flow problem the PINN is scored against is solved by MODFLOW-2005
# through the model builder in ``2d_darcy_modflow_datagen/mf05_lib.py``:
#
#     div[ K grad u ] = 0                 on [0, L] x [0, L],  L = 0.5
#     u = 1 on the left column,   u = 0 on the right column
#     no flow on the top and bottom rows  (no flow package is added there)
#
# Grid: one layer, unit thickness, ``n x n`` block-centred cells of equal size,
# K given per cell, head read at the cell centres.  Because MODFLOW is
# block-centred, its constant-head cells sit half a cell inside the domain
# (x1 = dx/2 and x1 = L - dx/2); that is the convention every archived head
# file follows.

HEAD_DIR = DATA_DIR / "output_head"

#: Where the MODFLOW-2005 model builder lives (``mf05_lib.py`` + the ``mf2005``
#: executable).  The heads are archived, so nothing needs it at experiment time
#: -- but regenerating them does, and the folder is easy to leave behind when
#: the repository is reorganised.  Point ``MODFLOW_DIR`` elsewhere if it lives
#: outside the repository.
MODFLOW_DIR = Path(os.environ.get(
    "MODFLOW_DIR", str(BASE_DIR / "2d_darcy_modflow_datagen")))


def head_field_path(gamma: float, realization: int = 0, n: int = 128,
                    base_dir=None):  # noqa: ANN001
    """Where the head field for ``(gamma, realization, n)`` lives."""
    return Path(base_dir or HEAD_DIR) / (
        f"head_gamma_{gamma:g}_realization_{realization}_N{n}.npz")


def cell_grid(n: int, L: float) -> Dict[str, Any]:
    """Cell centres of an ``n x n`` block-centred MODFLOW grid."""
    dx = L / n
    xc = (np.arange(n) + 0.5) * dx
    rows_top = L - xc                      # MODFLOW row 0 = top
    Xc, Yc = np.meshgrid(xc, rows_top)     # (row, column), row 0 = top
    return dict(dx=dx, x=xc, y_top=rows_top, X=Xc, Y=Yc, n=n, L=L)


def modflow_head_from_cells(K: np.ndarray, n: int = 128, L: float = 0.5,
                            u_left: float = 1.0, u_right: float = 0.0,
                            ) -> Dict[str, Any]:
    """Run MODFLOW-2005 on a per-cell conductivity and return the head field.

    ``K`` is ``(n, n)`` with row 0 = top, exactly the orientation of the stored
    ``logT`` arrays, so ``K = exp(logT)`` can be passed straight through.
    """
    grid = cell_grid(n, L)
    K = np.asarray(K, dtype=np.float64)
    if K.shape != (n, n):
        raise ValueError(f"K has shape {K.shape}, expected ({n}, {n})")

    builder = MODFLOW_DIR / "mf05_lib.py"
    if not builder.exists():
        raise FileNotFoundError(
            f"MODFLOW model builder not found: {builder}\n"
            f"Head generation needs the two files that used to live in "
            f"2d_darcy_modflow_datagen/ -- mf05_lib.py and the mf2005 "
            f"executable.  Restore that folder, or point MODFLOW_DIR at the "
            f"folder that holds them:\n"
            f"    MODFLOW_DIR=/path/to/2d_darcy_modflow_datagen "
            f"python data/generate_head_modflow.py ...")
    if str(MODFLOW_DIR) not in sys.path:
        sys.path.insert(0, str(MODFLOW_DIR))
    from mf05_lib import solve_steady_flow           # lazy: needs flopy

    with tempfile.TemporaryDirectory(prefix="mf05_head_") as workspace:
        head = solve_steady_flow(K, grid["x"], grid["y_top"], L, L,
                                 np.full(n, float(u_left)), workspace)

    layout = _reference_layout(head, grid, u_left, u_right)
    return dict(head_top=head, K_top=K, grid=grid,
                discharge=midplane_discharge(K, layout["u"]), **layout)


def midplane_discharge(K: np.ndarray, u: np.ndarray) -> float:
    """Discharge per unit thickness through ``x1 = L/2``.

    ``K`` and ``u`` are indexed ``[x, y]``; the face between x-index ``c-1`` and
    ``c`` lies exactly on the mid-plane, and the interblock conductance is the
    harmonic mean, as in MODFLOW.
    """
    n = u.shape[0]
    if n % 2:
        return float("nan")
    c = n // 2
    kh = 2.0 * K[c - 1, :] * K[c, :] / (K[c - 1, :] + K[c, :])
    return float(np.sum(kh * (u[c - 1, :] - u[c, :])))


def _reference_layout(head_top: np.ndarray, grid: Dict[str, Any],
                      u_left: float, u_right: float) -> Dict[str, Any]:
    """Reorder MODFLOW's top-first array to ``[i, j]`` = (x_i, y_j), y ascending."""
    n, L = grid["n"], grid["L"]
    y_ascending = grid["y_top"][::-1]          # row 0 = bottom
    u = head_top[::-1].T                       # [x index, y index]
    X, Y = np.meshgrid(grid["x"], y_ascending, indexing="ij")
    return dict(x=X, y=Y, x1d=grid["x"], y1d=y_ascending,
                xy=np.column_stack([X.ravel(), Y.ravel()]),
                u=u, u_flat=u.reshape(-1), n=int(n), L=float(L),
                u_left=float(u_left), u_right=float(u_right))


def save_head_field(result: Dict[str, Any], path) -> None:  # noqa: ANN001
    """Write one head field in MODFLOW order, with its metadata.

    Only the head is stored: the conductivity is the ``Y`` field of the same
    (gamma, realization) in ``data/outputs_logT``.
    """
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, head=result["head_top"],
        x=result["grid"]["x"], y_top=result["grid"]["y_top"],
        discharge=result["discharge"],
        meta=json.dumps(result["meta"], sort_keys=True))


def load_head_field(gamma: float, realization: int = 0, n: int = 128,
                    base_dir=None) -> Dict[str, Any]:  # noqa: ANN001
    """Load an archived MODFLOW head field and return the y-ascending layout."""
    path = head_field_path(gamma, realization, n, base_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found -- generate it with\n"
            f"    python data/generate_head_modflow.py --gamma {gamma:g} "
            f"--realizations {realization} --grid {n}")
    with np.load(path) as archive:
        head_top = np.asarray(archive["head"], dtype=np.float64)
        xc = np.asarray(archive["x"], dtype=np.float64)
        y_top = np.asarray(archive["y_top"], dtype=np.float64)
        meta = json.loads(str(archive["meta"]))
        discharge = float(archive["discharge"])
    _check_meta(meta, path, gamma, realization)
    if head_top.shape != (n, n):
        raise ValueError(f"{path.name} holds a {head_top.shape} grid, expected "
                         f"({n}, {n}); pass --grid {head_top.shape[0]}")
    L = float(meta.get("L", y_top.max() + (y_top[0] - y_top[1]) / 2))
    grid = dict(dx=L / n, x=xc, y_top=y_top, n=n, L=L,
                X=np.meshgrid(xc, y_top)[0], Y=np.meshgrid(xc, y_top)[1])
    layout = _reference_layout(head_top, grid,
                               float(meta.get("u_left", 1.0)),
                               float(meta.get("u_right", 0.0)))
    layout.update(head_top=head_top, grid=grid, meta=meta, discharge=discharge,
                  source=str(path))
    return layout


# --- Visualization: structured-grid (rectangular) helpers --- #
# These work for the structured-grid drivers.

def plot_comparison_2d(
    xx: np.ndarray,
    yy: np.ndarray,
    pred: np.ndarray,
    ref: np.ndarray,
    save_fig: Optional[str] = None,
    suptitle: Optional[str] = None,
    points: Optional[np.ndarray] = None,
    cmap: str = "turbo",
    dpi: int = 200,
) -> None:
    """Prediction / reference / absolute-error triptych on a structured grid.

    Args:
        xx, yy: coordinate meshgrids, shape (Nx2, Nx1).
        pred, ref: fields on the same grid.
        points: optional (N, 2) points to overlay on the error panel.
    """
    error = np.abs(pred - ref)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, dpi=dpi, figsize=(12, 4))
    for ax, z, title in (
        (ax1, pred, "Prediction"), (ax2, ref, "Reference"), (ax3, error, "Error"),
    ):
        c = ax.pcolormesh(xx, yy, z, vmin=np.min(z), vmax=np.max(z), cmap=cmap)
        # Pin the colorbar to the axes height (matters because aspect is "equal").
        cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.05)
        fig.colorbar(c, cax=cax)
        ax.set_xlabel("$x_1$", fontsize=16)
        ax.set_ylabel("$x_2$", fontsize=16)
        ax.set_title(title, fontsize=16)
        ax.set_aspect("equal")
    if points is not None:
        ax3.plot(points[:, 0], points[:, 1], "ko", markersize=1.0)
    if suptitle is not None:
        fig.suptitle(suptitle, fontsize=18)
    fig.tight_layout()
    if save_fig is not None:
        fig.savefig(save_fig, bbox_inches="tight")
    plt.close(fig)


def plot_collocation_2d(
    xy_res: ArrayLike,
    xy_dir: ArrayLike,
    xy_neu: ArrayLike,
    xy_test: Optional[ArrayLike] = None,
    save_fig: Optional[str] = None,
    dpi: int = 200,
) -> None:
    """Scatter of residual / Dirichlet / Neumann (and optional test) sample points."""
    fig, ax = plt.subplots(figsize=(6, 4), dpi=dpi)
    res, dir_, neu = to_np(xy_res), to_np(xy_dir), to_np(xy_neu)
    ax.scatter(res[:, 0], res[:, 1], s=2, color="gray", alpha=0.4, label="Residual")
    if xy_test is not None:
        test = to_np(xy_test)
        ax.scatter(test[:, 0], test[:, 1], s=40, color="red", marker="x", label="test")
    ax.scatter(dir_[:, 0], dir_[:, 1], s=20, color="darkorange", marker="o",
               label="Dirichlet")
    ax.scatter(neu[:, 0], neu[:, 1], s=20, color="purple", marker="^", label="Neumann")
    ax.set_xlabel("$x_1$", fontsize=14)
    ax.set_ylabel("$x_2$", fontsize=14)
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=10)
    fig.tight_layout()
    if save_fig is not None:
        fig.savefig(save_fig, bbox_inches="tight")
    plt.close(fig)


def plot_loss_curves(
    logs: Dict[str, np.ndarray],
    off2: Optional[int] = None,
    off3: Optional[int] = None,
    save_fig: Optional[str] = None,
    title: Optional[str] = None,
) -> None:
    """Semilogy of total/PDE/Dirichlet/Neumann loss vs a continuous epoch axis.

    Args:
        logs: dict with "epoch" plus any of "total"/"pde"/"dirichlet"/"neumann".
        off2: x-position of the "PDE turns on" marker (Stage-1 -> Stage-2). Skipped if None.
        off3: x-position of the "L-BFGS starts" marker (Stage-2 -> Stage-3). Skipped if None.
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    for k, label in (("total", "total"), ("pde", "PDE"),
                     ("dirichlet", "Dirichlet"), ("neumann", "Neumann")):
        if k in logs:
            ax.semilogy(logs["epoch"], np.clip(logs[k], 1e-16, None), label=label)
    if off2 is not None:
        ax.axvline(off2, color="gray", linestyle="--", alpha=0.6, label=f"PDE on @ {off2}")
    if off3 is not None:
        ax.axvline(off3, color="purple", linestyle=":", alpha=0.6, label=f"L-BFGS @ {off3}")
    ax.set_xlabel("epoch (Adam) / step (L-BFGS)")
    ax.set_ylabel("loss")
    if title is not None:
        ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    if save_fig is not None:
        fig.savefig(save_fig, dpi=200, bbox_inches="tight")
    plt.close(fig)


# --- Visualization: mesh-based (irregular-domain) helpers --- #

def plot_field(
    mesh,
    values: np.ndarray,     
    grid_res: int = 200,   
    save_path: Optional[str] = None,
    title: str = "ln(T) Field",  
    cmap: str = "viridis",     
    vmin: Optional[float] = None,
    vmax: Optional[float] = None 
) -> None:
    
    """
    输入任意在 cell_centroids 上的数值，将其插值并可视化到网格上。

    Parameters
    ----------
    mesh : object
        包含几何信息的网格对象。
    values : np.ndarray
        需要绘制的物理量，形状为 (n_cells,)，对应 mesh.cells.centroids。
    grid_res : int
        输出图像的分辨率 (grid_res x grid_res)。
    save_path : str, optional
        图片保存路径。
    title : str
        图片标题。
    cmap : str
        Matplotlib 的 colormap 名称 (如 'viridis', 'coolwarm', 'plasma')。
    vmin/vmax : float, optional
        手动指定颜色条的范围。
    """

    nodes = mesh.nodes.coords.cpu().numpy()
    x_min, y_min = nodes.min(axis=0)
    x_max, y_max = nodes.max(axis=0)
    
    x = np.linspace(x_min, x_max, grid_res)
    y = np.linspace(y_min, y_max, grid_res)
    X, Y = np.meshgrid(x, y)
    pts = np.column_stack([X.ravel(), Y.ravel()])  # (N, 2) 展平的网格坐标

    ccs = mesh.cells.centroids.detach().cpu().numpy()  # (n_cells, 2) 单元中心坐标
    
    # 使用线性插值将 values 映射到 ccs 上
    Z = griddata(
        points=ccs,
        values=values,
        xi=pts,
        method='linear', 
        fill_value=np.nan 
    )

    # 3. 处理几何边界与空洞 (Masking)
    # 标记在外边界内的点
    outer = nodes[mesh.nodes.outer_loop.cpu().numpy()]
    mask = MplPath(outer).contains_points(pts)
    # 剔除所有内部空洞区域的点
    for v_nodes in mesh.nodes.void_loops:
        ring = nodes[v_nodes.cpu().numpy()]
        mask &= ~MplPath(ring).contains_points(pts) 
    # 应用掩码，并将结果重塑回 2D 网格形状
    Z = np.where(mask, Z, np.nan).reshape(X.shape)
    
    fig, ax = plt.subplots(1, 1, figsize=(4, 4), dpi =300)
    im = ax.pcolormesh(X, Y, Z, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=ax, label="Value")
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()  
    plt.close(fig)

def plot_comparison(
    mesh,
    ref: np.ndarray,
    pred: np.ndarray,
    grid_res: int = 200,
    save_path: Optional[str] = None,
    field_label: str = "ln(T)",
) -> None:
    """
    并列绘制 Reference, Prediction 以及 Difference 三张物理场对比图。
    """
    # 准备基础数据与网格
    nodes = mesh.nodes.coords.cpu().numpy()
    ccs = mesh.cells.centroids.detach().cpu().numpy()
    
    # 生成规则网格用于插值
    x_min, y_min = nodes.min(axis=0)
    x_max, y_max = nodes.max(axis=0)
    x = np.linspace(x_min, x_max, grid_res)
    y = np.linspace(y_min, y_max, grid_res)
    X, Y = np.meshgrid(x, y)
    pts = np.column_stack([X.ravel(), Y.ravel()])

    # 计算几何掩码 (处理外边界与内部空洞)
    outer = nodes[mesh.nodes.outer_loop.cpu().numpy()]
    mask = MplPath(outer).contains_points(pts)
    for v_nodes in mesh.nodes.void_loops:
        ring = nodes[v_nodes.cpu().numpy()]
        mask &= ~MplPath(ring).contains_points(pts)

    # 定义插值与掩码应用的辅助函数
    def interpolate_field(values):
        Z = griddata(points=ccs, values=values, xi=pts, method='linear', fill_value=np.nan)
        return np.where(mask, Z, np.nan).reshape(X.shape)

    # 对三种数据进行插值
    Z_ref = interpolate_field(ref)
    Z_pred = interpolate_field(pred)
    Z_diff = np.abs(Z_pred - Z_ref)  # 直接在网格上计算差值

    # 创建一行三列的画布
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    titles = [f"Reference {field_label}", f"Predicted {field_label}", "Abs Difference"]
    
    # 统一物理场的颜色范围 (取参考值和预测值的整体极值)
    vmin_field = min(np.nanmin(Z_ref), np.nanmin(Z_pred))
    vmax_field = max(np.nanmax(Z_ref), np.nanmax(Z_pred))
    # 差值场的颜色范围 (取绝对值的最大值，保证正负对称)
    vmax_diff = np.nanmax(np.abs(Z_diff))
    vmin_diff = np.nanmin(np.abs(Z_diff))

    fields = [Z_ref, Z_pred, Z_diff]
    cmaps = ['viridis', 'viridis', 'coolwarm']
    vmins = [vmin_field, vmin_field, vmin_diff]
    vmaxs = [vmax_field, vmax_field, vmax_diff]

    # 循环绘制三个子图
    for i, ax in enumerate(axes):
        im = ax.pcolormesh(X, Y, fields[i], shading="auto", cmap=cmaps[i], 
                        vmin=vmins[i], vmax=vmaxs[i])
        
        # 为每个子图添加独立的 colorbar
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(field_label if i < 2 else "Error")
        
        ax.set_title(titles[i], fontsize=14)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x"); ax.set_ylabel("y")

    plt.tight_layout(rect=[0, 0, 1, 0.96]) # 调整布局防止标题重叠
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

def _to_np_xy(arr: ArrayLike) -> np.ndarray:
    """Convert (N, 2) torch/numpy to a NumPy (N, 2) float array."""
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().numpy()
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected (N, 2) array, got shape {arr.shape}.")
    return arr

def _min_dist_to_edges(
    query: np.ndarray,
    edge_a: np.ndarray,
    edge_b: np.ndarray,
) -> np.ndarray:
    """Per-query minimum distance to any line segment in (edge_a, edge_b).

    Args:
        query: (Q, 2) sample points.
        edge_a, edge_b: (E, 2) segment endpoints.

    Returns:
        (Q,) array of min distances. Returns inf when there are no edges.
    """
    if edge_a.shape[0] == 0 or query.shape[0] == 0:
        return np.full(query.shape[0], np.inf)
    ab = edge_b - edge_a                                 # (E, 2)
    ab_sq = (ab ** 2).sum(axis=-1)                       # (E,)
    ap = query[:, None, :] - edge_a[None, :, :]          # (Q, E, 2)
    t = (ap * ab[None, :, :]).sum(axis=-1) / np.maximum(ab_sq[None, :], 1e-30)
    t = np.clip(t, 0.0, 1.0)
    closest = edge_a[None, :, :] + t[:, :, None] * ab[None, :, :]
    return np.linalg.norm(query[:, None, :] - closest, axis=-1).min(axis=1)


def plot_pinn_setup(
    mesh: MeshData,
    xy_residual: ArrayLike,
    xy_dirichlet: ArrayLike,
    xy_neumann: ArrayLike,
    q_neumann: Optional[ArrayLike] = None,
    save_path: Optional[str] = None,
    show: bool = False,
    tol: float = 1e-6,
) -> dict:
    """Plot the irregular domain with the supplied collocation / BC samples
    overlaid, and validate that each set lies where it should.

    Args:
        mesh:        MeshData with `mesh.nodes`, `mesh.faces`, etc.
        xy_residual: (N_r, 2) interior collocation points to overlay.
        xy_dirichlet:(N_d, 2) sampled Dirichlet boundary points.
        xy_neumann:  (N_n, 2) sampled Neumann boundary points.
        q_neumann:   optional (N_n,) or (N_n, 1) prescribed flux at each Neumann
                     sample. Rows with q == 0 are drawn red (no-flow); rows with
                     q != 0 are drawn blue (prescribed-flux). When omitted the
                     full Neumann set is drawn blue.
        save_path:   optional PNG path.
        show:        call plt.show() before closing.
        tol:         max distance (in physical units) at which a boundary
                     sample is considered "on" the corresponding edge group.

    Returns:
        dict report keyed:
            interior_valid / dirichlet_valid / neumann_valid : bool
            interior_bad_idx / dirichlet_bad_idx / neumann_bad_idx : np.ndarray
            interior_n / dirichlet_n / neumann_n : int
            dirichlet_max_dist / neumann_max_dist : float
    """
    # ---------- normalize inputs ---------- #
    xy_r = _to_np_xy(xy_residual)
    xy_d = _to_np_xy(xy_dirichlet)
    xy_n = _to_np_xy(xy_neumann)
    q_n = None
    if q_neumann is not None:
        if isinstance(q_neumann, torch.Tensor):
            q_n = q_neumann.detach().cpu().numpy()
        else:
            q_n = np.asarray(q_neumann)
        q_n = q_n.reshape(-1)
        if q_n.shape[0] != xy_n.shape[0]:
            raise ValueError(
                f"q_neumann length {q_n.shape[0]} doesn't match xy_neumann {xy_n.shape[0]}"
            )

    nodes_np = mesh.nodes.coords.detach().cpu().numpy()

    # ---------- validate interior points ---------- #
    outer_path, void_paths = mesh._domain_paths()
    inside = mesh._in_domain(xy_r, outer_path, void_paths) if xy_r.size else np.empty(0, dtype=bool)
    interior_bad = np.where(~inside)[0]

    # ---------- validate boundary samples against their edge group ---------- #
    def _check_group(query, group):
        if query.shape[0] == 0:
            return np.empty(0, dtype=np.int64), 0.0
        ep = mesh.faces.bnd_endpoints[group].detach().cpu().numpy()
        if ep.shape[0] == 0:
            return np.arange(query.shape[0]), float("inf")
        a, b = nodes_np[ep[:, 0]], nodes_np[ep[:, 1]]
        d = _min_dist_to_edges(query, a, b)
        bad = np.where(d > tol)[0]
        return bad, float(d.max()) if d.size else 0.0

    dir_bad, dir_max_d = _check_group(xy_d, "dirichlet")
    neu_bad, neu_max_d = _check_group(xy_n, "neumann")

    # ---------- plot ---------- #
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))

    # Boundary edges colored by physical role:
    #   green = Dirichlet, blue = prescribed-flux Neumann, red = no-flow.
    # No-flow edges are the Neumann subset whose stored q_N value is zero.
    neu_vals_full = mesh.faces.bnd_values["neumann"].detach().cpu().numpy()
    is_noflow_edge = (neu_vals_full == 0)
    ep_dir = mesh.faces.bnd_endpoints["dirichlet"].detach().cpu().numpy()
    ep_neu = mesh.faces.bnd_endpoints["neumann"].detach().cpu().numpy()
    for ep, color, label in (
        (ep_dir,                     "tab:green", "Dirichlet edges"),
        (ep_neu[~is_noflow_edge],    "tab:blue",  "Neumann edges (q_N ≠ 0)"),
        (ep_neu[is_noflow_edge],     "tab:red",   "No-flow edges (q_N = 0)"),
    ):
        for ai, bi in ep:
            ax.plot([nodes_np[ai, 0], nodes_np[bi, 0]],
                    [nodes_np[ai, 1], nodes_np[bi, 1]],
                    color=color, lw=1.0, alpha=0.85)
        ax.plot([], [], color=color, lw=2, label=label)

    # Residual points
    if xy_r.size:
        good = np.setdiff1d(np.arange(xy_r.shape[0]), interior_bad)
        ax.scatter(xy_r[good, 0], xy_r[good, 1], s=4, color="black", alpha=0.5,
                   label=f"residual ({xy_r.shape[0]})")
        if interior_bad.size:
            ax.scatter(xy_r[interior_bad, 0], xy_r[interior_bad, 1], s=40,
                       marker="x", color="red", linewidths=1.5,
                       label=f"residual INVALID ({interior_bad.size})")

    # Dirichlet samples
    if xy_d.size:
        good = np.setdiff1d(np.arange(xy_d.shape[0]), dir_bad)
        ax.scatter(xy_d[good, 0], xy_d[good, 1], s=22, marker="o",
                   color="tab:green", edgecolors="black", linewidths=0.3,
                   alpha=0.9, label=f"Dirichlet samples ({xy_d.shape[0]})")
        if dir_bad.size:
            ax.scatter(xy_d[dir_bad, 0], xy_d[dir_bad, 1], s=80, marker="x",
                       color="red", linewidths=1.8,
                       label=f"Dirichlet INVALID ({dir_bad.size})")

    # Neumann samples — split by q value when provided.
    if xy_n.size:
        good = np.setdiff1d(np.arange(xy_n.shape[0]), neu_bad)
        if q_n is not None:
            noflow_mask = (q_n == 0)
            flux_idx   = np.intersect1d(good, np.where(~noflow_mask)[0])
            noflow_idx = np.intersect1d(good, np.where( noflow_mask)[0])
            if flux_idx.size:
                ax.scatter(xy_n[flux_idx, 0], xy_n[flux_idx, 1], s=22, marker="s",
                           color="tab:blue", edgecolors="black", linewidths=0.3,
                           alpha=0.9,
                           label=f"Neumann samples (q_N ≠ 0; {flux_idx.size})")
            if noflow_idx.size:
                ax.scatter(xy_n[noflow_idx, 0], xy_n[noflow_idx, 1], s=22, marker="s",
                           color="tab:red", edgecolors="black", linewidths=0.3,
                           alpha=0.9,
                           label=f"No-flow samples (q_N = 0; {noflow_idx.size})")
        else:
            ax.scatter(xy_n[good, 0], xy_n[good, 1], s=22, marker="s",
                       color="tab:blue", edgecolors="black", linewidths=0.3,
                       alpha=0.9, label=f"Neumann samples ({xy_n.shape[0]})")
        if neu_bad.size:
            ax.scatter(xy_n[neu_bad, 0], xy_n[neu_bad, 1], s=80, marker="x",
                       color="red", linewidths=1.8,
                       label=f"Neumann INVALID ({neu_bad.size})")

    n_bad_total = int(interior_bad.size + dir_bad.size + neu_bad.size)
    status = "all valid" if n_bad_total == 0 else f"{n_bad_total} INVALID sample(s)"
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title(f"Hanford domain — collocation + BC sampling ({status})")
    ax.legend(loc="upper right", fontsize=8)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    return dict(
        interior_n=int(xy_r.shape[0]),
        dirichlet_n=int(xy_d.shape[0]),
        neumann_n=int(xy_n.shape[0]),
        interior_valid=bool(interior_bad.size == 0),
        dirichlet_valid=bool(dir_bad.size == 0),
        neumann_valid=bool(neu_bad.size == 0),
        interior_bad_idx=interior_bad,
        dirichlet_bad_idx=dir_bad,
        neumann_bad_idx=neu_bad,
        dirichlet_max_dist=dir_max_d,
        neumann_max_dist=neu_max_d,
    )

def plot_training_history(
    history: List[Tuple[Union[int, str], float]], 
    save_path: str = None
) -> None:
    """
    根据返回的 history 绘制损失函数下降曲线。
    
    Parameters
    ----------
    history : List of tuples
        格式为 [(epoch, loss), ...]，其中 epoch 可以是 int 或 "lbfgs"。
    save_path : str, optional
        图片保存路径。
    """

    adam_epochs = []
    adam_losses = []
    lbfgs_loss = None
    for step, loss in history:
        if isinstance(step, int):
            adam_epochs.append(step)
            adam_losses.append(loss)
        elif step == "lbfgs":
            lbfgs_loss = loss

    plt.figure(figsize=(4, 4))
    if adam_epochs:
        plt.plot(adam_epochs, adam_losses, label='Adam Training Loss', color='#1f77b4', linewidth=2)

    if lbfgs_loss is not None:
        final_epoch = adam_epochs[-1] if adam_epochs else 0
        plt.scatter(final_epoch, lbfgs_loss, color='#d62728', s=100, marker='*', 
                    label=f'L-BFGS Final (Loss={lbfgs_loss:.4e})', zorder=5)
        
        if adam_epochs:
            plt.plot([final_epoch, final_epoch], [adam_losses[-1], lbfgs_loss], 
                    color='gray', linestyle='--', alpha=0.5)

    plt.title('Training Loss Curve', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss (MSE)', fontsize=12)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.legend(fontsize=10)
    plt.yscale('log') 
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Loss curve saved to {save_path}")
    
    plt.show()
    plt.close()

######################## PSD ################################
def compute_psd2d(
    field: np.ndarray,
    hann_window: bool = True,
    dx: float = 1.0,
    dy: float = 1.0,
    shift: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes the 2D Power Spectral Density (PSD) of a spatial field.
    The PSD is defined as S(f1, f2) = (1 / (N1 * N2)) * |FFT2{field - mean(field)}|^2.

    Args:
        field: 2D spatial field sampled on a uniform grid.
        hann_window: If True, applies a separable 2D Hann window to reduce boundary artifacts.
        dx: Grid spacing in the x1-direction.
        dy: Grid spacing in the x2-direction.
        shift: If True, shifts the zero-frequency component to the center.

    Returns:
        A tuple containing:
        - S: 2D power spectral density (shape: N1, N2).
        - f1: Spatial frequency coordinates for the first dimension.
        - f2: Spatial frequency coordinates for the second dimension.
    """
    def _hann2d(n1: int, n2: int) -> np.ndarray:
        w1 = np.hanning(n1)
        w2 = np.hanning(n2)
        return np.outer(w1, w2)

    nx1, nx2 = field.shape
    x = field.copy()
    x -= x.mean()

    if hann_window:
        x *= _hann2d(nx1, nx2)

    y_fft = np.fft.fft2(x)
    s_psd = (np.abs(y_fft) ** 2) / (nx1 * nx2)

    f1 = np.fft.fftfreq(nx1, d=dx)
    f2 = np.fft.fftfreq(nx2, d=dy)

    if shift:
        s_psd = np.fft.fftshift(s_psd)
        f1 = np.fft.fftshift(f1)
        f2 = np.fft.fftshift(f2)

    return s_psd, f1, f2

def radial_average_psd(
    s_psd: np.ndarray,
    f1: np.ndarray,
    f2: np.ndarray,
    nbins: int = 64
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes the radially averaged (isotropic) 1D PSD from a 2D PSD.

    Args:
        s_psd: 2D Power Spectral Density array.
        f1: Frequency coordinates for dimension 1.
        f2: Frequency coordinates for dimension 2.
        nbins: Number of radial bins for averaging.

    Returns:
        A tuple containing:
        - f_centers: Radial frequency bin centers.
        - s_radial: Radially averaged PSD values corresponding to f_centers.
    """
    f2_mesh, f1_mesh = np.meshgrid(f2, f1)
    f_radial = np.sqrt(f1_mesh**2 + f2_mesh**2)

    edges = np.linspace(0, f_radial.max(), nbins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    s_rad = np.zeros(nbins)

    for k in range(nbins):
        mask = (f_radial >= edges[k]) & (f_radial < edges[k + 1])
        if np.any(mask):
            s_rad[k] = s_psd[mask].mean()
        else:
            s_rad[k] = np.nan

    # Filter out NaNs
    valid_mask = np.isfinite(s_rad)
    return centers[valid_mask], s_rad[valid_mask]

def plot_comparison_psd_2d(
    f1: np.ndarray,
    f2: np.ndarray,
    s_pred: np.ndarray,
    s_ref: np.ndarray,
    **kwargs
) -> None:
    """
    Plots 2D PSD comparison (Prediction vs Reference vs Error).

    Args:
        f1: Frequency coordinates (dim 1).
        f2: Frequency coordinates (dim 2).
        s_pred: Predicted PSD.
        s_ref: Reference PSD.
        **kwargs: Visualization settings (log_scale, figsize, etc.).
    """
    figsize = kwargs.get('figsize', (12, 4))
    dpi = kwargs.get('dpi', DPI)
    fontsize = kwargs.get('fontsize', LABEL_SIZE)
    labelsize = kwargs.get('labelsize', FONT_SIZE)
    cmap = kwargs.get('cmap', 'viridis')
    subtitle = kwargs.get('subtitle', True)
    eps = kwargs.get('eps', 1e-12)
    log_scale = kwargs.get('log_scale', True)

    if log_scale:
        a = np.log10(s_pred + eps)
        b = np.log10(s_ref + eps)
        cbar_label = r"$\log_{10}(S)$"
    else:
        a = s_pred
        b = s_ref
        cbar_label = r"$S$"

    diff = np.abs(s_pred - s_ref)
    diff_label = r"$|S_{\mathrm{pred}}-S_{\mathrm{ref}}|$"
    diff_plot = np.log10(diff + eps) if log_scale else diff
    diff_cbar = r"$\log_{10}(\Delta S)$" if log_scale else diff_label

    extent = [f2[0], f2[-1], f1[0], f1[-1]]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, dpi=dpi, figsize=figsize)

    # Prediction
    im1 = ax1.imshow(a, origin="lower", aspect="auto", extent=extent, cmap=cmap)
    fig.colorbar(im1, ax=ax1, fraction=0.05, pad=0.05, label=cbar_label)
    ax1.tick_params(axis='both', which='major', labelsize=labelsize)
    ax1.set_xlabel(r"$f_2$ ", fontsize=fontsize)
    ax1.set_ylabel(r"$f_1$ ", fontsize=fontsize)
    if subtitle:
        ax1.set_title("Prediction", fontsize=fontsize)

    # Reference
    im2 = ax2.imshow(b, origin="lower", aspect="auto", extent=extent, cmap=cmap)
    fig.colorbar(im2, ax=ax2, fraction=0.05, pad=0.05, label=cbar_label)
    ax2.tick_params(axis='both', which='major', labelsize=labelsize)
    ax2.set_xlabel(r"$f_2$ ", fontsize=fontsize)
    ax2.set_ylabel(r"$f_1$ ", fontsize=fontsize)
    if subtitle:
        ax2.set_title("Reference", fontsize=fontsize)

    # Error
    im3 = ax3.imshow(diff_plot, origin="lower", aspect="auto", extent=extent, cmap=cmap)
    fig.colorbar(im3, ax=ax3, fraction=0.05, pad=0.05, label=diff_cbar)
    ax3.tick_params(axis='both', which='major', labelsize=labelsize)
    ax3.set_xlabel(r"$f_2$", fontsize=fontsize)
    ax3.set_ylabel(r"$f_1$", fontsize=fontsize)
    if subtitle:
        ax3.set_title("Point error", fontsize=fontsize)

    fig.tight_layout()
    plt.show()

def plot_radial_psd_curves(
    s_pred: np.ndarray,
    s_ref: np.ndarray,
    f1: np.ndarray,
    f2: np.ndarray,
    nbins: int = 80,
    **kwargs
) -> None:
    """
    Radially averages 2D PSDs and plots 1D PSD curves vs radial frequency.

    Args:
        s_pred: Predicted 2D PSD.
        s_ref: Reference 2D PSD.
        f1: Frequency coordinates (dim 1).
        f2: Frequency coordinates (dim 2).
        nbins: Number of radial bins.
        **kwargs: Plotting arguments (loglog, normalize, figsize, save_fig).
    """
    dpi = kwargs.get('dpi', DPI)
    fontsize = kwargs.get('fontsize', LABEL_SIZE)
    labelsize = kwargs.get('labelsize', FONT_SIZE)
    lw = kwargs.get("lw", 2.0)
    eps = kwargs.get('eps', 1e-12)
    loglog = kwargs.get('loglog', True)
    normalize = kwargs.get('normalize', False)
    save_fig = kwargs.get('save_fig', None)

    fr, sref_r = radial_average_psd(s_ref, f1, f2, nbins=nbins)
    _, spred_r = radial_average_psd(s_pred, f1, f2, nbins=nbins)

    # Restrict to well-sampled radii (important for rectangular grids)
    fmax = min(np.max(np.abs(f1)), np.max(np.abs(f2)))
    valid_mask = fr <= fmax
    fr, sref_r, spred_r = fr[valid_mask], sref_r[valid_mask], spred_r[valid_mask]

    if normalize:
        sref_r = sref_r / (np.sum(sref_r) + eps)
        spred_r = spred_r / (np.sum(spred_r) + eps)

    plt.figure(figsize=kwargs.get("figsize", (3, 3)), dpi=dpi)
    plt.plot(fr, sref_r, color="blue", linestyle="-", label="Ref", linewidth=lw)
    plt.plot(fr, spred_r, color="red", linestyle="--", label="Pred", linewidth=lw)

    plt.xlabel(r"Radial frequency", fontsize=fontsize)
    plt.ylabel(r"Radially averaged PSD", fontsize=fontsize)
    plt.tick_params(axis='both', which='major', labelsize=labelsize)

    if loglog:
        plt.xscale("log")
        plt.yscale("log")
        # Avoid log(0) issues
        min_val = max(np.min([sref_r[sref_r > 0].min(), spred_r[spred_r > 0].min()]), eps)
        plt.ylim(bottom=min_val)

    plt.legend(fontsize=labelsize)
    plt.tight_layout()

    if save_fig is not None:
        plt.savefig(save_fig, bbox_inches="tight")
    plt.show()

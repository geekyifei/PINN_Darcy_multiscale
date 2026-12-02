"""
Empirical-NTK demonstration of DNN spectral bias for multiscale log-conductivity fields.

--------------
The field is available in analytical closed form:

    C_gamma = var_y * kron(C_y, C_x),   C[i,j] = exp(-((s_i - s_j)/gamma)^2).

The covariance is projected onto the kernel exactly:

    E_i = q_i^T C_gamma q_i     for every NTK eigenvector q_i
                                (``covariance_projected_energy``)

Separability makes this a pair of small matrix products per eigenvector, so the
full N x N covariance is never formed, and because ``Q`` is orthogonal,
``sum_i E_i = tr(C) = N * var_y`` holds to machine precision -- a self-test the
old realization-averaged estimator failed by up to 2.7%.

What this script computes, and nothing else
-------------------------------------------
    K                the empirical NTK
    lambda_i, q_i    its eigenvalues and eigenvectors
    rank             the numerical rank, lambda_i > eig_floor * lambda_1
    k_res            the network's resolvable bandwidth
    E_i(gamma)       the exact covariance-projected modal energies

The residual curve R_gamma(t) and everything derived from it are built from
``lambda_i`` and ``E_i`` downstream, in ntk_gamma_mse_vs_time.py.

Frequency content of the kernel
-------------------------------
The old wavenumber axis was a heuristic: reshape each eigenvector, 2D-FFT it,
call the argmax "its" wavenumber, then bin the eigenvalues.  That had two
defects.  Eigenvalues within one bin spanned decades, so the bin statistic was
arbitrary (mean and median differed by orders of magnitude).  Worse, the ~16300
eigenvectors below the float64 floor are defined only up to an arbitrary
rotation within the null space, so a per-eigenvector frequency label there
carries no information at all.

It is replaced by one exact, rotation-invariant quantity indexed by the fixed
Fourier basis ``e_m[x] = exp(2 pi i m . x / n) / sqrt(N)`` rather than by
eigenvectors:

    learnable(m) = sum_{i <= rank} |q_i^H e_m|^2   (``resolved_fourier_overlap``)

the share of a wavenumber-``m`` error lying in the resolved (non-null) part of
the kernel.  Its complement ``rho_m(inf) = 1 - learnable(m)`` is the share that
gradient flow cannot remove at *any* time.  Summing over the whole resolved
block makes it invariant under rotations inside either subspace, so it is a
property of the kernel rather than of a particular eigenbasis.  The bandwidth
``k_res`` is defined from it: the largest ``k`` at which at least half the error
is learnable.

Computational note
------------------
With ``width = 1000`` the network has 1,005,001 parameters, so the full
Jacobian on ``N`` points needs ``N * 1.005e6 * 8`` bytes -- 132 GB for a
128x128 grid.  The Gram matrix is therefore accumulated as
``K = sum_c J_c J_c^T`` over contiguous *parameter* chunks ``c``.  This is
algebraically identical to ``J @ J.T``; it just never materialises ``J``.

That accumulation is ``N^2 P`` flops -- 2.7e14 at 128x128 -- and is essentially
the whole cost of the script, so it is the one step with a GPU path
(``--device cuda``).  Everything after it is O(N^2) or better and stays on the
host; in particular the eigendecomposition does *not* move, because float64
runs at 1/64 rate on consumer NVIDIA cards and LAPACK wins outright there.  GPU
and CPU results differ only in summation order, i.e. in the last bits.

Usage
-----
    python ntk_spectral_bias.py                 # 128x128 NTK grid, ~1 h
    python ntk_spectral_bias.py --device cuda   # ditto, Gram on the GPU
    python ntk_spectral_bias.py --ntk-grid 64   # 16x cheaper, same conclusions
    python ntk_spectral_bias.py --quick         # fast smoke test

Requires torch >= 2.0 for ``torch.func``.

Outputs
    results/ntk_spectral_bias_<grid>.npz   spectrum, eigenvectors, exact E_i
    results/summary_<grid>.json            per-gamma scalars
"""

from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
sys.path.insert(0, str(DATA_DIR))

# Imported before numpy on purpose: cap_thread_pools has to run first, or scipy
# and torch each spin up an uncapped OpenMP pool and LAPACK collapses.  See
# common.cap_thread_pools for the measurement.
from common import EIG_FLOOR, cap_thread_pools  # noqa: E402

cap_thread_pools()

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.func import jacrev, vmap  # noqa: E402

from kle_lognormal_gaussian_separable import (  # noqa: E402
    OUTPUT_DIR,
    GAMMAS,
    cell_centers,
    characteristic_wavenumber,
    gaussian_covariance_1d,
    n_modes_for_energy,
)

torch.set_default_dtype(torch.float64)


# ==========================================================================
# Configuration
# ==========================================================================


@dataclass
class Config:
    # Domain (must match the KLE ensembles)
    Lx: float = 0.5
    Ly: float = 0.5

    # NTK collocation grid (uniform, cell-centered)
    ntk_grid: int = 128

    # Network
    width: int = 1000
    activation: str = "tanh"
    input_scale: str = "unit"      # "unit": [0,L] -> [-1,1]; "raw": as-is
    net_seed: int = 0

    # Correlation lengths of the target covariance
    gammas: tuple[float, ...] = GAMMAS

    # Numerics / bookkeeping
    device: str = "auto"                 # "auto" | "cpu" | "cuda"; Gram only
    jac_mem_gb: float = 4.0
    example_batch: int = 256
    eig_floor: float = EIG_FLOOR         # rel. floor: below it lambda is noise
    kle_energy: float = 0.99             # eps: shared by KLE truncation and k_99
    n_q_archive: int = 512               # leading eigenvectors kept in the npz
    verify: bool = True
    result_dir: str = "results"


ACTIVATIONS = {"tanh": torch.tanh, "relu": torch.relu, "gelu": torch.nn.functional.gelu}


# ==========================================================================
# Network with flat parameter vector
# ==========================================================================


def parameter_count(width: int) -> int:
    return 2 * width + width + width * width + width + width + 1


def init_flat_parameters(width: int, seed: int) -> torch.Tensor:
    """Standard PyTorch ``nn.Linear`` initialisation, flattened into one vector."""
    torch.manual_seed(seed)
    layers = [nn.Linear(2, width), nn.Linear(width, width), nn.Linear(width, 1)]
    parts = []
    for layer in layers:
        parts.append(layer.weight.detach().reshape(-1))
        parts.append(layer.bias.detach().reshape(-1))
    theta = torch.cat(parts).to(torch.float64).contiguous()
    assert theta.numel() == parameter_count(width)
    return theta


def net_forward(theta: torch.Tensor, x: torch.Tensor, width: int, act) -> torch.Tensor:
    """Scalar output of a 2-hidden-layer MLP for a single input ``x`` of shape (2,)."""
    o = 0
    W1 = theta[o:o + 2 * width].view(width, 2);      o += 2 * width
    b1 = theta[o:o + width];                          o += width
    W2 = theta[o:o + width * width].view(width, width); o += width * width
    b2 = theta[o:o + width];                          o += width
    W3 = theta[o:o + width].view(1, width);           o += width
    b3 = theta[o:o + 1]

    h = act(W1 @ x + b1)
    h = act(W2 @ h + b2)
    return (W3 @ h + b3).reshape(())


# ==========================================================================
# Empirical NTK
# ==========================================================================


def resolve_device(name: str) -> torch.device:
    """Map the ``--device`` choice onto a real device.

    ``mps`` is refused rather than silently downcast: Apple's backend has no
    float64, and every linear-algebra step in this study is float64.
    """
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "mps":
        raise ValueError("mps has no float64 support; use --device cpu or cuda")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda, but torch.cuda.is_available() is False")
    return torch.device(name)


def parameter_chunks(n_params: int, n_points: int, mem_gb: float) -> list[tuple[int, int]]:
    """Contiguous parameter ranges whose Jacobian block fits in ``mem_gb``."""
    per_col = n_points * 8
    chunk = int(max(2000, min(n_params, (mem_gb * 1024 ** 3) // per_col)))
    return [(lo, min(lo + chunk, n_params)) for lo in range(0, n_params, chunk)]


def jacobian_block(
    theta: torch.Tensor, X: torch.Tensor, lo: int, hi: int,
    width: int, act, example_batch: int, out: torch.Tensor,
) -> None:
    """Fill ``out`` (shape ``(hi-lo, N)``) with ``d f(x_n) / d theta[lo:hi]``.

    ``out`` is a tensor on ``theta``'s device.  It is stored transposed so that
    on the CPU path ``out.T`` is Fortran-contiguous and can be handed to BLAS
    ``dsyrk`` without a copy.
    """
    left = theta[:lo].clone()
    right = theta[hi:].clone()
    theta_chunk = theta[lo:hi].clone()

    def f_chunk(tc: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        full = torch.cat([left, tc, right])
        return net_forward(full, x, width, act)

    jac = vmap(jacrev(f_chunk), in_dims=(None, 0))
    for i0 in range(0, X.shape[0], example_batch):
        i1 = min(i0 + example_batch, X.shape[0])
        out[:, i0:i1] = jac(theta_chunk, X[i0:i1]).T      # (b, hi-lo) -> (hi-lo, b)


def empirical_ntk(
    X: torch.Tensor, cfg: Config, verbose: bool = True
) -> np.ndarray:
    """Gram matrix ``K[i,j] = <grad_theta f(x_i), grad_theta f(x_j)>`` in float64.

    Always returned on the host as numpy, whatever ``cfg.device`` was used.
    """
    device = resolve_device(cfg.device)
    act = ACTIVATIONS[cfg.activation]
    theta = init_flat_parameters(cfg.width, cfg.net_seed).to(device)
    X = X.to(device)
    n_params = theta.numel()
    n_points = X.shape[0]

    chunks = parameter_chunks(n_params, n_points, cfg.jac_mem_gb)
    max_chunk = max(hi - lo for lo, hi in chunks)
    if verbose:
        print(f"  device          : {device}")
        print(f"  parameters      : {n_params:,}")
        print(f"  points          : {n_points:,}")
        print(f"  parameter chunks: {len(chunks)} "
              f"(<= {max_chunk * n_points * 8 / 1024**3:.2f} GB per Jacobian "
              f"block, plus {n_points**2 * 8 / 1024**3:.2f} GB for the Gram)")

    on_gpu = device.type != "cpu"
    if on_gpu:
        K = torch.zeros((n_points, n_points), dtype=torch.float64, device=device)
        buf = torch.empty((max_chunk, n_points), dtype=torch.float64, device=device)
        dsyrk = None
    else:
        # The Gram is Fortran-ordered and the Jacobian buffer is aliased by a
        # torch view, so blocks are written straight into the array BLAS reads.
        K = np.zeros((n_points, n_points), dtype=np.float64, order="F")
        buf_np = np.empty((max_chunk, n_points), dtype=np.float64)
        buf = torch.from_numpy(buf_np)
        try:
            from scipy.linalg.blas import dsyrk
        except ImportError:                               # pragma: no cover
            dsyrk = None

    t0 = time.time()
    for c, (lo, hi) in enumerate(chunks):
        view = buf[: hi - lo]
        jacobian_block(theta, X, lo, hi, cfg.width, act, cfg.example_batch, view)
        if on_gpu:
            K.addmm_(view.T, view)                        # K += J_c^T J_c
        elif dsyrk is not None:
            K = dsyrk(1.0, buf_np[: hi - lo].T, beta=1.0, c=K, trans=0,
                      lower=0, overwrite_c=1)
        else:                                             # pragma: no cover
            K += buf_np[: hi - lo].T @ buf_np[: hi - lo]
        if verbose:
            done = (c + 1) / len(chunks)
            el = time.time() - t0
            print(f"    chunk {c+1:3d}/{len(chunks)}  "
                  f"elapsed {el:7.1f}s  eta {el*(1-done)/done:7.1f}s", flush=True)
    del view, buf

    if on_gpu:
        # addmm_ writes the full matrix, so there is no triangle to mirror.
        K_host = K.cpu().numpy()
        del K
        torch.cuda.empty_cache()
        return K_host

    del buf_np
    if dsyrk is not None:
        # dsyrk filled the upper triangle only; mirror it in place, block by
        # block, so a 16384^2 Gram never needs a second full-size temporary.
        b = 2048
        for i0 in range(0, n_points, b):
            i1 = min(i0 + b, n_points)
            diag = K[i0:i1, i0:i1]
            K[i0:i1, i0:i1] = np.triu(diag) + np.triu(diag, 1).T
            if i1 < n_points:
                K[i1:, i0:i1] = K[i0:i1, i1:].T
    return K


def verify_ntk(X: torch.Tensor, cfg: Config, K: np.ndarray, n_check: int = 48) -> float:
    """Recompute a small NTK sub-block with one unchunked ``jacrev`` call."""
    device = resolve_device(cfg.device)
    act = ACTIVATIONS[cfg.activation]
    theta = init_flat_parameters(cfg.width, cfg.net_seed).to(device)

    def f(th: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return net_forward(th, x, cfg.width, act)

    idx = np.linspace(0, X.shape[0] - 1, n_check).astype(int)
    J = vmap(jacrev(f), in_dims=(None, 0))(theta, X[idx].to(device))   # (n_check, P)
    K_ref = (J @ J.T).cpu().numpy()
    K_sub = K[np.ix_(idx, idx)]
    return float(np.abs(K_ref - K_sub).max() / np.abs(K_ref).max())


# ==========================================================================
# Frequency content of the kernel, on the fixed Fourier basis
# ==========================================================================


def fft_wavenumbers(ny: int, nx: int) -> np.ndarray:
    """Radial wavenumber, in cycles per domain, of every full-FFT bin.

    ``np.fft.fftfreq(n) * n`` gives the signed integer frequencies
    ``0, 1, ..., n/2-1, -n/2, ..., -1``, which is the correct labelling for a
    real field: bin ``m`` and bin ``-m`` are the same physical oscillation.
    """
    ky = np.fft.fftfreq(ny) * ny
    kx = np.fft.fftfreq(nx) * nx
    return np.hypot(ky[:, None], kx[None, :])


def resolved_fourier_overlap(Q_res: np.ndarray, ny: int, nx: int) -> np.ndarray:
    """``P[i, my, mx] = |q_i^H e_m|^2`` for the numerically resolved eigenvectors.

    This is the object that makes frequency-resolved statements well posed.  The
    individual eigenvectors *below* the float64 floor are defined only up to an
    arbitrary rotation within the null space, so any per-eigenvector frequency
    label there is meaningless -- which is what invalidated the old
    "argmax of the eigenvector's power spectrum" heuristic.  Summing ``P`` over
    the resolved block is invariant under rotations inside either subspace, so
    every quantity built from it below is basis-independent.

    ``sum_m P[i, m] = ||q_i||^2 = 1`` by Parseval, which the driver checks.
    """
    V = Q_res.T.reshape(-1, ny, nx)
    F = np.fft.fft2(V, axes=(-2, -1)) / np.sqrt(ny * nx)
    return (F.real ** 2 + F.imag ** 2)


def shell_average(field: np.ndarray, k_rad: np.ndarray) -> dict[str, np.ndarray]:
    """Aggregate a per-bin map over integer radial shells ``|k| ~ b``.

    Mean, median and range are all reported: within a shell the values still
    vary (the kernel is isotropic only approximately), and quoting one number
    without its spread was one of the failure modes of the old binned curve.
    """
    b = np.rint(k_rad).astype(int)
    n_bins = int(b.max()) + 1
    out = {n: np.full(n_bins, np.nan) for n in ("mean", "median", "min", "max")}
    count = np.zeros(n_bins, dtype=int)
    flat_b, flat_v = b.ravel(), field.ravel()
    for i in range(n_bins):
        sel = flat_b == i
        count[i] = int(sel.sum())
        if count[i]:
            v = flat_v[sel]
            out["mean"][i] = v.mean()
            out["median"][i] = np.median(v)
            out["min"][i] = v.min()
            out["max"][i] = v.max()
    out["k"] = np.arange(n_bins, dtype=np.float64)
    out["count"] = count
    return out


def shell_overlap_matrix(P: np.ndarray, k_rad: np.ndarray) -> np.ndarray:
    """``S[i, b] = mean_{m in shell b} |q_i^H e_m|^2``.

    With ``S`` in hand the exact residual of a wavenumber-``k`` error under
    gradient flow is a closed form with no further reference to the kernel,

        rho_b(t) = sum_i S[i,b] exp(-4 lambda_i t) + (1 - sum_i S[i,b]),

    the trailing term being the share of that error lying in the NTK null
    space, which no amount of training removes.
    """
    b = np.rint(k_rad).astype(int)
    n_bins = int(b.max()) + 1
    flat = P.reshape(P.shape[0], -1)
    lab = b.ravel()
    S = np.zeros((P.shape[0], n_bins), dtype=np.float64)
    for i in range(n_bins):
        sel = lab == i
        if sel.any():
            S[:, i] = flat[:, sel].mean(axis=1)
    return S


def at_wavenumber(k99: float, k: np.ndarray, vals: np.ndarray) -> float:
    """Linearly interpolate a shell curve at the (generally non-integer) ``k99``.

    Interpolation is the one approximation anywhere in this script, because
    ``k_99`` falls between shells.  It affects exactly one reported column,
    ``learnable_at_k99``; ``R_inf`` answers the same question with no
    interpolation at all, so the two can be compared rather than trusted.
    """
    ok = np.isfinite(vals)
    if not ok.any():
        return float("nan")
    return float(np.interp(k99, k[ok], vals[ok]))


def resolvable_wavenumber(k: np.ndarray, learnable: np.ndarray,
                          threshold: float = 0.5) -> float:
    """Largest ``k`` at which at least ``threshold`` of the error is learnable.

    ``learnable(k) = 1 - rho_k(inf)`` is the share of a wavenumber-``k`` error
    that lies in the resolved (non-null) part of the kernel.  It falls
    monotonically from 1, so the crossing is a sharp, interpolation-free
    definition of the network's bandwidth -- unlike the old ``k_res``, which was
    the largest argmax label among resolved eigenvectors and therefore inherited
    the argmax's arbitrariness.
    """
    ok = np.isfinite(learnable) & (learnable >= threshold)
    return float(k[ok].max()) if ok.any() else 0.0


# ==========================================================================
# Exact projections of the field covariance
# ==========================================================================


def covariance_projected_energy(
    Q: np.ndarray, Cx: np.ndarray, Cy: np.ndarray, var_y: float,
    batch: int = 512,
) -> np.ndarray:
    """Exact ``E_i = q_i^T C q_i`` for every NTK eigenvector.

    ``C = var_y * kron(Cy, Cx)`` is separable and never formed: with
    ``Q[:, i]`` reshaped to ``V`` of shape ``(ny, nx)`` under the C-order
    convention ``index = iy * nx + ix`` (see ``build_grids``),

        q^T kron(Cy, Cx) q = sum(V * (Cy @ V @ Cx)),

    using the symmetry of ``Cx``.  This is the population quantity; nothing is
    estimated from realizations, so ``sum_i E_i = tr(C) = N * var_y`` holds to
    machine precision.
    """
    ny, nx = Cy.shape[0], Cx.shape[0]
    if Q.shape[0] != ny * nx:
        raise ValueError(f"Q has {Q.shape[0]} rows, expected {ny * nx}")
    out = np.empty(Q.shape[1], dtype=np.float64)
    for i0 in range(0, Q.shape[1], batch):
        i1 = min(i0 + batch, Q.shape[1])
        V = Q[:, i0:i1].T.reshape(i1 - i0, ny, nx)
        out[i0:i1] = np.einsum("bij,bij->b", V, Cy @ V @ Cx)
    return var_y * out


def kle_projected_energy(
    Q: np.ndarray, Ax: np.ndarray, Ay: np.ndarray, var_y: float,
    batch: int = 512,
) -> np.ndarray:
    """``E_i`` under the *truncated* KLE covariance that realizations actually have.

    ``ntk_train_vs_bound.py`` trains on draws from ``SeparableGaussianField``,
    which keeps ``m`` modes per direction.  Those draws have covariance
    ``var_y * kron(Ay Ay^T, Ax Ax^T)`` with ``A = U[:, :m] sqrt(lambda[:m])``,
    not the analytic RBF.  The relative difference is the discarded KLE energy
    (~5e-13 here), which is negligible against ``R(inf)`` for short correlation
    lengths but is the *same order* as ``R(inf)`` at ``gamma = 0.5``.  Archiving
    both makes that distinction checkable rather than assumed.
    """
    ny, nx = Ay.shape[0], Ax.shape[0]
    out = np.empty(Q.shape[1], dtype=np.float64)
    for i0 in range(0, Q.shape[1], batch):
        i1 = min(i0 + batch, Q.shape[1])
        V = Q[:, i0:i1].T.reshape(i1 - i0, ny, nx)
        W = np.einsum("pi,bij,jq->bpq", Ay.T, V, Ax)
        out[i0:i1] = np.einsum("bpq,bpq->b", W, W)
    return var_y * out


# ==========================================================================
# Figures
# ==========================================================================


def build_grid(cfg: Config):
    n = cfg.ntk_grid
    xg = cell_centers(cfg.Lx, n)
    yg = cell_centers(cfg.Ly, n)
    XX, YY = np.meshgrid(xg, yg, indexing="xy")          # (ny, nx)
    P = np.stack([XX.ravel(), YY.ravel()], axis=1)        # index = iy*nx + ix
    return xg, yg, P


def scale_inputs(P: np.ndarray, cfg: Config) -> np.ndarray:
    if cfg.input_scale == "raw":
        return P
    if cfg.input_scale == "unit":
        return 2.0 * P / np.array([cfg.Lx, cfg.Ly]) - 1.0
    raise ValueError(f"unknown input_scale {cfg.input_scale!r}")


def load_kle_basis(path: Path, grid: int):
    """Truncated KLE factors ``A = U[:, :m] sqrt(lambda[:m])`` from an ensemble.

    ``Ax``/``Ay`` are returned as ``None`` when the ensemble was built on a
    different grid than the NTK: the truncated-covariance diagnostic is then
    simply unavailable (it compares against *these* realizations), while the
    analytic RBF projection, which needs only the grid coordinates, still runs.
    """
    with np.load(path) as e:
        meta = dict(var_y=float(e["var_y"]), mean_y=float(e["mean_y"]),
                    retained_fraction=float(e["retained_fraction"]),
                    lambda_sorted=e["kle_lambda_sorted"],
                    grid=(int(e["Ny"]), int(e["Nx"])))
        if meta["grid"] != (grid, grid):
            return None, None, meta
        mx, my = int(e["mx"]), int(e["my"])
        Ax = e["Ux"][:, :mx] * np.sqrt(e["lambda_x"][:mx])
        Ay = e["Uy"][:, :my] * np.sqrt(e["lambda_y"][:my])
    return Ax, Ay, meta


def main() -> None:
    cfg = parse_args()
    res_dir = BASE_DIR / cfg.result_dir
    res_dir.mkdir(parents=True, exist_ok=True)
    n = cfg.ntk_grid
    print("=" * 78)
    print("NTK spectral bias vs log-conductivity correlation length")
    print("=" * 78)
    print(f"NTK grid        : {n} x {n} ({n**2} points) on [0,{cfg.Lx}]^2")
    print(f"network         : 2 -> {cfg.width} -> {cfg.width} -> 1, "
          f"{cfg.activation}, standard PyTorch init")
    print(f"input scaling   : {cfg.input_scale}")
    print(f"gammas          : {list(cfg.gammas)}")
    print("targets         : covariance operator, no realizations")
    print()

    xg, yg, pts = build_grid(cfg)
    n_train = pts.shape[0]
    X = torch.tensor(scale_inputs(pts, cfg), dtype=torch.float64)

    # ---- empirical NTK, computed ONCE -----------------------------------
    print("[1/6] empirical NTK (architecture + point locations only)")
    t0 = time.time()
    K = empirical_ntk(X, cfg)
    print(f"  done in {time.time()-t0:.1f}s")

    if cfg.verify:
        rel = verify_ntk(X, cfg, K)
        print(f"  chunked-vs-direct max rel. error: {rel:.3e}")
        if rel > 1e-10:
            raise RuntimeError("chunked NTK accumulation disagrees with jacrev")

    # ---- spectrum -------------------------------------------------------
    k_rad = fft_wavenumbers(n, n)
    print("[2/4] eigendecomposition (float64)")
    t0 = time.time()
    import scipy.linalg as spl
    trace_ref = float(np.trace(K))
    asym = float(np.abs(K[:512, :512] - K[:512, :512].T).max())
    # eigh returns ascending eigenvalues; overwrite_a avoids a 2 GB copy.
    w, Q = spl.eigh(K, driver="evd", overwrite_a=True, check_finite=False)
    del K
    lam = np.clip(w[::-1].copy(), 0.0, None)
    Q = np.ascontiguousarray(Q[:, ::-1])
    print(f"  done in {time.time()-t0:.1f}s   "
          f"lambda_1={lam[0]:.6e}  lambda_N={w[0]:.6e}  "
          f"asymmetry={asym:.2e}  "
          f"trace check={abs(lam.sum()-trace_ref)/lam.sum():.2e}")

    floor_abs = cfg.eig_floor * lam[0]
    rank = int((lam > floor_abs).sum())
    print(f"  numerical rank (lambda > {cfg.eig_floor:g} lambda_1): "
          f"{rank} of {n_train}")

    # ---- what gradient flow can and cannot do at each wavenumber --------
    #
    # The share of a wavenumber-m error lying in the resolved subspace.  This
    # is a rotation-invariant property of the kernel, unlike any per-eigenvector
    # frequency label, and it is what falls off a cliff at k_res.
    print("[3/4] resolved-subspace overlap  |q_i^H e_m|^2")
    t0 = time.time()
    ovl = resolved_fourier_overlap(Q[:, :rank], n, n)
    parseval = float(np.abs(ovl.sum(axis=(1, 2)) - 1.0).max())
    learnable = ovl.sum(axis=0)                    # in [0, 1], per Fourier bin
    S = shell_overlap_matrix(ovl, k_rad)
    shell_learn = shell_average(learnable, k_rad)
    k_res = resolvable_wavenumber(shell_learn["k"], shell_learn["mean"])
    print(f"  done in {time.time()-t0:.1f}s   "
          f"Parseval max|sum_m P - 1| = {parseval:.2e}")
    if parseval > 1e-10:
        raise RuntimeError("Fourier overlap failed its Parseval check")
    print(f"  bandwidth k_res = {k_res:.0f} cycles/domain "
          f"(learnable share >= 1/2; grid Nyquist = {n//2})")

    print(f"\n  {'k':>4} {'bins':>6} {'learnable':>11} {'rho_k(inf)':>12}")
    for i in range(min(shell_learn["k"].size, 10)):
        if not shell_learn["count"][i]:
            continue
        print(f"  {shell_learn['k'][i]:4.0f} {shell_learn['count'][i]:6d} "
              f"{shell_learn['mean'][i]:11.6f} "
              f"{1.0 - shell_learn['mean'][i]:12.4e}")

    # ---- exact covariance projection onto the NTK eigenbasis ------------
    print("\n[4/4] exact projection  E_i = q_i^T C_gamma q_i")
    Cx = {g: gaussian_covariance_1d(xg, g) for g in cfg.gammas}
    Cy = {g: gaussian_covariance_1d(yg, g) for g in cfg.gammas}
    ens_dir = DATA_DIR / OUTPUT_DIR
    results = dict(kle={}, summary={})
    energies: dict[float, np.ndarray] = {}
    energies_kle: dict[float, np.ndarray] = {}

    print(f"\n{'gamma':>7} {'k_99':>7} {'sumE/tr(C)':>12} "
          f"{'R(inf)':>12} {'R(inf) KLE':>12}")
    for g in cfg.gammas:
        npz_path = ens_dir / f"kle_gamma_{g:g}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(
                f"{npz_path} not found -- run\n"
                f"    python {DATA_DIR / 'kle_lognormal_gaussian_separable.py'} "
                f"--ensemble")
        Ax, Ay, meta = load_kle_basis(npz_path, n)
        var_y = meta["var_y"]
        results["kle"][g] = dict(lambda_sorted=meta["lambda_sorted"])

        E = covariance_projected_energy(Q, Cx[g], Cy[g], var_y)
        energies[g] = E
        E_kle = (None if Ax is None
                 else kle_projected_energy(Q, Ax, Ay, var_y))
        if E_kle is not None:
            energies_kle[g] = E_kle

        tot = float(E.sum())
        # Q is orthogonal and C has unit-diagonal correlation factors, so this
        # ratio is 1 exactly; any deviation is eigenvector non-orthogonality.
        trace_ratio = tot / (n_train * var_y)
        null = lam <= floor_abs
        r_inf = float(E[null].sum() / tot)
        r_inf_kle = (None if E_kle is None
                     else float(E_kle[null].sum() / E_kle.sum()))
        k99 = characteristic_wavenumber(g, cfg.Lx, cfg.kle_energy)

        results["summary"][g] = dict(
            gamma=float(g), k_99=k99, var_y=var_y,
            total_energy=tot, trace_ratio=trace_ratio,
            R_inf=r_inf, R_inf_kle=r_inf_kle,
            kle_retained_fraction=meta["retained_fraction"],
            # The k_99 -> NTK map, by interpolation on the shell curve.  This
            # should track R_inf: both answer "what share of this field is
            # unlearnable", one through its bandwidth and one through its full
            # covariance.
            learnable_at_k99=at_wavenumber(k99, shell_learn["k"],
                                           shell_learn["mean"]),
        )
        print(f"{g:7g} {k99:7.2f} {trace_ratio:12.8f} "
              f"{r_inf:12.4e} "
              f"{'         n/a' if r_inf_kle is None else format(r_inf_kle, '12.4e')}")

    dev = max(abs(results["summary"][g]["trace_ratio"] - 1.0) for g in cfg.gammas)
    print(f"\n  worst |sumE/tr(C) - 1| = {dev:.2e}   "
          f"(realization averaging gave 2.7e-2)")
    if dev > 1e-9:
        raise RuntimeError("exact covariance projection failed its self-test")

    print(f"\n  the k_99 -> NTK map, and the same conclusion without binning")
    print(f"{'gamma':>7} {'k_99':>7} {'unlearnable(k_99)':>18} "
          f"{'R_inf (exact)':>15}")
    for g in cfg.gammas:
        s = results["summary"][g]
        print(f"{g:7g} {s['k_99']:7.2f} "
              f"{1.0 - s['learnable_at_k99']:18.4e} {s['R_inf']:15.4e}")

    # ---- archive -------------------------------------------------------
    n_q = int(min(Q.shape[1], max(cfg.n_q_archive, 4 * rank)))
    archive = dict(
        ntk_lambda=lam, ntk_rank=rank, ntk_k_res=k_res,
        # Leading eigenvectors, so that any future covariance projection can be
        # redone without recomputing the kernel.  Modes beyond the numerical
        # rank contribute exp(-4 lambda t) = 1 for all reachable t, so their
        # total energy tr(C) - sum_{i<n_q} E_i is all that is ever needed.
        ntk_Q_lead=Q[:, :n_q], ntk_Q_lead_count=n_q,
        k_radial=k_rad, learnable_share=learnable,
        # S[i, b] = mean_{m in shell b} |q_i^H e_m|^2, enough to reconstruct the
        # exact residual curve of a wavenumber-k error without the kernel.
        shell_overlap=S,
        shell_k=shell_learn["k"], shell_count=shell_learn["count"],
        shell_learnable_mean=shell_learn["mean"],
        shell_learnable_median=shell_learn["median"],
        shell_learnable_min=shell_learn["min"],
        shell_learnable_max=shell_learn["max"],
        config=json.dumps({k: (list(v) if isinstance(v, tuple) else v)
                           for k, v in cfg.__dict__.items()}),
    )
    for g in cfg.gammas:
        tag = f"g{g:g}"
        archive[f"{tag}_kle_lambda"] = results["kle"][g]["lambda_sorted"]
        archive[f"{tag}_mode_energy_exact"] = energies[g]
        if g in energies_kle:
            archive[f"{tag}_mode_energy_kle"] = energies_kle[g]
        archive[f"{tag}_trace_C"] = n_train * results["summary"][g]["var_y"]
    np.savez_compressed(res_dir / f"ntk_spectral_bias_{cfg.ntk_grid}.npz", **archive)

    summary_path = res_dir / f"summary_{cfg.ntk_grid}.json"
    with open(summary_path, "w") as fh:
        json.dump(dict(
            ntk=dict(lambda_1=float(lam[0]), rank=rank, n_modes=int(lam.size),
                     k_res=k_res, grid=cfg.ntk_grid),
            shells=[dict(k=float(shell_learn["k"][i]),
                         count=int(shell_learn["count"][i]),
                         learnable_mean=float(shell_learn["mean"][i]),
                         learnable_median=float(shell_learn["median"][i]),
                         learnable_min=float(shell_learn["min"][i]),
                         learnable_max=float(shell_learn["max"][i]))
                    for i in range(shell_learn["k"].size)
                    if shell_learn["count"][i]],
            per_gamma={str(g): results["summary"][g] for g in cfg.gammas},
        ), fh, indent=2)
    print(f"  {res_dir / f'ntk_spectral_bias_{cfg.ntk_grid}.npz'}")
    print(f"  {summary_path}")
    print("\ndone.  Now run ntk_gamma_mse_vs_time.py for R_gamma(t) and T(gamma,delta).")


def parse_args() -> Config:
    cfg = Config()
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ntk-grid", type=int, default=cfg.ntk_grid)
    p.add_argument("--width", type=int, default=cfg.width)
    p.add_argument("--activation", choices=sorted(ACTIVATIONS), default=cfg.activation)
    p.add_argument("--input-scale", choices=["unit", "raw"], default=cfg.input_scale)
    p.add_argument("--gammas", type=float, nargs="+", default=list(cfg.gammas))
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default=cfg.device,
                   help="where to accumulate the Gram; everything after it, "
                        "including the eigendecomposition, stays on the CPU")
    p.add_argument("--jac-mem-gb", type=float, default=cfg.jac_mem_gb)
    p.add_argument("--example-batch", type=int, default=cfg.example_batch)
    p.add_argument("--net-seed", type=int, default=cfg.net_seed)
    p.add_argument("--no-verify", action="store_true")
    p.add_argument("--result-dir", default=cfg.result_dir)
    p.add_argument("--quick", action="store_true",
                   help="small run for smoke-testing the pipeline")
    a = p.parse_args()

    cfg.ntk_grid = a.ntk_grid
    cfg.width = a.width
    cfg.activation = a.activation
    cfg.input_scale = a.input_scale
    cfg.gammas = tuple(a.gammas)
    cfg.device = a.device
    cfg.jac_mem_gb = a.jac_mem_gb
    cfg.example_batch = a.example_batch
    cfg.net_seed = a.net_seed
    cfg.verify = not a.no_verify
    cfg.result_dir = a.result_dir
    if a.quick:
        cfg.ntk_grid = 32
        cfg.width = 128
        if a.result_dir == Config.result_dir:
            cfg.result_dir = "results_quick"
    return cfg


if __name__ == "__main__":
    main()

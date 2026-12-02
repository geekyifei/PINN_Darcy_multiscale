"""Boundary-consistent reference head for Case 2, and the head-error spectrum.

The archived MODFLOW head (data/output_head) uses constant-head cells: u = 1 and u = 0 are
imposed at the first and last cell CENTRES, x1 = h/2 and x1 = L - h/2.  The PDE and every
PINN impose them on the boundary FACES, x1 = 0 and x1 = L.  The half-cell offset alone changes
the head by rL2 = 2.3e-3 to 3.3e-3, which is larger than the HSF-PINN error at every gamma.

`face_reference(gamma)` solves the same cell-centred two-point-flux (TPFA) system as MODFLOW on
the same 128 x 128 cells (harmonic-mean interface conductances, no flow at x2 = 0, L), with the
Dirichlet conditions on the boundary faces (half-cell conductance 2K).  With constant-head cells
instead, the same solver reproduces the archived MODFLOW head to rL2 ~ 1e-5 (see the check below).

`error_spectrum(e)`: sine coefficients of the head error along the flow direction, where the error
vanishes at both Dirichlet boundaries (Section 2.3 of the manuscript),
    e(x1, x2) = sum_n c_n(x2) sin(n pi x1 / L),   k = n / 2,
computed per row with the cell-centred sine transform (DST-II, exactly orthogonal on x_i = (i+1/2)h).
|c_n| is the RMS of c_n(x2) over the rows; the large-scale share is the fraction of the squared
error at k <= 2 (wavelengths of at least half the domain).

    python face_reference.py          # checks for all gamma -> results/reference_check.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.fft import dst

from fields import load_case2

BASE = Path(__file__).resolve().parent
GAMMAS = [0.5, 0.2, 0.1, 0.05, 0.02]
HL = 14.19                      # h_l - h_r (heads are reported in these units)


def tpfa(K: np.ndarray, dirichlet: str = "faces") -> np.ndarray:
    """Normalised head (1 at x1 = 0, 0 at x1 = L) for cell conductivities K[row = x2, col = x1].

    dirichlet = "faces": u = 1, 0 on the faces x1 = 0, L (boundary-consistent reference);
    dirichlet = "cells": u = 1, 0 in the first and last cell columns (MODFLOW constant-head cells).
    """
    ny, nx = K.shape
    N = nx * ny
    idx = np.arange(N).reshape(ny, nx)
    tx = 2 * K[:, :-1] * K[:, 1:] / (K[:, :-1] + K[:, 1:])
    ty = 2 * K[:-1, :] * K[1:, :] / (K[:-1, :] + K[1:, :])
    p = np.concatenate([idx[:, :-1].ravel(), idx[:-1, :].ravel()])
    q = np.concatenate([idx[:, 1:].ravel(), idx[1:, :].ravel()])
    t = np.concatenate([tx.ravel(), ty.ravel()])
    diag = np.zeros(N)
    np.add.at(diag, p, t)
    np.add.at(diag, q, t)
    b = np.zeros(N)
    if dirichlet == "faces":
        diag[idx[:, 0]] += 2 * K[:, 0]
        b[idx[:, 0]] += 2 * K[:, 0]
        diag[idx[:, -1]] += 2 * K[:, -1]
        A = sp.csr_matrix((np.concatenate([diag, -t, -t]),
                           (np.concatenate([np.arange(N), p, q]), np.concatenate([np.arange(N), q, p]))),
                          shape=(N, N))
        return spla.spsolve(A, b).reshape(ny, nx)
    if dirichlet != "cells":
        raise ValueError(dirichlet)
    A = sp.csr_matrix((np.concatenate([diag, -t, -t]),
                       (np.concatenate([np.arange(N), p, q]), np.concatenate([np.arange(N), q, p]))),
                      shape=(N, N)).tolil()
    for i in range(ny):
        for j, v in ((0, 1.0), (nx - 1, 0.0)):
            r = idx[i, j]
            A.rows[r] = [r]
            A.data[r] = [1.0]
            b[r] = v
    return spla.spsolve(A.tocsr(), b).reshape(ny, nx)


def face_reference(gamma: float, realization: int = 0, n: int = 128) -> dict:
    """Boundary-consistent reference on the archived n x n cells (rows = x2, cols = x1)."""
    field, ref = load_case2(gamma, realization=realization, n=n)
    return dict(u=tpfa(np.exp(field.Yg), "faces"), x=ref["x"], L=ref["L"],
                u_modflow=ref["u"], field=field)


def trapezoid_weights(x: np.ndarray) -> np.ndarray:
    """2-D weights used for every rL2 in this folder (as in train_rect.py)."""
    w = np.full(len(x), x[1] - x[0])
    w[[0, -1]] *= 0.5
    return np.outer(w, w)


def rel_l2(e: np.ndarray, u: np.ndarray, W: np.ndarray) -> float:
    return float(np.sqrt((W * e ** 2).sum() / (W * u ** 2).sum()))


def error_spectrum(e: np.ndarray):
    """(k, |c_n| RMS over rows, large-scale share at k <= 2) of an error field e[row = x2, col = x1]."""
    n = e.shape[1]
    a = dst(e, type=2, norm="ortho", axis=1)
    a[:, -1] *= np.sqrt(2.0)                       # the ortho DST-II scales the n = N term by 1/sqrt(2)
    k = np.arange(1, n + 1) / 2.0
    energy = (a ** 2).sum(0)
    cn = np.sqrt(2.0 / n) * np.sqrt((a ** 2).mean(0))
    return k, cn, float(energy[k <= 2].sum() / energy.sum())


def _block_vertex_mean(u: np.ndarray, r: int) -> np.ndarray:
    """Fine solution at the coarse cell centres (each is a vertex of r x r fine blocks)."""
    c = r // 2
    return 0.25 * (u[c - 1::r, c - 1::r] + u[c::r, c - 1::r] + u[c - 1::r, c::r] + u[c::r, c::r])


def main() -> None:
    out = {}
    for g in GAMMAS:
        R = face_reference(g)
        U, Um, W, field = R["u"], R["u_modflow"], trapezoid_weights(R["x"]), R["field"]
        cells = tpfa(np.exp(field.Yg), "cells")
        xf = (np.arange(512) + 0.5) * R["L"] / 512
        u512 = _block_vertex_mean(tpfa(np.exp(field.grid(xf, xf)[0]), "faces"), 4)
        out[f"{g:g}"] = dict(
            cells_vs_modflow=rel_l2(cells - Um, Um, W),
            faces_vs_modflow=rel_l2(U - Um, Um, W),
            faces_vs_modflow_max=float(HL * np.abs(U - Um).max()),
            faces128_vs_faces512=rel_l2(U - u512, u512, W),
        )
        r = out[f"{g:g}"]
        print(f"gamma={g:<5g} TPFA constant-head cells vs MODFLOW {r['cells_vs_modflow']:.1e} | "
              f"face reference vs MODFLOW {r['faces_vs_modflow']:.2e} (max {r['faces_vs_modflow_max']:.3f} in h) | "
              f"128^2 vs 512^2 (bilinear ln K) {r['faces128_vs_faces512']:.1e}")
    path = BASE / "results" / "reference_check.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

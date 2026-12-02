"""Convert the MRST `.mat` files for one Hanford resolution into a single HDF5
file for `irregular_mesh_loader.load_mesh`, and compute the reference head.

Source files (resolution R in {1x, 4x, 16x}):
    geom/geom_{R}.mat
    bc/bc_{R}.mat
    RF1/conduct_log_RF1_{R}.mat

Output: hanford_{R}.h5
    geom/nodes/coords      (2, N_n)       column-major as in MRST
    geom/cells/centroids   (2, N_c)
    geom/cells/volumes     (1, N_c)       cell areas
    geom/faces/nodes       (1, sum_face_nodes)
    geom/faces/nodePos     (1, N_f + 1)
    geom/faces/neighbors   (2, N_f)       1-based, 0 = boundary sentinel
    geom/faces/areas       (1, N_f)       edge lengths
    bc/index               (1, N_label)   face ids (1-based)
    bc/kind                (1, N_label)   ASCII codes (68='D', 78='N')
    bc/value               (1, N_label)   Dirichlet head (m) or TOTAL edge inflow
    conduct_log            (1, N_c)       ln(T) at cell centroids
    u                      (N_c,)         TPFA reference head (see tpfa.py)

Fine-mesh Neumann correction
----------------------------
The 4x / 16x meshes split every 1x cell into 4 / 16 cells, so every 1x
boundary edge into 2 / 4 child edges.  In the source `bc_{4x,16x}.mat` each
child Neumann edge carries the PARENT's total flux, which doubles (4x) or
quadruples (16x) the total boundary inflow.  `bc/value` on Neumann edges is a
total edge flux, so each child value is rescaled here by
|child edge| / |parent edge|; the per-parent sum then equals the 1x value
exactly.  Dirichlet heads are point values and are copied unchanged.

The source `.mat` files are left untouched.

GP ln T (``--gp``)
-----------------
Writes hanford_gp_{R}.h5 instead: same mesh and corrected BCs, but
conduct_log on 4x / 16x is the Gaussian-process interpolation of the 1x RF1
values used by Yeung et al. (Matérn 5/2, see gp_field.py); 1x keeps RF1.
The fitted GP is stored under `gp/` so the continuous field can be evaluated
anywhere (gp_field.load_gp).

Usage:  python data/mat_to_h5py.py [--gp] [1x 4x 16x]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable, Optional

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # repo root: irregular_mesh_loader, tpfa

GEOM_DATASETS = ("nodes/coords", "cells/centroids", "cells/volumes", "faces/nodes",
                 "faces/nodePos", "faces/neighbors", "faces/areas")
BC_DATASETS = ("index", "kind", "value")
KIND_NEUMANN = 78
COARSE = "1x"


def _bc_segments(geom_path: Path, bc_path: Path):
    """Endpoints, lengths, kinds and values of every labelled BC face."""
    with h5py.File(geom_path, "r") as g, h5py.File(bc_path, "r") as b:
        nodes = np.array(g["nodes/coords"]).T
        fnodes = np.array(g["faces/nodes"]).ravel().astype(np.int64) - 1
        fpos = np.array(g["faces/nodePos"]).ravel().astype(np.int64) - 1
        areas = np.array(g["faces/areas"]).ravel()
        idx = np.array(b["index"]).ravel().astype(np.int64) - 1
        kind = np.array(b["kind"]).ravel().astype(np.int64)
        value = np.array(b["value"]).ravel().astype(np.float64)
    p0, p1 = nodes[fnodes[fpos[idx]]], nodes[fnodes[fpos[idx] + 1]]
    return p0, p1, areas[idx], kind, value


def rescaled_bc_values(data_dir: Path, resolution: str, tol: float = 1e-9) -> np.ndarray:
    """`bc/value` of `resolution` with Neumann fluxes split over child edges."""
    a0, b0, L0, k0, v0 = _bc_segments(data_dir / "geom" / f"geom_{COARSE}.mat",
                                      data_dir / "bc" / f"bc_{COARSE}.mat")
    a, b, L, k, v = _bc_segments(data_dir / "geom" / f"geom_{resolution}.mat",
                                 data_dir / "bc" / f"bc_{resolution}.mat")
    if resolution == COARSE:
        return v
    mid = 0.5 * (a + b)
    seg = b0 - a0                                            # parent segments
    ap = mid[:, None, :] - a0[None]
    t = np.clip((ap * seg).sum(-1) / (seg ** 2).sum(-1), 0.0, 1.0)
    dist = np.linalg.norm(ap - t[..., None] * seg, axis=-1)
    parent = dist.argmin(1)
    if dist.min(1).max() > tol or np.any(k0[parent] != k) or np.any(v0[parent] != v):
        raise RuntimeError(f"{resolution}: BC faces do not map cleanly onto {COARSE} parents.")
    out = v.copy()
    neu = k == KIND_NEUMANN
    out[neu] = v[neu] * L[neu] / L0[parent[neu]]
    # check: children of each Neumann parent sum to the parent flux
    s = np.zeros_like(v0)
    np.add.at(s, parent[neu], out[neu])
    if not np.allclose(s[k0 == KIND_NEUMANN], v0[k0 == KIND_NEUMANN], rtol=1e-10, atol=1e-9):
        raise RuntimeError(f"{resolution}: rescaled Neumann fluxes do not sum to parents.")
    return out


def fit_gp(data_dir: Path):
    """GP of the 1x RF1 field (Yeung et al. construction)."""
    from gp_field import MaternGPField
    with h5py.File(data_dir / "geom" / f"geom_{COARSE}.mat", "r") as g:
        X = np.array(g["cells/centroids"]).T
    with h5py.File(data_dir / "RF1" / f"conduct_log_RF1_{COARSE}.mat", "r") as f:
        y = np.array(f["conduct_log"]).ravel()
    gp = MaternGPField(X, y).fit()
    print(f"[mat_to_h5py] GP fitted: s2={gp.s2:.4f}, ell={gp.ell:.5f}, noise={gp.noise:.2e}")
    return gp


def convert_one(data_dir: Path, resolution: str, gp=None) -> Path:
    geom_path = data_dir / "geom" / f"geom_{resolution}.mat"
    bc_path = data_dir / "bc" / f"bc_{resolution}.mat"
    cond_path = data_dir / "RF1" / f"conduct_log_RF1_{resolution}.mat"
    out_path = data_dir / (f"hanford_gp_{resolution}.h5" if gp is not None else f"hanford_{resolution}.h5")
    for p in (geom_path, bc_path, cond_path):
        if not p.exists():
            raise FileNotFoundError(p)

    bc_value = rescaled_bc_values(data_dir, resolution)
    with h5py.File(out_path, "w") as dst:
        with h5py.File(geom_path, "r") as src:
            for name in GEOM_DATASETS:
                dst.create_dataset(f"geom/{name}", data=np.array(src[name]))
        with h5py.File(bc_path, "r") as src:
            for name in ("index", "kind"):
                dst.create_dataset(f"bc/{name}", data=np.array(src[name]))
            dst.create_dataset("bc/value", data=bc_value.reshape(np.array(src["value"]).shape))
        with h5py.File(cond_path, "r") as src:
            lnT = np.array(src["conduct_log"])
        if gp is not None and resolution != COARSE:
            with h5py.File(geom_path, "r") as src:
                cc = np.array(src["cells/centroids"]).T
            lnT = gp.value(cc).reshape(lnT.shape)
        dst.create_dataset("conduct_log", data=lnT)
        dst.attrs["neumann_rescaled_to_child_edges"] = resolution != COARSE
        dst.attrs["lnT"] = "GP interpolation of 1x RF1" if gp is not None else "RF1 cell values"
        if gp is not None:
            from gp_field import save_gp
            save_gp(dst.create_group("gp"), gp)

    # reference head from the TPFA system of exactly this data
    import torch
    from irregular_mesh_loader import load_mesh
    from tpfa import TpfaStencil

    mesh = load_mesh(data_dir, resolution, dtype=torch.float64,
                     prefix="hanford_gp" if gp is not None else "hanford")
    st = TpfaStencil(mesh)
    u = st.solve()
    res = st.residual(torch.as_tensor(u)).abs().max().item()
    with h5py.File(out_path, "a") as dst:
        dst.create_dataset("u", data=u.astype(np.float64))
        dst.attrs["u_source"] = "TPFA direct solve (tpfa.TpfaStencil.solve)"

    q_tot = float(st.neu_value.sum())
    print(f"[mat_to_h5py] {out_path.name}: N_cells={st.num_cells}, total inflow={q_tot:.3f}, "
          f"u range=[{u.min():.3f}, {u.max():.3f}] m, max|R(u)|={res:.1e}")
    return out_path


def convert_all(data_dir: Path, resolutions: Iterable[str], use_gp: bool = False) -> None:
    gp = fit_gp(data_dir) if use_gp else None
    for r in resolutions:
        convert_one(data_dir, r, gp)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--gp"]
    use_gp = "--gp" in sys.argv[1:]
    resolutions = args or sorted(
        (p.stem.removeprefix("geom_") for p in (HERE / "geom").glob("geom_*.mat")),
        key=lambda r: int(r.rstrip("x")))
    if not resolutions:
        raise SystemExit("[mat_to_h5py] no geom_*.mat files found.")
    convert_all(HERE, resolutions, use_gp)

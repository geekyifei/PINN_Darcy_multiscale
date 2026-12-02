"""
fem_reference.py — independent high-accuracy reference for the continuous problem

    div(T grad u) = 0,  T = exp(GP-mean ln T),  u = u_D on ΓD,  T ∂u/∂n = q on ΓN,

solved with P2 finite elements on a Delaunay triangulation of the Hanford
polygon (the voids are holes).  This is the problem the Ritz network solves
(same boundary data: piecewise-linear Dirichlet data from the edge values,
piecewise-constant inflow per edge), so it measures the PINN error without the
TPFA discretisation error of the cell-centred reference.

  python fem_reference.py 4e-6 1e-6      # max triangle areas (two levels for a convergence check)

Writes data/fem_ref_<area>.npz with the head at the 16x cell centroids and the
P2 solution data.
"""
import sys, time
import numpy as np
import torch
import triangle
import scipy.sparse.linalg as spla
from skfem import (Basis, FacetBasis, BilinearForm, LinearForm, ElementTriP2, MeshTri, asm,
                   condense, solve)
from skfem.helpers import dot, grad

from gp_field import load_gp
from irregular_mesh_loader import load_mesh
from ritz import DirichletLift
from training_utils import head_norm_params


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def point_in_poly(pt, poly):
    x, y = pt; inside = False
    for i in range(len(poly)):
        x1, y1 = poly[i]; x2, y2 = poly[i - 1]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def hole_point(poly):
    """A point strictly inside a simple polygon."""
    c = poly.mean(0)
    if point_in_poly(c, poly):
        return c
    lo, hi = poly.min(0), poly.max(0)
    rng = np.random.default_rng(0)
    for _ in range(100000):
        p = lo + rng.random(2) * (hi - lo)
        if point_in_poly(p, poly):
            return p
    raise RuntimeError("no interior point")


def build(mesh, max_area):
    X = mesh.nodes.coords.numpy().astype(float)
    ed = mesh.faces.bnd_endpoints["dirichlet"].numpy(); en = mesh.faces.bnd_endpoints["neumann"].numpy()
    seg = np.concatenate([ed, en]); kind = np.r_[np.zeros(len(ed)), np.ones(len(en))].astype(int)
    used = np.unique(seg); remap = -np.ones(len(X), int); remap[used] = np.arange(len(used))
    holes = [hole_point(X[v.numpy()]) for v in mesh.nodes.void_loops]
    A = dict(vertices=X[used], segments=remap[seg], segment_markers=np.arange(1, len(seg) + 1)[:, None],
             holes=np.array(holes))
    T = triangle.triangulate(A, f"pq30a{max_area:.12f}")
    return T, seg, kind


def evaluate_p2(m, basis, u, pts):
    """P2 solution at points: triangle lookup (trapezoid map) + reference-element basis."""
    from matplotlib.tri import Triangulation
    tri = Triangulation(m.p[0], m.p[1], m.t.T)
    e_idx = tri.get_trifinder()(pts[:, 0], pts[:, 1])
    if (e_idx < 0).any():
        raise RuntimeError(f"{(e_idx < 0).sum()} points outside the triangulation")
    v = m.p[:, m.t[:, e_idx]]                                   # (2, 3, N)
    J = np.stack([v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]], -1)    # (2, N, 2)
    rhs = pts.T - v[:, 0]                                       # (2, N)
    ref = np.linalg.solve(J.transpose(1, 0, 2), rhs.T[..., None])[..., 0].T   # (2, N) reference coords
    out = np.zeros(len(pts))
    for i in range(basis.elem.doflocs.shape[0]):
        phi, _ = basis.elem.lbasis(ref, i)
        out += phi * u[basis.element_dofs[i, e_idx]]
    return out


def main():
    areas = [float(a) for a in sys.argv[1:]] or [4e-6]
    mesh16 = load_mesh("data", "16x", prefix="hanford_gp", dtype=torch.float64)
    gp = load_gp("data/hanford_gp_16x.h5")
    lift = DirichletLift(mesh16, ell=0.1)
    npar = head_norm_params(mesh16)
    qn = mesh16.faces.bnd_values["neumann"].numpy().astype(float).ravel()
    Ln = mesh16.faces.bnd_lengths["neumann"].numpy().astype(float).ravel()
    xy16 = mesh16.cells.centroids.numpy().astype(float)
    u_tpfa = mesh16.cells.u.numpy().ravel()
    nd = len(mesh16.faces.bnd_endpoints["dirichlet"])
    prev = None
    for area in areas:
        t0 = time.time()
        T, seg, kind = build(mesh16, area)
        p, t = T["vertices"].T, T["triangles"].T
        m = MeshTri(p, t)
        log(f"area {area:.1e}: {m.t.shape[1]} triangles, {m.p.shape[1]} vertices")
        e = ElementTriP2()
        basis = Basis(m, e, intorder=6)
        xq = basis.mapping.F(basis.X)                        # (2, nelems, nqp)
        lnT = gp.value(xq.reshape(2, -1).T).reshape(xq.shape[1:])
        Tq = np.exp(lnT)

        @BilinearForm
        def a(u, v, w):
            return w["T"] * dot(grad(u), grad(v))
        K = asm(a, basis, T=Tq)

        # boundary facets -> original edge (via triangle's segment markers)
        segmap = {tuple(sorted(s)): int(mk) - 1 for s, mk in zip(T["segments"], T["segment_markers"].ravel())}
        bf = m.boundary_facets()
        orig = np.array([segmap[tuple(sorted(m.facets[:, f]))] for f in bf])
        is_dir = kind[orig] == 0
        # Neumann: flux density q_e / L_e on each inflow edge
        f_neu = bf[~is_dir]
        g = np.zeros(m.facets.shape[1]); g[f_neu] = qn[orig[~is_dir] - nd] / Ln[orig[~is_dir] - nd]
        fb = FacetBasis(m, e, facets=f_neu, intorder=4)

        @LinearForm
        def l(v, w):
            return w["g"] * v
        gq = np.repeat(g[f_neu][:, None], fb.X.shape[1], 1)
        b = asm(l, fb, g=gq)
        # Dirichlet DOFs: piecewise-linear edge data (same as the network's lift G)
        D = basis.get_dofs(bf[is_dir]).all()
        locs = basis.doflocs[:, D].T
        G, _, _, _ = lift.values_and_grads(torch.tensor(locs), npar["u_min"], npar["u_scale"])
        uD = np.zeros(basis.N); uD[D] = G.numpy() * npar["u_scale"] + npar["u_min"]
        u = solve(*condense(K, b, x=uD, D=D), solver=lambda A, f: spla.spsolve(A.tocsc(), f))
        u16 = evaluate_p2(m, basis, u, xy16)
        d = u16 - u_tpfa
        log(f"area {area:.1e}: DOFs {basis.N}, solve {time.time() - t0:.0f}s; "
            f"FEM vs TPFA-16x: RMS {np.sqrt((d ** 2).mean()):.4f} m, max {np.abs(d).max():.3f} m, mean {d.mean():+.4f}")
        if prev is not None:
            dd = u16 - prev
            log(f"   change from previous level at 16x centroids: RMS {np.sqrt((dd ** 2).mean()):.2e} m, max {np.abs(dd).max():.2e} m")
        prev = u16
        np.savez(f"data/fem_ref_{area:.0e}.npz", u16=u16, p=m.p, t=m.t, u=u, area=area)


if __name__ == "__main__":
    main()

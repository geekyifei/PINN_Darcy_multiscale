"""
ritz.py — mesh-free Deep Ritz solver for  div(T grad u) = 0  on the Hanford domain.

    J(u) = 1/2 ∫_Ω T |∇u|² dx  −  ∫_ΓN q u ds ,      u = u_D on ΓD (exact)

The minimiser of J over functions that match u_D on ΓD is the weak solution
(natural no-flow condition on voids and on the remaining outer boundary).
Everything is evaluated at random points: the domain is used only through its
boundary polygons (point-in-domain test, Dirichlet / Neumann edges).

Normalisation: u_n = (u − u_min)/u_scale and T̃ = T/T_ref, so the loss is
    J_n = 1/2 ∫ T̃ |∇u_n|² − ∫_ΓN q̃ u_n ds,   q̃ = q/(T_ref u_scale)
(J = T_ref u_scale² J_n + const).

Dirichlet data are imposed exactly with
    u_n(x) = G(x) + φ(x) N_θ(x)
  G : transfinite (inverse-squared-distance) interpolation of the boundary data,
      piecewise linear along each Dirichlet edge.  Near ΓD it behaves like the
      Poisson-kernel (harmonic) extension, so it is smooth with bounded gradient.
  φ : ℓ tanh(d/ℓ), d the exact distance to ΓD.  Zero on ΓD with unit normal
      slope; saturating, so the distance function's medial-axis kinks far from
      ΓD do not enter u.

The energy is estimated by Monte Carlo at new uniform points every step
(FreshSampler); RitzPool is a fixed point set used only for printing J_n.
G, ∇G, φ, ∇φ and T do not depend on θ and are computed once per batch on the
CPU in float64.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from training_utils import bbox_normalize, register_bbox


# --------------------------------------------------------------------------- #
#  Dirichlet lift  G(x), φ(x)
# --------------------------------------------------------------------------- #
class DirichletLift:
    def __init__(self, mesh, ell: float = 0.1, chunk: int = 4096):
        e = mesh.faces.bnd_endpoints["dirichlet"].cpu().numpy()
        val = mesh.faces.bnd_values["dirichlet"].cpu().numpy().astype(float)
        X = mesh.nodes.coords.cpu().numpy().astype(float)
        # node values = mean of the adjacent Dirichlet edge values -> continuous data
        acc, cnt = {}, {}
        for (i, j), v in zip(e, val):
            for k in (i, j):
                acc[k] = acc.get(k, 0.0) + v; cnt[k] = cnt.get(k, 0) + 1
        node_val = {k: acc[k] / cnt[k] for k in acc}
        self.a = torch.tensor(X[e[:, 0]]); self.b = torch.tensor(X[e[:, 1]])
        self.ga = torch.tensor([node_val[i] for i in e[:, 0]])
        self.gb = torch.tensor([node_val[j] for j in e[:, 1]])
        self.ell, self.chunk = float(ell), chunk

    @torch.no_grad()
    def values_and_grads(self, xy, u_min, u_scale):
        """(N,2) -> float64 tensors G, ∇G, φ, ∇φ (closed-form gradients)."""
        xy = torch.as_tensor(xy, dtype=torch.float64)
        a, b, ga, dg = self.a, self.b, self.ga, self.gb - self.ga
        ab = b - a; ab2 = (ab * ab).sum(-1)
        out = [[], [], [], []]
        for i in range(0, len(xy), self.chunk):
            x = xy[i:i + self.chunk]
            ap = x[:, None, :] - a[None]
            t_raw = (ap * ab[None]).sum(-1) / ab2[None]
            inside = (t_raw > 0) & (t_raw < 1)
            t = t_raw.clamp(0.0, 1.0)
            r = ap - t[..., None] * ab[None]                    # x - foot point
            d2 = (r * r).sum(-1)
            w = 1.0 / (d2 + 1e-14)
            g = ga[None] + t * dg[None]
            sw = w.sum(1)
            G = (w * g).sum(1) / sw
            gw = -2.0 * (w * w)[..., None] * r                  # ∇w = −w² ∇d², ∇d² = 2r
            gg = (inside * dg[None] / ab2[None])[..., None] * ab[None]   # ∇g = dg ∇t
            gG = ((gw * (g - G[:, None])[..., None]) + w[..., None] * gg).sum(1) / sw[:, None]
            k = d2.argmin(1); dmin = torch.sqrt(d2.gather(1, k[:, None]).squeeze(1) + 1e-20)
            rk = r[torch.arange(len(x)), k]
            sech2 = 1.0 - torch.tanh(dmin / self.ell) ** 2
            phi = self.ell * torch.tanh(dmin / self.ell)
            gphi = (sech2 / dmin)[:, None] * rk
            for o, v in zip(out, ((G - u_min) / u_scale, gG / u_scale, phi, gphi)):
                o.append(v)
        return [torch.cat(o) for o in out]



def polygon_area(mesh) -> float:
    X = mesh.nodes.coords.cpu().numpy().astype(float)
    def shoelace(ids):
        p = X[ids]; return 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))
    A = shoelace(mesh.nodes.outer_loop.cpu().numpy())
    return A - sum(shoelace(v.cpu().numpy()) for v in mesh.nodes.void_loops)


# --------------------------------------------------------------------------- #
#  Ritz model
# --------------------------------------------------------------------------- #
class RitzDarcy2D(nn.Module):
    def __init__(self, unet, logTnet, mesh, norm_params, lift: DirichletLift,
                 T_ref: float, n_gauss: int = 3):
        super().__init__()
        self.unet, self.logTnet, self.lift = unet, logTnet, lift
        register_bbox(self, mesh.bbox)
        for k in ("u_min", "u_scale", "y_min", "y_scale"):
            setattr(self, k, float(norm_params[k]))
        self.T_ref, self.area = float(T_ref), polygon_area(mesh)
        self.dtype = next(unet.parameters()).dtype
        self.device = next(unet.parameters()).device   # lift / pool data stay on the CPU
        # Neumann quadrature: Gauss–Legendre points on every edge with non-zero inflow
        e = mesh.faces.bnd_endpoints["neumann"].cpu().numpy()
        Q = mesh.faces.bnd_values["neumann"].cpu().numpy().astype(float)
        X = mesh.nodes.coords.cpu().numpy().astype(float)
        keep = Q != 0
        s, wq = np.polynomial.legendre.leggauss(n_gauss)
        s, wq = 0.5 * (s + 1), 0.5 * wq
        A, B = X[e[keep, 0]], X[e[keep, 1]]
        pts = (A[:, None] * (1 - s)[None, :, None] + B[:, None] * s[None, :, None]).reshape(-1, 2)
        # ∫_e q u ds = Q_e Σ w_k u(x_k)  (Q_e total edge inflow)
        qw = (Q[keep, None] * wq[None]).reshape(-1) / (self.T_ref * self.u_scale)
        G, _, phi, _ = lift.values_and_grads(pts, self.u_min, self.u_scale)
        self.neu = dict(xy=torch.tensor(pts, dtype=self.dtype), w=torch.tensor(qw, dtype=torch.float64),
                        G=G, phi=phi)

    # ---- fields ----
    def N(self, xy):
        return self.unet(bbox_normalize(self, xy.to(self.device, self.dtype))).reshape(-1)

    def u_n(self, xy, G=None, phi=None):
        if G is None:
            G, _, phi, _ = self.lift.values_and_grads(xy, self.u_min, self.u_scale)
        Nv = self.N(xy)
        return G.to(Nv) + phi.to(Nv) * Nv

    @torch.no_grad()
    def u_physical(self, xy, chunk=8192):
        return torch.cat([self.u_n(xy[i:i + chunk]) for i in range(0, len(xy), chunk)]).double().cpu() * self.u_scale + self.u_min

    def T_tilde(self, xy, chunk=8192):
        with torch.no_grad():
            out = [self.logTnet.logT(xy[i:i + chunk].to(self.device, self.dtype)).reshape(-1).double().cpu()
                   for i in range(0, len(xy), chunk)]
        return torch.exp(torch.cat(out) * self.y_scale + self.y_min) / self.T_ref

    def grad_u_n(self, xy, G, gG, phi, gphi):
        """∇u_n = ∇G + N ∇φ + φ ∇N  (only ∇N through autograd)."""
        x = xy.to(self.device, self.dtype).detach().requires_grad_(True)
        N = self.N(x)
        gN = torch.autograd.grad(N.sum(), x, create_graph=True)[0]
        return gG.to(gN) + N[:, None] * gphi.to(gN) + phi.to(gN)[:, None] * gN

    # ---- energy ----
    def energy_density(self, batch):
        """1/2 T̃ |∇u_n|² at the batch points."""
        g = self.grad_u_n(batch["xy"], batch["G"], batch["gG"], batch["phi"], batch["gphi"])
        return 0.5 * batch["T"].to(g) * (g * g).sum(-1)

    def neumann_term(self):
        n = self.neu
        Nv = self.N(n["xy"])
        u = n["G"].to(Nv) + n["phi"].to(Nv) * Nv
        return (n["w"].to(u) * u).sum()

    def energy(self, batch):
        """J_n estimate: |Ω| mean(f) − ∫ q̃ u_n  (uniform points)."""
        return self.area * self.energy_density(batch).mean() - self.neumann_term()


# --------------------------------------------------------------------------- #
#  Quadrature pool and samplers
# --------------------------------------------------------------------------- #
class RitzPool:
    """Fixed uniform random points in Ω with precomputed G, ∇G, φ, ∇φ, T̃
    (used only to print J_n on the same points during training)."""

    def __init__(self, model: RitzDarcy2D, mesh, n_pool: int, seed: int = 0):
        xy = mesh.sample_interior(n_pool, seed=seed).double()
        G, gG, phi, gphi = model.lift.values_and_grads(xy, model.u_min, model.u_scale)
        self.d = dict(xy=xy.to(model.dtype), G=G, gG=gG, phi=phi, gphi=gphi, T=model.T_tilde(xy))
        self.n = n_pool


class FreshSampler:
    """New uniform points in Ω at every call (no reuse, so the network cannot
    fit a fixed quadrature), with the lift fields and T̃ at those points."""

    def __init__(self, model: RitzDarcy2D, mesh, seed=0):
        self.model, self.mesh = model, mesh
        self.paths = mesh._domain_paths()
        self.rng = np.random.default_rng(seed)
        self.bbox = mesh.bbox
        self.acc = 0.4

    def _uniform(self, n):
        xmin, xmax, ymin, ymax = self.bbox
        out, need = [], n
        while need > 0:
            pts = self.rng.uniform([xmin, ymin], [xmax, ymax], size=(int(need / self.acc * 1.2) + 16, 2))
            ok = self.mesh._in_domain(pts, *self.paths)
            out.append(pts[ok][:need]); need -= out[-1].shape[0]
        return torch.as_tensor(np.concatenate(out))

    def batch(self, n):
        m = self.model
        xy = self._uniform(n)
        G, gG, phi, gphi = m.lift.values_and_grads(xy, m.u_min, m.u_scale)
        return dict(xy=xy.to(m.dtype), G=G, gG=gG, phi=phi, gphi=gphi, T=m.T_tilde(xy))

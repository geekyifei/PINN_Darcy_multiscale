"""
hsf.py — head–stream-function PINN (HSF-PINN, Section 3.2) for div(T grad u) = 0
on the Hanford domain.

The Darcy flux q = −T∇u is divergence-free, so in 2D it is the curl of a stream
function ψ:  q = curl ψ = (∂ψ/∂y, −∂ψ/∂x).  Both u and ψ are networks, and

    L(u, ψ) = ∫_Ω T | ∇u + T⁻¹ curl ψ |² dx                     (normalised units)

vanishes only at the exact solution (Prager–Synge: L = ‖u − u*‖²_E + ‖curl ψ − q*‖²_{T⁻¹}).
All boundary conditions are built into the trial functions:
  u = G + φ_D N_u            u = u_D on the Dirichlet (river) boundary, as in ritz.py
  ψ = B + Σ_k c_k χ_k + φ_N N_ψ
      B   : cumulative inflow along the Neumann reach of the outer boundary
      χ_k : = 1 on void k, 0 on the reach and the other voids; the five constants
            c_k are learned (they fix how the flow divides around each void)
      φ_N : vanishes on the reach and on the voids; ψ is free on the Dirichlet boundary.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ritz import RitzDarcy2D
from training_utils import bbox_normalize


class SegmentLift:
    """Inverse-squared-distance (transfinite) interpolation over boundary segments.
    Segment s has endpoint values (ga, gb) if group[s] < 0 (data), or carries the
    unknown constant c_k if group[s] = k ≥ 0.  Returns, at points x,
        B(x) (data part), χ_k(x) (k = 0..K−1), φ(x) = ℓ tanh(d/ℓ) (d = distance to all segments)
    and their gradients (autograd, float64)."""

    def __init__(self, a, b, ga, gb, group, ell=0.1, chunk=2048):
        self.a, self.b = torch.as_tensor(a, dtype=torch.float64), torch.as_tensor(b, dtype=torch.float64)
        self.ga, self.gb = torch.as_tensor(ga, dtype=torch.float64), torch.as_tensor(gb, dtype=torch.float64)
        self.group = torch.as_tensor(group, dtype=torch.long)
        self.K = int(self.group.max()) + 1
        self.onehot = torch.stack([(self.group == k).double() for k in range(self.K)], 1)   # (S, K)
        self.data = (self.group < 0).double()
        self.ell, self.chunk = float(ell), chunk

    @torch.no_grad()
    def values_and_grads(self, xy):
        """Closed-form values and gradients (float64)."""
        xy = torch.as_tensor(xy, dtype=torch.float64)
        a, ab = self.a, self.b - self.a
        ab2 = (ab * ab).sum(-1); dg = self.gb - self.ga
        out = [[] for _ in range(6)]
        for i in range(0, len(xy), self.chunk):
            x = xy[i:i + self.chunk]
            ap = x[:, None, :] - a[None]
            t_raw = (ap * ab[None]).sum(-1) / ab2[None]
            inside = (t_raw > 0) & (t_raw < 1)
            t = t_raw.clamp(0.0, 1.0)
            r = ap - t[..., None] * ab[None]
            d2 = (r * r).sum(-1)
            w = 1.0 / (d2 + 1e-14)
            gw = -2.0 * (w * w)[..., None] * r                         # (n, S, 2)
            W = w.sum(1); gW = gw.sum(1)
            g = (self.ga[None] + t * dg[None]) * self.data[None]
            gg = ((inside * dg[None] / ab2[None]) * self.data[None])[..., None] * ab[None]
            B = (w * g).sum(1) / W
            gB = ((gw * g[..., None]).sum(1) + (w[..., None] * gg).sum(1) - B[:, None] * gW) / W[:, None]
            chi = (w @ self.onehot) / W[:, None]                        # (n, K)
            gchi = (torch.einsum("nsd,sk->nkd", gw, self.onehot) - chi[..., None] * gW[:, None, :]) / W[:, None, None]
            k = d2.argmin(1); dmin = torch.sqrt(d2.gather(1, k[:, None]).squeeze(1) + 1e-20)
            rk = r[torch.arange(len(x)), k]
            phi = self.ell * torch.tanh(dmin / self.ell)
            gphi = ((1.0 - torch.tanh(dmin / self.ell) ** 2) / dmin)[:, None] * rk
            for o, v in zip(out, (B, gB, chi, gchi, phi, gphi)):
                o.append(v)
        return [torch.cat(o) for o in out]



def stream_lift(mesh, u_scale, T_ref, ell=0.1):
    """SegmentLift for ψ̃ = ψ / (T_ref u_scale): cumulative inflow along the
    Neumann arc of the outer loop (ψ grows along the clockwise loop by the
    inflow), constants on the voids."""
    X = mesh.nodes.coords.cpu().numpy().astype(float)
    en = mesh.faces.bnd_endpoints["neumann"].cpu().numpy()
    Q = mesh.faces.bnd_values["neumann"].cpu().numpy().astype(float).ravel()
    on_void = mesh.faces.bnd_on_void["neumann"].cpu().numpy()
    key = {}
    for e, (i, j) in enumerate(en):
        key[(i, j)] = e; key[(j, i)] = e
    lo = mesh.nodes.outer_loop.cpu().numpy()
    P = X[lo]
    signed = 0.5 * (np.dot(P[:, 0], np.roll(P[:, 1], -1)) - np.dot(P[:, 1], np.roll(P[:, 0], -1)))
    if signed > 0:                       # make the loop clockwise
        lo = lo[::-1]
    n = len(lo)
    isN = np.array([(lo[i], lo[(i + 1) % n]) in key for i in range(n)])
    # start of the Neumann arc: a Neumann edge preceded by a Dirichlet edge
    starts = [i for i in range(n) if isN[i] and not isN[i - 1]]
    if len(starts) != 1:
        raise ValueError(f"expected one contiguous Neumann arc on the outer loop, found {len(starts)}")
    a, b, ga, gb, grp = [], [], [], [], []
    psi, i = 0.0, starts[0]
    while isN[i]:
        p0, p1 = lo[i], lo[(i + 1) % n]
        dpsi = Q[key[(p0, p1)]] / (T_ref * u_scale)
        a.append(X[p0]); b.append(X[p1]); ga.append(psi); gb.append(psi + dpsi); grp.append(-1)
        psi += dpsi; i = (i + 1) % n
    for k, loop in enumerate(mesh.nodes.void_loops):
        v = loop.cpu().numpy()
        for j in range(len(v)):
            a.append(X[v[j]]); b.append(X[v[(j + 1) % len(v)]]); ga.append(0.0); gb.append(0.0); grp.append(k)
    assert on_void.sum() == sum(len(l) for l in mesh.nodes.void_loops)
    return SegmentLift(np.array(a), np.array(b), ga, gb, grp, ell=ell), psi


class HSFDarcy2D(nn.Module):
    """Head network (inside a RitzDarcy2D, reused for u, the lift and T̃) plus a
    stream-function network and the void constants."""

    def __init__(self, ritz: RitzDarcy2D, psinet, mesh, ell=0.1):
        super().__init__()
        self.ritz, self.psinet = ritz, psinet
        self.slift, self.Q_tot = stream_lift(mesh, ritz.u_scale, ritz.T_ref, ell)
        self.c = nn.Parameter(torch.zeros(self.slift.K, dtype=torch.float64))

    def batch_fields(self, b):
        """Add ψ-lift fields to a sampler batch."""
        B, gB, chi, gchi, phi, gphi = self.slift.values_and_grads(b["xy"].double())
        b.update(sB=B, sgB=gB, schi=chi, sgchi=gchi, sphi=phi, sgphi=gphi)
        return b

    def grad_psi(self, b):
        r = self.ritz
        x = b["xy"].to(r.device, r.dtype).detach().requires_grad_(True)
        M = self.psinet(bbox_normalize(r, x)).reshape(-1)
        gM = torch.autograd.grad(M.sum(), x, create_graph=True)[0]
        g = b["sgB"].to(gM) + (b["sgchi"].to(gM) * self.c.to(gM)[None, :, None]).sum(1) \
            + M[:, None] * b["sgphi"].to(gM) + b["sphi"].to(gM)[:, None] * gM
        return g

    def loss(self, b):
        gu = self.ritz.grad_u_n(b["xy"], b["G"], b["gG"], b["phi"], b["gphi"])
        gp = self.grad_psi(b)
        T = b["T"].to(gu)
        curl = torch.stack([gp[:, 1], -gp[:, 0]], -1)
        res = gu + curl / T[:, None]
        return self.ritz.area * (T * (res * res).sum(-1)).mean()

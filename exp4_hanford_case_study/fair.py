"""
fair.py — one training protocol for the Case 3 comparison (`--protocol fair` in train_strongform.py,
train_dd.py and train_hsf.py; always used by train_strong_hardD.py).

  optimizer   Adam, 50,000 steps, learning rate 1e-3 decaying exponentially to 1e-5; every parameter group
              (Fourier branch multipliers, HSF void constants) decays by the same factor, 0.99990790 per step
  clipping    gradient norm clipped at 2 x the median of the last 100 norms (the rule of the HSF-PINN run),
              from the 21st step on
  points      fresh collocation points every step: 4096 uniform interior points, and one uniform random point
              on every Dirichlet and every Neumann edge (strong-form, domain-decomposed and hard-Dirichlet
              runs); the domain decomposition also draws 512 new interface points every step
  Dirichlet   piecewise linear along the boundary (node value = mean of the two adjacent edge values), the
              data of the HSF lift and of the P2-FEM reference
  weights     inverse-Dirichlet loss weights for the penalty formulations, updated every 100 steps

The legacy protocol (`--protocol legacy`, the default of the older trainers) reproduces the runs of
results/result_strong_ID.npz, result_dd_ID.npz and result_hsf.npz: 30,000 steps, step decay, no clipping for
the strong form and DD, and the penalty terms at the fixed edge midpoints.
"""
from __future__ import annotations

import numpy as np
import torch

FAIR = dict(steps=50000, lr=1e-3, lr_final=1e-5, clip=2.0, weights="ID")


def exp_scheduler(opt, steps: int, lr: float = FAIR["lr"], lr_final: float = FAIR["lr_final"]):
    """Multiply every group's learning rate by (lr_final/lr)^(1/steps) after each step."""
    return torch.optim.lr_scheduler.ExponentialLR(opt, gamma=(lr_final / lr) ** (1.0 / steps))


class MedianClipper:
    """Clip the global gradient norm at `factor` x the median of the last `window` norms (no clipping during
    the first `warmup` steps).  Call after backward() and before opt.step()."""

    def __init__(self, params, factor: float = FAIR["clip"], window: int = 100, warmup: int = 20):
        self.params = [p for p in params if p.requires_grad]
        self.factor, self.window, self.warmup = float(factor), int(window), int(warmup)
        self.hist: list[float] = []
        self.n_clip = 0                      # clipped steps since the last reset (for logging)

    def __call__(self) -> bool:
        if self.factor <= 0:
            return False
        gn = float(torch.sqrt(sum((p.grad.double() ** 2).sum().cpu() for p in self.params if p.grad is not None)))
        clipped = False
        if len(self.hist) >= self.warmup:
            thr = self.factor * float(np.median(self.hist))
            if gn > thr:
                for p in self.params:
                    if p.grad is not None:
                        p.grad.mul_(thr / gn)
                clipped = True
                self.n_clip += 1
        self.hist.append(gn)
        del self.hist[:-self.window]
        return clipped

    def state_dict(self):
        return {"hist": list(self.hist), "n_clip": self.n_clip}

    def load_state_dict(self, s):
        self.hist, self.n_clip = list(s.get("hist", [])), int(s.get("n_clip", 0))


class BoundarySampler:
    """One uniform random point on every Dirichlet and every Neumann edge, new at every step (the points depend
    only on (seed, step), so a resumed run sees the same points).

    __call__(step) -> (dirichlet, neumann) dicts in the format of mesh.sample_boundary: xy, value (Dirichlet:
    linear interpolation of the node values; Neumann: the edge's total inflow Q_f), nxny, length."""

    def __init__(self, mesh, device=None, dtype=torch.float32, seed: int = 0):
        X = mesh.nodes.coords.detach().cpu().numpy().astype(float)
        self.device, self.dtype, self.seed = device or torch.device("cpu"), dtype, int(seed)
        self.e = {}
        for g in ("dirichlet", "neumann"):
            ends = mesh.faces.bnd_endpoints[g].cpu().numpy()
            a, b = X[ends[:, 0]], X[ends[:, 1]]
            mid = mesh.faces.bnd_midpoints[g].detach().cpu().numpy().astype(float)
            if not np.allclose(0.5 * (a + b), mid, atol=1e-9 * max(1.0, np.abs(X).max())):
                raise RuntimeError(f"{g}: edge end points and midpoints are not in the same order")
            val = mesh.faces.bnd_values[g].detach().cpu().numpy().astype(float)
            self.e[g] = dict(a=a, b=b, val=val, ends=ends,
                             nxny=mesh.faces.bnd_normals[g].detach().cpu().numpy().astype(float),
                             length=mesh.faces.bnd_lengths[g].detach().cpu().numpy().astype(float))
        # Dirichlet node values: mean of the adjacent Dirichlet edge values (as ritz.DirichletLift)
        d = self.e["dirichlet"]
        acc, cnt = {}, {}
        for (i, j), v in zip(d["ends"], d["val"]):
            for k in (i, j):
                acc[k] = acc.get(k, 0.0) + v
                cnt[k] = cnt.get(k, 0) + 1
        d["ga"] = np.array([acc[i] / cnt[i] for i in d["ends"][:, 0]])
        d["gb"] = np.array([acc[j] / cnt[j] for j in d["ends"][:, 1]])

    def _t(self, x):
        return torch.as_tensor(x, device=self.device, dtype=self.dtype)

    def __call__(self, step: int):
        rng = np.random.default_rng([self.seed, int(step), 7])
        d, n = self.e["dirichlet"], self.e["neumann"]
        s = rng.uniform(size=len(d["a"]))[:, None]
        dirichlet = dict(xy=self._t(d["a"] + s * (d["b"] - d["a"])), value=self._t(d["ga"] + s[:, 0] * (d["gb"] - d["ga"])),
                         nxny=self._t(d["nxny"]), length=self._t(d["length"]))
        s = rng.uniform(size=len(n["a"]))[:, None]
        neumann = dict(xy=self._t(n["a"] + s * (n["b"] - n["a"])), value=self._t(n["val"]),
                       nxny=self._t(n["nxny"]), length=self._t(n["length"]))
        return dirichlet, neumann

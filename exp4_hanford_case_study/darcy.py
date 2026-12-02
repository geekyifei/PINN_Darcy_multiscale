"""
darcy.py — strong-form PINN for the Hanford steady groundwater problem.

Governing problem (head u in metres, transmissivity T = exp(ln T)):

    div( T grad u ) = 0                          in D
    u = u_D                                      on Gamma_D
    T grad u . n = Q_f / |f|                     on Gamma_N   (n outward)

where Q_f is the Hanford ``bc/value`` on a Neumann edge: the TOTAL inflow
across that edge (inflow positive; 0 on no-flow edges).  This is the same
convention as the TPFA reference (``tpfa.py``).

Normalised form used in the loss, with u_n = (u - u_min)/u_scale and the
frozen ln T network y_n = (ln T - y_min)/y_scale:

    PDE:      Lap u_n + y_scale * grad y_n . grad u_n = 0
    Neumann:  grad u_n . n - Q_f / (|f| T u_scale) = 0

T on Neumann edges comes from the same ln T network as the PDE, so the
boundary flux is consistent with the interior operator.  Note that the strong
form solves the problem for the network-SMOOTHED ln T, not the piecewise-
constant cell field of the reference.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from adaptive_weights import AdaptiveLossWeights
from irregular_mesh_loader import MeshData
from training_utils import bbox_normalize, param_groups, register_bbox

TERMS = ("pde", "dirichlet", "neumann")


class PinnDarcy2D(nn.Module):

    def __init__(self, logTnet: nn.Module, unet: nn.Module, lambdas: Dict,
                 mesh: MeshData, norm_params: Dict) -> None:
        super().__init__()
        self.logTnet = logTnet
        self.unet = unet
        register_bbox(self, mesh.bbox)
        for k in ("u_min", "u_scale", "y_min", "y_scale"):
            self.register_buffer(k, torch.tensor(float(norm_params[k])))
        self.lambdas = {"pde": float(lambdas["lambda_res"]),
                        "dirichlet": float(lambdas["lambda_dirichlet"]),
                        "neumann": float(lambdas["lambda_neumann"])}

    # ------------------------------------------------------------------ #
    def normalize(self, xy: torch.Tensor) -> torch.Tensor:
        return bbox_normalize(self, xy)

    def u(self, xy: torch.Tensor) -> torch.Tensor:
        """Normalised head u_n at physical coordinates xy."""
        return self.unet(self.normalize(xy))

    def u_physical(self, xy: torch.Tensor) -> torch.Tensor:
        return self.u(xy) * self.u_scale + self.u_min

    def _u_and_grads(self, xy: torch.Tensor, second: bool = True):
        """u_n, its gradient (N,2) and, if `second`, its Laplacian (N,1)."""
        xy = xy.detach().requires_grad_(True)
        u = self.u(xy)
        g = torch.autograd.grad(u, xy, torch.ones_like(u), create_graph=True)[0]
        if not second:
            return u, g, None
        uxx = torch.autograd.grad(g[..., 0:1], xy, torch.ones_like(u), create_graph=True)[0][..., 0:1]
        uyy = torch.autograd.grad(g[..., 1:2], xy, torch.ones_like(u), create_graph=True)[0][..., 1:2]
        return u, g, uxx + uyy

    def _grad_logT(self, xy: torch.Tensor) -> torch.Tensor:
        """grad y_n of the frozen ln T network (a constant for the u-training)."""
        return self.logTnet.grad_logT(xy).detach()

    def _T(self, xy: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            y_n = self.logTnet.logT(xy.detach()).reshape(-1)
        return torch.exp(y_n * self.y_scale + self.y_min)

    # ------------------------------ residuals ----------------------------- #
    def darcy_residual(self, xy: torch.Tensor) -> torch.Tensor:
        """Lap u_n + y_scale * grad y_n . grad u_n  (u_scale cancels)."""
        _, g, lap = self._u_and_grads(xy, second=True)
        return lap + self.y_scale * (self._grad_logT(xy) * g).sum(-1, keepdim=True)

    def dirichlet_residual(self, xy: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        """u_n - (u_D - u_min)/u_scale;  `value` is u_D in metres."""
        if not xy.numel():
            return xy.new_zeros((0,))
        u_n = self.u(xy).reshape(-1)
        return u_n - ((value.reshape(-1).to(u_n) - self.u_min) / self.u_scale)

    def neumann_residual(self, xy: torch.Tensor, normal: torch.Tensor, value: torch.Tensor,
                         edge_length: torch.Tensor) -> torch.Tensor:
        """grad u_n . n - Q_f / (|f| T u_scale);  `value` = total edge inflow Q_f."""
        if not xy.numel():
            return xy.new_zeros((0,))
        if edge_length is None:
            raise ValueError("neumann_residual needs edge_length: bc/value is a TOTAL edge flux.")
        _, g, _ = self._u_and_grads(xy, second=False)
        gdotn = (g * normal.to(g)).sum(-1)
        q_per_len = value.reshape(-1).to(g) / edge_length.reshape(-1).to(g)
        return gdotn - q_per_len / (self._T(xy) * self.u_scale)

    def compute_residuals_and_losses(
        self, xy_interior, xy_dirichlet, u_dirichlet,
        xy_neumann, normal_neumann, q_neumann, edge_length_neumann,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Raw residual vectors (for NTK weights) and their MSEs."""
        residuals = {
            "pde": self.darcy_residual(xy_interior).reshape(-1),
            "dirichlet": self.dirichlet_residual(xy_dirichlet, u_dirichlet).reshape(-1),
            "neumann": self.neumann_residual(xy_neumann, normal_neumann, q_neumann,
                                             edge_length_neumann).reshape(-1),
        }
        losses = {k: (r.pow(2).mean() if r.numel() else r.new_zeros(())) for k, r in residuals.items()}
        return residuals, losses

    def weighted_total(self, losses: Dict[str, torch.Tensor],
                       adaptive_weights: Optional[AdaptiveLossWeights] = None) -> torch.Tensor:
        if adaptive_weights is not None:
            return adaptive_weights.weighted_sum(losses)
        return sum(self.lambdas[k] * losses[k] for k in TERMS)

    def total_loss(self, xy_interior, xy_dirichlet, u_dirichlet,
                   xy_neumann, normal_neumann, q_neumann, edge_length_neumann,
                   adaptive_weights: Optional[AdaptiveLossWeights] = None):
        _, losses = self.compute_residuals_and_losses(
            xy_interior, xy_dirichlet, u_dirichlet,
            xy_neumann, normal_neumann, q_neumann, edge_length_neumann)
        loss = self.weighted_total(losses, adaptive_weights)
        comps = {k: v.detach() for k, v in losses.items()} | {"total": loss.detach()}
        return loss, comps

    # ------------------------------ training ------------------------------ #
    @torch.no_grad()
    def test_rmse(self, xy_test: torch.Tensor, u_test: torch.Tensor) -> float:
        """RMS head error in metres (`u_test` in metres)."""
        pred = self.u_physical(xy_test).reshape(-1)
        return float((pred - u_test.reshape(-1).to(pred)).pow(2).mean().sqrt())

    def _freeze_logT(self) -> None:
        for p in self.logTnet.parameters():
            p.requires_grad_(False)
        self.logTnet.eval()

    def train_forward(
        self,
        xy_interior, xy_dirichlet, u_dirichlet,
        xy_neumann, normal_neumann, q_neumann, edge_length_neumann,
        xy_test=None, u_test=None,
        sgd_dict=None,
        adaptive_weights: Optional[AdaptiveLossWeights] = None,
        resample_interior=None,
        resample_every: int = 1,
        ckpt_path=None, ckpt_every: int = 1000,
        resample_boundary=None,
        clipper=None,
    ) -> Dict[str, np.ndarray]:
        """Adam with adaptive loss weights and a step learning-rate schedule.
        logs['test_rmse_m'] is the RMS head error (m) against u_test.

        resample_interior: optional callable epoch -> new interior collocation
        points, called every `resample_every` epochs (a fixed small set is
        overfitted: the PDE holds at the points and fails in between).

        ckpt_path: if given, the network, optimiser, schedule, loss weights and
        logs are saved there every `ckpt_every` epochs, and training resumes from
        an existing file (exactly: the collocation points depend only on the
        epoch).  The file is removed when training finishes.

        resample_boundary: optional callable epoch -> (dirichlet, neumann) point dicts (fair.BoundarySampler),
        new boundary points every epoch.  clipper: optional fair.MedianClipper, applied after backward().
        lr_scheduler_config_dict {"type": "exp", "gamma": g} gives an exponential schedule; without "type" the
        step schedule {"step_size", "gamma"}.  All three are off by default (legacy runs unchanged)."""
        self._freeze_logT()
        sgd_dict = sgd_dict or {}
        num_epoch = int(sgd_dict.get("num_epoch", 1000))
        num_print = int(sgd_dict.get("num_print", 200))
        adam = optim.Adam(param_groups(self.unet, float(sgd_dict.get("lr", 1e-3))),
                          lr=float(sgd_dict.get("lr", 1e-3)),
                          betas=(0.9, 0.999), eps=1e-7,
                          weight_decay=float(sgd_dict.get("weight_decay", 0.0)))
        sc = sgd_dict.get("lr_scheduler_config_dict")
        if sc and sc.get("type") == "exp":
            scheduler = torch.optim.lr_scheduler.ExponentialLR(adam, gamma=float(sc["gamma"]))
        else:
            scheduler = (torch.optim.lr_scheduler.StepLR(adam, step_size=int(sc["step_size"]), gamma=float(sc["gamma"]))
                         if sc else None)
        data = (xy_interior, xy_dirichlet, u_dirichlet,
                xy_neumann, normal_neumann, q_neumann, edge_length_neumann)
        adaptive_on = adaptive_weights is not None and adaptive_weights.mode != "none"

        logs: Dict[str, list] = {k: [] for k in ("epoch", "total", *TERMS, "test_rmse_m")}
        if adaptive_on:
            logs["lambdas"] = []

        def _log(comps, ep):
            logs["epoch"].append(int(ep))
            for k in ("total", *TERMS):
                logs[k].append(float(comps[k]))
            logs["test_rmse_m"].append(self.test_rmse(xy_test, u_test)
                                       if xy_test is not None and u_test is not None else float("nan"))
            if adaptive_on:
                logs["lambdas"].append(adaptive_weights.state_dict_for_logging())

        print(f"Adam: strong-form Darcy PINN{f' (adaptive={adaptive_weights.mode})' if adaptive_on else ''}", flush=True)
        since = time.time()
        adam_data = data
        start = 0
        if ckpt_path is not None and Path(ckpt_path).exists():
            ck = torch.load(ckpt_path, weights_only=False, map_location=next(self.unet.parameters()).device)
            self.unet.load_state_dict(ck["unet"]); adam.load_state_dict(ck["adam"])
            if scheduler is not None:
                scheduler.load_state_dict(ck["sched"])
            if adaptive_on:
                adaptive_weights.lambdas.update(ck["lambdas"])
            if clipper is not None and "clip" in ck:
                clipper.load_state_dict(ck["clip"])
            logs, start = ck["logs"], ck["epoch"]
            since -= ck["secs"]
            print(f"resumed from epoch {start}", flush=True)
        for epoch in range(start, num_epoch):
            if ckpt_path is not None and epoch % ckpt_every == 0 and epoch > start:
                torch.save({"unet": self.unet.state_dict(), "adam": adam.state_dict(),
                            "sched": scheduler.state_dict() if scheduler is not None else None,
                            "lambdas": dict(adaptive_weights.lambdas) if adaptive_on else {},
                            "logs": logs, "epoch": epoch, "secs": time.time() - since}
                           | ({"clip": clipper.state_dict()} if clipper is not None else {}), ckpt_path)
            if resample_interior is not None and epoch % resample_every == 0:
                adam_data = (resample_interior(epoch),) + data[1:]
            if resample_boundary is not None:
                bd, bn = resample_boundary(epoch)
                adam_data = (adam_data[0], bd["xy"], bd["value"], bn["xy"], bn["nxny"], bn["value"], bn["length"])
            adam.zero_grad(set_to_none=True)
            residuals, losses = self.compute_residuals_and_losses(*adam_data)
            if adaptive_on and adaptive_weights.should_update(epoch):
                adaptive_weights.update(self, losses=losses, residuals=residuals, step=epoch)
            loss = self.weighted_total(losses, adaptive_weights)
            loss.backward()
            if clipper is not None:
                clipper()
            adam.step()
            if scheduler is not None:
                scheduler.step()
            if epoch % num_print == 0:
                comps = {k: v.detach() for k, v in losses.items()} | {"total": loss.detach()}
                _log(comps, epoch)
                if epoch % (10 * num_print) == 0:
                    lam = (" lam " + " ".join(f"{k}={v:.3g}" for k, v in logs["lambdas"][-1].items())
                           if adaptive_on else "")
                    clip = ""
                    if clipper is not None:
                        clip, clipper.n_clip = f" clipped {clipper.n_clip}", 0
                    print(f"[{time.strftime('%H:%M:%S')}] epoch {epoch:6d} " + " ".join(f"{k}={logs[k][-1]:.3e}" for k in ("total", *TERMS))
                          + f" head RMS {logs['test_rmse_m'][-1]:.3f} m{lam}{clip} ({time.time() - since:.0f}s)", flush=True)
        _, comps = self.total_loss(*data, adaptive_weights=adaptive_weights)
        _log(comps, num_epoch - 1)
        el = time.time() - since
        print(f"Adam: {el // 60:.0f}m {el % 60:.0f}s | "
              + " ".join(f"{k}={float(comps[k]):.3e}" for k in ("total", *TERMS)))
        if adaptive_on:
            print(f"  final lambdas: {adaptive_weights.state_dict_for_logging()}")
        if ckpt_path is not None:
            try:
                Path(ckpt_path).unlink(missing_ok=True)
            except OSError as e:          # e.g. a folder where deleting is not allowed
                print(f"  checkpoint kept ({e})")

        return {k: (v if k == "lambdas" else np.asarray(v)) for k, v in logs.items()}

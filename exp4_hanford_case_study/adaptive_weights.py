"""
adaptive_weights.py
===================

Adaptive global loss weighting for multi-term PINN objectives.

Supports four modes:

* "none"  : keep the user-supplied static weights (identity behavior).
* "NTK"   : Neural-Tangent-Kernel weighting -- each term's weight equals
            (sum of all NTK traces) / (this term's NTK trace).
            For a residual vector r_i in R^{N_i} the NTK trace is
                tr(K_i) = tr(J_i J_i^T) = || J_i ||_F^2
            with J_i = d r_i / d theta.  Only the trace is computed,
            from at most `kernel_size` random rows, rescaled by
            N_i / n_sampled to estimate the full trace.
* "MA"    : Max-Average gradient balancing.  A reference term is chosen
            (e.g. the continuity equation).  For every other term:
                lam_i_candidate = max|grad L_ref| / mean|grad L_i|
            Updated with exponential-moving-average smoothing.
* "ID"    : Inverse-Dirichlet weighting.  For each term compute the
            variance of the (flattened) parameter gradient and set
                lam_i_candidate = max_j Var(grad L_j) / Var(grad L_i)
            with EMA smoothing.

The lambdas are stored as detached scalar tensors and never participate
in autograd.  They are read by `weighted_sum()` during the regular
forward pass to build `total_loss`.

Integration assumes the training loop computes raw residual vectors and
scalar losses via `model.compute_residuals_and_losses(...)` and then
calls

    if adaptive.should_update(epoch):
        adaptive.update(model, losses=losses, residuals=residuals)
    total = adaptive.weighted_sum(losses)
    total.backward()

with the same graph for both the update and the backward.  Because
`update` calls `autograd.grad(..., retain_graph=True)` repeatedly, the
graph survives until `total.backward()` releases it.
"""

from __future__ import annotations
from typing import Dict, Iterable, List, Optional

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
#  Small gradient utilities
# ---------------------------------------------------------------------------
def _valid_grads(grads):
    """Drop the `None` entries that autograd.grad returns for unused params."""
    return [g.detach() for g in grads if g is not None]


def max_abs_grad(grads, eps: float) -> torch.Tensor:
    vals = _valid_grads(grads)
    if not vals:
        return torch.tensor(eps)
    return torch.stack([g.abs().max() for g in vals]).max()


def mean_abs_grad(grads, eps: float) -> torch.Tensor:
    vals = _valid_grads(grads)
    if not vals:
        return torch.tensor(eps)
    numerator = torch.stack([g.abs().sum() for g in vals]).sum()
    n = sum(g.numel() for g in vals)
    denom = torch.tensor(float(max(n, 1)), device=numerator.device, dtype=numerator.dtype)
    return numerator / denom


def flatten_grads(loss: torch.Tensor, params: List[nn.Parameter]) -> torch.Tensor:
    """Compute d loss / d params and return a single flat vector.

    Missing entries (autograd returns None for an unused parameter) are
    replaced by zeros of the matching shape so the flat layout remains
    aligned across calls.
    """
    grads = torch.autograd.grad(
        loss, params, retain_graph=True, create_graph=False, allow_unused=True,
    )
    flats = []
    for p, g in zip(params, grads):
        if g is None:
            flats.append(torch.zeros_like(p).reshape(-1))
        else:
            flats.append(g.detach().reshape(-1))
    return torch.cat(flats, dim=0)


# ---------------------------------------------------------------------------
#  Main adaptive weighting class
# ---------------------------------------------------------------------------
class AdaptiveLossWeights:
    """Adaptive global loss-weighting for a multi-term PINN objective."""

    SUPPORTED_MODES = ("none", "NTK", "MA", "ID")

    def __init__(
        self,
        term_names: Iterable[str],
        mode: str = "none",
        ref_name: Optional[str] = None,
        update_every: int = 100,
        alpha: float = 0.9,
        eps: float = 1e-12,
        clip_min: float = 1e-6,
        clip_max: float = 1e6,
        normalize: str = "none",          # "none" or "mean_one"
        kernel_size: int = 128,           # NTK subsample size per term
        init_lambdas: Optional[Dict[str, float]] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if mode not in self.SUPPORTED_MODES:
            raise ValueError(f"mode must be one of {self.SUPPORTED_MODES}, got {mode!r}")
        self.term_names = list(term_names)
        self.mode = mode
        self.ref_name = ref_name
        self.update_every = int(update_every)
        self.alpha = float(alpha)
        self.eps = float(eps)
        self.clip_min = float(clip_min)
        self.clip_max = float(clip_max)
        self.normalize = normalize
        self.kernel_size = int(kernel_size)
        self.device = device if device is not None else torch.device("cpu")
        self.dtype = dtype

        if mode == "MA" and (ref_name is None or ref_name not in self.term_names):
            raise ValueError(
                f"MA mode requires ref_name to be one of {self.term_names}, got {ref_name!r}"
            )

        init = {k: 1.0 for k in self.term_names}
        if init_lambdas is not None:
            init.update({k: float(v) for k, v in init_lambdas.items() if k in init})
        self.lambdas: Dict[str, torch.Tensor] = {
            k: torch.tensor(v, device=self.device, dtype=self.dtype)
            for k, v in init.items()
        }
        # Bookkeeping of last update step for logging.
        self.last_update_step: int = -1

    # ------------------------------ public API ------------------------------
    def should_update(self, step: int) -> bool:
        if self.mode == "none":
            return False
        return (step % self.update_every) == 0

    def update(
        self,
        model: nn.Module,
        losses: Optional[Dict[str, torch.Tensor]] = None,
        residuals: Optional[Dict[str, torch.Tensor]] = None,
        step: Optional[int] = None,
    ) -> None:
        """Dispatch to the right update rule for the current mode."""
        if self.mode == "none":
            return
        if self.mode == "NTK":
            if residuals is None:
                raise ValueError("NTK mode requires `residuals=...` to be passed.")
            self.update_ntk(model, residuals)
        elif self.mode == "MA":
            if losses is None:
                raise ValueError("MA mode requires `losses=...` to be passed.")
            self.update_ma(model, losses)
        elif self.mode == "ID":
            if losses is None:
                raise ValueError("ID mode requires `losses=...` to be passed.")
            self.update_id(model, losses)
        if step is not None:
            self.last_update_step = int(step)

    def weighted_sum(self, losses: Dict[str, torch.Tensor]) -> torch.Tensor:
        total = None
        for name, loss in losses.items():
            lam = self.lambdas.get(name)
            if lam is None:
                lam = torch.tensor(1.0, device=loss.device, dtype=loss.dtype)
            else:
                lam = lam.to(device=loss.device, dtype=loss.dtype)
            term = lam * loss
            total = term if total is None else total + term
        if total is None:
            raise ValueError("weighted_sum received an empty losses dict.")
        return total

    def state_dict_for_logging(self) -> Dict[str, float]:
        return {k: float(v.detach().cpu()) for k, v in self.lambdas.items()}

    # ------------------------------ NTK update ------------------------------
    def update_ntk(
        self,
        model: nn.Module,
        residuals: Dict[str, torch.Tensor],
    ) -> None:
        """Empirical-NTK-trace based weighting.

        For each term:  tr(K_i) = || dr_i/dtheta ||_F^2
        Per-element grad is computed in a Python loop -- expensive, so the
        residual vector is subsampled to at most `kernel_size` entries.
        """
        params = [p for p in model.parameters() if p.requires_grad]
        traces: Dict[str, torch.Tensor] = {}

        for name in self.term_names:
            r = residuals.get(name)
            if r is None:
                # Term is not present in residuals (e.g. empty boundary set):
                # leave its lambda untouched.
                continue
            r_flat = r.reshape(-1)
            n_total = r_flat.numel()
            if n_total == 0:
                continue

            # Subsample to kernel_size to keep cost bounded.
            if n_total > self.kernel_size > 0:
                idx = torch.randperm(n_total, device=r_flat.device)[: self.kernel_size]
                r_sample = r_flat[idx]
            else:
                r_sample = r_flat

            trace = torch.zeros((), device=self.device, dtype=self.dtype)
            # Per-element backward.  retain_graph=True so the outer graph
            # (and other residual graphs that share it) survive.
            for k in range(r_sample.numel()):
                grads = torch.autograd.grad(
                    r_sample[k], params,
                    retain_graph=True, create_graph=False, allow_unused=True,
                )
                for g in grads:
                    if g is not None:
                        trace = trace + torch.sum(g.detach().to(self.dtype) ** 2)
            # Unbiased estimate of the FULL trace: terms with different point
            # counts (e.g. thousands of collocation points vs a few dozen
            # Neumann edges) are otherwise compared on unequal footing.
            trace = trace * (n_total / r_sample.numel())
            traces[name] = trace.clamp_min(self.eps)

        if not traces:
            return
        trace_sum = torch.stack(list(traces.values())).sum()

        new_lambdas = dict(self.lambdas)  # carry forward untouched entries
        for name, tr in traces.items():
            new_lambdas[name] = (trace_sum / tr).detach()
        self.lambdas.update(self._postprocess(new_lambdas))

    # ------------------------------ MA update -------------------------------
    def update_ma(
        self,
        model: nn.Module,
        losses: Dict[str, torch.Tensor],
    ) -> None:
        """Max-Average gradient balancing relative to a reference loss."""
        params = [p for p in model.parameters() if p.requires_grad]

        if self.ref_name not in losses:
            raise ValueError(
                f"MA reference loss {self.ref_name!r} missing from losses; "
                f"available={list(losses.keys())}"
            )

        ref_loss = losses[self.ref_name]
        g_ref = torch.autograd.grad(
            ref_loss, params,
            retain_graph=True, create_graph=False, allow_unused=True,
        )
        ref_abs_max = max_abs_grad(g_ref, self.eps).to(device=self.device, dtype=self.dtype)

        new_lambdas = dict(self.lambdas)
        for name, loss in losses.items():
            if name == self.ref_name:
                new_lambdas[name] = torch.tensor(1.0, device=self.device, dtype=self.dtype)
                continue
            g_i = torch.autograd.grad(
                loss, params,
                retain_graph=True, create_graph=False, allow_unused=True,
            )
            mean_abs_i = mean_abs_grad(g_i, self.eps).to(device=self.device, dtype=self.dtype)
            candidate = ref_abs_max / (mean_abs_i + self.eps)
            old = self.lambdas.get(
                name, torch.tensor(1.0, device=self.device, dtype=self.dtype)
            ).to(device=self.device, dtype=self.dtype)
            updated = self.alpha * old + (1.0 - self.alpha) * candidate.detach()
            new_lambdas[name] = updated
        self.lambdas.update(self._postprocess(new_lambdas))

    # ------------------------------ ID update -------------------------------
    def update_id(
        self,
        model: nn.Module,
        losses: Dict[str, torch.Tensor],
    ) -> None:
        """Inverse-Dirichlet weighting based on per-term gradient variance."""
        params = [p for p in model.parameters() if p.requires_grad]

        variances: Dict[str, torch.Tensor] = {}
        for name, loss in losses.items():
            g = flatten_grads(loss, params)
            variances[name] = torch.var(g, unbiased=False).to(
                device=self.device, dtype=self.dtype
            )

        if not variances:
            return

        with torch.no_grad():
            max_var = torch.stack(list(variances.values())).max()
            new_lambdas = dict(self.lambdas)
            for name, var in variances.items():
                lam_hat = max_var / (var + self.eps)
                old = self.lambdas.get(
                    name, torch.tensor(1.0, device=self.device, dtype=self.dtype)
                ).to(device=self.device, dtype=self.dtype)
                new_lambdas[name] = (
                    self.alpha * old + (1.0 - self.alpha) * lam_hat
                )
            self.lambdas.update(self._postprocess(new_lambdas))

    # ----------------------------- bookkeeping ------------------------------
    def _postprocess(self, lambdas: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for k, v in lambdas.items():
            v = v.detach().to(device=self.device, dtype=self.dtype)
            v = torch.clamp(v, self.clip_min, self.clip_max)
            out[k] = v
        if self.normalize == "mean_one" and out:
            mean_val = torch.stack(list(out.values())).mean().clamp_min(self.eps)
            out = {k: v / mean_val for k, v in out.items()}
        return out

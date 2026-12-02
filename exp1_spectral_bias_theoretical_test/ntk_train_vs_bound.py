"""
Does real gradient-descent training follow the NTK residual prediction R_gamma(t)?

``ntk_gamma_mse_vs_time.py`` predicts, from the empirical NTK alone, that the
normalised training MSE of the 2-layer width-1000 tanh network on a field of
correlation length gamma follows

    R_gamma(t) = sum_i E_i exp(-4 lambda_i t) / sum_i E_i, E_i = q_i^T C_gamma q_i,

with a hard asymptote ``R_gamma(inf)`` -- the share of field variance lying in
the NTK null space, which gradient flow cannot move at any time.  That is a
prediction about an *idealisation* (gradient flow, kernel frozen at
initialisation).  This script tests it by actually training the network.

SETUP, matched to the theory exactly
    * same architecture: 2 hidden layers, width 1000, tanh, 1,005,001 params;
    * same init: ``torch.manual_seed(net_seed)``, so the weights are bit-identical
      to those the NTK was computed from;
    * same inputs: the 128x128 cell-centred grid mapped from [0,L]^2 to
      [-1,1]^2;
    * same targets: a draw of realization from the y ensemble, mean-subtracted;
    * same loss: ``L = sum_n (f - y)^2`` (a sum, not a mean), which is what the
      gradient-flow derivation assumes;
    * same initial condition: the theory starts from ``yhat(0) = 0``, so we
      train the *centred* predictor ``hat{y}(x) - hat{y}_0(x)``, removing the network's
      arbitrary output at initialisation;
    * float64 throughout, as in the kernel computation.

Plain full-batch gradient descent is the only optimizer here.  It is the Euler
discretisation of the flow, so ``t = eta * step`` maps a run onto theory time;
an adaptive optimizer has no such mapping and the NTK curve is not a prediction
for it.  This is a test of a theoretical statement, not a benchmark.

TWO REFERENCE CURVES, AND WHY THE COMPARISON NEEDS BOTH
The naive test -- plot the trained loss on top of ``R_gamma(t)`` -- confounds
two separate discrepancies.  Each is isolated here:

1. ``R_gamma(t)``, the *ensemble* prediction (Eq. 19 of the report).  Its
   weights ``E_i = q_i^T C q_i`` are the population mean of the modal energy
   ``alpha_i^2 = (q_i^T y)^2``, obtained in closed form from the separable
   covariance by ``ntk_spectral_bias.py``; nothing is estimated by averaging
   realizations.  Being an ensemble mean is precisely why a single run is not
   expected to land on it: for a Gaussian field ``alpha_i^2 = E_i * chi^2_1``
   exactly, with standard deviation ``sqrt(2) E_i`` and median ``0.455 E_i``
   -- the typical mode carries *less* than ``E_i`` and a few carry several
   times it.  At late times the residual is carried by a handful of modes, so
   disagreement here means nothing; the curve is drawn for context, to show how
   much of any gap is sampling scatter.

2. ``R_gd(step)``, the same formula with the measured ``alpha_i^2`` of the draw
   actually being fitted *and* the exact decay factor of discrete gradient
   descent, ``sum_i alpha_i^2 (1 - 2 eta lambda_i)^{2k}``.  This removes the
   sampling scatter and the time discretisation together, so what is left is the
   only thing actually under test: **whether the kernel stays frozen**, i.e.
   whether the network is in the lazy regime.  It is computable because the
   archive keeps the leading eigenvectors; energy outside that block sits at
   ``lambda ~ 0`` and is carried as one aggregate tail term.

Curve 2 is the like-for-like comparison and is what ``max_log10_dev_gd``
measures.  ``pred_flow``, the continuous-time version of curve 2, is computed
and stored as well: at the default step size it is indistinguishable from curve
2, which is the check that the Euler step is faithful.

STEP SIZE, AND WHY IT IS NOT AT THE STABILITY EDGE
``eta = safety / lambda_1``.  The linearised update is ``e <- (I - 2 eta K) e``,
so a mode is stable iff ``eta lambda_i < 1``: with ``safety`` measured against
``lambda_1`` at *initialisation*, the run destabilises as soon as the
**empirical** top eigenvalue grows by a factor ``1 / safety``.

At ``safety = 0.5`` that factor is 2, which a tanh network at this width reaches
well inside the run.  The symptom is a catapult: the loss spikes by up to a
decade over a few steps and then lands *below* where it started -- observed at
``lambda_1 t ~ 1e3`` for ``gamma = 0.05``, ``2.8e3`` for ``gamma = 0.1``.  Those
events are kernel movement, so at ``safety = 0.5`` the headline deviation number
mixes a discrete-time instability into the lazy-regime question it is supposed
to answer.  The default is therefore ``safety = 0.1``, which needs a 10x
sharpening to destabilise.  That is a margin, not a guarantee, so every run
reports its own catapult diagnostics (``n_loss_increases``, ``max_loss_rise``,
``first_catapult_step``) and ``summarise`` prints them: if the spikes come back,
the table says so rather than leaving it to be eyeballed off the figure.

REACHABLE TIME.  Plain GD advances ``lambda_1 t`` by ``eta lambda_1 = safety``
per step, so ``n_steps`` steps reach ``lambda_1 t = safety * n_steps`` and no
further.  The default 50000 steps at safety 0.1 reach ``5.0e3``.  Read against
the ``T`` table from ``ntk_gamma_mse_vs_time.py``: that is past the
``delta = 1e-3`` crossing for ``gamma = 0.5`` but far short of it for
``gamma = 0.2``.  This is a statement about how slow the network is, not a
defect of the test -- but it does mean the plateau ``R_gamma(inf)`` is only
directly observable for the short correlation lengths, where it is reached
early.  ``--gd-steps`` raises the ceiling at linear cost.

COST, AND HOW TO SHARD.  Measured on a 14-core M-series CPU at grid 128 / width
1000 in float64: 312 ms per step in one process with 8 threads, and 1.30 s per
step in each of five concurrent 2-thread shards -- 3.85 steps/s aggregate, the
best layout found.  The default 50000 steps is then about 18 h for all five
gammas together.

**The OpenMP cap and ``--threads`` must agree.**  This used to call
``cap_thread_pools(6)`` while running five 2-thread shards: the BLAS pools then
asked for 30 threads on 14 cores and each step took 2.45 s instead of 1.30 s,
an unforced factor of 1.9 (measured both ways, and it is what the runs archived
before 2026-08-13 paid).  Raising ``--threads`` is equally counterproductive --
five 3-thread shards manage 1.93 steps/s in aggregate, slower than running the
gammas one at a time.  Each invocation writes its own result shard and the
figure merges every shard it finds:

    for g in 0.5 0.2 0.1 0.05 0.02; do
        python ntk_train_vs_bound.py --gammas $g --tag _g$g --threads 2 &
    done; wait
    python ntk_train_vs_bound.py --summary-only

A single gamma on its own should use the whole machine instead:
``OMP_NUM_THREADS=8 python ntk_train_vs_bound.py --gammas 0.1 --threads 8``.

Results are checkpointed after every run, so partial output is usable.

    python ntk_train_vs_bound.py                    # all gammas
    python ntk_train_vs_bound.py --gammas 0.1
    python ntk_train_vs_bound.py --device cuda      # auto selects CUDA if present
    python ntk_train_vs_bound.py --summary-only     # merge/print existing shards

Requires the archive written by the current ntk_spectral_bias.py (it needs the
leading eigenvectors ``ntk_Q_lead``, which older archives do not contain).

Outputs
    results/train_vs_bound_<grid><tag>.json   loss traces + final numbers

The draft train-vs-NTK figure is generated from those shards by
``plotting.py --figure fig2b``; this script does not plot.
"""

from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
# The KLE module and the ensemble archives live at the repository root.
DATA_DIR = BASE_DIR.parent / "data"
sys.path.insert(0, str(DATA_DIR))

# Imported before numpy on purpose; see the note in ntk_spectral_bias.py.  The
# cap matches the per-shard thread count in Config: five concurrent shards on a
# 14-core machine.  It is a setdefault, so OMP_NUM_THREADS still wins for a
# single-gamma run that should have the whole machine.
from common import EIG_FLOOR, cap_thread_pools  # noqa: E402

cap_thread_pools(2)

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass, asdict  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from kle_lognormal_gaussian_separable import (  # noqa: E402
    OUTPUT_DIR,
    GAMMAS,
    SeparableGaussianField,
    cell_centers,
)

# Weights must be generated in float64, not generated in float32 and cast: the
# RNG draws differ, and these have to be bit-identical to the ones the NTK was
# computed from.  Module level, so build_net is safe to call from anywhere.
torch.set_default_dtype(torch.float64)

# A single GD step raising the loss by more than this fraction is logged as a
# catapult.  Well above float64 noise on a sum-of-squares loss, well below the
# factor-of-several spikes that an unstable leading mode produces.
CATAPULT_TOL = 1.0e-2


@dataclass
class Config:
    grid: int = 128
    width: int = 1000
    net_seed: int = 0
    Lx: float = 0.5
    Ly: float = 0.5
    gammas: tuple[float, ...] = GAMMAS
    realization: int = 0             # which ensemble draw to fit

    # Reach is safety * gd_steps, so these two move together: 50000 at 0.1
    # reaches lambda_1 t = 5e3.  ~18 h for all five gammas as concurrent
    # 2-thread shards (see the module docstring).
    gd_steps: int = 50000
    # eta = safety / lambda_1.  Stability needs the *empirical* top eigenvalue
    # to stay below 1/eta, i.e. below 1/safety times its value at
    # initialisation; 0.1 buys a 10x margin.  See STEP SIZE in the docstring for
    # why 0.5 is too close to the edge to measure what this script measures.
    gd_eta_safety: float = 0.1

    # The time axis is logarithmic, so a uniform stride leaves the first decade
    # as one straight chord across the steepest part of the curve.  Every step
    # is logged up to log_dense, every log_every after that.  Logging is free --
    # the loss is already computed for the update.
    log_dense: int = 200
    log_every: int = 10
    threads: int = 2                 # per shard; five shards fill 14 cores
    # Where the matmuls run; resolved from auto/cpu/cuda/cuda:N in main.
    device: str = "auto"             # "auto" | "cpu" | "cuda" | "cuda:N"
    result_dir: str = "results"


def build_net(cfg: Config) -> nn.Sequential:
    """Same weights as ``init_flat_parameters(cfg.width, cfg.net_seed)``."""
    torch.manual_seed(cfg.net_seed)
    return nn.Sequential(
        nn.Linear(2, cfg.width), nn.Tanh(),
        nn.Linear(cfg.width, cfg.width), nn.Tanh(),
        nn.Linear(cfg.width, 1),
    ).to(torch.float64)


def build_data(cfg: Config, gamma: float):
    """Scaled inputs in [-1,1]^2 and the mean-subtracted target field."""
    xg = cell_centers(cfg.Lx, cfg.grid)
    yg = cell_centers(cfg.Ly, cfg.grid)
    XX, YY = np.meshgrid(xg, yg, indexing="xy")
    P = np.stack([XX.ravel(), YY.ravel()], axis=1)      # index = iy*nx + ix
    Xs = 2.0 * P / np.array([cfg.Lx, cfg.Ly]) - 1.0

    with np.load(DATA_DIR / OUTPUT_DIR
                 / f"kle_gamma_{gamma:g}.npz") as e:
        mean_y, var_y = float(e["mean_y"]), float(e["var_y"])
        n_real, seed = int(e["n_real"]), int(e["seed"])
    fm = SeparableGaussianField(gamma, Lx=cfg.Lx, Ly=cfg.Ly, Nx=cfg.grid,
                                Ny=cfg.grid, mean_y=mean_y, var_y=var_y)
    Z = fm.draw_coefficients(n_real, seed)
    y = (fm.evaluate_on_grid(Z[cfg.realization:cfg.realization + 1], xg, yg)
         .reshape(-1) - mean_y)
    return Xs, y


# ==========================================================================
# The two reference curves
# ==========================================================================


class Reference:
    """NTK spectrum plus everything needed to predict one training run.

    ``Q_lead`` holds the leading ``n_q`` eigenvectors, which is all that is
    needed: modes past the numerical rank have ``lambda ~ 0``, so they neither
    decay under the flow nor move under GD, and only their *total* energy
    matters.  That total is obtained by subtracting the resolved part from
    ``||y||^2``, so it is exact rather than truncated.
    """

    def __init__(self, cfg: Config):
        path = BASE_DIR / cfg.result_dir / f"ntk_spectral_bias_{cfg.grid}.npz"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found -- run ntk_spectral_bias.py first")
        d = np.load(path, allow_pickle=False)
        if "ntk_Q_lead" not in d.files:
            raise KeyError(
                f"{path.name} has no 'ntk_Q_lead'.  It was written by an older "
                f"ntk_spectral_bias.py; re-run it to regenerate the archive.")
        # The whole comparison assumes the trained network *is* the one the
        # kernel came from.  Nothing downstream would notice a mismatch -- the
        # shapes all still line up -- so check it here rather than silently
        # comparing a run against someone else's kernel.
        if "config" in d.files:
            ntk_cfg = json.loads(str(d["config"]))
            for ours, theirs in (("width", "width"), ("grid", "ntk_grid"),
                                 ("net_seed", "net_seed")):
                mine, archived = getattr(cfg, ours), ntk_cfg.get(theirs)
                if archived is not None and mine != archived:
                    raise ValueError(
                        f"{path.name} was built with {theirs}={archived}, but "
                        f"this run has {ours}={mine}.  The prediction would be "
                        f"for a different network.")
        self.lam = d["ntk_lambda"]
        self.lam1 = float(self.lam[0])
        self.lam_rel = self.lam / self.lam1
        self.Q_lead = d["ntk_Q_lead"]
        self.n_q = self.Q_lead.shape[1]
        self.lam_lead = self.lam[:self.n_q]
        self.rank = int(d["ntk_rank"])
        null = self.lam_rel <= EIG_FLOOR
        # Sub-floor modes *inside* the archived block.  The block holds several
        # times the numerical rank, so most of it is already null space; the
        # realization floor must count those as well as the unresolved tail.
        self.null_lead = null[:self.n_q]

        # Ensemble weights.  mode_energy_kle is preferred over
        # mode_energy_exact here, and only here: this script trains on an
        # actual draw from SeparableGaussianField, whose covariance is the
        # *truncated* KLE rather than the analytic RBF.  Using the analytic
        # floor would compare the run against a bound it was never subject to.
        # Either way the quantity is a closed-form projection of a covariance,
        # not an average over draws.
        self.w, self.r_inf = {}, {}
        for g in cfg.gammas:
            for key in (f"g{g:g}_mode_energy_kle", f"g{g:g}_mode_energy_exact"):
                if key in d.files:
                    break
            else:
                raise KeyError(f"no archived mode energies for gamma={g:g}")
            E = d[key]
            self.w[g] = E / E.sum()
            self.r_inf[g] = float(self.w[g][null].sum())

    def ensemble_curve(self, g: float, s: np.ndarray) -> np.ndarray:
        """``R_gamma(t)`` at normalised times ``s = lambda_1 t``."""
        return np.exp(-4.0 * np.multiply.outer(s, self.lam_rel)) @ self.w[g]

    def decompose(self, y: np.ndarray) -> tuple[np.ndarray, float, float]:
        """``alpha_i^2`` on the leading modes, the unresolved tail, the total.

        ``tail = ||y||^2 - sum_i alpha_i^2`` is the energy of this particular
        realization outside the archived block.  Every mode there has
        ``lambda ~ 0``, so this quantity is constant in time under both the flow
        and GD -- it is exactly the run's own floor.
        """
        alpha = self.Q_lead.T @ y
        a2 = alpha ** 2
        total = float(y @ y)
        tail = total - float(a2.sum())
        # Orthogonality makes the tail non-negative up to roundoff.
        return a2, max(tail, 0.0), total

    def realization_flow(self, a2, tail, total, s: np.ndarray) -> np.ndarray:
        """Exact gradient-*flow* residual for this realization."""
        decay = np.exp(-4.0 * np.multiply.outer(s, self.lam_lead / self.lam1))
        return (decay @ a2 + tail) / total

    def realization_gd(self, a2, tail, total, eta: float,
                       steps: np.ndarray) -> np.ndarray:
        """Exact *discrete* gradient-descent residual for this realization.

        Under the NTK linearisation the update is ``e <- (I - 2 eta K) e``, so
        mode ``i`` contributes ``alpha_i^2 (1 - 2 eta lambda_i)^{2k}``.  Powers
        are taken in log space because ``2k`` reaches 10^5 and the base can be
        arbitrarily close to 1.  A mode annihilated exactly (``base == 0``,
        which happens at ``safety = 0.5`` for the leading mode) gives
        ``0 * -inf = nan`` at ``k = 0``, so step 0 is set to its analytic value
        of 1 rather than left as a hole at the start of the curve.
        """
        steps = np.asarray(steps, dtype=np.float64)
        base = np.abs(1.0 - 2.0 * eta * self.lam_lead)
        with np.errstate(divide="ignore"):
            log_base = np.where(base > 0.0, np.log(base), -np.inf)
        expo = 2.0 * steps[:, None] * log_base
        decay = np.exp(np.where(steps[:, None] == 0.0, 0.0, expo))
        return (decay @ a2 + tail) / total

    def realization_floor(self, a2, tail, total) -> float:
        """``R(inf)`` for this particular draw.

        Everything the flow cannot move: the sub-floor modes inside the
        archived block plus the whole unresolved tail.  Counting only the tail
        would understate the floor by whatever sits in modes
        ``rank < i < n_q``, which is most of the archived block.
        """
        return float(a2[self.null_lead].sum() + tail) / total


# ==========================================================================


def train(cfg: Config, gamma: float, ref: Reference,
          progress=None) -> dict:
    """Train one gamma and return the run record.

    ``cfg.device`` selects where the matmuls happen.  The weights are always
    constructed on the host under ``manual_seed`` and only then moved, because
    the CUDA RNG draws different numbers from the same seed and these have to be
    bit-identical to the ones the NTK was computed from.

    ``progress(k, n_steps, t0)`` is called every ``cfg.log_every`` steps if
    given, with the wall time the loop started at; a caller can use it to print
    a throughput estimate.  It receives
    ``t0`` rather than an elapsed time because on CUDA the launches are
    asynchronous, so only the callback -- after synchronising -- knows how much
    work has actually finished.
    """
    dev = torch.device(cfg.device)
    if dev.type == "cpu":
        torch.set_num_threads(cfg.threads)

    Xs, y_np = build_data(cfg, gamma)
    X = torch.from_numpy(Xs).to(dev)
    y = torch.from_numpy(y_np).reshape(-1, 1).to(dev)

    net = build_net(cfg).to(dev)
    with torch.no_grad():
        f0 = net(X).clone()          # theory assumes yhat(0) = 0
    mse0 = float((y ** 2).mean())    # = variance of the target field

    # The prediction for *this* draw, evaluated on the same step grid the run
    # is logged on, so trained and predicted values are directly subtractable.
    a2, tail, total = ref.decompose(y_np)

    eta = cfg.gd_eta_safety / ref.lam1
    opt = torch.optim.SGD(net.parameters(), lr=eta)
    n_steps = cfg.gd_steps

    # The whole loss history is kept on the device and read back once at the
    # end.  Reading each step's loss inside the loop would force a device
    # synchronisation per step, which on CUDA serialises the pipeline and costs
    # more than the training does; 50001 float64 is 400 kB either way.
    hist = torch.empty(n_steps + 1, dtype=torch.float64, device=dev)

    t0 = time.time()
    for k in range(n_steps + 1):
        opt.zero_grad(set_to_none=True)
        resid = (net(X) - f0) - y
        loss = (resid ** 2).sum()        # the loss the flow derivation uses
        hist[k] = loss.detach()
        if k == n_steps:
            break
        loss.backward()
        opt.step()
        if progress is not None and k % cfg.log_every == 0:
            progress(k, n_steps, t0)

    h = hist.cpu().numpy()
    # Catapult detection runs on *every* step, not on the logged subsample: a
    # spike is a few steps wide and log_every would step over most of them.
    # rises[j] compares step j+1 against step j, so index j+1 is the step that
    # rose.
    with np.errstate(divide="ignore", invalid="ignore"):
        rises = np.where(h[:-1] > 0.0, h[1:] / h[:-1] - 1.0, 0.0)
    big = rises > CATAPULT_TOL
    n_up = int((rises > 0.0).sum())
    max_rise = float(rises.max(initial=0.0))
    first_catapult = int(np.argmax(big)) + 1 if big.any() else None

    steps = [k for k in range(n_steps + 1)
             if k < cfg.log_dense or k % cfg.log_every == 0 or k == n_steps]
    rel_mse = (h[steps] / (y.numel() * mse0)).tolist()

    st = np.asarray(steps, dtype=np.float64)
    pred_gd = ref.realization_gd(a2, tail, total, eta, st)
    pred_flow = ref.realization_flow(a2, tail, total, st * eta * ref.lam1)
    # A predicted zero has no log; it can only happen if a mode is annihilated
    # exactly and carries the entire residual.
    m = (np.asarray(rel_mse) > 0) & (pred_gd > 0)
    return dict(
        gamma=float(gamma), eta=float(eta), eta_safety=float(cfg.gd_eta_safety),
        n_steps=int(n_steps), mse0=mse0, realization=cfg.realization,
        theory_time_per_step=float(eta),
        steps=steps, rel_mse=rel_mse,
        pred_gd=pred_gd.tolist(), pred_flow=pred_flow.tolist(),
        final_rel_mse=rel_mse[-1], min_rel_mse=float(min(rel_mse)),
        # This run's own null-space floor, from its measured modal energies.
        r_inf_realization=ref.realization_floor(a2, tail, total),
        r_inf_ensemble=ref.r_inf[gamma],
        # The headline number: how well the linearised prediction tracks the
        # real network, over the whole trace, in log space.
        max_log10_dev_gd=float(
            np.abs(np.log10(np.asarray(rel_mse)[m] / pred_gd[m])).max()),
        # Largest gap between the discrete and continuous predictions; small
        # means eta is small enough for GD to be a faithful Euler step.
        max_log10_gd_vs_flow=float(
            np.abs(np.log10(pred_gd[m] / pred_flow[m])).max()),
        n_loss_increases=n_up, max_loss_rise=max_rise,
        first_catapult_step=first_catapult,
        device=str(dev), wall_seconds=time.time() - t0,
    )


# ==========================================================================


def realization_floors(cfg: Config, ref: Reference,
                       gammas) -> dict[float, float]:
    """``R(inf)`` per gamma, recomputed from the archive rather than reloaded.

    Deriving this at report time rather than trusting the value stored in a
    shard keeps old shards usable after a change to how the floor is defined --
    it costs one field evaluation and one ``Q_lead^T y`` per gamma.
    """
    out = {}
    for g in gammas:
        _, y = build_data(cfg, g)
        a2, tail, total = ref.decompose(y)
        out[g] = ref.realization_floor(a2, tail, total)
    return out


def summarise(cfg: Config, runs: list[dict], ref: Reference,
              floors: dict[float, float]):
    print("\n" + "=" * 78)
    print("Trained MSE vs the NTK prediction")
    print("=" * 78)
    print(f"{'gamma':>7} {'steps':>7} {'lam_1 t':>11} {'final MSE/MSE0':>15} "
          f"{'predicted':>12} {'max dex dev':>12}")
    for r in sorted(runs, key=lambda r: -r["gamma"]):
        reach = r["n_steps"] * r["theory_time_per_step"] * ref.lam1
        print(f"{r['gamma']:7g} {r['n_steps']:7d} {reach:11.3e} "
              f"{r['final_rel_mse']:15.4e} {r['pred_gd'][-1]:12.4e} "
              f"{r['max_log10_dev_gd']:12.3f}")
    print("\n'max dex dev' is the largest |log10(trained / predicted)| over the "
          "whole trace:\n0.30 is a factor of 2, 1.0 is a decade.  It is the "
          "test of the lazy-regime\nassumption, with sampling scatter and time "
          "discretisation both removed.")

    print(f"\n{'gamma':>7} {'safety':>8} {'loss rises':>11} {'max rise':>10} "
          f"{'1st catapult':>13} {'GD vs flow':>11}")
    for r in sorted(runs, key=lambda r: -r["gamma"]):
        first = r.get("first_catapult_step")
        print(f"{r['gamma']:7g} {r.get('eta_safety', float('nan')):8.3f} "
              f"{r.get('n_loss_increases', -1):11d} "
              f"{r.get('max_loss_rise', float('nan')):10.3f} "
              f"{('none' if first is None else str(first)):>13} "
              f"{r.get('max_log10_gd_vs_flow', float('nan')):11.3f}")
    print(f"\nA catapult is a step raising the loss by more than "
          f"{CATAPULT_TOL:g}: the leading mode has\ngone unstable because the "
          f"empirical kernel sharpened past 1/eta.  Any entry other\nthan "
          f"'none' means part of the deviation above is a discretisation "
          f"instability\nrather than kernel drift -- lower --gd-eta-safety and "
          f"re-run.  'GD vs flow' is the\nlargest |log10| between the discrete "
          f"and continuous predictions, i.e. the size of\nthe time-"
          f"discretisation error that comparing against the discrete curve "
          f"removes.\nIt peaks early, while the leading mode still carries the "
          f"residual and decays by\n(1 - 2 eta lam_1)^2 per step against "
          f"exp(-4 eta lam_1) under the flow.")

    print(f"\n{'gamma':>7} {'R_inf (this draw)':>19} {'R_inf (ensemble)':>18} "
          f"{'best MSE reached':>18}  below floor?")
    for r in sorted(runs, key=lambda r: -r["gamma"]):
        fl = floors[r["gamma"]]
        print(f"{r['gamma']:7g} {fl:19.4e} {r['r_inf_ensemble']:18.4e} "
              f"{r['min_rel_mse']:18.4e}  "
              f"{'YES' if r['min_rel_mse'] < fl else 'no'}")
    print("\nGetting below R(inf) would mean the kernel has moved, i.e. the "
          "network has left\nthe lazy regime the analysis assumes.  The "
          "per-draw floor is the relevant one;\nthe ensemble column is there to "
          "show the sampling scatter between them.")


# ==========================================================================
# Driver pieces
# ==========================================================================


def add_common_args(p: argparse.ArgumentParser, cfg: Config) -> None:
    p.add_argument("--gammas", type=float, nargs="+", default=list(cfg.gammas))
    p.add_argument("--grid", type=int, default=cfg.grid)
    p.add_argument("--width", type=int, default=cfg.width)
    p.add_argument("--gd-steps", type=int, default=cfg.gd_steps)
    p.add_argument("--gd-eta-safety", type=float, default=cfg.gd_eta_safety)
    p.add_argument("--realization", type=int, default=cfg.realization)
    p.add_argument("--threads", type=int, default=cfg.threads)
    p.add_argument("--log-every", type=int, default=cfg.log_every)
    p.add_argument("--result-dir", default=cfg.result_dir)
    p.add_argument("--device", default=cfg.device,
                   help="auto, cpu, cuda, or cuda:N (default: auto)")
    p.add_argument("--summary-only", action="store_true",
                   help="merge/print existing shards without training")
    p.add_argument("--tag", default="",
                   help="suffix for the result shard; parallel invocations "
                        "must use distinct tags to avoid clobbering each other")


def config_from_args(a: argparse.Namespace, **overrides) -> Config:
    return Config(gammas=tuple(a.gammas), grid=a.grid, width=a.width,
                  gd_steps=a.gd_steps, gd_eta_safety=a.gd_eta_safety,
                  realization=a.realization, threads=a.threads,
                  log_every=a.log_every, result_dir=a.result_dir,
                  device=a.device, **overrides)


def load_all(cfg: Config, res_dir: Path, ref: Reference) -> list[dict]:
    """Merge every shard for this grid, so parallel jobs compose into one table."""
    out: list[dict] = []
    for f in sorted(res_dir.glob(f"train_vs_bound_{cfg.grid}*.json")):
        with open(f) as fh:
            for r in json.load(fh)["runs"]:
                # Records without pred_gd are Adam runs from a version that had
                # an adaptive optimizer.  Adam is not a discretisation of the
                # flow, so there was never a prediction to compare them
                # against; drop them rather than plot a bare trace.
                if "pred_gd" not in r:
                    continue
                safety = r.get("eta_safety", r["eta"] * ref.lam1)
                if abs(safety - cfg.gd_eta_safety) > 1e-9:
                    print(f"[warn] {f.name}: gamma={r['gamma']:g} was run at "
                          f"safety={safety:g}, not {cfg.gd_eta_safety:g} -- "
                          f"mixing step sizes in one figure")
                out.append(r)
    return out


def train_gammas(cfg: Config, ref: Reference, store: Path,
                 progress=None) -> None:
    """Train every gamma in ``cfg``, checkpointing the shard after each one."""
    runs: list[dict] = []
    if store.exists():
        with open(store) as fh:
            runs = json.load(fh)["runs"]
    for g in cfg.gammas:
        runs = [r for r in runs if abs(r["gamma"] - g) >= 1e-12]
        print(f"[train] gamma={g:g} on {cfg.device} ...", flush=True)
        r = train(cfg, g, ref, progress=progress)
        cat = ("none" if r["first_catapult_step"] is None
               else "FROM STEP " + str(r["first_catapult_step"]))
        print(f"  final MSE/MSE0 = {r['final_rel_mse']:.6e}  "
              f"predicted {r['pred_gd'][-1]:.6e}  "
              f"max dex dev {r['max_log10_dev_gd']:.3f}  catapults {cat} "
              f"({r['wall_seconds']:.0f}s)", flush=True)
        runs.append(r)
        with open(store, "w") as fh:              # checkpoint every run
            json.dump(dict(config=asdict(cfg), runs=runs), fh, indent=1)


def resolve_device(name: str) -> str:
    """Map auto/cpu/cuda[:N] to a concrete device and validate CUDA."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cpu":
        return "cpu"
    if not name.startswith("cuda"):
        raise SystemExit(f"unknown device {name!r}; use auto, cpu, cuda, or cuda:N")
    if not torch.cuda.is_available():
        raise SystemExit(f"--device {name} requested but CUDA is not available")
    dev = torch.device(name)
    idx = dev.index or 0
    if idx >= torch.cuda.device_count():
        raise SystemExit(f"--device {name} but only "
                         f"{torch.cuda.device_count()} CUDA device(s) visible")
    torch.cuda.set_device(idx)
    # float64 is unaffected by TF32, but pin it off so a dtype change cannot
    # silently alter the trace.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    props = torch.cuda.get_device_properties(idx)
    print(f"[device] {name}: {props.name}, {props.total_memory / 2**30:.1f} GB")
    return str(dev)


def report(cfg: Config, ref: Reference, res_dir: Path, store: Path) -> None:
    merged = load_all(cfg, res_dir, ref)
    if not merged:
        raise SystemExit("no runs found; drop --summary-only to train first")
    floors = realization_floors(cfg, ref, sorted({r["gamma"] for r in merged}))
    summarise(cfg, merged, ref, floors)
    if store.exists():
        print(f"\nwrote {store}")


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p, Config())
    a = p.parse_args()
    cfg = config_from_args(a)
    cfg.device = resolve_device(cfg.device)

    res_dir = BASE_DIR / cfg.result_dir
    store = res_dir / f"train_vs_bound_{cfg.grid}{a.tag}.json"
    ref = Reference(cfg)

    if not a.summary_only:
        train_gammas(cfg, ref, store)
    report(cfg, ref, res_dir, store)


if __name__ == "__main__":
    main()

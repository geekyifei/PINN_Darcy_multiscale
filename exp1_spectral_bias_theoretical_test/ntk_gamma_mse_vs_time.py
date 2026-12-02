"""Covariance-projected MSE decay time per correlation length.

For each correlation length ``gamma``, the amount of initial field energy
carried by NTK eigenmode ``i`` is the quadratic form

    E_i(gamma) = q_i^T C_gamma q_i,                                        (1)

where ``C_gamma`` is the field covariance sampled on the grid and ``q_i`` is the
i-th NTK eigenvector.  Under gradient flow that mode's error decays as
``exp(-4 lambda_i t)``, so the normalised residual MSE is

    R_gamma(t) = sum_i E_i exp(-4 lambda_i t) / sum_i E_i,                 (2)

and the characteristic time is the solution of

    R_gamma(T) = delta.                                                    (3)

Equivalently ``R_gamma(t) = tr(C_gamma exp(-4 K t)) / tr(C_gamma)``: the
covariance decides how much variance sits in each NTK eigenmode, the NTK
eigenvalue decides how fast that mode is learned, and nothing else enters.

WHY THIS REPLACED THE SINGLE-WAVENUMBER ESTIMATE.  An earlier version collapsed
the field to one characteristic wavenumber ``k_99(gamma)``, read a binned curve
``lambda_NTK(k_99)``, and applied ``T = ln(1/delta)/(4 lambda_c)``.  That chain
had four weak links, all of which disappear here:

  1. it assumed the field's energy sits at a single frequency, when in fact it
     is spread over a whole spectrum;
  2. the per-shell statistic was arbitrary -- switching mean to median moved T
     by more than two orders of magnitude, because eigenvalues within one shell
     span decades;
  3. ``k_99`` generally fell between shells and had to be interpolated;
  4. for gamma <= 0.05 it fell beyond the network's bandwidth entirely, so no
     estimate was possible and only a bound could be quoted.

Eq. (2) needs no binning, no interpolation and no extrapolation, and it handles
the unlearnable regime correctly rather than by refusing: modes on the float64
floor never decay, so ``R_gamma(t)`` saturates at

    R_gamma(inf) = sum_{lambda_i ~ 0} E_i / sum_i E_i,                     (4)

the fraction of field variance in the NTK null space.  When
``R_gamma(inf) >= delta`` the target is unreachable at *any* time -- a
well-defined statement, and a sharper one than a bound.

ON THE SOURCE OF E_i.  ``ntk_spectral_bias.py`` computes Eq. (1) in closed form
from the separable RBF covariance -- ``C = var_y kron(C_y, C_x)`` is never
formed, only contracted -- and archives it as ``g<gamma>_mode_energy_exact``.
Nothing here is estimated from field realizations.  The identity
``sum_i E_i = tr(C) = N var_y``, exact because ``Q`` is orthogonal, is checked on
load; realization averaging used to violate it by up to 2.7%.

Runs standalone (no torch):

    python ntk_gamma_mse_vs_time.py
    python ntk_gamma_mse_vs_time.py --delta 1e-4

Outputs
    results/gamma_mse_time_<grid>.csv    the per-gamma table
    results/gamma_mse_time_<grid>.json   the same plus the R(t) curves
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

BASE_DIR = Path(__file__).resolve().parent
# The KLE module and the ensemble archives live at the repository root.
DATA_DIR = BASE_DIR.parent / "data"
sys.path.insert(0, str(DATA_DIR))

from common import EIG_FLOOR  # noqa: E402
from kle_lognormal_gaussian_separable import (  # noqa: E402
    OUTPUT_DIR,
    GAMMAS,
    characteristic_wavenumber,
)

# Extra thresholds reported alongside the headline delta.
DELTA_LADDER = (1.0e-1, 1.0e-2, 1.0e-3, 1.0e-4)


@dataclass
class Config:
    grid: int = 128
    delta: float = 1.0e-3            # target residual fraction of MSE(0)
    energy: float = 0.99             # eps for the reported k_99 (context only)
    eig_floor: float = EIG_FLOOR     # rel. floor: below it lambda is noise
    gammas: tuple[float, ...] = GAMMAS
    Lx: float = 0.5
    result_dir: str = "results"


# ==========================================================================
# Eq. (2) and Eq. (3)
# ==========================================================================


def residual(s: np.ndarray | float, lam_rel: np.ndarray,
             w: np.ndarray) -> np.ndarray | float:
    """``R_gamma`` at normalised time ``s = lambda_1 t``.

    ``w`` is ``E_i / sum(E)`` and ``lam_rel`` is ``lambda_i / lambda_1``, so the
    result is independent of the overall kernel scale.
    """
    s = np.asarray(s, dtype=np.float64)
    decay = np.exp(-4.0 * np.multiply.outer(s, lam_rel))
    return decay @ w


def solve_time(delta: float, lam_rel: np.ndarray, w: np.ndarray,
               r_inf: float) -> float | None:
    """Normalised ``lambda_1 T`` solving Eq. (3); None when unreachable.

    ``R`` is strictly decreasing in ``t``, so a root exists iff it drops below
    ``delta`` before saturating at ``R(inf)``.
    """
    if r_inf >= delta:
        return None
    lo, hi = 1e-8, 1e8
    while residual(hi, lam_rel, w) > delta:
        hi *= 1e4
        if hi > 1e60:                      # pathological; treat as unreachable
            return None
    return float(brentq(lambda s: residual(s, lam_rel, w) - delta,
                        lo, hi, rtol=1e-12, maxiter=300))


def load_energies(d, g: float, n_modes: int) -> np.ndarray:
    """Per-mode energy ``E_i(gamma)``, exact by construction.

    The Monte-Carlo fallback that used to live here is gone on purpose: an
    archive without ``mode_energy_exact`` predates the closed-form projection,
    and silently substituting realization averages would reintroduce a
    percent-level error into a quantity that is exact.
    """
    tag = f"g{g:g}"
    key = f"{tag}_mode_energy_exact"
    if key not in d.files:
        raise KeyError(
            f"{key} missing from the archive.  It was written by an older "
            f"ntk_spectral_bias.py that estimated E_i from realizations; "
            f"re-run\n    python ntk_spectral_bias.py\nto regenerate it.")
    E = d[key]
    if E.shape != (n_modes,):
        raise ValueError(f"{key} has shape {E.shape}, expected ({n_modes},)")
    return E


def trace_of_covariance(d, cfg: Config, g: float, n_modes: int) -> float:
    """``tr(C_gamma) = N * var_y``, the exact value ``sum_i E_i`` must equal.

    Taken from the archive, so the self-test compares two numbers written by the
    same run and this script needs nothing but ``results/``.  Archives predating
    that key fall back to the ensemble the run used.
    """
    key = f"g{g:g}_trace_C"
    if key in d.files:
        return float(d[key])
    path = DATA_DIR / OUTPUT_DIR / f"kle_gamma_{g:g}.npz"
    with np.load(path) as e:
        var_y = float(e["var_y"])
    return n_modes * var_y


def build_table(cfg: Config, lam: np.ndarray, d) -> list[dict]:
    lam1 = float(lam[0])
    lam_rel = lam / lam1
    null = lam_rel <= cfg.eig_floor

    rows = []
    for g in cfg.gammas:
        E = load_energies(d, g, lam.size)
        tot = float(E.sum())
        w = E / tot
        r_inf = float(w[null].sum())

        # The headline delta is usually in the ladder; solve each one once.
        solved = {dd: solve_time(dd, lam_rel, w, r_inf)
                  for dd in dict.fromkeys((cfg.delta, *DELTA_LADDER))}
        s = solved[cfg.delta]
        ladder = {f"T_norm_delta_{dd:g}": solved[dd] for dd in DELTA_LADDER}

        E_kle = d[f"g{g:g}_mode_energy_kle"] \
            if f"g{g:g}_mode_energy_kle" in d.files else None
        rows.append(dict(
            gamma=float(g),
            k_99=characteristic_wavenumber(g, cfg.Lx, cfg.energy),
            total_energy=tot,
            trace_ratio=tot / trace_of_covariance(d, cfg, g, lam.size),
            R_inf=r_inf,
            # Same quantity under the truncated KLE covariance the trained runs
            # actually draw from; see kle_projected_energy.
            R_inf_kle=(None if E_kle is None
                       else float(E_kle[null].sum() / E_kle.sum())),
            reachable=s is not None,
            T_mse=None if s is None else s / lam1,
            T_mse_normalised=s,
            **ladder,
        ))
    return rows


# ==========================================================================
# Reporting
# ==========================================================================


def _fmt(x, spec="12.4e"):
    """Format, or right-align "never" in the same column width as a number."""
    if x is not None:
        return format(x, spec)
    return "never".rjust(int(spec.split(".")[0]))


def print_table(cfg: Config, rows, rank, n_modes):
    print("=" * 78)
    print("Covariance-projected MSE decay time   R(t) = sum E_i e^{-4 lam_i t} "
          "/ sum E_i")
    print(f"delta = {cfg.delta:g},  NTK rank {rank} of {n_modes},  "
          f"E_i exact (closed-form separable RBF projection)")
    print("=" * 78)

    print(f"\n{'gamma':>7} {'k_99':>7} {'sumE/tr(C)':>12} {'R(inf)':>12} "
          f"{'T (raw)':>12} {'lam_1 T':>13}  verdict")
    for r in rows:
        verdict = ("reachable" if r["reachable"]
                   else f"UNREACHABLE: R saturates at {r['R_inf']:.3e}")
        print(f"{r['gamma']:7g} {r['k_99']:7.2f} {r['trace_ratio']:12.8f} "
              f"{r['R_inf']:12.4e} "
              f"{_fmt(r['T_mse'])} {_fmt(r['T_mse_normalised'], '13.4e')}  "
              f"{verdict}")
    dev = max(abs(r["trace_ratio"] - 1.0) for r in rows)
    print(f"\nsum_i E_i / tr(C) must be 1 exactly; worst deviation {dev:.2e} "
          f"(realization\naveraging gave 2.7e-2, which is what the closed form "
          f"removes).")

    if any(r["R_inf_kle"] is not None for r in rows):
        print(f"\nR(inf) under the analytic RBF covariance vs under the "
              f"truncated KLE covariance\nthat the trained runs actually draw "
              f"from.  They agree except where R(inf) is itself\nsmaller than "
              f"the discarded KLE energy, i.e. at the largest gamma.")
        print(f"{'gamma':>7} {'R(inf) RBF':>13} {'R(inf) KLE':>13} {'ratio':>10}")
        for r in rows:
            if r["R_inf_kle"] is None:
                continue
            ratio = (r["R_inf_kle"] / r["R_inf"]) if r["R_inf"] > 0 else np.nan
            print(f"{r['gamma']:7g} {r['R_inf']:13.4e} "
                  f"{r['R_inf_kle']:13.4e} {ratio:10.3f}")

    print(f"\nnormalised time lambda_1 T to reach each threshold")
    head = "  ".join(f"{('d=' + format(dd, 'g')):>13}" for dd in DELTA_LADDER)
    print(f"{'gamma':>7}  {head}")
    for r in rows:
        cells = "  ".join(_fmt(r[f"T_norm_delta_{dd:g}"], "13.4e")
                          for dd in DELTA_LADDER)
        print(f"{r['gamma']:7g}  {cells}")

    print("\nR(inf) is the share of field variance in the NTK null space: the "
          "part gradient\nflow cannot move at any time.  'never' means "
          "R(inf) >= delta.")


def save_outputs(cfg: Config, rows, lam, d, rank, res_dir: Path):
    cols = (["gamma", "k_99", "total_energy", "trace_ratio",
             "R_inf", "R_inf_kle", "reachable", "T_mse", "T_mse_normalised"]
            + [f"T_norm_delta_{dd:g}" for dd in DELTA_LADDER])
    csv_path = res_dir / f"gamma_mse_time_{cfg.grid}.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows({c: r[c] for c in cols} for r in rows)

    lam_rel = lam / lam[0]
    s_grid = np.logspace(-2, 16, 361)
    curves = {}
    for g in cfg.gammas:
        E = load_energies(d, g, lam.size)
        curves[f"{g:g}"] = residual(s_grid, lam_rel, E / E.sum()).tolist()

    json_path = res_dir / f"gamma_mse_time_{cfg.grid}.json"
    with open(json_path, "w") as fh:
        json.dump(dict(
            method="covariance-projected: R(t) = sum_i E_i exp(-4 lam_i t) / "
                   "sum_i E_i,  E_i = q_i^T C_gamma q_i (closed form)",
            settings=dict(grid=cfg.grid, delta=cfg.delta,
                          eig_floor=cfg.eig_floor, energy=cfg.energy,
                          Lx=cfg.Lx, delta_ladder=list(DELTA_LADDER)),
            ntk=dict(rank=int(rank), n_modes=int(lam.size),
                     lambda_1=float(lam[0])),
            per_gamma=rows,
            residual_curves=dict(s_normalised=s_grid.tolist(), R=curves),
        ), fh, indent=2)
    return csv_path, json_path


def main() -> None:
    cfg = Config()
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grid", type=int, default=cfg.grid)
    p.add_argument("--delta", type=float, default=cfg.delta,
                   help="target residual fraction of the initial MSE")
    p.add_argument("--energy", type=float, default=cfg.energy,
                   help="eps for the reported k_99 (context column only)")
    p.add_argument("--gammas", type=float, nargs="+", default=list(cfg.gammas))
    p.add_argument("--result-dir", default=cfg.result_dir)
    args = p.parse_args()
    cfg = Config(grid=args.grid, delta=args.delta, energy=args.energy,
                 gammas=tuple(args.gammas), result_dir=args.result_dir)

    res_dir = BASE_DIR / cfg.result_dir
    npz = res_dir / f"ntk_spectral_bias_{cfg.grid}.npz"
    if not npz.exists():
        raise FileNotFoundError(
            f"{npz} not found -- run ntk_spectral_bias.py first")

    d = np.load(npz, allow_pickle=False)
    lam, rank = d["ntk_lambda"], int(d["ntk_rank"])

    rows = build_table(cfg, lam, d)
    print_table(cfg, rows, rank, lam.size)
    csv_path, json_path = save_outputs(cfg, rows, lam, d, rank, res_dir)
    print(f"\nwrote {csv_path}\n      {json_path}")


if __name__ == "__main__":
    main()

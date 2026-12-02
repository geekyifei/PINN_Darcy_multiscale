"""
case3_fair_summary.py — head errors of the four Case 3 PINNs trained with the common protocol (fair.py).

  python case3_fair_summary.py            # reads results/result_<tag>.npz, writes results/case3_fair_summary.md

Runs (run_case3_fair.sh): strong-form PINN (soft BCs), domain-decomposed strong form, strong form with exact
Dirichlet condition, HSF-PINN.  Errors at the 23,600 cell centroids against the P2-FEM reference: RMSE, maximum
absolute error, relative l2 error of the head anomaly (head minus its mean), and the change of the RMSE against
the TPFA head over the last 5000 steps of the training history (a check that the run has converged).
Flux errors need the networks: case3_flux.py.
"""
from pathlib import Path

import numpy as np

from metrics import head_metrics
from training_utils import RESULTS, load_fem_ref

RUNS = [("strong_ID_fair", "Strong-form PINN (soft BCs)"),
        ("dd_ID_fair", "Strong-form PINN, domain decomposition"),
        ("strong_hardD_ID_fair", "Strong-form PINN, exact Dirichlet"),
        ("hsf_fair", "HSF-PINN")]


def history(z):
    """(steps, RMSE vs TPFA) from the training log of any of the four trainers."""
    if "log_epoch" in z:                                    # strong form, hard Dirichlet
        return np.asarray(z["log_epoch"]), np.asarray(z["log_test_rmse_m"])
    h = np.asarray(z["hist"])                               # DD: (ep, rms, rms_fem); HSF: (step, L, rms, rms_fem)
    return (h[:, 0], h[:, 1]) if h.shape[1] == 3 else (h[:, 0], h[:, 2])


def main():
    u_fem = load_fem_ref()
    rows = []
    for tag, label in RUNS:
        f = Path(RESULTS) / f"result_{tag}.npz"
        if not f.exists():
            rows.append(f"| {label} | `{tag}` | not finished | | | |")
            continue
        z = np.load(f, allow_pickle=True)
        m = head_metrics(z["u_pred"], u_fem)
        steps, rms = history(z)
        last = steps.max()
        old = rms[np.argmin(np.abs(steps - (last - 5000)))]
        rows.append(f"| {label} | `{tag}` | {m['rmse_m']:.3f} | {m['max_m']:.2f} | {m['rl2_anomaly']:.3e} | "
                    f"{100 * (rms[-1] - old) / old:+.1f}% |")
    md = ["# Case 3, common training protocol (fair.py)", "",
          "Adam 50,000 steps, lr 1e-3 -> 1e-5 exponential, gradient norm clipped at 2 x the median of the last 100,",
          "new interior and boundary points every step.  Errors at the 23,600 centroids against the P2-FEM head.", "",
          "| Method | Tag | RMSE (m) | max (m) | rel. l2 (anomaly) | RMSE change, last 5000 steps |",
          "|---|---|---:|---:|---:|---:|", *rows, ""]
    out = Path(RESULTS) / "case3_fair_summary.md"
    out.write_text("\n".join(md))
    print("\n".join(md))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

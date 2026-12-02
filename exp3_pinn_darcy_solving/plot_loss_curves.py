"""Unweighted training-loss curves of the three Case 2 methods (one panel per method, one curve per gamma).
The ID runs are plotted with the static-weight loss (pde + 100 neumann), so the panels are comparable.
Reads g<gamma>_<method>_s<seed>_st<steps>.json from --results-dir (default: the redrawn gamma sweep)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
GAMMAS = [0.5, 0.2, 0.1, 0.05, 0.02]
METHODS = [
    ("l2_ID_vanilla", "Vanilla PINN (ID)"),
    ("l2_ID_small", "Fourier PINN (ID)"),
    ("hsf_small", "HSF-PINN"),
]
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]

plt.rcParams.update({"font.size": 9, "axes.labelsize": 10,
                     "axes.titlesize": 10, "legend.fontsize": 7})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag-extra", default="", help="tag parts between s<seed> and st<steps>, e.g. _lhs_clip2")
    ap.add_argument("--results-dir", default="results/sweep_gamma_with_collocation_redrawn",
                    help="folder with the run files (relative to this folder or absolute)")
    ap.add_argument("--out", default=None, help="figure path without suffix (default <results-dir>/figures/loss_curves)")
    args = ap.parse_args()

    results = BASE / args.results_dir
    if args.out is None:
        args.out = str(results / "figures" / "loss_curves")
    elif not Path(args.out).is_absolute():
        args.out = str(BASE / args.out)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharex=True)
    for ax, (tag, label) in zip(axes.ravel(), METHODS):
        for color, gamma in zip(COLORS, GAMMAS):
            path = results / f"g{gamma:g}_{tag}_s{args.seed}{args.tag_extra}_st{args.steps}.json"
            if not path.exists():
                continue
            hist = json.loads(path.read_text())["hist"]
            if int(hist[-1]["step"]) != args.steps:
                continue
            steps = np.array([h["step"] for h in hist], dtype=float)
            loss = np.array([h.get("loss_raw", h.get("loss", np.nan))
                             for h in hist], dtype=float)
            keep = np.isfinite(loss) & (loss > 0)
            ax.loglog(steps[keep], loss[keep], color=color, lw=1.3,
                      label=rf"$\gamma={gamma:g}$")
        ax.set_title(label, loc="left")
        ax.set_xlabel("Adam step")
        ax.set_ylabel("unweighted loss")
        ax.grid(True, which="both", alpha=0.25, lw=0.5)
    axes[0].legend(frameon=False, ncol=1)
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    print(f"wrote {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()

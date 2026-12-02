"""Figure 6: reference head and absolute head errors of the vanilla PINN (ID), the Fourier PINN (ID)
and the HSF-PINN after 50k steps, all against the boundary-consistent reference of face_reference.py
(Dirichlet on the faces x1 = 0, L; same 128 x 128 cells as the archived MODFLOW head).
Each error map has its own colour scale.  Reads u_g<gamma>_<method>_s<seed>_st<steps>.npz from --results-dir
(default: the redrawn gamma sweep); called by sweep_gamma_with_collocation_redrawn.py."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker

from face_reference import HL, face_reference

BASE = Path(__file__).resolve().parent
GAMMAS = [0.5, 0.2, 0.1, 0.05, 0.02]
METHODS = [
    ("l2_ID_vanilla", "vanilla\nPINN (ID)"),
    ("l2_ID_small", "Fourier\nPINN (ID)"),
    ("hsf_small", "HSF-PINN"),
]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 11,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "xtick.major.size": 3, "ytick.major.size": 3, "axes.linewidth": 0.8,
})


def colorbar(fig, im, cax, sci: bool, hi: float) -> None:
    cb = fig.colorbar(im, cax=cax, ticks=ticker.MaxNLocator(4))
    if sci:
        cb.formatter = ticker.ScalarFormatter(useMathText=True)
        cb.formatter.set_powerlimits((0, 0))
        cb.update_ticks()
        offset = cb.ax.yaxis.get_offset_text()
        offset.set_fontsize(9.5)
        if hi > 0 and int(np.floor(np.log10(hi))) == 0:
            # Matplotlib suppresses the offset for 10^0; keep it explicit.
            offset.set_visible(False)
            cax.set_title(r"$\times10^{0}$", fontsize=9.5, pad=1)
    cb.ax.tick_params(labelsize=9.5, length=2, pad=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag-extra", default="", help="tag parts between s<seed> and st<steps>, e.g. _lhs_clip2")
    ap.add_argument("--results-dir", default="results/sweep_gamma_with_collocation_redrawn",
                    help="folder with the run files (relative to this folder or absolute)")
    ap.add_argument("--out", default=None, help="figure path without suffix (default <results-dir>/figures/error_grid)")
    args = ap.parse_args()
    results = BASE / args.results_dir
    if args.out is None:
        args.out = str(results / "figures" / "error_grid")
    elif not Path(args.out).is_absolute():
        args.out = str(BASE / args.out)

    ncol = 1 + len(METHODS)
    ratios = [1, 0.05]
    for _ in METHODS:
        ratios += [0.42, 1, 0.05]
    fig = plt.figure(figsize=(5.4, 6.85))
    gs = fig.add_gridspec(
        len(GAMMAS), len(ratios), width_ratios=ratios,
        wspace=0.08, hspace=0.32, left=0.175, right=0.925, top=0.855, bottom=0.07,
    )

    for row, gamma in enumerate(GAMMAS):
        ref = face_reference(gamma)
        U, L = ref["u"], float(ref["L"])
        ext = [0, L, 0, L]
        maps, data = [], [(HL * U, False, HL)]
        for tag, _ in METHODS:
            pred = np.load(results / f"u_g{gamma:g}_{tag}_s{args.seed}{args.tag_extra}_st{args.steps}.npz")["u"]
            err = HL * np.abs(pred - U)
            data.append((err, True, float(err.max())))
        for col, (img, sci, hi) in enumerate(data):
            c = 0 if col == 0 else 2 + 3 * (col - 1) + 1
            ax, cax = fig.add_subplot(gs[row, c]), fig.add_subplot(gs[row, c + 1])
            im = ax.imshow(img, origin="lower", extent=ext, cmap="rainbow", vmin=0.0, vmax=hi)
            colorbar(fig, im, cax, sci, hi)
            maps.append(ax)

        for col, ax in enumerate(maps):
            ax.set_xticks([0, L / 2, L])
            ax.set_yticks([0, L / 2, L])
            if row == len(GAMMAS) - 1:
                ax.set_xticklabels(["0", "", f"{L:g}"])
                ax.set_xlabel(r"$x_1$", labelpad=1)
                labels = ax.get_xticklabels()
                labels[0].set_horizontalalignment("left")
                labels[-1].set_horizontalalignment("right")
            else:
                ax.set_xticklabels([])
            if col == 0:
                ax.set_yticklabels(["0", f"{L / 2:g}", f"{L:g}"])
                ax.set_ylabel(r"$x_2$", labelpad=1)
            else:
                ax.set_yticklabels([])

        maps[0].text(-0.95, 0.5, rf"$\gamma={gamma:g}$", transform=maps[0].transAxes, rotation=90,
                     ha="center", va="center", fontsize=11)
        if row == 0:
            maps[0].set_title("reference\nhead $h$", pad=22)
            for ax, (_, label) in zip(maps[1:], METHODS):
                ax.set_title(label, pad=22)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    print(f"wrote {out.with_suffix('.png')}")
    print(f"wrote {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()

"""Fig. 5 of the manuscript: reference ln K and absolute regression errors at the printed size.

Rows: gamma = 0.5, 0.2, 0.1, 0.05, 0.02.  Columns: reference, error of a vanilla DNN, error of a multi-scale
Fourier network, on a shared colour scale per row.  The run of each architecture is chosen per gamma among
the seeds of results/sweep_architecture: best (lowest test rL2), worst, or a given seed.

The defaults reproduce the figure in the manuscript (Figures/fig5_regression_field_error_grid_50k.png):
vanilla 3 x 200 at its worst seed and the concatenated Fourier net at its best seed.  Note that the caption
says "best result among ten initialization seeds" for both columns; for that, use --vanilla-seed best.

    python plot_regression_error_grid.py
    python plot_regression_error_grid.py --vanilla vanilla333 --vanilla-seed best --fourier add_equal \
        --out results/sweep_architecture/figures/regression_field_error_grid_vanilla333_add_equal
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator, ScalarFormatter  # noqa: E402

BASE = Path(__file__).resolve().parent
GAMMAS = [0.5, 0.2, 0.1, 0.05, 0.02]
L = 0.5
FIG_W = 390.0 / 72.27                  # printed geometry: 390 pt text width, five 1.33 in rows + 0.5 in header
FIG_H = 1.33 * 5 + 0.5
RC = {"font.size": 10, "axes.labelsize": 11, "axes.titlesize": 11, "xtick.labelsize": 9.5,
      "ytick.labelsize": 9.5, "legend.fontsize": 10, "mathtext.fontset": "dejavusans", "figure.dpi": 300}


def select_run(folder: Path, arch: str, gamma: float, which: str) -> dict:
    runs = [json.loads(p.read_text()) for p in sorted((folder / "runs").glob(f"g{gamma:g}_*.json"))]
    runs = [r for r in runs if r["arch"] == arch and abs(r["gamma"] - gamma) < 1e-12
            and r["config"].get("epochs", 50000) == 50000 and (r["n_freq"] in (None, 64))]
    if which not in ("best", "worst"):
        runs = [r for r in runs if r["seed"] == int(which)]
    if not runs:
        raise SystemExit(f"no {arch} run for gamma={gamma:g} (seed {which}) in {folder}")
    key = lambda r: r["metrics"]["test"]["rl2"]
    return max(runs, key=key) if which == "worst" else min(runs, key=key)


def load_pred(folder: Path, run: dict) -> tuple[np.ndarray, np.ndarray, int]:
    with np.load(folder / run["files"]["preds"]) as z:
        n = int(z["n"])
        return (np.asarray(z["y_ref"], dtype=float).reshape(n, n),
                np.asarray(z["y_pred"], dtype=float).reshape(n, n), n)


def make_figure(folder: Path, vanilla: str = "vanilla200", fourier: str = "concat", vanilla_seed: str = "worst",
                fourier_seed: str = "best", out: Path | None = None, vanilla_label: str = "vanilla DNN",
                fourier_label: str = "multi-scale\nFourier") -> list[dict]:
    out = out or folder / "figures" / "regression_field_error_grid"
    with matplotlib.rc_context():
        plt.rcdefaults()                                     # independent of styles set by the caller
        plt.rcParams.update(RC)
        return _draw(folder, vanilla, fourier, vanilla_seed, fourier_seed, out, vanilla_label, fourier_label)


def _draw(folder, vanilla, fourier, vanilla_seed, fourier_seed, out, vanilla_label, fourier_label) -> list[dict]:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    gs = fig.add_gridspec(5, 6, width_ratios=[1, 0.055, 0.42, 1, 1, 0.055], wspace=0.2, hspace=0.16,
                          left=0.15, right=0.875, top=0.915, bottom=0.07)
    chosen = []
    for row, gamma in enumerate(GAMMAS):
        rv = select_run(folder, vanilla, gamma, vanilla_seed)
        rf = select_run(folder, fourier, gamma, fourier_seed)
        ref, pred_v, n = load_pred(folder, rv)
        ref_f, pred_f, n_f = load_pred(folder, rf)
        if n != n_f or not np.allclose(ref, ref_f):
            raise RuntimeError(f"reference mismatch at gamma={gamma:g}")
        err_v, err_f = np.abs(pred_v - ref), np.abs(pred_f - ref)
        vmax = max(float(err_v.max()), float(err_f.max()))
        for r, pred in ((rv, pred_v), (rf, pred_f)):
            all_rl2 = float(np.linalg.norm(pred - ref) / np.linalg.norm(ref))
            chosen.append(dict(gamma=gamma, arch=r["arch"], seed=r["seed"], tag=r["tag"],
                               test_rl2=r["metrics"]["test"]["rl2"], all_rl2=all_rl2))
            print(f"gamma={gamma:g} {r['arch']:<10s} seed={r['seed']} test_rl2={r['metrics']['test']['rl2']:.6e} "
                  f"all_rl2={all_rl2:.6e}")

        ax_ref = fig.add_subplot(gs[row, 0])
        cax_ref = fig.add_subplot(gs[row, 1])
        ax_v = fig.add_subplot(gs[row, 3])
        ax_f = fig.add_subplot(gs[row, 4])
        cax_err = fig.add_subplot(gs[row, 5])

        im_ref = ax_ref.imshow(ref, origin="lower", extent=[0, L, 0, L], cmap="rainbow")
        cb_ref = fig.colorbar(im_ref, cax=cax_ref, ticks=MaxNLocator(4))
        cb_ref.ax.tick_params(labelsize=9.5, length=2, pad=2)
        im_v = ax_v.imshow(err_v, origin="lower", extent=[0, L, 0, L], cmap="rainbow", vmin=0.0, vmax=vmax)
        ax_f.imshow(err_f, origin="lower", extent=[0, L, 0, L], cmap="rainbow", vmin=0.0, vmax=vmax)

        fmt = ScalarFormatter(useMathText=True)
        fmt.set_powerlimits((0, 0))
        cb_err = fig.colorbar(im_v, cax=cax_err, ticks=MaxNLocator(4), format=fmt)
        cb_err.ax.tick_params(labelsize=9.5, length=2, pad=2)
        # the offset of the error colorbar is drawn once in the right margin, clear of the tick labels
        cb_err.ax.yaxis.get_offset_text().set_visible(False)
        exp = int(np.floor(np.log10(vmax))) if vmax > 0 else 0
        cb_err.ax.text(3.2, 1.0, rf"$\times10^{{{exp}}}$", transform=cb_err.ax.transAxes, ha="left",
                       va="bottom", fontsize=9.5, clip_on=False)

        if row == 0:
            ax_ref.set_title(r"reference $\ln K$", pad=14)
            ax_v.set_title(vanilla_label, pad=14)
            ax_f.set_title(fourier_label, pad=14)
        for ax in (ax_ref, ax_v, ax_f):
            ax.set_xlim(0, L)
            ax.set_ylim(0, L)
            ax.set_xticks([0, L / 2, L])
            ax.set_yticks([0, L / 2, L])
            ax.set_xticklabels(["0", "0.25", "0.5"])
            ax.set_yticklabels(["0", "0.25", "0.5"])
            ax.tick_params(direction="out", length=3, width=0.8, labelsize=9.5)
            if row != len(GAMMAS) - 1:
                ax.tick_params(labelbottom=False)
            if ax is not ax_ref:
                ax.tick_params(labelleft=False)
        for ax in (ax_ref, ax_v, ax_f):                      # keep the end labels inside their panels
            labels = ax.get_xticklabels()
            if labels:
                labels[0].set_ha("left")
                labels[-1].set_ha("right")
        if row == len(GAMMAS) - 1:
            for ax in (ax_ref, ax_v, ax_f):
                ax.set_xlabel(r"$x_1$", labelpad=1)
        ax_ref.set_ylabel(r"$x_2$", labelpad=1)
        ax_ref.text(-0.72, 0.5, rf"$\gamma={gamma:g}$", transform=ax_ref.transAxes, rotation=90,
                    ha="center", va="center", fontsize=11)

    fig.savefig(out.with_suffix(".png"), dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    (out.parent / f"{out.name}_runs.json").write_text(json.dumps(dict(
        vanilla=vanilla, vanilla_seed=vanilla_seed, fourier=fourier, fourier_seed=fourier_seed, runs=chosen),
        indent=1))
    print(f"wrote {out.with_suffix('.png')} and .pdf")
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default="results/sweep_architecture")
    ap.add_argument("--vanilla", default="vanilla200", choices=("vanilla200", "vanilla333"))
    ap.add_argument("--fourier", default="concat", choices=("concat", "add_equal", "add_fixed"))
    ap.add_argument("--vanilla-seed", default="worst", help="best | worst | <seed>")
    ap.add_argument("--fourier-seed", default="best", help="best | worst | <seed>")
    ap.add_argument("--vanilla-label", default="vanilla DNN")
    ap.add_argument("--fourier-label", default="multi-scale\nFourier", help=r"use \n for a line break")
    ap.add_argument("--out", default=None,
                    help="output path without suffix (default <results-dir>/figures/regression_field_error_grid)")
    a = ap.parse_args()
    folder = BASE / a.results_dir
    make_figure(folder, a.vanilla, a.fourier, a.vanilla_seed, a.fourier_seed,
                (Path(a.out) if Path(a.out).is_absolute() else BASE / a.out) if a.out else None, a.vanilla_label, a.fourier_label.replace("\\n", "\n"))


if __name__ == "__main__":
    main()

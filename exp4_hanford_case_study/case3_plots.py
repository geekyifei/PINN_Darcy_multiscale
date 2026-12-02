"""
case3_plots.py — the Case 3 field figures of the manuscript (Section 4.4).

  python case3_plots.py [--results results] [--strong strong_ID] [--dd dd_ID] [--hsf hsf]
  python case3_plots.py --strong strong_ID_fair --dd dd_ID_fair --hsf hsf_concat_fair   # common-protocol runs

  figures/case3_lnT.{pdf,png}    (a) reference y = ln T (GP-interpolated field at the 23,600 centroids of the 16x mesh),
                                 (b) the frozen multi-scale learnable Fourier network ŷ at the same points,
                                 (c) pointwise error ŷ − y;  (a) and (b) share one colour scale
  figures/case3_head.{pdf,png}   (a) P2-FEM reference head, (b)–(d) head error ĥ − h of the strong-form,
                                 domain-decomposed and HSF PINNs, each on its own symmetric colour scale
                                 (3 x 3 block grid drawn in (c))
  figures/case3_lnT.json         error statistics of ŷ at the centroids
The flux figure case3_flux_errors (reference flux and flux errors, same 2 x 2 layout as case3_head) is drawn by
case3_flux.py.
--strong picks the strong-form run shown in (b): strong_ID (inverse-Dirichlet weights, the manuscript setting) or
strong (MA weights); --dd likewise.  The first-draft runs in results/draft_v1 have only the MA runs:
  python case3_plots.py --results results/draft_v1 --strong strong --dd dd
The earlier single figure case3_maps (ln T, reference head and the three head errors) is no longer drawn.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import PolyCollection

from training_utils import RESULTS, load_case3_mesh, load_fem_ref

FIG = Path("figures")
RUNS = {  # key: (panel title, result file)
    "strong": ("strong-form PINN", "result_strong.npz"),
    "strong_ID": ("strong-form PINN", "result_strong_ID.npz"),
    "dd": ("domain decomposition", "result_dd.npz"),
    "dd_ID": ("domain decomposition", "result_dd_ID.npz"),
    "hsf": ("HSF-PINN", "result_hsf.npz"),
    # common-protocol runs (sweep_case3_controlled.py, 50,000 steps)
    "strong_ID_fair": ("strong-form PINN", "result_strong_ID_fair.npz"),
    "dd_ID_fair": ("domain decomposition", "result_dd_ID_fair.npz"),
    "strong_hardD_ID_fair": ("exact-Dirichlet PINN", "result_strong_hardD_ID_fair.npz"),
    "hsf_concat_fair": ("HSF-PINN", "result_hsf_concat_fair.npz"),
}
WIDTH = 5.4            # printed width (\textwidth, in); same font sizes as Figs. 5 and 6
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                     "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 9,
                     "xtick.labelsize": 9, "ytick.labelsize": 9})


def cell_polygons(mesh):
    nodes = mesh.nodes.coords.numpy()
    return [nodes[v[v >= 0]] for v in mesh.cells.vertexes.numpy()]


def draw_map(fig, rect, P, vals, cmap, norm=None, vmin=None, vmax=None, title=""):
    """Cell map in `rect` (figure fractions); returns (axes, collection)."""
    ax = fig.add_axes(rect)
    pc = PolyCollection(P, array=vals, cmap=cmap, norm=norm, edgecolor="face", linewidth=0.05)
    if norm is None:
        pc.set_clim(vmin, vmax)
    ax.add_collection(pc); ax.autoscale_view(); ax.set_aspect("equal", anchor="SW")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, loc="left", pad=3)
    return ax, pc


def colorbar(fig, rect, pc, label):
    cb = fig.colorbar(pc, cax=fig.add_axes(rect))
    cb.set_label(label, labelpad=2)
    cb.ax.tick_params(labelsize=9, length=2.5, pad=2)
    return cb


def map_aspect(mesh):
    x0, x1, y0, y1 = [float(v) for v in mesh.bbox]
    return (y1 - y0) / (x1 - x0)


def grid_2x2(aspect, map_w=1.5, cb_gap=0.06, cb_w=0.08, cb_space=0.66, col_gap=0.12, title_h=0.36,
             row_gap=0.10, bottom=0.04):
    """Figure size and rectangles of a 2 x 2 grid of maps, each followed by a colorbar slot:
    returns (fig_w, fig_h, {slot: (map_rect, colorbar_rect)}) with slots a, b (top) and c, d (bottom)."""
    map_h = map_w * aspect
    col_w = map_w + cb_gap + cb_w + cb_space
    fig_w, fig_h = WIDTH, bottom + 2 * (map_h + title_h) + row_gap
    x_left = (fig_w - (2 * col_w + col_gap)) / 2 + 0.05
    f = lambda x, y, w, h: [x / fig_w, y / fig_h, w / fig_w, h / fig_h]
    out = {}
    for slot, (col, row) in zip("abcd", [(0, 1), (1, 1), (0, 0), (1, 0)]):
        x = x_left + col * (col_w + col_gap)
        y = bottom + row * (map_h + title_h + row_gap)
        out[slot] = (f(x, y, map_w, map_h), f(x + map_w + cb_gap, y, cb_w, map_h))
    return fig_w, fig_h, out


def lnT_figure(mesh, P, out_dir):
    """Reference y, network ŷ and ŷ − y at the cell centroids."""
    from transmissivity import load_logT_net
    xy = mesh.cells.centroids.numpy().astype(float)
    y = mesh.cells.log_T.numpy().astype(float)          # GP-interpolated ln T at the centroids
    net, y_min, y_scale = load_logT_net(load_case3_mesh(dtype=torch.float32))
    with torch.no_grad():
        y_hat = net.logT(torch.as_tensor(xy, dtype=torch.float32)).reshape(-1).double().numpy() * y_scale + y_min
    e = y_hat - y
    stats = dict(points="23,600 cell centroids of the 16x mesh", rmse=float(np.sqrt(np.mean(e ** 2))),
                 max_abs=float(np.abs(e).max()), rel_l2=float(np.linalg.norm(e) / np.linalg.norm(y)),
                 rel_l2_anomaly=float(np.linalg.norm(e) / np.linalg.norm(y - y.mean())),
                 y_range=[float(y.min()), float(y.max())])

    aspect = map_aspect(mesh)
    map_w, gap, cb_gap, cb_w, cb_space, title_h, bottom = 1.2, 0.14, 0.06, 0.08, 0.66, 0.30, 0.03
    map_h = map_w * aspect
    fig_w, fig_h = WIDTH, bottom + map_h + title_h
    used = 3 * map_w + gap + 2 * (cb_gap + cb_w + cb_space)
    x = max((fig_w - used) / 2, 0.02)
    f = lambda x, y_, w, h: [x / fig_w, y_ / fig_h, w / fig_w, h / fig_h]
    fig = plt.figure(figsize=(fig_w, fig_h))
    lo, hi = float(min(y.min(), y_hat.min())), float(max(y.max(), y_hat.max()))
    draw_map(fig, f(x, bottom, map_w, map_h), P, y, "viridis", vmin=lo, vmax=hi, title=r"(a) reference $y$")
    xb = x + map_w + gap
    _, pc = draw_map(fig, f(xb, bottom, map_w, map_h), P, y_hat, "viridis", vmin=lo, vmax=hi,
                     title=r"(b) network $\hat y$")
    colorbar(fig, f(xb + map_w + cb_gap, bottom, cb_w, map_h), pc, r"$\ln T$")
    xc = xb + map_w + cb_gap + cb_w + cb_space
    v = float(np.abs(e).max())
    _, pc = draw_map(fig, f(xc, bottom, map_w, map_h), P, e, "RdBu_r", vmin=-v, vmax=v,
                     title=r"(c) error $\hat y-y$")
    colorbar(fig, f(xc + map_w + cb_gap, bottom, cb_w, map_h), pc, r"$\hat y-y$")
    fig.savefig(out_dir / "case3_lnT.png", dpi=300); fig.savefig(out_dir / "case3_lnT.pdf")
    plt.close(fig)
    (out_dir / "case3_lnT.json").write_text(json.dumps(stats, indent=1))
    print(f"wrote {out_dir}/case3_lnT.(pdf|png): ŷ − y RMSE {stats['rmse']:.4f}, max {stats['max_abs']:.4f}, "
          f"rel. L2 {stats['rel_l2']:.2e}")


def head_figure(mesh, P, res, keys, out_dir):
    u_fem = load_fem_ref()
    fig_w, fig_h, L = grid_2x2(map_aspect(mesh))
    fig = plt.figure(figsize=(fig_w, fig_h))
    _, pc = draw_map(fig, L["a"][0], P, u_fem, "rainbow", vmin=u_fem.min(), vmax=u_fem.max(),
                     title="(a) reference head (P2-FEM)")
    colorbar(fig, L["a"][1], pc, "head (m)")
    axd = {}
    for slot, key in zip("bcd", keys):
        e = res[key]["u_pred"] - u_fem
        v = float(np.abs(e).max())
        axd[slot], pc = draw_map(fig, L[slot][0], P, e, "RdBu_r", vmin=-v, vmax=v, title=f"({slot}) {RUNS[key][0]}")
        colorbar(fig, L[slot][1], pc, "head error (m)")
    ax = axd["c"]                                            # block grid of the domain decomposition
    x0, x1, y0, y1 = [float(v) for v in mesh.bbox]
    for i in (1, 2):
        ax.plot([x0 + i * (x1 - x0) / 3] * 2, [y0, y1], "k--", lw=0.6)
        ax.plot([x0, x1], [y0 + i * (y1 - y0) / 3] * 2, "k--", lw=0.6)
    fig.savefig(out_dir / "case3_head.png", dpi=300); fig.savefig(out_dir / "case3_head.pdf")
    plt.close(fig)
    print(f"wrote {out_dir}/case3_head.(pdf|png) with panel (b) = {keys[0]}, (c) = {keys[1]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--results", default=str(RESULTS), help="folder with result_*.npz")
    ap.add_argument("--strong", default="strong_ID", choices=["strong_ID", "strong", "strong_ID_fair"],
                    help="strong-form run shown in panel (b) of case3_head")
    ap.add_argument("--dd", default="dd_ID", choices=["dd_ID", "dd", "dd_ID_fair"],
                    help="domain-decomposition run shown in panel (c) of case3_head")
    ap.add_argument("--hsf", default="hsf", choices=["hsf", "hsf_concat_fair"],
                    help="HSF-PINN run shown in panel (d) of case3_head")
    args = ap.parse_args()
    runs = Path(args.results)
    out_dir = FIG if runs == RESULTS else runs
    out_dir.mkdir(exist_ok=True)
    m = load_case3_mesh(dtype=torch.float64)
    P = cell_polygons(m)
    keys = [args.strong, args.dd, args.hsf]
    missing = [k for k in keys if not (runs / RUNS[k][1]).exists()]
    if missing:
        raise SystemExit(f"missing results in {runs}: {missing}")
    res = {k: np.load(runs / RUNS[k][1], allow_pickle=True) for k in keys}
    lnT_figure(m, P, out_dir)
    head_figure(m, P, res, keys, out_dir)


if __name__ == "__main__":
    main()

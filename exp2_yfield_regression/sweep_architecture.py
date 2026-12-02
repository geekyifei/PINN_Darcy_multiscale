"""exp2 sweep 1: architecture comparison for ln K regression at five correlation lengths.

Five backbones x five gammas x seeds, 50k full-batch Adam epochs each (train_regression.py):
    vanilla200   tanh MLP 3 x 200                     81,201 params
    vanilla333   tanh MLP 3 x 333                     223,777 params (matched to add_equal)
    concat       Ms Fourier, branches concatenated     235,716 params
    add_equal    Ms Fourier, additive, B learnable     223,491 params
    add_fixed    Ms Fourier, additive, B frozen        223,107 trainable params
Fourier nets: 3 branches, 64 frequencies each, validated sigmas per gamma.  The train/test split (80/20)
is the same for every run; --seeds varies the network initialization.

Output (results/sweep_architecture/): the runs (runs/, preds/, weights/, logs/), runs.csv, summary.csv /
.json / .md, table_rl2_all.tex, table_gamma_regression.tex, and figures/ (metrics_vs_gamma, one field figure
per architecture and gamma for the best seed, and Fig. 5 regression_field_error_grid).

    python sweep_architecture.py --dry-run
    python sweep_architecture.py --device cuda:0,cuda:1,cuda:2,cuda:3          # 4 runs at a time, 1 per GPU
    python sweep_architecture.py --device cpu --jobs 8 --threads 2 --archs vanilla333 --seeds 0 1 2
    python sweep_architecture.py --summary-only
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import sweep_common as C

OUT = "results/sweep_architecture"


def write_summary(folder: Path, rows: list[dict], table_archs: list[str], field_plots: bool,
                  fig5: bool = True) -> None:
    summary = C.aggregate(rows, ("arch", "gamma"))
    order = list(C.ARCHS)
    summary.sort(key=lambda g: (-g["gamma"], order.index(g["arch"])))
    rows.sort(key=lambda r: (-r["gamma"], order.index(r["arch"]), r["seed"]))
    C.write_tables(folder, rows, summary)
    S = {(g["arch"], g["gamma"]): g for g in summary}
    archs = [a for a in order if any(g["arch"] == a for g in summary)]
    gammas = sorted({g["gamma"] for g in summary}, reverse=True)
    n_seeds = sorted({g["n_seeds"] for g in summary})

    def best(gamma, key="rl2_mean", among=None):
        c = [S[(a, gamma)] for a in (among or archs) if (a, gamma) in S]
        return min(c, key=lambda g: g[key])["arch"] if c else None

    def grid(fmt, key="rl2_mean"):
        out = []
        for g in gammas:
            b = best(g, key)
            out.append([f"{g:g}"] + [(lambda s: f"**{s}**" if a == b else s)(fmt(S[(a, g)])) if (a, g) in S
                                     else "–" for a in archs])
        return out

    head = ["γ"] + archs
    md = [f"# exp2 sweep 1 — architectures × γ (ln K regression)\n",
          "Realization-0 ln K on the 128 × 128 grid, fixed 80/20 node split, full-batch Adam for 50,000 epochs, "
          "learning rate 1e-3 with cosine decay to 1e-5.  Fourier nets: 3 branches, 64 frequencies each, validated "
          f"σ per γ.  Seeds per entry: {', '.join(map(str, n_seeds))}.  All metrics on the 3,277 test nodes "
          "except the radial-PSD error (all nodes).  Bold: lowest mean in the row.\n",
          "## Architectures\n",
          C.md_table(["key", "description", "trainable params"],
                     [[a, C.ARCHS[a][0], f"{next(g['n_parameters'] for g in summary if g['arch'] == a):,}"]
                      for a in archs], "|---|---|---:|"),
          "\n## Test rL2, mean ± std over seeds\n",
          C.md_table(head, grid(lambda s: f"{s['rl2_mean']:.3e} ± {s['rl2_std']:.1e}")),
          "\n## Test rL2, best and worst seed (min / max)\n",
          C.md_table(head, [[f"{g:g}"] + [f"{S[(a, g)]['rl2_min']:.2e} (s{S[(a, g)]['best_seed']}) / "
                                          f"{S[(a, g)]['rl2_max']:.2e} (s{S[(a, g)]['worst_seed']})"
                                          if (a, g) in S else "–" for a in archs] for g in gammas]),
          "\n## Maximum absolute test error, mean over seeds\n",
          C.md_table(head, grid(lambda s: f"{s['max_abs_mean']:.3e}", "max_abs_mean")),
          "\n## Radial-PSD relative error, mean over seeds\n",
          C.md_table(head, grid(lambda s: f"{s['psd_mean']:.3e}", "psd_mean"))]
    if "add_equal" in archs:
        md += ["\n## Mean test rL2 relative to add_equal\n",
               C.md_table(head, [[f"{g:g}"] + [f"{S[(a, g)]['rl2_mean'] / S[('add_equal', g)]['rl2_mean']:.2f}"
                                               if (a, g) in S and ("add_equal", g) in S else "–" for a in archs]
                                 for g in gammas])]
    if len(gammas) > 1:
        g0, g1 = max(gammas), min(gammas)
        md += [f"\n## Growth of the mean test rL2 from γ = {g0:g} to γ = {g1:g}\n",
               C.md_table(["arch", f"γ = {g0:g}", f"γ = {g1:g}", "factor"],
                          [[a, f"{S[(a, g0)]['rl2_mean']:.3e}", f"{S[(a, g1)]['rl2_mean']:.3e}",
                            f"{S[(a, g1)]['rl2_mean'] / S[(a, g0)]['rl2_mean']:.0f}"]
                           for a in archs if (a, g0) in S and (a, g1) in S])]
        ranks: dict = {a: [] for a in archs}
        for g in gammas:
            c = sorted((S[(a, g)]["rl2_mean"], a) for a in archs if (a, g) in S)
            for k, (_, a) in enumerate(c, 1):
                ranks[a].append(k)
        md += ["\n## Mean rank of the mean test rL2 across γ\n",
               C.md_table(["arch", "mean rank"], [[a, f"{np.mean(v):.1f}"] for a, v in
                                                  sorted(ranks.items(), key=lambda kv: np.mean(kv[1])) if v])]
    md += ["\n## Files\n",
           "- `runs.csv` (one row per run), `summary.csv` / `summary.json` (one row per architecture and γ)",
           "- `table_rl2_all.tex`: mean ± std test rL2 of every architecture",
           f"- `table_gamma_regression.tex`: manuscript layout (rL2 and ε∞), columns {', '.join(table_archs)}",
           "- `figures/metrics_vs_gamma.png`, `figures/best_<arch>_g<γ>.png`, "
           "`figures/regression_field_error_grid.png` (Fig. 5; see its `_runs.json` for the seeds shown)", ""]
    (folder / "summary.md").write_text("\n".join(md))

    # LaTeX: every architecture, mean ± std
    tex = ["\\begin{tabular}{l" + "c" * len(archs) + "}", "\\toprule",
           "$\\gamma$ & " + " & ".join(a.replace("_", "\\_") for a in archs) + " \\\\", "\\midrule"]
    for g in gammas:
        b = best(g)
        tex.append(f"{g:g} & " + " & ".join(C.tex_number(S[(a, g)]["rl2_mean"], S[(a, g)]["rl2_std"], a == b)
                                           if (a, g) in S else "--" for a in archs) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", ""]
    (folder / "table_rl2_all.tex").write_text("\n".join(tex))

    # LaTeX: manuscript layout (Table tab:gamma_regression), mean over seeds
    ta = [a for a in table_archs if a in archs]
    tex = ["\\begin{tabular}{l" + "cc" * len(ta) + "}", "\\toprule",
           "$\\gamma$ & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{C.ARCHS[a][0]}}}" for a in ta) + " \\\\",
           "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(ta))),
           " & " + " & ".join("$\\varepsilon_{r\\ell2}$ & $\\varepsilon_{\\infty}$" for _ in ta) + " \\\\",
           "\\midrule"]
    for g in gammas:
        b = best(g, among=ta)
        cells = []
        for a in ta:
            s = S.get((a, g))
            cells += ([C.tex_number(s["rl2_mean"], None, a == b), C.tex_number(s["max_abs_mean"])] if s
                      else ["--", "--"])
        tex.append(f"{g:g} & " + " & ".join(cells) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", ""]
    (folder / "table_gamma_regression.tex").write_text("\n".join(tex))

    # figure: metrics against gamma
    plt = C.plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), layout="constrained")
    panels = (("rl2", "test $r\\ell_2$ error"), ("max_abs", "max. absolute test error"),
              ("psd_rl2", "radial PSD error"))
    for ax, (key, title) in zip(axes, panels):
        for a in archs:
            gs = sorted(g for g in gammas if (a, g) in S)
            vals = [np.array([r[key] for r in rows if r["arch"] == a and r["gamma"] == g]) for g in gs]
            st = C.STYLE[a]
            ax.plot(gs, [v.mean() for v in vals], ls=st["ls"], marker=st["marker"], color=st["color"], lw=1.5,
                    ms=5, mfc=st["mfc"] or st["color"], mec=st["color"], label=C.ARCHS[a][0], zorder=3)
            if key == "rl2":
                ax.fill_between(gs, [v.min() for v in vals], [v.max() for v in vals], color=st["color"],
                                alpha=0.12, lw=0, zorder=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(gammas)
        ax.set_xticklabels([f"{g:g}" for g in gammas])
        ax.minorticks_off()
        ax.set_xlabel("correlation length $\\gamma$")
        ax.set_title(title)
        ax.grid(True, which="major", color="0.88", lw=0.6)
    axes[0].text(0.02, 0.02, "line: mean, band: min–max over seeds", transform=axes[0].transAxes, fontsize=7.5,
                 color="0.35")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=len(archs), frameon=False, fontsize=8)
    (folder / "figures").mkdir(exist_ok=True)
    fig.savefig(folder / "figures" / "metrics_vs_gamma.png", dpi=250)
    fig.savefig(folder / "figures" / "metrics_vs_gamma.pdf")
    plt.close(fig)

    if field_plots:
        for g in summary:
            tag = C.Run(g["arch"], g["gamma"], g["best_seed"]).tag
            C.plot_field(folder, tag, f"{C.ARCHS[g['arch']][0]}, γ = {g['gamma']:g}, best of {g['n_seeds']} seeds "
                         f"(seed {g['best_seed']}), test rL2 = {g['rl2_min']:.2e}",
                         folder / "figures" / f"best_{g['arch']}_g{g['gamma']:g}.png")
    if fig5 and all(("vanilla200", g) in S and ("concat", g) in S for g in C.GAMMAS):
        from plot_regression_error_grid import make_figure
        make_figure(folder)
    print(f"wrote {folder.relative_to(C.ROOT)}/summary.md, tables and figures")


def main() -> None:
    p = C.common_parser(__doc__, OUT, list(C.ARCHS), list(C.ARCHS), list(range(10)))
    p.add_argument("--gammas", type=float, nargs="+", default=C.GAMMAS)
    p.add_argument("--table-archs", nargs="+", default=["vanilla333", "add_equal", "add_fixed"],
                   choices=list(C.ARCHS), help="columns of table_gamma_regression.tex")
    a = p.parse_args()
    runs = [C.Run(arch, g, s, epochs=a.epochs) for g in a.gammas for arch in a.archs for s in a.seeds]
    if not a.summary_only:
        C.launch(runs, a.out, a.device, a.jobs, a.threads, a.dry_run, reuse_from=["results/sweep_frequency_gamma_002"])
    if a.dry_run or a.no_summary:
        return
    folder = C.ROOT / a.out
    rows = C.collect(folder, runs)
    if rows:
        write_summary(folder, rows, a.table_archs, not a.no_field_plots, fig5=a.epochs == C.EPOCHS)


if __name__ == "__main__":
    main()

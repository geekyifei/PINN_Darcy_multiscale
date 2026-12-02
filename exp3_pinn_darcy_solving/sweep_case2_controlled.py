"""Case 2 under one controlled protocol, five network initializations per entry: vanilla PINN (ID), Fourier PINN
(ID) and HSF-PINN at gamma = 0.02, 0.05, 0.1, 0.2, 0.5.

Protocol, the same for all three methods (train_rect.py):
  Adam, 50,000 steps, learning rate 1e-3 decaying exponentially to 1e-5 (the HSF discharge Qc: 10 x, same decay)
  a new Latin hypercube of N_r = 4096 interior points at every step (--redraw-design lhs); the strong form also
      draws 64 stratified no-flow points on each of x2 = 0, L at every step
  global gradient norm clipped at 2 x the median of the last 100 norms, from step 21 (--clip 2)
  inverse-Dirichlet weights for the two strong-form terms, updated every 100 steps (EMA 0.9)
  Dirichlet conditions exact for all three methods (shared head ansatz)
Seeds: --seeds sets the network initialization; the collocation-point stream is the same for every seed
(--points-seed, default 0), so the spread over seeds is the spread over initializations, as in Case 1.

Output folder results/sweep_case2_controlled/:
    run files (see sweep_common.py), logs/, commands.txt
    runs.csv, summary.csv, summary.json   per run and mean / std over seeds (face reference)
    summary.md                            rL2 and max error (mean +/- std), ratios to HSF, |c_n| ratios
    table_case2.tex                       the manuscript table (rL2 and max error, mean +/- std)
    figures/error_grid.{png,pdf}          reference head and absolute errors (Fig. 6), seed --figure-seed
    figures/loss_curves.{png,pdf}         unweighted training losses, seed --figure-seed

    python sweep_case2_controlled.py --dry-run
    python sweep_case2_controlled.py --device cuda:0,cuda:1,cuda:2,cuda:3 --jobs 8
    python sweep_case2_controlled.py --device cpu --jobs 24 --threads 1
    python sweep_case2_controlled.py --summary-only
"""
from __future__ import annotations

import subprocess
import sys

import numpy as np

from sweep_common import (METHODS, ROOT, Run, aggregate, collect, common_parser, launch, md_table, reference,
                          write_tables)

NAME = "sweep_case2_controlled"
GAMMAS = [0.5, 0.2, 0.1, 0.05, 0.02]
SAMPLING = "lhs_clip"


def runs_for(a) -> list[Run]:
    ps = None if a.points_seed < 0 else a.points_seed
    return [Run(m, g, SAMPLING, 4096, s, a.steps, points_seed=ps) for g in a.gammas for m in a.methods
            for s in a.seeds]


def tex_pm(vals, bold=False) -> str:
    """$(m \\pm s)\\times10^{e}$ from a list of values (mean and sample std)."""
    v = np.asarray(vals, float)
    mean, std = float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
    e = int(np.floor(np.log10(mean))) if mean > 0 else 0
    body = (f"({mean / 10**e:.2f}\\pm{std / 10**e:.2f})" if len(v) > 1 else f"{mean / 10**e:.2f}") + f"\\times10^{{{e}}}"
    return f"$\\mathbf{{{body}}}$" if bold else f"${body}$"


def pm(vals) -> str:
    v = np.asarray(vals, float)
    return f"{v.mean():.2e} ± {v.std(ddof=1):.1e}" if len(v) > 1 else f"{v.mean():.2e}"


def main() -> None:
    p = common_parser(__doc__, f"results/{NAME}", residual_default=False)
    p.set_defaults(seeds=[0, 1, 2, 3, 4])
    p.add_argument("--gammas", type=float, nargs="+", default=GAMMAS)
    p.add_argument("--points-seed", type=int, default=0,
                   help="seed of the collocation-point stream, the same for every --seeds value (-1: follow --seeds)")
    p.add_argument("--figure-seed", type=int, default=None, help="seed shown in the figures (default: first seed)")
    a = p.parse_args()
    runs = runs_for(a)
    if not a.summary_only:
        launch(runs, a.out, a.device, a.jobs, a.threads, a.dry_run)
    if a.dry_run or a.no_summary:
        return
    from face_reference import HL, error_spectrum
    folder = ROOT / a.out
    print(f"summary of {folder.relative_to(ROOT)}")
    rows = collect(folder, runs, a.residual)
    if not rows:
        return
    for r in rows:                                   # max error in head units (h_l - h_r = HL)
        r["max_abs_head"] = HL * r["max_abs"]
    summary = aggregate(rows, ("method", "gamma"))
    for s in summary:
        mx = [r["max_abs_head"] for r in rows if (r["method"], r["gamma"]) == (s["method"], s["gamma"])]
        s.update(max_abs_head_mean=float(np.mean(mx)), max_abs_head_std=float(np.std(mx, ddof=1)) if len(mx) > 1 else 0.0)
    write_tables(folder, rows, summary)
    methods = [m for m in METHODS if m in a.methods]
    gammas = [g for g in GAMMAS if g in {r["gamma"] for r in rows}]
    seeds = sorted({r["seed"] for r in rows})
    val = lambda g, m, k: [r[k] for r in rows if (r["gamma"], r["method"]) == (g, m)]

    # |c_n| of the error along the flow direction, averaged over seeds: ratio strong form / HSF at k = 1/2 and 16
    spec = {}
    for g in gammas:
        fr, _ = reference(g)
        for m in methods:
            cs = []
            for r in runs:
                if (r.gamma, r.method) == (g, m) and r.seed in seeds and (folder / f"u_{r.tag}.npz").exists():
                    k, cn, _ = error_spectrum(np.load(folder / f"u_{r.tag}.npz")["u"] - fr["u"])
                    cs.append(cn)
            if cs:
                spec[(g, m)] = (k, np.mean(cs, axis=0))

    header = ["γ"] + [f"{METHODS[m][0]} rL2" for m in methods] + [f"{METHODS[m][0]} max" for m in methods]
    body = [[f"{g:g}"] + [pm(val(g, m, "rel_l2")) for m in methods] + [pm(val(g, m, "max_abs_head")) for m in methods]
            for g in gammas]
    ratio_h = ["γ"] + [f"{METHODS[m][0]} / HSF ({q})" for m in methods if m != "hsf" for q in ("rL2", "max", "|c| k=1/2", "|c| k=16")]
    ratio_b = []
    for g in gammas:
        line = [f"{g:g}"]
        for m in methods:
            if m == "hsf" or "hsf" not in methods:
                continue
            line += [f"{np.mean(val(g, m, 'rel_l2')) / np.mean(val(g, 'hsf', 'rel_l2')):.3g}",
                     f"{np.mean(val(g, m, 'max_abs_head')) / np.mean(val(g, 'hsf', 'max_abs_head')):.3g}"]
            if (g, m) in spec and (g, "hsf") in spec:
                k, c = spec[(g, m)]; _, h = spec[(g, "hsf")]
                i05, i16 = int(np.argmin(abs(k - 0.5))), int(np.argmin(abs(k - 16)))
                line += [f"{c[i05] / h[i05]:.3g}", f"{c[i16] / h[i16]:.3g}"]
            else:
                line += ["–", "–"]
        ratio_b.append(line)
    (folder / "summary.md").write_text(
        f"# {NAME}\n\nHead errors against the face reference after {a.steps} steps; mean ± std over seeds {seeds} "
        f"(network initialization; collocation-point stream {a.points_seed}).  Max error in units of the head drop "
        f"h_l - h_r = {HL}.\n\n" + md_table(header, body) +
        "\n## Ratios of the seed means to the HSF-PINN\n\n|c_n|: RMS over x2 of the sine coefficients of the error "
        "along the flow direction, wavenumber k = n/2, averaged over seeds.\n\n" + md_table(ratio_h, ratio_b))

    lines = [r"\begin{tabular}{l" + "cc" * len(methods) + "}", r"\toprule",
             r"$\gamma$ & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{METHODS[m][0]}}}" for m in methods) + r" \\",
             "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(methods))),
             " & " + " & ".join([r"$\varepsilon_{r\ell2}$ & $\varepsilon_{\infty}$"] * len(methods)) + r" \\",
             r"\midrule"]
    for g in gammas:
        best = min(methods, key=lambda m: np.mean(val(g, m, "rel_l2")))
        cells = []
        for m in methods:
            cells += [tex_pm(val(g, m, "rel_l2"), m == best), tex_pm(val(g, m, "max_abs_head"))]
        lines.append(f"{g:g} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (folder / "table_case2.tex").write_text("\n".join(lines) + "\n")
    print((folder / "summary.md").read_text())

    fs = a.figure_seed if a.figure_seed is not None else seeds[0]
    r0 = next(r for r in runs if r.seed == fs)
    extra = r0.tag.split(f"_s{fs}", 1)[1].rsplit(f"_st{a.steps}", 1)[0]
    for script, name in (("plot_error_grid.py", "error_grid"), ("plot_loss_curves.py", "loss_curves")):
        subprocess.run([sys.executable, script, "--results-dir", a.out, "--seed", str(fs), "--tag-extra", extra,
                        "--steps", str(a.steps), "--out", f"{a.out}/figures/{name}"], cwd=ROOT, check=False)


if __name__ == "__main__":
    main()

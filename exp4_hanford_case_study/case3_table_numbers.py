"""
case3_table_numbers.py — head and flux errors of four Case 3 runs, as numbers, a Markdown table and a LaTeX table.

  python case3_table_numbers.py                     # manuscript runs -> results/case3_table_numbers.{json,md,tex}
  python case3_table_numbers.py --name controlled_s30000 \
      --tags strong=strong_ID_e30000_fair dd=dd_ID_e30000_fair \
             hardD=strong_hardD_ID_s30000_fair hsf=hsf_s30000_fair
                                                    # (sweep_case3_controlled.py calls this for its runs)

Head, at the 23,600 cell centroids against the P2-FEM head (as tab:case3):
    RMSE (m), eps_inf = max |h_hat - h| (m), eps_h = ||h_hat - h|| / ||h||, and the relative l2 error of the
    head anomaly (head minus its mean).
Flux.  Reference q = -T_hat grad h_FEM (the same T_hat as the PINNs); q_hat = -T_hat grad h_hat for the
strong-form runs and curl psi_hat for the HSF-PINN.
    centroids  RMSE, eps_inf = max |q_hat - q| and eps_q = ||q_hat - q|| / ||q||, unweighted over the 23,600
               centroids exactly as the head errors.  Units: (m^2/day) x (m per model length unit); the
               coordinates are scaled, and the length of one model unit is not stored with the data.
    uniform    relative l2 and relative energy-norm (weight 1/T_hat) errors on the 32 x 4096 uniform points of
               case3_flux.py (ritz.FreshSampler, seed 777), the values quoted in the flux paragraph.
Convergence: change of the head RMSE against the TPFA head over the last 5000 steps of the training log.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import case3_flux as CF
from case3_fair_summary import history
from metrics import head_metrics
from neural_networks import make_multiscale_net
from ritz import DirichletLift, FreshSampler, RitzDarcy2D
from train_strong_hardD import HardDirichletStrong
from training_utils import RESULTS, head_norm_params, load_case3_mesh, load_fem_ref
from transmissivity import load_logT_net

METHODS = ("strong", "dd", "hardD", "hsf")
LABELS = {"strong": "Strong-form", "dd": "Strong-form, domain decomposition",
          "hardD": "Strong-form, exact Dirichlet BC", "hsf": "HSF"}
MANUSCRIPT = {"strong": "strong_ID", "dd": "dd_ID", "hardD": "strong_hardD_ID_s30000_fair", "hsf": "hsf"}


def flux_functions(mesh, mesh64, lnT, npar, tags):
    """method -> xy (numpy, N x 2) -> predicted flux q_hat (numpy, N x 2); T_hat(xy) for the strong forms."""
    y_min, y_scale = npar["y_min"], npar["y_scale"]

    def T_hat(xy):
        with torch.no_grad():
            return np.exp(lnT.logT(torch.as_tensor(xy, dtype=torch.float32)).reshape(-1).double().numpy()
                          * y_scale + y_min)

    def from_grad(g):
        return lambda xy: -T_hat(xy)[:, None] * g(torch.as_tensor(xy, dtype=torch.float32))

    out = {}
    for k, tag in tags.items():
        path = RESULTS / f"net_{tag}.pth"
        if k == "strong":
            out[k] = from_grad(CF.strong_grad(mesh, lnT, npar, path))
        elif k == "dd":
            out[k] = from_grad(CF.dd_grad(mesh, lnT, npar, path))
        elif k == "hardD":
            sd = torch.load(path, weights_only=False, map_location="cpu")
            unet = make_multiscale_net("concat", None)
            unet.load_state_dict(sd["unet"] if "unet" in sd else sd)
            model = HardDirichletStrong(lnT, unet, mesh, npar, DirichletLift(mesh64, ell=0.1),
                                        torch.device("cpu")).eval()

            def grad_h(xy, model=model):
                g = []
                for i in range(0, len(xy), 4096):
                    x = xy[i:i + 4096]
                    gu, _ = model.grads(x, model.fields(x), second=False)
                    g.append(gu.detach().double())
                return torch.cat(g).numpy() * npar["u_scale"]

            out[k] = from_grad(grad_h)
        elif k == "hsf":
            ritz, hsf, scale = CF.hsf_model(mesh, path)
            out[k] = lambda xy, ritz=ritz, hsf=hsf, scale=scale: CF.hsf_fluxes(ritz, hsf, scale, xy)[1]
    return out, T_hat


def evaluate(tags: dict, flux_batches: int = 32) -> dict:
    mesh = load_case3_mesh(dtype=torch.float32)
    mesh64 = load_case3_mesh(dtype=torch.float64)
    lnT, y_min, y_scale = load_logT_net(mesh)
    npar = head_norm_params(mesh) | {"y_min": y_min, "y_scale": y_scale}
    qfun, T_hat = flux_functions(mesh, mesh64, lnT, npar, tags)

    # centroids
    xc = mesh64.cells.centroids.numpy().astype(float)
    q = -T_hat(xc)[:, None] * CF.fem_gradient(xc)
    qn = np.linalg.norm(q, axis=1)
    fem = load_fem_ref()
    runs = {}
    for k, tag in tags.items():
        z = np.load(RESULTS / f"result_{tag}.npz", allow_pickle=True)
        m = head_metrics(z["u_pred"], fem)
        e = np.linalg.norm(qfun[k](xc) - q, axis=1)
        steps, rms = history(z)
        old = rms[np.argmin(np.abs(steps - (steps.max() - 5000)))]
        runs[k] = dict(tag=tag, steps=int(steps.max()),
                       head=dict(rmse_m=m["rmse_m"], max_m=m["max_m"], eps_h=m["rl2_abs"], rl2_anomaly=m["rl2_anomaly"]),
                       flux_centroids=dict(rmse=float(np.sqrt((e ** 2).mean())), max=float(e.max()),
                                           eps_q=float(np.linalg.norm(e) / np.linalg.norm(qn))),
                       rmse_change_last_5000_steps=float((rms[-1] - old) / old))

    # uniform points (same sampler and seed as case3_flux.py)
    if flux_batches > 0:
        # the sampler only needs the domain and the lift; an untrained Ritz model provides them
        T_ref = float(np.exp(np.median(mesh.cells.log_T.numpy())))
        ritz = RitzDarcy2D(make_multiscale_net("add"), lnT, mesh, npar, DirichletLift(mesh, ell=0.1), T_ref)
        smp = FreshSampler(ritz, mesh, seed=777)
        s2 = dict.fromkeys(tags, 0.0); sE = dict.fromkeys(tags, 0.0); n2 = nE = 0.0
        for _ in range(flux_batches):
            xy = smp.batch(4096)["xy"].double().numpy()
            T = T_hat(xy)
            qu = -T[:, None] * CF.fem_gradient(xy)
            for k in tags:
                d2 = ((qfun[k](xy) - qu) ** 2).sum(1)
                s2[k] += d2.sum(); sE[k] += (d2 / T).sum()
            n2 += (qu ** 2).sum(); nE += ((qu ** 2).sum(1) / T).sum()
        for k in tags:
            runs[k]["flux_uniform"] = dict(eps_q=float(np.sqrt(s2[k] / n2)), eps_qE=float(np.sqrt(sE[k] / nE)),
                                           points=4096 * flux_batches)
    return dict(reference_flux_centroids=dict(rms=float(np.sqrt((qn ** 2).mean())), max=float(qn.max())), runs=runs)


def fmt(x: float) -> str:
    """3 significant digits; scientific notation outside [0.01, 1000)."""
    if x == 0 or 0.01 <= abs(x) < 1000:
        return f"{x:#.3g}".rstrip(".")
    a, b = f"{x:.2e}".split("e")
    return rf"{a}\times10^{{{int(b)}}}"


def tables(res: dict, caption_note: str = "") -> tuple[str, str]:
    R = res["runs"]
    md = ["| Run | Tag | Head RMSE (m) | Head max (m) | eps_h | Flux RMSE | Flux max | eps_q | eps_q (uniform) | "
          "eps_qE (uniform) | RMSE change, last 5000 steps |", "|---|---|" + "---:|" * 9]
    tex_rows = []
    for k in METHODS:
        if k not in R:
            continue
        r = R[k]; h, f = r["head"], r["flux_centroids"]; u = r.get("flux_uniform", {})
        md.append(f"| {LABELS[k]} | `{r['tag']}` | {h['rmse_m']:.3f} | {h['max_m']:.2f} | {h['eps_h']:.3e} | "
                  f"{f['rmse']:.3e} | {f['max']:.3e} | {f['eps_q']:.3g} | {u.get('eps_q', float('nan')):.3g} | "
                  f"{u.get('eps_qE', float('nan')):.3g} | {100 * r['rmse_change_last_5000_steps']:+.1f}% |")
        tex_rows.append(f"{LABELS[k]} & ${fmt(h['rmse_m'])}$ & ${fmt(h['max_m'])}$ & ${fmt(h['eps_h'])}$ & "
                        f"${fmt(f['rmse'])}$ & ${fmt(f['max'])}$ & ${fmt(f['eps_q'])}$ \\\\")
    ref = res["reference_flux_centroids"]
    md += ["", f"Reference flux at the centroids: RMS {ref['rms']:.3e}, max {ref['max']:.3e} "
               "(units of the flux columns: m^2/day x m per model length unit)."]
    tex = "\n".join([
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Case 3: errors of the predicted head and Darcy flux at the $23{,}600$ cell centroids against the "
        r"P2 finite-element reference. The predicted flux is $\hat{\mathbf q}=-\hat T\nabla\hat h$ for the "
        r"strong-form PINNs and $\operatorname{curl}\hat\psi$ for the HSF-PINN; the reference flux is "
        r"$\mathbf q=-\hat T\nabla h$. Flux RMSE and $\varepsilon_\infty$ are in m$^2$/day times m per model "
        r"length unit." + (" " + caption_note if caption_note else "") + "}",
        r"\label{tab:case3}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Head} & \multicolumn{3}{c}{Flux} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"PINN & RMSE (m) & $\varepsilon_\infty$ (m) & $\varepsilon_h$ & RMSE & $\varepsilon_\infty$ & $\varepsilon_q$ \\",
        r"\midrule",
        *tex_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{adjustbox}",
        r"\end{table}", ""])
    return "\n".join(md) + "\n", tex


def write(res: dict, name: str, caption_note: str = "") -> Path:
    md, tex = tables(res, caption_note)
    base = RESULTS / f"case3_table_{name}"
    base.with_suffix(".json").write_text(json.dumps(res, indent=1))
    base.with_suffix(".md").write_text(md)
    base.with_suffix(".tex").write_text(tex)
    print(md)
    print(tex)
    print(f"wrote {base}.json / .md / .tex")
    return base


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--tags", nargs="*", default=None, metavar="METHOD=TAG",
                    help=f"runs to evaluate, METHOD in {METHODS} (default: the manuscript runs)")
    ap.add_argument("--name", default="numbers", help="output results/case3_table_<name>.{json,md,tex}")
    ap.add_argument("--flux-batches", type=int, default=32, help="4096-point batches for the uniform-point flux errors")
    args = ap.parse_args()
    tags = dict(t.split("=", 1) for t in args.tags) if args.tags else dict(MANUSCRIPT)
    bad = set(tags) - set(METHODS)
    if bad:
        raise SystemExit(f"unknown method(s) {sorted(bad)}; use {METHODS}")
    write(evaluate(tags, args.flux_batches), args.name)


if __name__ == "__main__":
    main()

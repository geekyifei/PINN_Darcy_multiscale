"""
case3_flux.py — Darcy flux of the Case 3 PINNs against the P2-FEM reference (Fig. `case3_flux`).

  python case3_flux.py [--results results]
  python case3_flux.py --strong strong_ID_fair --dd dd_ID_fair --hsf hsf_concat_fair   # common-protocol runs

Fluxes at the 23,600 cell centroids of the 16x mesh:
  reference            q = −T ∇h_FEM          (T = exp of the GP-mean ln T used by fem_reference.py,
                                               ∇h_FEM from the P2 solution data/fem_ref_1e-06.npz)
  strong-form, DD      q̂ = −T̂ ∇ĥ             (T̂ = exp(ŷ), the frozen ln T network every PINN uses)
  HSF-PINN             q̂ = curl ψ̂            (the mass-conserving flux, = T_ref u_scale curl ψ̂_n);
                       −T̂ ∇ĥ is also reported
Errors (printed and saved to figures/case3_flux.json):
  on 32 x 4096 uniform points (the sampler and weights of the energy norms in case3_analysis.py;
  reference flux −T̂ ∇h_FEM):
    rel. L2       (Σ |q̂ − q|² / Σ |q|²)^1/2
    energy norm   (Σ |q̂ − q|²/T̂ / Σ |q|²/T̂)^1/2
  at the cell centroids, area-weighted, reference −T ∇h_FEM with the GP T (as in the figure);
  plus the share of the squared flux error in the 10 % highest-T cells.
Figure: figures/case3_flux_errors.{pdf,png} — the 2 x 2 layout of case3_head: (a) reference |q|, (b)–(d) flux-error
magnitude |q̂ − q| of the strong-form, domain-decomposed and HSF (curl ψ̂) PINNs, all normalised by the RMS reference
flux magnitude q_rms on log colour scales ((b)–(d) share one scale).
--figure-only redraws the figure from the cached fluxes (results/case3_flux.npz) without the networks or the
uniform-point errors (case3_flux.json is left as it is).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import colors
from matplotlib.collections import PolyCollection

from darcy import PinnDarcy2D
from gp_field import load_gp
from neural_networks import make_multiscale_net
from training_utils import DATA, MESH_FILE, RESULTS, head_norm_params, load_case3_mesh
from transmissivity import load_logT_net

FIG = Path("figures")
FEM_FILE = DATA / "fem_ref_1e-06.npz"
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                     "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
                     "xtick.labelsize": 9, "ytick.labelsize": 9})


# --------------------------------------------------------------------------- reference
_FEM = {}


def fem_gradient(xy):
    """∇h of the P2-FEM reference at points xy (N, 2)."""
    from matplotlib.tri import Triangulation
    from skfem import Basis, ElementTriP2, MeshTri
    if not _FEM:
        F = np.load(FEM_FILE)
        fm = MeshTri(F["p"], F["t"])
        _FEM.update(F=F, fm=fm, fb=Basis(fm, ElementTriP2(), intorder=2),
                    finder=Triangulation(fm.p[0], fm.p[1], fm.t.T).get_trifinder())
    F, fm, fb = _FEM["F"], _FEM["fm"], _FEM["fb"]
    e = _FEM["finder"](xy[:, 0], xy[:, 1])
    if (e < 0).any():
        raise RuntimeError(f"{(e < 0).sum()} points outside the FEM triangulation")
    v = fm.p[:, fm.t[:, e]]
    J = np.stack([v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]], -1).transpose(1, 0, 2)    # (N, 2, 2)
    ref = np.linalg.solve(J, (xy - v[:, 0].T)[..., None])[..., 0].T
    Ji = np.linalg.inv(J)
    g = np.zeros((len(xy), 2))
    for i in range(fb.elem.doflocs.shape[0]):
        _, d = fb.elem.lbasis(ref, i)
        g += np.einsum("nij,in->nj", Ji, d) * F["u"][fb.element_dofs[i, e]][:, None]
    return g


# --------------------------------------------------------------------------- PINN heads
def grad_of(fn, xy, chunk=4096):
    out = []
    for i in range(0, len(xy), chunk):
        x = xy[i:i + chunk].detach().requires_grad_(True)
        u = fn(x)
        out.append(torch.autograd.grad(u.sum(), x)[0].detach())
    return torch.cat(out).double().numpy()


def strong_grad(mesh, lnT_net, npar, path):
    """xy (torch) -> ∇ĥ (numpy, physical) of the strong-form PINN."""
    unet = make_multiscale_net("concat", None)
    unet.load_state_dict(torch.load(path, map_location="cpu"))
    model = PinnDarcy2D(lnT_net, unet, {"lambda_res": 1.0, "lambda_dirichlet": 1.0, "lambda_neumann": 1.0},
                        mesh, npar)
    return lambda xy: grad_of(model.u, xy) * npar["u_scale"]


def dd_grad(mesh, lnT_net, npar, path):
    """Head gradient of the domain-decomposed PINN (block partition rebuilt exactly as in train_dd.py)."""
    sd = torch.load(path, map_location="cpu", weights_only=False)
    NX, NY = int(sd.get("nx", 3)), int(sd.get("ny", 3))
    xmin, xmax, ymin, ymax = [float(v) for v in mesh.bbox]

    def block_raw(p):
        gx = ((p[:, 0] - xmin) / (xmax - xmin) * NX).floor().long().clamp(0, NX - 1)
        gy = ((p[:, 1] - ymin) / (ymax - ymin) * NY).floor().long().clamp(0, NY - 1)
        return gx * NY + gy

    dense = mesh.sample_interior(400000, seed=12345)
    cnt = torch.bincount(block_raw(dense), minlength=NX * NY)
    big = torch.where(cnt.double() / cnt.sum() >= 0.02)[0]
    remap = torch.full((NX * NY,), -1, dtype=torch.long)
    remap[big] = torch.arange(len(big))
    ctr = lambda b: torch.stack([b // NY, b % NY], -1).double()
    for b in torch.where((cnt > 0) & (remap < 0))[0]:
        remap[b] = remap[big[((ctr(big) - ctr(b)) ** 2).sum(1).argmin()]]
    if not torch.equal(big, torch.as_tensor(sd["active"]).long()):
        raise RuntimeError("rebuilt DD blocks differ from the saved run")
    nets = torch.nn.ModuleList([make_multiscale_net("concat", None) for _ in range(len(big))])
    nets.load_state_dict(sd["nets"])
    base = PinnDarcy2D(lnT_net, nets[0], {"lambda_res": 1.0, "lambda_dirichlet": 1.0, "lambda_neumann": 1.0},
                       mesh, npar)

    def u(x):
        sid = remap[block_raw(x.detach())]
        xn = base.normalize(x)
        out = x.new_zeros(x.shape[0], 1)
        for k in range(len(big)):
            m = torch.where(sid == k)[0]
            if len(m):
                out = out.index_put((m,), nets[k](xn[m]))
        return out

    return lambda xy: grad_of(u, xy) * npar["u_scale"]


def hsf_model(mesh, path):
    from hsf import HSFDarcy2D
    from ritz import DirichletLift, RitzDarcy2D
    lnT32, y_min, y_scale = load_logT_net(mesh)
    npar = head_norm_params(mesh) | {"y_min": y_min, "y_scale": y_scale}
    T_ref = float(np.exp(np.median(mesh.cells.log_T.numpy())))
    sd = torch.load(path, map_location="cpu", weights_only=False)
    arch = sd.get("head_arch", "add")                       # older HSF runs: additive networks
    unet, psinet = make_multiscale_net(arch), make_multiscale_net(arch)
    unet.load_state_dict(sd["unet"]); psinet.load_state_dict(sd["psinet"])
    ritz = RitzDarcy2D(unet, lnT32, mesh, npar, DirichletLift(mesh, ell=0.1), T_ref)
    hsf = HSFDarcy2D(ritz, psinet, mesh)
    with torch.no_grad():
        hsf.c.copy_(sd["c"])
    return ritz, hsf, T_ref * npar["u_scale"]


def hsf_fluxes(ritz, hsf, scale, xy):
    """(−T̂ ∇ĥ, curl ψ̂) of the HSF-PINN in physical units at points xy (numpy)."""
    qh, qp = [], []
    for i in range(0, len(xy), 4096):
        b = {"xy": torch.as_tensor(xy[i:i + 4096], dtype=torch.float64)}
        G, gG, phi, gphi = ritz.lift.values_and_grads(b["xy"], ritz.u_min, ritz.u_scale)
        b.update(G=G, gG=gG, phi=phi, gphi=gphi, T=ritz.T_tilde(b["xy"].float()).double())
        b = hsf.batch_fields(b)
        gu = ritz.grad_u_n(b["xy"].float(), b["G"], b["gG"], b["phi"], b["gphi"]).detach().double()
        gp = hsf.grad_psi(b).detach().double()
        T = b["T"].reshape(-1, 1)
        qh.append((-T * gu).numpy()); qp.append(torch.stack([gp[:, 1], -gp[:, 0]], -1).numpy())
    return np.concatenate(qh) * scale, np.concatenate(qp) * scale


def mc_errors(mesh, lnT_net, y_min, y_scale, grads, ritz, hsf, scale, n_batches=32):
    """Relative L2 and energy-norm flux errors on n_batches x 4096 uniform points, drawn by the same
    sampler (ritz.FreshSampler, seed 777) as the energy norms of case3_analysis.py; reference flux
    −T̂ ∇h_FEM and weights 1/T̂, as there."""
    from ritz import FreshSampler
    smp = FreshSampler(ritz, mesh, seed=777)
    keys = list(grads) + ["q_hsf_psi", "q_hsf_h"]
    s = {k: [0.0, 0.0] for k in keys}
    n2 = nE = 0.0
    for _ in range(n_batches):
        xy = smp.batch(4096)["xy"].double().numpy()
        with torch.no_grad():
            T = np.exp(lnT_net.logT(torch.as_tensor(xy, dtype=torch.float32)).reshape(-1).double().numpy()
                       * y_scale + y_min)
        q = -T[:, None] * fem_gradient(xy)
        qh, qp = hsf_fluxes(ritz, hsf, scale, xy)
        pred = {k: -T[:, None] * f(torch.as_tensor(xy, dtype=torch.float32)) for k, f in grads.items()}
        pred |= dict(q_hsf_psi=qp, q_hsf_h=qh)
        for k in keys:
            d2 = ((pred[k] - q) ** 2).sum(1)
            s[k][0] += d2.sum(); s[k][1] += (d2 / T).sum()
        n2 += (q ** 2).sum(); nE += ((q ** 2).sum(1) / T).sum()
    return {k: dict(rel_l2=float(np.sqrt(a / n2)), rel_energy=float(np.sqrt(b / nE))) for k, (a, b) in s.items()}


# --------------------------------------------------------------------------- figure
def panel(fig, ax, P, vals, norm, cmap, title):
    pc = PolyCollection(P, array=vals, cmap=cmap, norm=norm, edgecolor="face", linewidth=0.05)
    ax.add_collection(pc); ax.autoscale_view(); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left", pad=3)
    return pc


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--strong", default="strong_ID")
    ap.add_argument("--dd", default="dd_ID")
    ap.add_argument("--hsf", default="hsf", help="HSF-PINN run (net_<hsf>.pth), e.g. hsf_concat_fair")
    ap.add_argument("--figure-only", action="store_true", help="redraw the figure from results/case3_flux.npz")
    args = ap.parse_args()
    runs = Path(args.results)
    FIG.mkdir(exist_ok=True)
    tags = (args.strong, args.dd, args.hsf)        # the default runs keep the old cache name
    cache = runs / ("case3_flux.npz" if tags == ("strong_ID", "dd_ID", "hsf") else f"case3_flux_{'_'.join(tags)}.npz")

    mesh64 = load_case3_mesh(dtype=torch.float64)
    xy = mesh64.cells.centroids.numpy().astype(float)
    area = mesh64.cells.volumes.numpy().astype(float).reshape(-1)
    if args.figure_only:
        if not cache.exists():
            raise SystemExit(f"{cache} missing; run without --figure-only first")
        draw(mesh64, area, dict(np.load(cache)))
        return
    gp = load_gp(DATA / f"{MESH_FILE[0]}_{MESH_FILE[1]}.h5")
    mesh = load_case3_mesh(dtype=torch.float32)
    lnT_net, y_min, y_scale = load_logT_net(mesh)
    npar = head_norm_params(mesh) | {"y_min": y_min, "y_scale": y_scale}
    grads = dict(q_strong=strong_grad(mesh, lnT_net, npar, runs / f"net_{args.strong}.pth"),
                 q_dd=dd_grad(mesh, lnT_net, npar, runs / f"net_{args.dd}.pth"))
    ritz, hsf, scale = hsf_model(mesh, runs / f"net_{args.hsf}.pth")
    if cache.exists():
        Z = dict(np.load(cache))
    else:
        xt = torch.as_tensor(xy, dtype=torch.float32)
        with torch.no_grad():
            T_hat = np.exp(lnT_net.logT(xt).reshape(-1).double().numpy() * y_scale + y_min)
        T_gp = np.exp(gp.value(xy))
        gF = fem_gradient(xy)
        q_hsf_h, q_hsf_psi = hsf_fluxes(ritz, hsf, scale, xy)
        Z = dict(q_ref=-T_gp[:, None] * gF, q_ref_That=-T_hat[:, None] * gF, T_gp=T_gp, T_hat=T_hat,
                 q_hsf_h=q_hsf_h, q_hsf_psi=q_hsf_psi,
                 **{k: -T_hat[:, None] * f(xt) for k, f in grads.items()})
        np.savez(cache, **Z)
    mc = mc_errors(mesh, lnT_net, y_min, y_scale, grads, ritz, hsf, scale)
    for k, v in mc.items():
        print(f"{k:18s} flux error (131,072 uniform points): rel. L2 {v['rel_l2']:.3e}, rel. energy norm {v['rel_energy']:.3e}")

    q = Z["q_ref"]
    nq = (area * (q ** 2).sum(1)).sum()
    nqE = (area * (q ** 2).sum(1) / Z["T_gp"]).sum()
    rel = lambda p: float(np.sqrt((area * ((p - q) ** 2).sum(1)).sum() / nq))
    relE = lambda p: float(np.sqrt((area * ((p - q) ** 2).sum(1) / Z["T_gp"]).sum() / nqE))
    cen = {k: dict(rel_l2=rel(Z[k]), rel_energy=relE(Z[k])) for k in ("q_strong", "q_dd", "q_hsf_psi", "q_hsf_h")}
    cen["ln_T_network_only"] = dict(rel_l2=rel(Z["q_ref_That"]), rel_energy=relE(Z["q_ref_That"]))
    for k, v in cen.items():
        print(f"{k:18s} flux error (cell centroids, GP T): rel. L2 {v['rel_l2']:.3e}, rel. energy norm {v['rel_energy']:.3e}")
    hiT = Z["T_gp"] > np.percentile(Z["T_gp"], 90)
    share = {k: float((area * ((Z[k] - q) ** 2).sum(1))[hiT].sum() / (area * ((Z[k] - q) ** 2).sum(1)).sum())
             for k in ("q_strong", "q_dd", "q_hsf_psi")}
    ratio = {k: float(np.sqrt((Z[k][hiT] ** 2).sum(1).mean() / (q[hiT] ** 2).sum(1).mean()))
             for k in ("q_strong", "q_dd", "q_hsf_psi")}
    print("share of the squared flux error in the 10% highest-T cells:", {k: round(v, 2) for k, v in share.items()})
    print("RMS |q_hat| / RMS |q| in those cells:", {k: round(v, 2) for k, v in ratio.items()})
    (FIG / "case3_flux.json").write_text(json.dumps(dict(uniform_points=mc, centroids=cen, high_T_error_share=share,
                                                         high_T_magnitude_ratio=ratio), indent=1))

    draw(mesh64, area, Z)


def draw(mesh64, area, Z):
    """(a) reference |q|; (b)–(d) |q̂ − q| of the strong-form, DD and HSF PINNs; 2 x 2 like case3_head."""
    from case3_plots import cell_polygons, colorbar, draw_map, grid_2x2, map_aspect
    q = Z["q_ref"]
    q_rms = float(np.sqrt((area * (q ** 2).sum(1)).sum() / area.sum()))
    mag = lambda p: np.linalg.norm(p, axis=1) / q_rms
    P = cell_polygons(mesh64)
    preds = [("strong-form PINN", Z["q_strong"]), ("domain decomposition", Z["q_dd"]),
             ("HSF-PINN, " + r"$\mathrm{curl}\,\hat\psi$", Z["q_hsf_psi"])]
    m_ref = mag(q)
    lo, hi = np.percentile(m_ref, 0.5), m_ref.max()
    errs = [mag(p - q) for _, p in preds]
    e_hi = max(e.max() for e in errs)
    norm_e = colors.LogNorm(vmin=e_hi * 1e-4, vmax=e_hi)

    fig_w, fig_h, L = grid_2x2(map_aspect(mesh64))
    fig = plt.figure(figsize=(fig_w, fig_h))
    _, pc = draw_map(fig, L["a"][0], P, np.clip(m_ref, lo, None), "viridis", norm=colors.LogNorm(vmin=lo, vmax=hi),
                     title="(a) reference flux (P2-FEM)")
    colorbar(fig, L["a"][1], pc, r"$|\mathbf{q}|/q_{\mathrm{rms}}$")
    for slot, (title, _), e in zip("bcd", preds, errs):
        _, pc = draw_map(fig, L[slot][0], P, np.clip(e, e_hi * 1e-4, None), "magma", norm=norm_e,
                         title=f"({slot}) {title}")
        if slot in "bd":                                     # one error scale: colorbar at the end of each row
            colorbar(fig, L[slot][1], pc, r"$|\hat{\mathbf{q}}-\mathbf{q}|/q_{\mathrm{rms}}$")
    fig.savefig(FIG / "case3_flux_errors.png", dpi=300)
    fig.savefig(FIG / "case3_flux_errors.pdf")
    plt.close(fig)
    print(f"q_rms = {q_rms:.4g}; wrote {FIG / 'case3_flux_errors.pdf'}")


if __name__ == "__main__":
    main()

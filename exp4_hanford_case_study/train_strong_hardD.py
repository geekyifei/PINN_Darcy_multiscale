"""
train_strong_hardD.py — strong-form PINN for Case 3 with the Dirichlet condition imposed exactly (frozen ŷ).

Trial head (normalised, u_n = (u - u_min)/u_scale):

    u_n = G + φ_D N(x)

with the Dirichlet lift G and the boundary-vanishing function φ_D = ℓ tanh(d_D/ℓ) of the HSF-PINN
(ritz.DirichletLift, ℓ = 0.1), so u = u_D on Γ_D for any network N.  The Neumann condition stays a penalty:

  PDE:      Δu_n + y_scale ∇y_n·∇u_n = 0             at --n-colloc fresh interior points every step
  Neumann:  ∇u_n·n − Q_f/(|f| T u_scale) = 0          at the 768 Neumann edge midpoints

Δu_n = ΔG + N Δφ + 2 ∇φ·∇N + φ ΔN: G, φ and their first and second derivatives are evaluated in closed form
in float64 (lift_fields below, checked against autograd by --check-lift); ∇N and ΔN by autograd.  The PDE and
Neumann terms are balanced with inverse-Dirichlet weights (--weights ID, as the soft-BC strong-form run),
updated every 100 steps.  Training follows the common protocol of fair.py: new interior points and one new random
point on every Neumann edge at every step, and the gradient norm clipped at --clip (2) x the median of the last 100.

Head network: multi-scale learnable Fourier network, branches concatenated (as train_strongform.py).
Adam (β = 0.9, 0.999), lr --lr decaying exponentially to --lr-final over --steps steps (default 1e-3 → 1e-5
over 50,000 steps, i.e. × 0.99990790 per step).

  python train_strong_hardD.py --device cuda                 # results/result_strong_hardD_ID_fair.npz
  python train_strong_hardD.py --device cpu --steps 200      # quick test (tag ..._s200_fair)
  python train_strong_hardD.py --check-lift                  # closed-form vs autograd lift derivatives

Saves a checkpoint every 1000 steps (results/ckpt_<tag>.pt) and resumes from it after an interruption
(exactly: the collocation points depend only on the step).  Writes results/result_<tag>.npz (head at the
16x centroids as u_pred, metrics against the TPFA and P2-FEM heads, training log) and results/net_<tag>.pth.
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from adaptive_weights import AdaptiveLossWeights
from fair import FAIR, BoundarySampler, MedianClipper
from metrics import format_head_metrics, head_metrics
from neural_networks import make_multiscale_net
from ritz import DirichletLift
from training_utils import (bbox_normalize, common_args, head_norm_params, load_case3_mesh, load_fem_ref,
                            param_groups, pick_device, register_bbox, results_dir, set_seed)
from transmissivity import load_logT_net

TERMS = ("pde", "neumann")


# --------------------------------------------------------------------------- lift with second derivatives
def lift_fields(lift: DirichletLift, xy, u_min: float, u_scale: float, device=None):
    """G_n, ∇G_n, ΔG_n, φ, ∇φ, Δφ at xy (N, 2), float64, in closed form.

    G = Σ w_s g_s / Σ w_s with w_s = 1/d_s², d_s the distance to Dirichlet edge s and g_s the data at the
    closest point of s (linear along the edge).  On the part of the plane whose closest point is inside the
    edge, Δd_s² = 2 and Δt = 0; where it is an end point, Δd_s² = 4 and g_s is constant.
    φ = ℓ tanh(d/ℓ) with d = min_s d_s:  Δd = 0 (edge interior) or 1/d (end point), |∇d| = 1.
    (d and the region switches are not smooth on measure-zero sets; the formulas hold almost everywhere.)"""
    device = device or torch.device("cpu")
    xy = torch.as_tensor(xy, dtype=torch.float64, device=device)
    a, b = lift.a.to(device), lift.b.to(device)
    ga, dg = lift.ga.to(device), (lift.gb - lift.ga).to(device)
    ab = b - a
    ab2 = (ab * ab).sum(-1)
    ell = lift.ell
    out = [[] for _ in range(6)]
    for i in range(0, len(xy), lift.chunk):
        x = xy[i:i + lift.chunk]
        ap = x[:, None, :] - a[None]
        t_raw = (ap * ab[None]).sum(-1) / ab2[None]
        inside = ((t_raw > 0) & (t_raw < 1)).to(x.dtype)
        t = t_raw.clamp(0.0, 1.0)
        r = ap - t[..., None] * ab[None]                       # x − closest point
        d2 = (r * r).sum(-1)
        lap_d2 = 4.0 - 2.0 * inside                            # 2 (edge interior) or 4 (end point)
        w = 1.0 / (d2 + 1e-14)
        gw = -2.0 * (w * w)[..., None] * r                     # ∇w = −w² ∇d², ∇d² = 2r
        lw = 8.0 * w ** 3 * d2 - w * w * lap_d2                # Δw = 2w³|∇d²|² − w² Δd²
        g = ga[None] + t * dg[None]
        gg = (inside * dg[None] / ab2[None])[..., None] * ab[None]   # ∇g = dg ∇t (Δg = 0)
        S, A = w.sum(1), (w * g).sum(1)
        gS, gA = gw.sum(1), (gw * g[..., None] + w[..., None] * gg).sum(1)
        lS = lw.sum(1)
        lA = (lw * g + 2.0 * (gw * gg).sum(-1)).sum(1)
        G = A / S
        gG = (gA - G[:, None] * gS) / S[:, None]
        lG = (lA - G * lS - 2.0 * (gG * gS).sum(-1)) / S
        k = d2.argmin(1)
        rows = torch.arange(len(x), device=device)
        dmin = torch.sqrt(d2[rows, k] + 1e-20)
        rk = r[rows, k]
        th = torch.tanh(dmin / ell)
        sech2 = 1.0 - th * th
        phi = ell * th
        gphi = (sech2 / dmin)[:, None] * rk
        lap_d = (1.0 - inside[rows, k]) / dmin                 # Δd: 0 or 1/d
        lphi = sech2 * lap_d - (2.0 / ell) * th * sech2
        for o, v in zip(out, ((G - u_min) / u_scale, gG / u_scale, lG / u_scale, phi, gphi, lphi)):
            o.append(v)
    return [torch.cat(o) for o in out]


def check_lift(lift, mesh, u_min, u_scale, n=256, seed=3):
    """Compare the closed-form derivatives with autograd (float64) at random interior points."""
    xy = mesh.sample_interior(n, seed=seed).double()
    G, gG, lG, phi, gphi, lphi = lift_fields(lift, xy, u_min, u_scale)
    a, b, ga, dg, ell = lift.a, lift.b, lift.ga, lift.gb - lift.ga, lift.ell
    ab = b - a; ab2 = (ab * ab).sum(-1)

    def fields(x):
        ap = x[:, None, :] - a[None]
        t = ((ap * ab[None]).sum(-1) / ab2[None]).clamp(0.0, 1.0)
        r = ap - t[..., None] * ab[None]
        d2 = (r * r).sum(-1)
        w = 1.0 / (d2 + 1e-14)
        Gx = ((w * (ga[None] + t * dg[None])).sum(1) / w.sum(1) - u_min) / u_scale
        return Gx, ell * torch.tanh(torch.sqrt(d2.min(1).values + 1e-20) / ell)

    x = xy.clone().requires_grad_(True)
    rel = {}
    for name, (f, gref, lref) in {"G": (0, gG, lG), "phi": (1, gphi, lphi)}.items():
        v = fields(x)[f]
        gr = torch.autograd.grad(v.sum(), x, create_graph=True)[0]
        lap = sum(torch.autograd.grad(gr[:, j].sum(), x, retain_graph=True)[0][:, j] for j in range(2))
        rel[name] = (float((gr - gref).norm() / gr.norm()), float((lap - lref).norm() / lap.norm()))
    return rel


# --------------------------------------------------------------------------- model
class HardDirichletStrong(nn.Module):
    def __init__(self, logTnet, unet, mesh, norm_params, lift: DirichletLift, lift_device):
        super().__init__()
        self.logTnet, self.unet, self.lift, self.lift_device = logTnet, unet, lift, lift_device
        register_bbox(self, mesh.bbox)
        for k in ("u_min", "u_scale", "y_min", "y_scale"):
            self.register_buffer(k, torch.tensor(float(norm_params[k])))
        for p in self.logTnet.parameters():
            p.requires_grad_(False)
        self.logTnet.eval()

    def N(self, xy):
        return self.unet(bbox_normalize(self, xy)).reshape(-1)

    def fields(self, xy):
        """Lift fields at xy, cast to the network dtype and device."""
        dev, dt = xy.device, xy.dtype
        f = lift_fields(self.lift, xy, float(self.u_min), float(self.u_scale), self.lift_device)
        return [v.to(dev, dt) for v in f]

    def u_n(self, xy, f=None):
        G, _, _, phi, _, _ = f if f is not None else self.fields(xy)
        return G + phi * self.N(xy)

    @torch.no_grad()
    def u_physical(self, xy, chunk=8192):
        return torch.cat([self.u_n(xy[i:i + chunk]) for i in range(0, len(xy), chunk)]) * self.u_scale + self.u_min

    def grads(self, xy, f, second=True):
        """∇u_n and (if second) Δu_n at xy, given the lift fields f."""
        G, gG, lG, phi, gphi, lphi = f
        x = xy.detach().requires_grad_(True)
        Nv = self.N(x)
        gN = torch.autograd.grad(Nv.sum(), x, create_graph=True)[0]
        gu = gG + Nv[:, None] * gphi + phi[:, None] * gN
        if not second:
            return gu, None
        lapN = sum(torch.autograd.grad(gN[:, j].sum(), x, create_graph=True)[0][:, j] for j in range(2))
        lap = lG + Nv * lphi + 2.0 * (gphi * gN).sum(-1) + phi * lapN
        return gu, lap

    def pde_residual(self, xy, f):
        gu, lap = self.grads(xy, f)
        gy = self.logTnet.grad_logT(xy).detach()
        return lap + self.y_scale * (gy * gu).sum(-1)

    def T(self, xy):
        with torch.no_grad():
            return torch.exp(self.logTnet.logT(xy).reshape(-1) * self.y_scale + self.y_min)

    def neumann_residual(self, neu):
        gu, _ = self.grads(neu["xy"], neu["f"], second=False)
        return (gu * neu["n"]).sum(-1) - neu["q"] / (neu["T"] * self.u_scale)


# --------------------------------------------------------------------------- main
def main():
    p = common_args(argparse.ArgumentParser(description=__doc__.split("\n")[1]))
    p.add_argument("--n-colloc", type=int, default=4096, help="interior points per step (redrawn every step)")
    p.add_argument("--steps", type=int, default=50000, help="Adam steps")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-final", type=float, default=1e-5, help="learning rate at the last step (exponential)")
    p.add_argument("--weights", default="ID", help="PDE/Neumann loss weights: ID | MA | none")
    p.add_argument("--ell", type=float, default=0.1, help="saturation length of φ_D = ℓ tanh(d/ℓ)")
    p.add_argument("--ckpt-every", type=int, default=1000)
    p.add_argument("--clip", type=float, default=FAIR["clip"], help="clipping factor (0: off)")
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    p.add_argument("--check-lift", action="store_true", help="check the lift derivatives against autograd and exit")
    args = p.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    set_seed(args.seed)
    DEVICE, DTYPE = pick_device(args.device), torch.float32
    lift_device = DEVICE if DEVICE.type == "cuda" else torch.device("cpu")   # float64: not on MPS
    OUT = results_dir()
    TAG = ("strong_hardD" + (f"_{args.weights}" if args.weights != "none" else "")
           + (f"_n{args.n_colloc}" if args.n_colloc != 4096 else "") + (f"_s{args.steps}" if args.steps != 50000 else "")
           + (f"_lr{args.lr:g}-{args.lr_final:g}" if (args.lr, args.lr_final) != (1e-3, 1e-5) else "")
           + (f"_ell{args.ell:g}" if args.ell != 0.1 else "") + (f"_seed{args.seed}" if args.seed else "")
           + "_fair" + (f"_clip{args.clip:g}" if args.clip != FAIR["clip"] else ""))

    def log(m):
        print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

    mesh = load_case3_mesh(device=DEVICE, dtype=DTYPE)
    mesh64 = load_case3_mesh(dtype=torch.float64)
    lnT_net, y_min, y_scale = load_logT_net(mesh, device=DEVICE)
    npar = head_norm_params(mesh) | {"y_min": y_min, "y_scale": y_scale}
    lift = DirichletLift(mesh64, ell=args.ell)
    if args.check_lift:
        for k, (eg, el) in check_lift(lift, mesh64, npar["u_min"], npar["u_scale"]).items():
            log(f"{k}: closed form vs autograd, rel. error of gradient {eg:.1e}, of Laplacian {el:.1e}")
        return
    unet = make_multiscale_net("concat", None, device=DEVICE, dtype=DTYPE)
    model = HardDirichletStrong(lnT_net, unet, mesh, npar, lift, lift_device).to(DEVICE)

    bsampler = BoundarySampler(mesh, DEVICE, DTYPE, seed=args.seed)

    def neumann_points(nb):
        """Neumann points with the lift fields and T there."""
        out = dict(xy=nb["xy"].to(DEVICE, DTYPE), n=nb["nxny"].to(DEVICE, DTYPE),
                   q=(nb["value"].reshape(-1) / nb["length"].reshape(-1)).to(DEVICE, DTYPE))
        out["f"] = model.fields(out["xy"])
        out["T"] = model.T(out["xy"])
        return out

    neu = neumann_points(mesh.sample_boundary("neumann"))                      # edge midpoints, for the final report
    xy_ref, u_ref = mesh.cells.centroids, mesh.cells.u
    n_par = sum(q.numel() for q in unet.parameters() if q.requires_grad)
    log(f"[{TAG}] device {DEVICE} (lift on {lift_device}), params {n_par}, {args.n_colloc} fresh interior points "
        f"per step, one new point on each of the {len(neu['xy'])} Neumann edges per step, Dirichlet exact, "
        f"{args.steps} steps, lr {args.lr:g} -> {args.lr_final:g} (exponential), clip {args.clip:g} x median")

    adam = torch.optim.Adam(param_groups(unet, args.lr), lr=args.lr, betas=(0.9, 0.999), eps=1e-7)
    sched = torch.optim.lr_scheduler.ExponentialLR(adam, gamma=(args.lr_final / args.lr) ** (1.0 / args.steps))
    aw = AdaptiveLossWeights(list(TERMS), mode=args.weights, ref_name="pde", update_every=100, alpha=0.9,
                             device=DEVICE)
    adaptive_on = args.weights != "none"
    clipper = MedianClipper(unet.parameters(), args.clip)
    logs = {k: [] for k in ("epoch", "total", *TERMS, "test_rmse_m", "lr", "secs")}
    logs["lambdas"] = []
    ckpt = OUT / f"ckpt_{TAG}.pt"
    start, since = 0, time.time()
    if ckpt.exists():
        ck = torch.load(ckpt, weights_only=False, map_location=DEVICE)
        unet.load_state_dict(ck["unet"]); adam.load_state_dict(ck["adam"]); sched.load_state_dict(ck["sched"])
        aw.lambdas.update(ck["lambdas"])
        clipper.load_state_dict(ck.get("clip", {}))
        logs, start = ck["logs"], ck["epoch"]
        since -= ck["secs"]
        log(f"resumed from step {start}")

    f_ref = model.fields(xy_ref)                                              # lift at the centroids, fixed

    def rmse():
        with torch.no_grad():
            u = model.u_n(xy_ref, f_ref) * model.u_scale + model.u_min
        return float((u - u_ref.to(DTYPE)).pow(2).mean().sqrt())

    for ep in range(start, args.steps):
        if ep % args.ckpt_every == 0 and ep > start:
            torch.save({"unet": unet.state_dict(), "adam": adam.state_dict(), "sched": sched.state_dict(),
                        "lambdas": dict(aw.lambdas), "logs": logs, "epoch": ep, "secs": time.time() - since,
                        "clip": clipper.state_dict()}, ckpt)
        xy = mesh.sample_interior(args.n_colloc, seed=1000 + ep)               # fresh points every step
        f = model.fields(xy)
        neu_ep = neumann_points(bsampler(ep)[1])                                # new point on every Neumann edge
        adam.zero_grad(set_to_none=True)
        losses = {"pde": model.pde_residual(xy, f).pow(2).mean(),
                  "neumann": model.neumann_residual(neu_ep).pow(2).mean()}
        if adaptive_on and aw.should_update(ep):
            aw.update(model, losses=losses, step=ep)
        loss = aw.weighted_sum(losses) if adaptive_on else sum(losses.values())
        loss.backward()
        clipper()
        adam.step()
        sched.step()
        if ep % 100 == 0 or ep == args.steps - 1:
            logs["epoch"].append(ep); logs["total"].append(float(loss))
            for k in TERMS:
                logs[k].append(float(losses[k]))
            logs["test_rmse_m"].append(rmse()); logs["lr"].append(adam.param_groups[0]["lr"])
            logs["secs"].append(time.time() - since)
            logs["lambdas"].append(aw.state_dict_for_logging())
            if ep % 1000 == 0 or ep == args.steps - 1:
                el = time.time() - since
                rate = el / max(ep + 1 - start, 1) if ep > start else float("nan")
                lam = " ".join(f"{k}={v:.3g}" for k, v in logs["lambdas"][-1].items())
                log(f"step {ep:6d} total={float(loss):.3e} pde={float(losses['pde']):.3e} "
                    f"neumann={float(losses['neumann']):.3e} head RMS {logs['test_rmse_m'][-1]:.3f} m "
                    f"lr {logs['lr'][-1]:.2e} lam {lam} clipped {clipper.n_clip} ({el:.0f}s, {rate:.3f} s/step)")
                clipper.n_clip = 0

    el = time.time() - since
    model.eval()
    with torch.no_grad():
        u_pred = (model.u_n(xy_ref, f_ref) * model.u_scale + model.u_min).double().cpu().numpy()
    m, m_f = head_metrics(u_pred, u_ref.cpu().numpy()), head_metrics(u_pred, load_fem_ref())

    def res_rms(pts):
        r = []
        for i in range(0, len(pts), 2048):
            q = pts[i:i + 2048]
            r.append(model.pde_residual(q, model.fields(q)).detach())
        return float(torch.cat(r).pow(2).mean().sqrt())

    log(f"Adam: {el / 3600:.2f} h ({el / max(args.steps - start, 1):.3f} s/step over this session)")
    log(f"PDE residual RMS at fresh points {res_rms(mesh.sample_interior(8192, seed=7)):.2f}; "
        f"Neumann residual RMS at the edge midpoints {float(model.neumann_residual(neu).detach().pow(2).mean().sqrt()):.3e}")
    log(f"[{TAG}] vs TPFA-16x: " + format_head_metrics(m))
    log(f"[{TAG}] vs P2-FEM:   " + format_head_metrics(m_f))
    torch.save({k: v.detach().cpu() for k, v in unet.state_dict().items()}, OUT / f"net_{TAG}.pth")
    lam = logs.pop("lambdas")
    np.savez(OUT / f"result_{TAG}.npz", u_pred=u_pred, **{f"ref_{k}": v for k, v in m.items()},
             **{f"fem_{k}": v for k, v in m_f.items()}, **{f"log_{k}": np.asarray(v) for k, v in logs.items()},
             **{f"log_lambda_{k}": np.array([d[k] for d in lam]) for k in lam[0]})
    ckpt.unlink(missing_ok=True)
    log("saved.")


if __name__ == "__main__":
    main()

"""
train_dd.py — mesh-free domain-decomposed strong-form PINN for Case 3 (cPINN-type).

The bounding box is split into an nx x ny grid of blocks; every block that
contains part of the domain gets its own head network (same architecture as the
single-network strong-form PINN).  A point is evaluated by the network of the
block it lies in.  Loss (normalised as in darcy.py):

    pde        mean of (Lap u_k + y_scale grad y_n . grad u_k)^2   at fresh interior points
    dirichlet  mean of (u_k - u_D)^2                                at Dirichlet edge midpoints
    neumann    mean of (grad u_k . n - q / (T u_scale))^2            at Neumann edge midpoints
    iface_u    mean of (u_a - u_b)^2                                 at interface points
    iface_q    mean of ((grad u_a - grad u_b) . n)^2                 at interface points

(T is continuous, so flux continuity T grad u . n reduces to continuity of the
normal head gradient.)  Weights: the same adaptive scheme as train_strongform.py
(MA with the PDE term as reference, updated every 100 epochs).  Adam, lr 1e-3,
StepLR (x0.5 every epochs/3), fresh interior points every epoch — the settings of
the single-network run, so the decomposition is the only change.  With 3 x 3 blocks,
blocks holding less than 2% of the domain are merged into the nearest larger block,
which leaves 6 subdomain networks.

  python train_dd.py --device cuda                              # MA weights (legacy)
  python train_dd.py --device cuda --weights ID                 # results/result_dd_ID.npz (manuscript)
  python train_dd.py --device cuda --protocol fair              # results/result_dd_ID_fair.npz

--protocol fair (fair.py): inverse-Dirichlet weights, 50,000 steps, lr 1e-3 -> 1e-5 exponential, gradient norm
clipped at 2 x the median of the last 100 norms, new random points on every Dirichlet and Neumann edge every step
(piecewise-linear Dirichlet data), besides the new interior and interface points.

Saves a checkpoint every 1000 steps (results/ckpt_<tag>.pt) and resumes from it after
an interruption.  Writes results/result_<tag>.npz (head at the 16x centroids, training
history, block layout) and results/net_<tag>.pth.
"""
import argparse
import time

import numpy as np
import torch

from adaptive_weights import AdaptiveLossWeights
from darcy import PinnDarcy2D
from fair import FAIR, BoundarySampler, MedianClipper, exp_scheduler
from metrics import format_head_metrics, head_metrics
from neural_networks import make_multiscale_net
from training_utils import (common_args, head_norm_params, load_case3_mesh, load_fem_ref, param_groups, pick_device,
                            results_dir, set_seed)
from transmissivity import load_logT_net

p = common_args(argparse.ArgumentParser(description=__doc__.split("\n")[1]))
p.add_argument("--nx", type=int, default=3)
p.add_argument("--ny", type=int, default=3)
p.add_argument("--n-colloc", type=int, default=4096)
p.add_argument("--n-iface", type=int, default=512)
p.add_argument("--epochs", type=int, default=None, help="Adam steps (legacy 30,000, fair 50,000)")
p.add_argument("--weights", default=None, help="MA | ID | none (legacy MA, fair ID)")
p.add_argument("--ckpt-every", type=int, default=1000)
p.add_argument("--protocol", choices=["legacy", "fair"], default="legacy", help="training protocol (fair.py)")
p.add_argument("--clip", type=float, default=FAIR["clip"], help="fair: clipping factor (0: off)")
args = p.parse_args()
FAIRRUN = args.protocol == "fair"
E_DEF = FAIR["steps"] if FAIRRUN else 30000
args.epochs = args.epochs or E_DEF
args.weights = args.weights or (FAIR["weights"] if FAIRRUN else "MA")
set_seed(args.seed)
DEVICE, DTYPE = pick_device(args.device), torch.float32
OUT = results_dir()
TAG = ("dd" + (f"_{args.nx}x{args.ny}" if (args.nx, args.ny) != (3, 3) else "")
       + (f"_{args.weights}" if args.weights != "MA" else "") + (f"_n{args.n_colloc}" if args.n_colloc != 4096 else "")
       + (f"_e{args.epochs}" if args.epochs != E_DEF else "")
       + (f"_seed{args.seed}" if args.seed else "")
       + (("_fair" + (f"_clip{args.clip:g}" if args.clip != FAIR["clip"] else "")) if FAIRRUN else ""))
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

mesh = load_case3_mesh(device=DEVICE, dtype=DTYPE)
lnT_net, y_min, y_scale = load_logT_net(mesh, device=DEVICE)
norm_params = head_norm_params(mesh) | {"y_min": y_min, "y_scale": y_scale}
xmin, xmax, ymin, ymax = [float(v) for v in mesh.bbox]
NX, NY = args.nx, args.ny


def block_raw(xy):
    gx = ((xy[:, 0] - xmin) / (xmax - xmin) * NX).floor().long().clamp(0, NX - 1)
    gy = ((xy[:, 1] - ymin) / (ymax - ymin) * NY).floor().long().clamp(0, NY - 1)
    return gx * NY + gy


# active blocks: those containing interior points of a dense sample
dense = mesh.sample_interior(400000, seed=12345)
cnt = torch.bincount(block_raw(dense), minlength=NX * NY)
# blocks holding < 2% of the domain are merged into the nearest larger block
big = torch.where(cnt.double() / cnt.sum() >= 0.02)[0]
REMAP = torch.full((NX * NY,), -1, dtype=torch.long, device=DEVICE)
REMAP[big] = torch.arange(len(big), device=DEVICE)
ctr = lambda b: torch.stack([b // NY, b % NY], -1).double()
for b in torch.where((cnt > 0) & (REMAP < 0))[0]:
    REMAP[b] = REMAP[big[((ctr(big) - ctr(b)) ** 2).sum(1).argmin()]]
active = big
NSUB = len(big)
frac = np.array([float(cnt[REMAP == k].sum() / cnt.sum()) for k in range(NSUB)])


class DDStrong(PinnDarcy2D):
    def __init__(self, nets, *a, **k):
        super().__init__(lnT_net, nets[0], *a, **k)
        self.nets = torch.nn.ModuleList(nets)

    def sid(self, xy):
        s = REMAP[block_raw(xy.detach())]
        assert (s >= 0).all(), "point in an inactive block"
        return s

    def u_by(self, xy, sid):
        xn = self.normalize(xy)
        out = xy.new_zeros(xy.shape[0], 1)
        for k in range(NSUB):
            m = torch.where(sid == k)[0]
            if len(m):
                out = out.index_put((m,), self.nets[k](xn[m]))
        return out

    def u(self, xy):
        return self.u_by(xy, self.sid(xy))

    def grad_by(self, xy, sid):
        xy = xy.detach().requires_grad_(True)
        u = self.u_by(xy, sid)
        g = torch.autograd.grad(u, xy, torch.ones_like(u), create_graph=True)[0]
        return u, g


nets = [make_multiscale_net("concat", None, device=DEVICE, dtype=DTYPE) for _ in range(NSUB)]
model = DDStrong(nets, {"lambda_res": 1.0, "lambda_dirichlet": 1.0, "lambda_neumann": 1.0}, mesh, norm_params).to(DEVICE)
for q in lnT_net.parameters():
    q.requires_grad_(False)
lnT_net.eval()

# interface pool: points on the internal grid lines, inside the domain, between two active blocks
outer, voids = mesh._domain_paths()
pool, nrm = [], []
eps = 1e-6
for i in range(1, NX):
    x0 = xmin + i * (xmax - xmin) / NX
    t = np.linspace(ymin, ymax, 20001)[1:-1]
    pts = np.stack([np.full_like(t, x0), t], 1)
    pool.append(pts); nrm.append(np.tile([1.0, 0.0], (len(t), 1)))
for j in range(1, NY):
    y0 = ymin + j * (ymax - ymin) / NY
    t = np.linspace(xmin, xmax, 20001)[1:-1]
    pts = np.stack([t, np.full_like(t, y0)], 1)
    pool.append(pts); nrm.append(np.tile([0.0, 1.0], (len(t), 1)))
pool, nrm = np.concatenate(pool), np.concatenate(nrm)
inside = mesh._in_domain(pool, outer, voids)
pool, nrm = pool[inside], nrm[inside]
Pt, Nt = torch.tensor(pool, dtype=DTYPE, device=DEVICE), torch.tensor(nrm, dtype=DTYPE, device=DEVICE)
d = (eps * torch.tensor([xmax - xmin, ymax - ymin], dtype=DTYPE, device=DEVICE)) * Nt
sa, sb = REMAP[block_raw(Pt - d)], REMAP[block_raw(Pt + d)]
keep = (sa >= 0) & (sb >= 0) & (sa != sb)
IF_xy, IF_n, IF_a, IF_b = Pt[keep], Nt[keep], sa[keep], sb[keep]

dbc, nbc = mesh.sample_boundary("dirichlet"), mesh.sample_boundary("neumann")
log(f"[{TAG}] device {DEVICE}, {NSUB} subdomains (point fractions {np.round(frac, 3).tolist()}), "
    f"{sum(q.numel() for q in model.nets.parameters())} head parameters, interface pool {len(IF_xy)}, "
    f"Dirichlet edges {dbc['xy'].shape[0]}, Neumann edges {nbc['xy'].shape[0]}")

xy_ref, u_tpfa = mesh.cells.centroids, mesh.cells.u.cpu().double().numpy()
u_fem = load_fem_ref()


def predict():
    with torch.no_grad():
        u = torch.cat([model.u_physical(xy_ref[i:i + 8192]) for i in range(0, len(xy_ref), 8192)])
    return u.reshape(-1).cpu().double().numpy()


TERMS = ["pde", "dirichlet", "neumann", "iface_u", "iface_q"]
aw = AdaptiveLossWeights(TERMS, mode=args.weights, ref_name="pde", update_every=100, alpha=0.9, device=DEVICE)
groups = []
for n in model.nets:
    g = param_groups(n, 1e-3)
    groups += g if isinstance(g[0], dict) else [{"params": g}]
opt = torch.optim.Adam(groups, lr=1e-3, betas=(0.9, 0.999), eps=1e-7)
sched = (exp_scheduler(opt, args.epochs) if FAIRRUN
         else torch.optim.lr_scheduler.StepLR(opt, step_size=max(args.epochs // 3, 1), gamma=0.5))
clipper = MedianClipper(model.nets.parameters(), args.clip) if FAIRRUN else None
bsampler = BoundarySampler(mesh, DEVICE, DTYPE, seed=args.seed) if FAIRRUN else None
gen = torch.Generator().manual_seed(args.seed + 77)
hist, t0, start = [], time.time(), 0
CK = OUT / f"ckpt_{TAG}.pt"
if CK.exists():                          # resume after an interruption (exact)
    ck = torch.load(CK, weights_only=False, map_location=DEVICE)
    model.nets.load_state_dict(ck["nets"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
    aw.lambdas.update(ck["lambdas"]); gen.set_state(ck["gen"])
    if clipper is not None and "clip" in ck:
        clipper.load_state_dict(ck["clip"])
    hist, start = ck["hist"], ck["epoch"]
    t0 -= ck["secs"]
    log(f"resumed from epoch {start}")
for ep in range(start, args.epochs):
    if ep % args.ckpt_every == 0 and ep > start:
        torch.save({"nets": model.nets.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "lambdas": dict(aw.lambdas), "gen": gen.get_state(), "hist": hist, "epoch": ep,
                    "secs": time.time() - t0} | ({"clip": clipper.state_dict()} if clipper is not None else {}), CK)
    xy_r = mesh.sample_interior(args.n_colloc, seed=1000 + ep)
    k = torch.randint(len(IF_xy), (args.n_iface,), generator=gen).to(DEVICE)
    xi, ni, ai, bi = IF_xy[k], IF_n[k], IF_a[k], IF_b[k]
    db, nb = bsampler(ep) if FAIRRUN else (dbc, nbc)          # fair: new points on every boundary edge
    ua, ga = model.grad_by(xi, ai)
    ub, gb = model.grad_by(xi, bi)
    losses = {
        "pde": model.darcy_residual(xy_r).pow(2).mean(),
        "dirichlet": model.dirichlet_residual(db["xy"], db["value"]).pow(2).mean(),
        "neumann": model.neumann_residual(nb["xy"], nb["nxny"], nb["value"], nb["length"]).pow(2).mean(),
        "iface_u": (ua - ub).pow(2).mean(),
        "iface_q": (((ga - gb) * ni).sum(1)).pow(2).mean(),
    }
    opt.zero_grad(set_to_none=True)
    if aw.should_update(ep):
        aw.update(model, losses=losses, step=ep)
    L = aw.weighted_sum(losses)
    L.backward()
    if clipper is not None:
        clipper()
    opt.step(); sched.step()
    if ep % 500 == 0 or ep == args.epochs - 1:
        u = predict()
        mt, mf = head_metrics(u, u_tpfa)["rmse_m"], head_metrics(u, u_fem)["rmse_m"]
        hist.append((ep, mt, mf))
        log(f"epoch {ep:6d}  " + " ".join(f"{t}={float(losses[t]):.2e}" for t in TERMS)
            + f"  head RMS {mt:.3f} m (FEM {mf:.3f} m)  lam {np.round(list(aw.state_dict_for_logging().values()), 3).tolist()}"
            + (f"  clipped {clipper.n_clip}" if clipper is not None else "") + f"  ({time.time() - t0:.0f}s)")
        if clipper is not None:
            clipper.n_clip = 0

u = predict()
m_t, m_f = head_metrics(u, u_tpfa), head_metrics(u, u_fem)
log(f"[{TAG}] vs TPFA-16x: " + format_head_metrics(m_t))
log(f"[{TAG}] vs P2-FEM:   " + format_head_metrics(m_f))
torch.save({"nets": {k: v.detach().cpu() for k, v in model.nets.state_dict().items()}, "active": active.cpu(),
            "nx": NX, "ny": NY}, OUT / f"net_{TAG}.pth")
np.savez(OUT / f"result_{TAG}.npz", u_pred=u, hist=np.array(hist), active=active.cpu().numpy(), frac=frac,
         **{f"ref_{k}": v for k, v in m_t.items()}, **{f"fem_{k}": v for k, v in m_f.items()})
CK.unlink(missing_ok=True)
log("saved.")

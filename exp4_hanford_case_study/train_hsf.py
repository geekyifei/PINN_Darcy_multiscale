"""
train_hsf.py — head–stream-function PINN (HSF-PINN, hsf.py) for Case 3, frozen ŷ.

  L(u, ψ) = ∫ T |∇u + T⁻¹ curl ψ|² dx

u and ψ are two additive multi-scale networks (σ = 0.1, 1, 10; --head-arch concat: the concatenated network
of the strong-form PINN instead, one learning rate for all its weights).  The Dirichlet head,
the inflow along the Neumann reach and no flow through the voids are built into the
trial functions; the five void constants are learned.  Adam with branch learning
rates 10/3/1 × 1e-3, × 0.4 every steps/4, 30,000 steps; the void constants use 10 × 1e-3.
4096 new uniform points every step.  The Monte Carlo gradient is heavy-tailed (rare points in
low-T zones), so its norm is clipped at --clip (default 2) x the median of the last 100 norms.

  python train_hsf.py --device cuda                    # results/result_hsf.npz
  python train_hsf.py --device cuda --seed 1           # results/result_hsf_seed1.npz
  python train_hsf.py --device cuda --protocol fair    # results/result_hsf_fair.npz
  python train_hsf.py --device cuda --protocol fair --head-arch concat   # results/result_hsf_concat_fair.npz

--protocol fair (fair.py): 50,000 steps and every learning rate (branches 10/3/1 x 1e-3 or, with --head-arch
concat, 1e-3; void constants 10 x 1e-3) decaying exponentially by a factor 100 over the run; clipping and fresh
points as above.

The networks run on --device; the lift fields and the sampler stay on the CPU in
float64 and are copied to the device each step.  Saves a checkpoint every 1000 steps
(results/ckpt_<tag>.pth) and resumes from it after an interruption; the checkpoint
is removed when the run finishes.  Writes
results/result_<tag>.npz (head at the 16x centroids, history: step, L, RMS vs TPFA,
RMS vs P2-FEM, void constants) and results/net_<tag>.pth (both networks + constants).
"""
import argparse
import time

import numpy as np
import torch

from fair import FAIR, exp_scheduler
from hsf import HSFDarcy2D
from metrics import format_head_metrics, head_metrics
from neural_networks import make_multiscale_net
from ritz import DirichletLift, FreshSampler, RitzDarcy2D
from training_utils import (common_args, head_norm_params, load_case3_mesh, load_fem_ref, param_groups,
                            pick_device, results_dir, set_seed)
from transmissivity import load_logT_net

p = common_args(argparse.ArgumentParser(description=__doc__.split("\n")[1]))
p.add_argument("--steps", type=int, default=None, help="Adam steps (legacy 30,000, fair 50,000)")
p.add_argument("--protocol", choices=["legacy", "fair"], default="legacy", help="training protocol (fair.py)")
p.add_argument("--batch", type=int, default=4096)
p.add_argument("--head-arch", default="add", choices=["add", "concat"],
               help="u and ψ networks: additive multi-scale (branch learning rates 10/3/1) or concatenated")
p.add_argument("--lr", type=float, default=1e-3, help="base learning rate (× 10/3/1 per branch for --head-arch add)")
p.add_argument("--no-resume", action="store_true", help="ignore an existing checkpoint")
p.add_argument("--clip", type=float, default=2.0,
               help="clip the gradient norm at this multiple of the median of the last 100 norms (0: off)")
args = p.parse_args()
FAIRRUN = args.protocol == "fair"
S_DEF = FAIR["steps"] if FAIRRUN else 30000
args.steps = args.steps or S_DEF
set_seed(args.seed)
DEVICE, DTYPE = pick_device(args.device), torch.float32
OUT = results_dir()
LRS = [10.0, 3.0, 1.0] if args.head_arch == "add" else None
TAG = ("hsf" + ("_concat" if args.head_arch == "concat" else "") + (f"_seed{args.seed}" if args.seed else "") + (f"_s{args.steps}" if args.steps != S_DEF else "")
       + (f"_lr{args.lr:g}" if args.lr != 1e-3 else "")
       + (("_fair" + (f"_clip{args.clip:g}" if args.clip != FAIR["clip"] else "")) if FAIRRUN else ""))
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

mesh = load_case3_mesh(dtype=DTYPE)                       # geometry and lifts on the CPU
lnT_net, y_min, y_scale = load_logT_net(mesh, device=DEVICE)
npar = head_norm_params(mesh) | {"y_min": y_min, "y_scale": y_scale}
T_ref = float(np.exp(np.median(mesh.cells.log_T.cpu().numpy())))
unet = make_multiscale_net(args.head_arch, LRS, device=DEVICE, dtype=DTYPE)
psinet = make_multiscale_net(args.head_arch, LRS, device=DEVICE, dtype=DTYPE)
lift = DirichletLift(mesh, ell=0.1)
ritz = RitzDarcy2D(unet, lnT_net, mesh, npar, lift, T_ref)
model = HSFDarcy2D(ritz, psinet, mesh)          # model.c: the five void constants (float64, CPU)
sampler = FreshSampler(ritz, mesh, seed=args.seed + 101)
log(f"[{TAG}] device {DEVICE}; {args.head_arch} networks, "
    f"{sum(q.numel() for q in list(unet.parameters()) + list(psinet.parameters()))} parameters; total inflow ψ jump {model.Q_tot:.4f}; {model.slift.K} voids")

xy_ref, u_tpfa = mesh.cells.centroids.double().cpu(), mesh.cells.u.double().cpu().numpy()
u_fem = load_fem_ref()
G_ref, _, phi_ref, _ = lift.values_and_grads(xy_ref, ritz.u_min, ritz.u_scale)


def predict():
    with torch.no_grad():
        u = torch.cat([ritz.u_n(xy_ref[i:i + 8192], G_ref[i:i + 8192], phi_ref[i:i + 8192]).cpu()
                       for i in range(0, len(xy_ref), 8192)])
    return u.double().numpy() * ritz.u_scale + ritz.u_min


def rng_state():
    s = {"torch": torch.get_rng_state(), "sampler": sampler.rng.bit_generator.state}
    if DEVICE.type == "cuda":
        s["cuda"] = torch.cuda.get_rng_state(DEVICE)
    return s


groups = param_groups(unet, args.lr) + param_groups(psinet, args.lr) + [{"params": [model.c], "lr": 10 * args.lr}]
opt = torch.optim.Adam(groups, lr=args.lr)
sched = (exp_scheduler(opt, args.steps, args.lr, args.lr * FAIR["lr_final"] / FAIR["lr"]) if FAIRRUN
         else torch.optim.lr_scheduler.StepLR(opt, step_size=max(args.steps // 4, 1), gamma=0.4))

hist, t0, run, start = [], time.time(), 0.0, 0
PARAMS = [q for g in groups for q in g["params"]]
gn_hist, n_clip = [], 0                         # recent gradient norms; clipped steps since the last log


def clip_gradients():
    """Monte Carlo gradients of the HSF loss are heavy-tailed (rare points in low-T zones);
    cap the norm at args.clip x the median of the last 100 norms so one batch cannot derail Adam."""
    global n_clip
    gn = float(torch.sqrt(sum((q.grad.double() ** 2).sum().cpu() for q in PARAMS if q.grad is not None)))
    if len(gn_hist) >= 20:
        thr = args.clip * float(np.median(gn_hist))
        if gn > thr:
            for q in PARAMS:
                if q.grad is not None:
                    q.grad.mul_(thr / gn)
            n_clip += 1
    gn_hist.append(gn)
    del gn_hist[:-100]

CK = OUT / f"ckpt_{TAG}.pth"
if CK.exists() and not args.no_resume:          # resume after an interruption
    ck = torch.load(CK, weights_only=False, map_location="cpu")
    unet.load_state_dict(ck["unet"]); psinet.load_state_dict(ck["psinet"])
    with torch.no_grad():
        model.c.copy_(ck["c"])
    opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
    sampler.rng.bit_generator.state = ck["rng"]["sampler"]
    torch.set_rng_state(ck["rng"]["torch"])
    if "cuda" in ck["rng"] and DEVICE.type == "cuda":
        torch.cuda.set_rng_state(ck["rng"]["cuda"], DEVICE)
    hist, start = ck["hist"], ck["step"]
    gn_hist[:] = ck.get("gn", [])
    t0 -= ck["secs"]
    log(f"resumed from step {start}")

for step in range(start, args.steps + 1):
    if step % 1000 == 0 and step > start:
        torch.save({"unet": unet.state_dict(), "psinet": psinet.state_dict(), "c": model.c.detach().cpu(),
                    "opt": opt.state_dict(), "sched": sched.state_dict(), "rng": rng_state(),
                    "hist": hist, "step": step, "secs": time.time() - t0, "gn": list(gn_hist)}, CK)
    if (step % 1000 == 0 and not (hist and hist[-1][0] == step)) or step == args.steps:
        u = predict()
        mt, mf = head_metrics(u, u_tpfa)["rmse_m"], head_metrics(u, u_fem)["rmse_m"]
        hist.append((step, run, mt, mf))
        log(f"step {step:6d}  L = {run:.3e}  head RMS = {mt:.3f} m (FEM {mf:.3f} m)"
            f"  c = {model.c.detach().cpu().numpy().round(4)}  clipped {n_clip}  ({time.time() - t0:.0f}s)")
        run, n_clip = 0.0, 0
    if step == args.steps:
        break
    b = model.batch_fields(sampler.batch(args.batch))
    opt.zero_grad(set_to_none=True)
    L = model.loss(b)
    L.backward()
    if args.clip > 0:
        clip_gradients()
    opt.step(); sched.step()
    run += float(L.detach()) / 1000

u = predict()
m_t, m_f = head_metrics(u, u_tpfa), head_metrics(u, u_fem)
log(f"[{TAG}] vs TPFA-16x: " + format_head_metrics(m_t))
log(f"[{TAG}] vs P2-FEM:   " + format_head_metrics(m_f))
cpu_sd = lambda m: {k: v.detach().cpu() for k, v in m.state_dict().items()}
torch.save({"unet": cpu_sd(unet), "psinet": cpu_sd(psinet), "c": model.c.detach().cpu(), "head_arch": args.head_arch},
           OUT / f"net_{TAG}.pth")
np.savez(OUT / f"result_{TAG}.npz", u_pred=u, hist=np.array(hist), c=model.c.detach().cpu().numpy(), head_arch=args.head_arch,
         **{f"ref_{k}": v for k, v in m_t.items()}, **{f"fem_{k}": v for k, v in m_f.items()})
try:
    CK.unlink(missing_ok=True)  # finished: a rerun starts fresh
except OSError as e:            # e.g. a folder where deleting is not allowed
    log(f"checkpoint kept ({e})")
log("saved.")

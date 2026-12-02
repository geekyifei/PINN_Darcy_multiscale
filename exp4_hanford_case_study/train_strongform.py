"""
train_strongform.py — strong-form PINN for Case 3 (darcy.PinnDarcy2D), frozen ŷ.

  PDE:       Lap u_n + y_scale grad y_n . grad u_n = 0      at 4096 fresh interior points per step
  Dirichlet: u_n = (u_D - u_min)/u_scale                     at the 704 Dirichlet edge midpoints
  Neumann:   grad u_n . n = Q_f / (|f| T u_scale)            at the 768 Neumann edge midpoints

Head network: multi-scale learnable Fourier network, branches concatenated.
Loss weights: max–average gradient balancing (MA, default) or inverse-Dirichlet
weighting (--weights ID), updated every 100 steps.  Adam, lr 1e-3, halved every
epochs/3, 30,000 steps.

--protocol fair (fair.py) instead: inverse-Dirichlet weights, 50,000 steps, lr 1e-3 -> 1e-5 exponential, gradient
norm clipped at 2 x the median of the last 100 norms, and new random points on every Dirichlet and Neumann edge
every step (piecewise-linear Dirichlet data) besides the 4096 new interior points.

  python train_strongform.py --device cuda                 # results/result_strong.npz
  python train_strongform.py --device cuda --weights ID    # results/result_strong_ID.npz
  python train_strongform.py --device cuda --protocol fair # results/result_strong_ID_fair.npz

Saves a checkpoint every 1000 steps (results/ckpt_<tag>.pt) and resumes from it after
an interruption.  Writes results/result_<tag>.npz (head at the 16x centroids, training
log, loss weights) and results/net_<tag>.pth.  The training log scores the head against the TPFA head of
the dataset; case3_analysis.py scores it against the P2-FEM reference.
"""
import argparse
import time

import numpy as np
import torch

from adaptive_weights import AdaptiveLossWeights
from darcy import PinnDarcy2D
from fair import FAIR, BoundarySampler, MedianClipper
from metrics import format_head_metrics, head_metrics
from neural_networks import make_multiscale_net
from training_utils import (common_args, head_norm_params, load_case3_mesh, load_fem_ref, pick_device,
                            results_dir, set_seed)
from transmissivity import load_logT_net

p = common_args(argparse.ArgumentParser(description=__doc__.split("\n")[1]))
p.add_argument("--n-colloc", type=int, default=4096, help="interior points per step")
p.add_argument("--epochs", type=int, default=None, help="Adam steps (legacy 30,000, fair 50,000)")
p.add_argument("--weights", default=None, help="adaptive loss weights: MA | ID | NTK | none (legacy MA, fair ID)")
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
TAG = ("strong" + (f"_{args.weights}" if args.weights != "MA" else "") + (f"_n{args.n_colloc}" if args.n_colloc != 4096 else "")
       + (f"_e{args.epochs}" if args.epochs != E_DEF else "") + (f"_seed{args.seed}" if args.seed else "")
       + (("_fair" + (f"_clip{args.clip:g}" if args.clip != FAIR["clip"] else "")) if FAIRRUN else ""))
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

mesh = load_case3_mesh(device=DEVICE, dtype=DTYPE)
lnT_net, y_min, y_scale = load_logT_net(mesh, device=DEVICE)
norm_params = head_norm_params(mesh) | {"y_min": y_min, "y_scale": y_scale}
unet = make_multiscale_net("concat", None, device=DEVICE, dtype=DTYPE)
model = PinnDarcy2D(lnT_net, unet, {"lambda_res": 1.0, "lambda_dirichlet": 1.0, "lambda_neumann": 1.0},
                    mesh, norm_params).to(DEVICE)

N_R = args.n_colloc
xy_r = mesh.sample_interior(N_R, seed=args.seed)
d, n = mesh.sample_boundary("dirichlet"), mesh.sample_boundary("neumann")      # all edges
log(f"[{TAG}] device {DEVICE}, collocation={N_R}, Dirichlet edges={d['xy'].shape[0]}, "
    f"Neumann edges={n['xy'].shape[0]}")
aw = AdaptiveLossWeights(["pde", "dirichlet", "neumann"], mode=args.weights, ref_name="pde",
                         update_every=100, alpha=0.9, device=DEVICE)
xy_ref, u_ref = mesh.cells.centroids, mesh.cells.u
logs = model.train_forward(
    xy_r, d["xy"], d["value"], n["xy"], n["nxny"], n["value"], n["length"],
    xy_test=xy_ref, u_test=u_ref,
    sgd_dict={"lr": 1e-3, "num_epoch": args.epochs, "num_print": 100,
              "lr_scheduler_config_dict": (
                  {"type": "exp", "gamma": (FAIR["lr_final"] / FAIR["lr"]) ** (1.0 / args.epochs)} if FAIRRUN
                  else {"step_size": max(args.epochs // 3, 1), "gamma": 0.5})},
    adaptive_weights=aw,
    resample_interior=lambda ep: mesh.sample_interior(N_R, seed=1000 + ep),
    resample_every=1, ckpt_path=OUT / f"ckpt_{TAG}.pt", ckpt_every=args.ckpt_every,
    resample_boundary=BoundarySampler(mesh, DEVICE, DTYPE, seed=args.seed) if FAIRRUN else None,
    clipper=MedianClipper(unet.parameters(), args.clip) if FAIRRUN else None)
model.eval()
with torch.no_grad():
    u_pred = model.u_physical(xy_ref).reshape(-1).double().cpu().numpy()
m = head_metrics(u_pred, u_ref.cpu().numpy())
m_f = head_metrics(u_pred, load_fem_ref())


def res_rms(xy):
    r = torch.cat([model.darcy_residual(xy[i:i + 2048]).detach().reshape(-1) for i in range(0, len(xy), 2048)])
    return float(r.pow(2).mean().sqrt())


log(f"PDE residual RMS: training set {res_rms(xy_r):.2f}, fresh points {res_rms(mesh.sample_interior(8192, seed=7)):.2f}")
log(f"[{TAG}] vs TPFA-16x: " + format_head_metrics(m))
log(f"[{TAG}] vs P2-FEM:   " + format_head_metrics(m_f))
torch.save({k: v.detach().cpu() for k, v in unet.state_dict().items()}, OUT / f"net_{TAG}.pth")
np.savez(OUT / f"result_{TAG}.npz", u_pred=u_pred, **{f"ref_{k}": v for k, v in m.items()},
         **{f"fem_{k}": v for k, v in m_f.items()},
         **{f"log_{k}": np.asarray(v) for k, v in logs.items() if k != "lambdas"},
         **({f"log_lambda_{k}": np.array([d[k] for d in logs["lambdas"]]) for k in logs["lambdas"][0]}
            if logs.get("lambdas") else {}))
log("saved.")

"""
train_logT.py — fit the multi-scale learnable Fourier network ŷ to ln T (Case 3).

The target is the continuous GP-interpolated field stored in data/hanford_gp_16x.h5.
Loss: value and gradient (Sobolev) at the 16x centroids plus 60k random points,
    mean (ŷ_n − y_n)² + β mean |∇ŷ_n − ∇y_n|² / G²,   normalised.
Adam, lr 1e-3 × 0.4 every steps/4.  After training, prints the ln T error and the
TPFA head obtained with ŷ instead of the data's ln T (how much the ln T fit alone
limits any PINN).  Writes results/logTnet.pth and results/logTnet_meta.npz.

  python train_logT.py --device cuda
  python train_logT.py --device cuda --arch vanilla      # plain tanh MLP 3 x 343 (237,357 parameters), same
                                                         # training; writes results/logTnet_vanilla3x343.*
The vanilla network is a comparison only: every PINN uses the multi-scale network results/logTnet.pth.
"""
import argparse
import time

import numpy as np
import torch

from gp_field import load_gp
from tpfa import TpfaStencil
from training_utils import (DATA, MESH_FILE, common_args, load_case3_mesh, param_groups, pick_device,
                            results_dir, set_seed)
from transmissivity import LOGT_NET, make_logT_net

p = common_args(argparse.ArgumentParser(description=__doc__.split("\n")[1]))
p.add_argument("--steps", type=int, default=24000)
p.add_argument("--beta", type=float, default=1.0, help="weight of the gradient term")
p.add_argument("--batch", type=int, default=4096)
p.add_argument("--arch", default="concat", choices=["concat", "vanilla"],
               help="concat: the multi-scale learnable Fourier network (default); vanilla: tanh MLP, for comparison")
p.add_argument("--width", type=int, default=343, help="vanilla: hidden width (3 x 343: 237,357 parameters)")
p.add_argument("--depth", type=int, default=3, help="vanilla: number of hidden layers")
args = p.parse_args()
OUT = LOGT_NET if args.arch == "concat" else LOGT_NET.with_name(f"logTnet_vanilla{args.depth}x{args.width}")
if args.beta != 1.0:                                  # a non-default loss never overwrites the networks above
    OUT = OUT.with_name(f"{OUT.name}_beta{args.beta:g}")
set_seed(args.seed)
DEVICE, DTYPE = pick_device(args.device), torch.float32
results_dir()
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

ref = load_case3_mesh(dtype=DTYPE)
gp = load_gp(DATA / f"{MESH_FILE[0]}_{MESH_FILE[1]}.h5")
xy_pool = np.concatenate([ref.cells.centroids.numpy().astype(float),
                          ref.sample_interior(60000, seed=1).numpy().astype(float)])
xy_test = ref.sample_interior(20000, seed=2).numpy().astype(float)
y_pool, g_pool = gp.value(xy_pool), gp.grad(xy_pool)
y_test, g_test = gp.value(xy_test), gp.grad(xy_test)
log(f"value + gradient targets at {len(xy_pool)} points")

Y_MIN, Y_SCALE = float(y_pool.min()), float(y_pool.max() - y_pool.min())
to_t = lambda a: torch.as_tensor(a, dtype=DTYPE, device=DEVICE)
X, Yn = to_t(xy_pool), to_t((y_pool - Y_MIN) / Y_SCALE).reshape(-1, 1)
G_SCALE = float(np.sqrt((g_pool ** 2).sum(1).mean())) / Y_SCALE      # RMS |grad y_n|
Gn = to_t(g_pool / Y_SCALE)

if args.arch == "concat":
    net = make_logT_net(ref, DEVICE, DTYPE)
else:                                                # tanh MLP, PyTorch default initialization (as Case 1)
    from transmissivity import LogTNet
    sizes = [2] + [args.width] * args.depth + [1]
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(torch.nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(torch.nn.Tanh())
    net = LogTNet(torch.nn.Sequential(*layers), ref).to(device=DEVICE, dtype=DTYPE)
log(f"ln T network: {sum(q.numel() for q in net.parameters())} parameters, device {DEVICE}")
opt = torch.optim.Adam(param_groups(net.logTnet, 1e-3), lr=1e-3)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(args.steps // 4, 1), gamma=0.4)


def predict(xy, grad=True):
    y, g = [], []
    for i in range(0, len(xy), 4096):
        x = to_t(xy[i:i + 4096])
        with torch.no_grad():
            y.append(net.logT(x).reshape(-1).double().cpu())
        if grad:
            g.append(net.grad_logT(x).double().cpu())
    return torch.cat(y).numpy() * Y_SCALE + Y_MIN, (torch.cat(g).numpy() * Y_SCALE if grad else None)


def evaluate(tag):
    net.eval()
    yp, gp_ = predict(xy_test)
    net.train()
    e = yp - y_test
    out = dict(lnT_rmse=float(np.sqrt(np.mean(e ** 2))), lnT_max=float(np.abs(e).max()),
               lnT_rl2_anom=float(np.linalg.norm(e) / np.linalg.norm(y_test - y_test.mean())),
               grad_rl2=float(np.linalg.norm(gp_ - g_test) / np.linalg.norm(g_test)))
    log(f"  [{tag}] lnT RMS={out['lnT_rmse']:.4f}, max={out['lnT_max']:.3f}, "
        f"rL2(anomaly)={out['lnT_rl2_anom']:.3e}, grad rL2={out['grad_rl2']:.3e}")
    return out


t0 = time.time()
for step in range(args.steps):
    idx = torch.randint(0, X.shape[0], (min(args.batch, X.shape[0]),), device=DEVICE)
    opt.zero_grad(set_to_none=True)
    loss_v = (net.logT(X[idx]) - Yn[idx]).pow(2).mean()
    loss = loss_v
    if args.beta > 0:
        g = net.grad_logT(X[idx], create_graph=True)
        loss = loss + args.beta * ((g - Gn[idx]) / G_SCALE).pow(2).mean()
    loss.backward(); opt.step(); sched.step()
    if step % 2000 == 0 or step == args.steps - 1:
        log(f"step {step:6d} loss={loss.item():.3e} value={loss_v.item():.3e} ({time.time() - t0:.0f}s)")
        if step % 10000 == 0:
            evaluate(f"step {step}")
metrics = evaluate("final")

# effect on the head: 16x TPFA solve with the network's ln T at the centroids
ref64 = load_case3_mesh(dtype=torch.float64)
lnT_net = predict(ref64.cells.centroids.numpy().astype(float), grad=False)[0]
u_ref = ref64.cells.u.numpy()
u_net = np.asarray(TpfaStencil(ref64, log_T=torch.as_tensor(lnT_net)).solve()).ravel()
eh = u_net - u_ref
metrics |= dict(head_rmse_m=float(np.sqrt(np.mean(eh ** 2))), head_max_m=float(np.abs(eh).max()))
log(f"16x TPFA head with the network's ln T vs the data's: RMS {metrics['head_rmse_m']:.4f} m, "
    f"max {metrics['head_max_m']:.4f} m")

torch.save(net.state_dict(), f"{OUT}.pth")
np.savez(f"{OUT}_meta.npz", Y_MIN=Y_MIN, Y_SCALE=Y_SCALE, BETA=args.beta, STEPS=args.steps,
         ARCH=args.arch, WIDTH=args.width, DEPTH=args.depth, CONTINUOUS=True,
         N_PARAMS=sum(q.numel() for q in net.parameters()), SECONDS=time.time() - t0, **metrics)
log(f"saved {OUT}.pth")

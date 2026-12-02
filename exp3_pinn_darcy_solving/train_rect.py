"""Four losses for the same head network on the 2D synthetic Darcy problem.

    -div(K grad u) = 0  on [0, L]^2,  u = 1 at x = 0,  u = 0 at x = L,  no flow at y = 0, L
    ln K = Y: the archived realization-0 field data/outputs_logT (N=128)
    reference heads (both on the archived 128 x 128 cells):
      - the boundary-consistent TPFA head of face_reference.py (Dirichlet on the faces x = 0, L,
        as in the PDE and the head ansatz); logged as rel_face, max_face, share_large_face;
      - the archived MODFLOW head data/output_head (constant-head cells, i.e. Dirichlet at the
        first/last cell centres x = h/2, L - h/2); logged as rel, rel_large, rel_small (kept for
        compatibility with earlier result files).

Head:  u = (1 - xi) + xi (1 - xi) N(x_hat),  xi = x/L,  x_hat = 2x/L - 1   (Dirichlet exact)
N: the repository's multiscale learnable-Fourier-feature backbone (default configuration).

Losses (--loss), all from fresh jittered tensor grids every step (stratified in x and y):
  l2    strong-form PINN:  mean r^2 + lambda_N mean (du/dy)^2 on y = 0, L,
        r = Lap u + grad Y . grad u                              (log form, as run_pinn_darcy.py)
  hm1s  H^-1, strong evaluation:  b_nm = int R v_nm + int_{y=0,L} K du/dn v_nm,  R = -K r
  hm1w  H^-1, weak evaluation:    b_nm = int K grad u . grad v_nm
  ritz  Deep Ritz energy:         1/2 int K |grad u|^2
  ritzl2  Ritz + strong form:     1/2 int K |grad u|^2 + (ell^2/2) int K r^2,  ell = c / rms|grad Y|
        (the strong term outweighs the Ritz term for a head-error mode kappa by ~ ell^2 (kappa^2 + |grad Y|^2))
  ritzl2b ritzl2 + (ell/2) int_{y=0,L} K (du/dn)^2 ds   (the matching no-flow residual)
  hsf   head + stream function:  int K |grad u + K^-1 curl psi|^2,  curl psi = (psi_y, -psi_x) = Darcy flux,
        psi = Qc eta + eta (1 - eta) M(x_hat), eta = y/L  (psi = 0 on y = 0, psi = Qc on y = L: no flow exact;
        Qc = total discharge, learned).  Second network M of the same architecture.
H^-1 test functions v_nm = sin(n pi x / L) cos(m pi y / L), n = 1..K, m = 0..K-1 (eigenfunctions
of -Lap with these boundary conditions); loss = sum_nm b_nm^2 / (lambda_nm ||v_nm||^2).
H^-1 losses use the product of two independent half batches (unbiased): sum w b^A b^B.

Scores against both reference heads every --eval-every steps.

Collocation points (--npts N_r):
  default        a new jittered sqrt(N_r) x sqrt(N_r) tensor grid at every step (one point per cell)
  --fixed-points one set drawn at step 0 and reused for all steps; --fixed-design picks the set:
                 tensor (the step-0 jittered tensor grid), cell (an independent offset in every cell)
                 or lhs (Latin hypercube of N_r points).  The set is saved as points_<tag>.npz.

  --redraw-design (without --fixed-points) picks the set drawn at every step: tensor (default, the
                 jittered tensor grid above), cell (an independent offset in every cell) or lhs (a new Latin
                 hypercube of N_r points at every step; tag part _lhs).  The strong-form no-flow points stay
                 sqrt(N_r) stratified points per wall.

Gradient clipping (--clip c, default 0 = off): the global gradient norm over every trainable parameter
(networks and, for hsf, the discharge Qc) is clipped at c x the median of the last 100 norms, from step 21,
the rule of the Case 3 runs (exp4 fair.MedianClipper).  Tag part _clip<c>.

Seeds: --seed sets the network initialization (torch) and the collocation points (numpy generator
default_rng(1000 + seed)); --points-seed gives the points their own seed.  Every tag carries s<seed>.
Device: --device auto | cpu | cuda | cuda:N | mps (auto: cuda when available, else cpu).
The KLE field and the reference are evaluated in NumPy on the CPU and copied to the device per batch.

    python train_rect.py --gamma 0.02 --loss hsf --small --device cuda
    python train_rect.py --gamma 0.02 --loss l2 --weighting ID --arch vanilla --npts 16384 \
        --fixed-points --fixed-design lhs --seed 1 --device cpu --threads 4 --out results/my_runs
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from fields import load_case2
from face_reference import HL, error_spectrum, tpfa
from helper_functions import build_backbone

ROOT = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("--gamma", type=float, required=True)
p.add_argument("--loss", required=True, choices=["l2", "hm1s", "hm1w", "ritz", "ritzl2", "ritzl2b", "hsf"])
p.add_argument("--c", type=float, default=1.0,
               help="ritzl2: strong-term length ell = c / rms|grad Y| (ignored if --ell is given)")
p.add_argument("--ell", type=float, default=None, help="ritzl2: strong-term length scale ell (overrides --c)")
p.add_argument("--steps", type=int, default=50000)
p.add_argument("--npts", type=int, default=4096, help="points per step (all losses)")
p.add_argument("--K", type=int, default=32, help="test modes per axis (H^-1)")
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--lr-end", type=float, default=1e-5)
p.add_argument("--lambda-n", type=float, default=100.0, help="Neumann penalty weight (l2)")
p.add_argument("--weighting", default="static", choices=["static", "ID"],
               help="l2: static lambdas, or inverse-Dirichlet weighting (Maddu et al. 2022) of the PDE and\n                     no-flow terms, updated every 100 steps (EMA 0.9), seeded with lambda_pde=1, lambda_n")
p.add_argument("--realization", type=int, default=0)
p.add_argument("--seed", type=int, default=0,
               help="network initialization (torch) and, unless --points-seed is given, collocation points")
p.add_argument("--points-seed", type=int, default=None,
               help="seed of the collocation points (numpy default_rng(1000 + seed)); default: --seed")
p.add_argument("--threads", type=int, default=1, help="CPU threads (only used with --device cpu)")
p.add_argument("--device", default="auto",
               help="auto | cpu | cuda | cuda:N | mps (default auto: cuda when available, else cpu)")
p.add_argument("--arch", default="multiscale", choices=["multiscale", "vanilla"],
               help="network used for the head (and HSF stream function)")
p.add_argument("--width", type=int, default=200,
               help="vanilla MLP width (arch=vanilla)")
p.add_argument("--depth", type=int, default=3,
               help="vanilla MLP hidden layers (arch=vanilla)")
p.add_argument("--eval-every", type=int, default=500)
p.add_argument("--checkpoint-every", type=int, default=1000)
p.add_argument("--resume", action="store_true",
               help="resume from <out>/ckpt_<tag>.pth when present")
p.add_argument("--out", default="results", help="output folder, relative to this file's folder")
p.add_argument("--print-tag", action="store_true", help="print the run tag and exit")
p.add_argument("--small", action="store_true", help="smaller multiscale network (for sweeps)")
p.add_argument("--sigmas", type=float, nargs="+", default=[0.1, 1.0, 10.0],
               help="multiscale backbone: initial Fourier scale of each branch (default 0.1 1 10)")
p.add_argument("--stop-at", type=int, default=None,
               help="stop (and save) at this step while keeping the learning-rate schedule of --steps")
p.add_argument("--fixed-points", action="store_true",
               help="draw the collocation points once (one jittered nq x nq grid and, for the strong form, the "
                    "no-flow boundary points) and keep them for the whole run; with the same --seed every method "
                    "and every gamma uses the same points (the step-0 points of the resampled runs)")
p.add_argument("--fixed-design", default="tensor", choices=["tensor", "cell", "lhs"],
               help="--fixed-points set: 'tensor' = one jittered tensor grid (offsets per column and per row: 64 "
                    "distinct x and 64 distinct y, the sampler of the resampled runs); 'cell' = an independent "
                    "offset in every cell (one point per cell, 4096 distinct x and y); 'lhs' = Latin hypercube of "
                    "--npts points (one point in each of npts strips along x and along y, strips paired at random)")
p.add_argument("--redraw-design", default="tensor", choices=["tensor", "cell", "lhs"],
               help="points redrawn at every step (without --fixed-points): 'tensor' = jittered tensor grid "
                    "(default, the earlier runs), 'cell' = an independent offset in every cell, 'lhs' = a new "
                    "Latin hypercube of --npts points at every step")
p.add_argument("--clip", type=float, default=0.0,
               help="clip the global gradient norm (all trainable parameters) at this multiple of the median of "
                    "the last 100 norms, from step 21 (0: off, the earlier runs; 2: the rule of the Case 3 runs)")
args = p.parse_args()
if args.weighting == "ID" and args.loss != "l2":
    raise SystemExit("--weighting ID is only defined for the multi-term --loss l2")
if not (args.device in ("auto", "cpu", "cuda", "mps") or args.device.startswith("cuda:")):
    raise SystemExit(f"--device must be auto, cpu, cuda, cuda:N or mps, not {args.device!r}")
nq = int(round(math.sqrt(args.npts)))              # sqrt(N_r): grid size and no-flow points per wall
if args.loss in ("hm1s", "hm1w") and args.redraw_design != "tensor":
    raise SystemExit("--redraw-design cell/lhs is implemented for --loss l2, ritz, ritzl2, ritzl2b and hsf")
LHS_POINTS = args.fixed_design == "lhs" if args.fixed_points else args.redraw_design == "lhs"
if nq * nq != args.npts and not LHS_POINTS:
    raise SystemExit(f"--npts {args.npts} must be a perfect square for the tensor-grid and per-cell samplers")
POINTS_SEED = args.seed if args.points_seed is None else args.points_seed
dev_name = args.device
if dev_name in (None, "auto"):
    dev_name = "cuda" if torch.cuda.is_available() else "cpu"
DEV = torch.device(dev_name)
if DEV.type == "cuda" and not torch.cuda.is_available():
    raise SystemExit("CUDA requested but torch.cuda.is_available() is False")
if DEV.type == "cpu":
    torch.set_num_threads(args.threads)
torch.manual_seed(args.seed)                     # also seeds every CUDA device
rng = np.random.default_rng(1000 + POINTS_SEED)
DT = torch.float32
field, REF = load_case2(args.gamma, realization=args.realization, n=128)
L = field.L
OUT = ROOT / args.out
_sg = np.linspace(0, L, 513); _Y, _Yx, _Yy = field.grid(_sg, _sg)
RMS_GY = float(np.sqrt(np.mean(_Yx**2 + _Yy**2)))
ELL = args.ell if args.ell is not None else args.c / RMS_GY
def run_tag() -> str:
    parts = [f"g{args.gamma:g}", args.loss]
    if args.loss.startswith("hm1"):
        parts.append(f"K{args.K}")
    if args.loss.startswith("ritzl2"):
        parts.append(f"ell{args.ell:g}" if args.ell is not None else f"c{args.c:g}")
    if args.weighting == "ID":
        parts.append("ID")
    if args.arch == "vanilla":
        parts.append("vanilla")
    elif args.small:
        parts.append("small")
    parts.append(f"s{args.seed}")
    if POINTS_SEED != args.seed:
        parts.append(f"p{POINTS_SEED}")
    if list(args.sigmas) != [0.1, 1.0, 10.0]:
        parts.append("sig" + "-".join(f"{s:g}" for s in args.sigmas))
    if args.npts != 4096:
        parts.append(f"n{args.npts}")
    if args.fixed_points:
        parts.append({"tensor": "fixed", "cell": "fixedcell", "lhs": "fixedlhs"}[args.fixed_design])
    elif args.redraw_design != "tensor":
        parts.append(args.redraw_design)
    if args.clip > 0:
        parts.append(f"clip{args.clip:g}")
    parts.append(f"st{args.steps}")
    if args.stop_at is not None:
        parts.append(f"stop{args.stop_at}")
    return "_".join(parts)


TAG = run_tag()
if args.print_tag:
    print(TAG)
    raise SystemExit(0)
OUT.mkdir(parents=True, exist_ok=True)
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def build_net():
    if args.arch == "vanilla":
        return build_backbone("vanilla", width=args.width, depth=args.depth,
                              dtype=DT).to(DEV)
    cfg = dict(ff_dim=128, lff_hidden=128, lff_output=128,
               branch_layer_sizes=(128, 128, 64), head_hidden_sizes=(64,))
    if args.small:
        cfg = dict(ff_dim=64, lff_hidden=64, lff_output=64,
                   branch_layer_sizes=(64, 64, 32), head_hidden_sizes=(32,))
    return build_backbone("multiscale", width=0, depth=0,
                          multiscale_sigmas=tuple(args.sigmas),
                          use_branch_gates=True, dtype=DT, **cfg).to(DEV)


net = build_net()
psinet = None
if args.loss == "hsf":
    psinet = build_net()
    Qc = torch.nn.Parameter(torch.tensor(0.0, dtype=DT, device=DEV))


def psi_grad(xy):
    xy = xy.detach().requires_grad_(True)
    eta = xy[:, 1:2] / L
    p_ = Qc * eta + eta * (1 - eta) * psinet(2 * xy / L - 1)
    return torch.autograd.grad(p_.sum(), xy, create_graph=True)[0]


def head(xy):
    """u and grad u (and Laplacian if needed) at physical points xy (N, 2), autograd."""
    xi = xy[:, 0:1] / L
    return (1 - xi) + xi * (1 - xi) * net(2 * xy / L - 1)


def u_grads(xy, lap):
    xy = xy.detach().requires_grad_(True)
    u = head(xy)
    g = torch.autograd.grad(u.sum(), xy, create_graph=True)[0]
    if not lap:
        return u, g, None
    l = torch.autograd.grad(g[:, 0].sum(), xy, create_graph=True)[0][:, 0] + \
        torch.autograd.grad(g[:, 1].sum(), xy, create_graph=True)[0][:, 1]
    return u, g, l


# ---------------------------------------------------------------- test functions
nK = np.arange(1, args.K + 1); mK = np.arange(0, args.K)
lam = (nK[:, None] * np.pi / L) ** 2 + (mK[None, :] * np.pi / L) ** 2
vnorm2 = (L / 2) * np.where(mK == 0, L, L / 2)[None, :]
WT = torch.tensor(1.0 / (lam * vnorm2), dtype=DT, device=DEV)


def jitter(nx, ny):
    hx, hy = L / nx, L / ny
    return (np.arange(nx) + rng.random(nx)) * hx, (np.arange(ny) + rng.random(ny)) * hy, hx, hy


def grid_batch(nx, ny):
    """Jittered tensor grid: points (ny*nx, 2) in row-major (y, x), field values and weights."""
    x, y, hx, hy = jitter(nx, ny)
    Y, Yx, Yy = field.grid(x, y)
    X, Yg = np.meshgrid(x, y)
    t = lambda a: torch.tensor(a.reshape(-1), dtype=DT, device=DEV)
    return dict(x=x, y=y, hx=hx, hy=hy, xy=torch.tensor(np.stack([X.ravel(), Yg.ravel()], 1), dtype=DT, device=DEV),
                K=t(np.exp(Y)), Yx=t(Yx), Yy=t(Yy), nx=nx, ny=ny)


def cell_batch(n):
    """One point per cell with independent offsets: x = (i + U_ij) h, y = (j + V_ij) h (row-major (y, x))."""
    h = L / n
    i, j = np.meshgrid(np.arange(n), np.arange(n))
    x = (i + rng.random((n, n))) * h
    y = (j + rng.random((n, n))) * h
    Y, Yx, Yy = field.points(x.ravel(), y.ravel())
    t = lambda a: torch.tensor(np.asarray(a).reshape(-1), dtype=DT, device=DEV)
    return dict(xy=torch.tensor(np.stack([x.ravel(), y.ravel()], 1), dtype=DT, device=DEV),
                K=t(np.exp(Y)), Yx=t(Yx), Yy=t(Yy), nx=n, ny=n)


def lhs_batch(n):
    """Latin hypercube of n points: x = (P_k + U_k) L / n, y = (Q_k + V_k) L / n with random permutations P, Q."""
    x = (rng.permutation(n) + rng.random(n)) * L / n
    y = (rng.permutation(n) + rng.random(n)) * L / n
    Y, Yx, Yy = field.points(x, y)
    t = lambda a: torch.tensor(np.asarray(a).reshape(-1), dtype=DT, device=DEV)
    m = int(round(math.sqrt(n)))
    return dict(xy=torch.tensor(np.stack([x, y], 1), dtype=DT, device=DEV),
                K=t(np.exp(Y)), Yx=t(Yx), Yy=t(Yy), nx=m, ny=m)


def basis(x, y):
    a, c = np.pi * np.outer(x, nK) / L, np.pi * np.outer(y, mK) / L
    f = lambda z: torch.tensor(z, dtype=DT, device=DEV)
    return dict(Sx=f(np.sin(a)), dSx=f((nK * np.pi / L) * np.cos(a)),
                Cy=f(np.cos(c)), dCy=f(-(mK * np.pi / L) * np.sin(c)))


def hm1_coeffs(b, strong):
    """b_nm (K x K) for one jittered grid."""
    B = basis(b["x"], b["y"])
    w = b["hx"] * b["hy"]
    if strong:
        _, g, l = u_grads(b["xy"], lap=True)
        r = l + b["Yx"] * g[:, 0] + b["Yy"] * g[:, 1]
        R = (-b["K"] * r).reshape(b["ny"], b["nx"])
        coef = w * (B["Sx"].T @ R.T @ B["Cy"])
        # boundary term on y = 0 (n = -y) and y = L (n = +y):  int K du/dn v ds
        xb = b["x"]
        for yb, sgn in ((0.0, -1.0), (L, 1.0)):
            pts = torch.tensor(np.stack([xb, np.full_like(xb, yb)], 1), dtype=DT, device=DEV)
            _, gb, _ = u_grads(pts, lap=False)
            Kb = torch.tensor(np.exp(field.grid(xb, np.array([yb]))[0][0]), dtype=DT, device=DEV)
            cy = torch.tensor(np.cos(mK * np.pi * yb / L), dtype=DT, device=DEV)
            coef = coef + b["hx"] * torch.outer(B["Sx"].T @ (Kb * sgn * gb[:, 1]), cy)
        return coef
    _, g, _ = u_grads(b["xy"], lap=False)
    qx = (b["K"] * g[:, 0]).reshape(b["ny"], b["nx"]); qy = (b["K"] * g[:, 1]).reshape(b["ny"], b["nx"])
    return w * (B["dSx"].T @ qx.T @ B["Cy"] + B["Sx"].T @ qy.T @ B["dCy"])


nh = int(round(math.sqrt(args.npts / 2)))        # two grids nh x nh (H^-1)

FIXED = None                                     # --fixed-points: one draw, reused at every step
if args.fixed_points:
    if args.loss in ("hm1s", "hm1w"):
        raise SystemExit("--fixed-points is implemented for --loss l2, ritz, ritzl2, ritzl2b and hsf")
    FIXED = dict(b={"tensor": lambda: grid_batch(nq, nq), "cell": lambda: cell_batch(nq),
                    "lhs": lambda: lhs_batch(args.npts)}[args.fixed_design](),
                 xb=jitter(nq, 1)[0])            # tensor: same draw order as step 0 of a resampled run
    np.savez(OUT / f"points_{TAG}.npz", xy=FIXED["b"]["xy"].cpu().numpy(), x_boundary=FIXED["xb"])


REDRAW = {"tensor": lambda: grid_batch(nq, nq), "cell": lambda: cell_batch(nq), "lhs": lambda: lhs_batch(args.npts)}


def interior_batch():
    return FIXED["b"] if FIXED is not None else REDRAW[args.redraw_design]()


def boundary_x():
    return FIXED["xb"] if FIXED is not None else jitter(nq, 1)[0]


def loss_fn():
    if args.loss in ("hm1s", "hm1w"):
        s = args.loss == "hm1s"
        bA = hm1_coeffs(grid_batch(nh, nh), s); bB = hm1_coeffs(grid_batch(nh, nh), s)
        return (WT * bA * bB).sum()
    b = interior_batch()
    if args.loss == "ritz":
        _, g, _ = u_grads(b["xy"], lap=False)
        return L * L * (0.5 * b["K"] * (g * g).sum(1)).mean()
    if args.loss == "hsf":
        _, g, _ = u_grads(b["xy"], lap=False)
        gp = psi_grad(b["xy"])
        res = g + torch.stack([gp[:, 1], -gp[:, 0]], 1) / b["K"][:, None]
        return L * L * (b["K"] * (res * res).sum(1)).mean()
    if args.loss in ("ritzl2", "ritzl2b"):
        _, g, l = u_grads(b["xy"], lap=True)
        r = l + b["Yx"] * g[:, 0] + b["Yy"] * g[:, 1]
        out = L * L * (0.5 * b["K"] * ((g * g).sum(1) + ELL**2 * r**2)).mean()
        if args.loss == "ritzl2b":
            xb = boundary_x()
            pts = np.concatenate([np.stack([xb, np.zeros(nq)], 1), np.stack([xb, np.full(nq, L)], 1)])
            Kb = torch.tensor(np.concatenate([np.exp(field.grid(xb, np.array([0.0]))[0][0]),
                                              np.exp(field.grid(xb, np.array([L]))[0][0])]), dtype=DT, device=DEV)
            _, gb, _ = u_grads(torch.tensor(pts, dtype=DT, device=DEV), lap=False)
            out = out + 0.5 * ELL * L * (Kb * gb[:, 1] ** 2).mean() * 2     # two edges of length L
        return out
    _, g, l = u_grads(b["xy"], lap=True)
    r = l + b["Yx"] * g[:, 0] + b["Yy"] * g[:, 1]
    xb = boundary_x()
    pts = torch.tensor(np.concatenate([np.stack([xb, np.zeros(nq)], 1), np.stack([xb, np.full(nq, L)], 1)]), dtype=DT, device=DEV)
    _, gb, _ = u_grads(pts, lap=False)
    if args.weighting == "ID":
        return {"pde": (r ** 2).mean(), "neumann": (gb[:, 1] ** 2).mean()}
    return (r ** 2).mean() + args.lambda_n * (gb[:, 1] ** 2).mean()


# ---------------------------------------------------------------- evaluation
Ur, sr = REF["u"], REF["x"]                       # 128 x 128 nodes, rows = y
U_FACE = tpfa(np.exp(field.Yg), "faces")           # boundary-consistent reference (face_reference.py)
hr = sr[1] - sr[0]
XE, YE = np.meshgrid(sr, sr)
XYE = torch.tensor(np.stack([XE.ravel(), YE.ravel()], 1), dtype=DT, device=DEV)
Ufine, hf = REF["u"], REF["x"][1] - REF["x"][0]
Kn = np.exp(field.grid(sr, sr)[0])
gx_ref = np.gradient(Ufine, hf, axis=1)
gy_ref = np.gradient(Ufine, hf, axis=0)
Q_ref = float(REF["Q"])
trap = np.full(len(sr), hr); trap[[0, -1]] *= 0.5
W2 = np.outer(trap, trap)
# sine/cosine analysis of the error: e vanishes at x = 0, L
NA = 64
SA = np.sin(np.pi * np.outer(sr, np.arange(1, NA + 1)) / L) * trap[:, None]
CA = np.cos(np.pi * np.outer(sr, np.arange(0, NA)) / L) * trap[:, None]
nrm = (L / 2) * np.where(np.arange(NA) == 0, L, L / 2)


def evaluate():
    with torch.enable_grad():
        out = [u_grads(XYE[i:i + 16384], lap=False) for i in range(0, len(XYE), 16384)]
    u = torch.cat([o[0].detach() for o in out]).cpu().double().numpy().reshape(Ur.shape)
    g = torch.cat([o[1].detach() for o in out]).cpu().double().numpy()
    gx, gy = g[:, 0].reshape(Ur.shape), g[:, 1].reshape(Ur.shape)
    e = u - Ur
    rel = math.sqrt(np.sum(W2 * e**2) / np.sum(W2 * Ur**2))
    c = (SA.T @ e.T @ CA)                                 # (n, m) coefficients x norms
    E = c**2 / nrm[None, :]
    lo = E[:4, :5].sum() / E.sum()                        # wavelengths >= L/2: n <= 4, m <= 4
    en = math.sqrt(np.sum(W2 * Kn * ((gx - gx_ref) ** 2 + (gy - gy_ref) ** 2)) /
                   np.sum(W2 * Kn * (gx_ref**2 + gy_ref**2)))
    Q = -float(np.sum(W2 * Kn * gx)) / L
    ef = u - U_FACE
    rel_face = math.sqrt(np.sum(W2 * ef**2) / np.sum(W2 * U_FACE**2))
    _, _, share_face = error_spectrum(ef)
    return dict(rel=rel, rel_large=rel * math.sqrt(lo), rel_small=rel * math.sqrt(1 - lo),
                energy=en, Q_err=(Q - Q_ref) / Q_ref,
                rel_face=rel_face, max_face=float(HL * np.abs(ef).max()), share_large_face=share_face)


# ---------------------------------------------------------------- training
groups = [{"params": list(net.parameters()), "lr": args.lr}]
if psinet is not None:
    groups += [{"params": list(psinet.parameters()), "lr": args.lr}, {"params": [Qc], "lr": 10 * args.lr}]
opt = torch.optim.Adam(groups, lr=args.lr)
decay = (args.lr_end / args.lr) ** (1.0 / max(args.steps, 1))
sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=decay)
CLIP_PARAMS = [q for g in groups for q in g["params"]]
gn_hist: list = []                               # last 100 global gradient norms (--clip)


def clip_gradients() -> None:
    """Clip the global gradient norm at args.clip x the median of the last 100 norms, from step 21."""
    gn = float(torch.sqrt(sum((q.grad.double() ** 2).sum().cpu() for q in CLIP_PARAMS if q.grad is not None)))
    if len(gn_hist) >= 20:
        thr = args.clip * float(np.median(gn_hist))
        if gn > thr:
            for q in CLIP_PARAMS:
                if q.grad is not None:
                    q.grad.mul_(thr / gn)
    gn_hist.append(gn)
    del gn_hist[:-100]


npar = sum(q.numel() for q in net.parameters())
log(f"[{TAG}] device {DEV}, seed {args.seed} (points {POINTS_SEED}), arch {args.arch}, params {npar}, K-contrast {np.exp(np.ptp(field.Yg)):.0f}, points/step {args.npts}"
    + (f" (fixed, {args.fixed_design} design)" if args.fixed_points else f" (redrawn every step, {args.redraw_design})")
    + (f", clip {args.clip:g} x median" if args.clip > 0 else "")
    + (f", rms|grad Y| {RMS_GY:.1f}, ell {ELL:.4g}" if args.loss.startswith("ritzl2") else ""))
AW = None
if args.weighting == "ID":
    from adaptive_weights import AdaptiveLossWeights
    AW = AdaptiveLossWeights(["pde", "neumann"], mode="ID", update_every=100, alpha=0.9,
                             init_lambdas={"pde": 1.0, "neumann": args.lambda_n}, device=DEV)

CKPT = OUT / f"ckpt_{TAG}.pth"
start_step = 0
hist, run, run_raw = [], [], []
if args.resume and CKPT.exists():
    state = torch.load(CKPT, map_location=DEV, weights_only=False)
    net.load_state_dict(state["unet"])
    if psinet is not None and "psinet" in state:
        psinet.load_state_dict(state["psinet"])
        Qc.data.copy_(state["Qc"].to(DEV))
    opt.load_state_dict(state["opt"])
    sched.load_state_dict(state["sched"])
    if AW is not None and "lambdas" in state:
        AW.lambdas.update({k: torch.tensor(float(v), device=DEV)
                           for k, v in state["lambdas"].items()})
    hist = state["hist"]
    run = state["run"]
    run_raw = state["run_raw"]
    start_step = int(state["step"])
    torch.set_rng_state(state["cpu_rng"])
    if DEV.type == "cuda" and state.get("cuda_rng") is not None:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    rng.bit_generator.state = state["numpy_rng"]
    gn_hist[:] = state.get("gn_hist", [])
    log(f"resume {CKPT.name} at step {start_step}/{args.steps}")


def save_checkpoint(step: int) -> None:
    state = {
        "step": int(step), "hist": hist, "run": run, "run_raw": run_raw,
        "opt": opt.state_dict(), "sched": sched.state_dict(),
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if DEV.type == "cuda" else None,
        "numpy_rng": rng.bit_generator.state,
        "gn_hist": list(gn_hist),
    }
    state["unet"] = cpu_sd(net)
    if psinet is not None:
        state["psinet"] = cpu_sd(psinet)
        state["Qc"] = Qc.detach().cpu()
    if AW is not None:
        state["lambdas"] = AW.state_dict_for_logging()
    temporary = CKPT.with_suffix(CKPT.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(CKPT)


def cpu_sd(module):
    return {k: v.detach().cpu() for k, v in module.state_dict().items()}


t0 = time.time()
for step in range(start_step, args.steps + 1):
    if step % args.eval_every == 0 or step == args.steps:
        m = evaluate()
        m.update(step=step,
                 loss=float(np.mean(run)) if run else float("nan"),
                 loss_raw=float(np.mean(run_raw)) if run_raw else float("nan"),
                 secs=time.time() - t0)
        if AW is not None:
            m["lambdas"] = AW.state_dict_for_logging()
        hist.append(m); run, run_raw = [], []
        log(f"step {step:6d}  loss {m['loss']:.3e}  rel L2 {m['rel_face']:.3e} (k<=2 share {m['share_large_face']:.2f}, "
            f"max {m['max_face']:.2e})  [MODFLOW ref {m['rel']:.3e}]  energy {m['energy']:.3e}  "
            f"Q err {m['Q_err']:+.2e}  ({m['secs']:.0f}s)")
        json.dump(dict(args=vars(args), hist=hist), open(OUT / f"{TAG}.json", "w"), indent=1)
        if step % args.checkpoint_every == 0 or step == args.steps:
            save_checkpoint(step)
    if step == args.steps or (args.stop_at is not None and step >= args.stop_at):
        break
    opt.zero_grad(set_to_none=True)
    lo = loss_fn()
    raw = lo
    if isinstance(lo, dict):                       # inverse-Dirichlet weighting
        raw = (lo["pde"] + args.lambda_n * lo["neumann"]).detach()
        if AW.should_update(step):
            AW.update(net, losses=lo, step=step)
        lo = AW.weighted_sum(lo)
    lo.backward()
    if args.clip > 0:
        clip_gradients()
    opt.step(); sched.step()
    run.append(float(lo))
    run_raw.append(float(raw))
torch.save(cpu_sd(net) if psinet is None else {"unet": cpu_sd(net), "psinet": cpu_sd(psinet), "Qc": Qc.detach().cpu()},
           OUT / f"net_{TAG}.pth")
with torch.no_grad():
    U = torch.cat([head(XYE[i:i + 16384]) for i in range(0, len(XYE), 16384)]).cpu().double().numpy().reshape(Ur.shape)
np.savez_compressed(OUT / f"u_{TAG}.npz", u=U, s=sr)
log("done")

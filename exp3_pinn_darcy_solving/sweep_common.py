"""Shared pieces of the Case 2 sweeps (sweep_*.py): method and sampling definitions, run tags, a job
launcher that skips finished runs and resumes interrupted ones, and the evaluation of finished runs.

Each run is one call of train_rect.py.  Its files live in the sweep's output folder:
    <tag>.json  history and arguments          u_<tag>.npz      head on the 128 x 128 nodes
    net_<tag>.pth  trained network(s)           points_<tag>.npz the fixed collocation set (fixed runs)
    ckpt_<tag>.pth checkpoint (for --resume)    logs/<tag>.log   training log
The tag is g<gamma>_<method>_s<seed>[_n<N_r>][_fixed|_fixedcell|_fixedlhs]_st<steps>, as built by train_rect.py.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
STEPS = 50_000
DEFAULT_NPTS = 4096

# key: (label, train_rect.py arguments, tag part)
METHODS = {
    "vanilla": ("Vanilla PINN (ID)", ["--loss", "l2", "--weighting", "ID", "--arch", "vanilla"], "l2_ID_vanilla"),
    "fourier": ("Fourier PINN (ID)", ["--loss", "l2", "--weighting", "ID", "--arch", "multiscale", "--small"],
                "l2_ID_small"),
    "hsf": ("HSF-PINN", ["--loss", "hsf", "--arch", "multiscale", "--small"], "hsf_small"),
}
# key: (label, train_rect.py arguments, tag part)
SAMPLINGS = {
    "redrawn": ("redrawn every step", [], ""),
    "fixed_tensor": ("fixed, tensor grid", ["--fixed-points", "--fixed-design", "tensor"], "fixed"),
    "fixed_cell": ("fixed, per-cell", ["--fixed-points", "--fixed-design", "cell"], "fixedcell"),
    "fixed_lhs": ("fixed, LHS", ["--fixed-points", "--fixed-design", "lhs"], "fixedlhs"),
    "lhs_clip": ("LHS redrawn every step, clipped", ["--redraw-design", "lhs", "--clip", "2"], "lhs_clip2"),
}
COLORS = {"vanilla": "#0072B2", "fourier": "#D55E00", "hsf": "#009E73"}


@dataclass(frozen=True)
class Run:
    method: str
    gamma: float
    sampling: str = "redrawn"
    npts: int = DEFAULT_NPTS
    seed: int = 0
    steps: int = STEPS
    points_seed: int | None = None      # None: the points follow --seed (earlier runs)

    @property
    def tag(self) -> str:
        parts = [f"g{self.gamma:g}", METHODS[self.method][2], f"s{self.seed}"]
        if self.points_seed is not None and self.points_seed != self.seed:
            parts.append(f"p{self.points_seed}")
        if self.npts != DEFAULT_NPTS:
            parts.append(f"n{self.npts}")
        if SAMPLINGS[self.sampling][2]:
            parts.append(SAMPLINGS[self.sampling][2])
        parts.append(f"st{self.steps}")
        return "_".join(parts)

    def train_args(self) -> list[str]:
        return ["--gamma", f"{self.gamma:g}", *METHODS[self.method][1], "--npts", str(self.npts),
                *SAMPLINGS[self.sampling][1], "--seed", str(self.seed), "--steps", str(self.steps),
                *(["--points-seed", str(self.points_seed)] if self.points_seed is not None else [])]


def common_parser(description: str, out: str, residual_default: bool = True):
    import argparse
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0],
                   help="seeds: network initialization and collocation points (one run per seed)")
    p.add_argument("--device", default="auto",
                   help="auto | cpu | cuda | cuda:N, or a comma list (cuda:0,cuda:1): runs go to the least busy one")
    p.add_argument("--jobs", type=int, default=1, help="runs at the same time")
    p.add_argument("--threads", type=int, default=1, help="CPU threads per run (device cpu)")
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--out", default=out, help="output folder, relative to this folder")
    p.add_argument("--dry-run", action="store_true", help="print the train_rect.py commands and stop")
    p.add_argument("--summary-only", action="store_true", help="skip training, only summarize finished runs")
    p.add_argument("--no-summary", action="store_true", help="train only")
    if residual_default:
        p.add_argument("--no-residual", dest="residual", action="store_false",
                       help="summary without the residual ratio fresh / training points (faster)")
    else:
        p.add_argument("--residual", dest="residual", action="store_true",
                       help="add the residual ratio fresh / training points to the summary")
    return p


# ------------------------------------------------------------------------------------------ launcher
def finished(folder: Path, run: Run) -> bool:
    j, u = folder / f"{run.tag}.json", folder / f"u_{run.tag}.npz"
    if not (j.exists() and u.exists()):
        return False
    try:
        return int(json.loads(j.read_text())["hist"][-1]["step"]) == run.steps
    except (ValueError, KeyError, IndexError):
        return False


def reuse(run: Run, folder: Path, sources: list[Path], copy: bool = True) -> Path | None:
    """Copy a finished identical run (same tag) from another sweep folder instead of training it again."""
    for src in sources:
        if src.resolve() != folder.resolve() and finished(src, run):
            if not copy:
                return src
            for name in (f"{run.tag}.json", f"u_{run.tag}.npz", f"net_{run.tag}.pth", f"points_{run.tag}.npz",
                         f"logs/{run.tag}.log"):
                if (src / name).exists():
                    (folder / name).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src / name, folder / name)
            return src
    return None


def command(run: Run, out: str, device: str, threads: int) -> list[str]:
    return [sys.executable, "train_rect.py", *run.train_args(), "--device", device, "--threads", str(threads),
            "--resume", "--out", out]


def launch(runs: list[Run], out: str, device: str, jobs: int, threads: int, dry_run: bool,
           reuse_from: list[str] = ()) -> None:
    folder = ROOT / out
    devices = [d.strip() for d in device.split(",") if d.strip()]
    if not dry_run:
        (folder / "logs").mkdir(parents=True, exist_ok=True)
        with open(folder / "commands.txt", "a") as fh:            # one block per invocation
            fh.write(f"# {time.strftime('%Y-%m-%d %H:%M:%S')}  {' '.join(sys.argv)}\n")
            for r in runs:
                fh.write(" ".join(["python"] + command(r, out, devices[0], threads)[1:]) + "\n")
    todo = []
    for r in runs:
        if finished(folder, r):
            print(f"[skip] {r.tag} (finished)")
            continue
        src = reuse(r, folder, [ROOT / s for s in reuse_from], copy=not dry_run)
        if src is not None:
            print(f"[reuse] {r.tag} <- {src.relative_to(ROOT)}" + (" (would copy)" if dry_run else ""))
            continue
        todo.append(r)
    if dry_run:
        for i, r in enumerate(todo):                               # device shown: round robin over the list
            print(" ".join(["python"] + command(r, out, devices[i % len(devices)], threads)[1:]))
        return
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    running: list[tuple[Run, subprocess.Popen, float, str]] = []
    failed = []
    while todo or running:
        while todo and len(running) < jobs:
            r = todo.pop(0)
            dev = min(devices, key=lambda d: sum(1 for x in running if x[3] == d))     # least busy device
            log = open(folder / "logs" / f"{r.tag}.log", "a")
            print(f"[start] {r.tag} on {dev}  ({len(todo)} queued)", flush=True)
            running.append((r, subprocess.Popen(command(r, out, dev, threads), cwd=ROOT, env=env,
                                                stdout=log, stderr=subprocess.STDOUT), time.time(), dev))
        time.sleep(5)
        for item in list(running):
            r, proc, t0, _ = item
            if proc.poll() is not None:
                running.remove(item)
                ok = proc.returncode == 0 and finished(folder, r)
                print(f"[{'done' if ok else 'FAILED'}] {r.tag}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
                if not ok:
                    failed.append(r.tag)
    if failed:
        print("failed runs (see logs/):", ", ".join(failed))


# ------------------------------------------------------------------------------------------ evaluation
_REF: dict = {}


def reference(gamma: float):
    if gamma not in _REF:
        from face_reference import face_reference, trapezoid_weights
        fr = face_reference(gamma)
        _REF[gamma] = (fr, trapezoid_weights(fr["x"]))
    return _REF[gamma]


def evaluate(folder: Path, run: Run, residual: bool) -> dict:
    """rL2 / max error / large-scale share against the face reference, from u_<tag>.npz; optionally the ratio
    of the training loss density at fresh uniform points to its value at the run's own training points."""
    from face_reference import error_spectrum, rel_l2
    fr, W = reference(run.gamma)
    U = np.load(folder / f"u_{run.tag}.npz")["u"]
    e = U - fr["u"]
    hist = json.loads((folder / f"{run.tag}.json").read_text())["hist"]
    row = dict(asdict(run), tag=run.tag, method_label=METHODS[run.method][0],
               sampling_label=SAMPLINGS[run.sampling][0], rel_l2=rel_l2(e, fr["u"], W),
               max_abs=float(np.abs(e).max()), large_scale_share=error_spectrum(e)[2],
               final_loss=hist[-1].get("loss_raw", hist[-1].get("loss")), wall_s=hist[-1].get("secs"))
    if residual:
        row.update(residual_ratio(folder, run))
    return row


def _build(a: dict):
    import torch
    from helper_functions import build_backbone
    if a.get("arch") == "vanilla":
        return build_backbone("vanilla", width=a.get("width", 200), depth=a.get("depth", 3), dtype=torch.float32)
    cfg = dict(ff_dim=128, lff_hidden=128, lff_output=128, branch_layer_sizes=(128, 128, 64), head_hidden_sizes=(64,))
    if a.get("small"):
        cfg = dict(ff_dim=64, lff_hidden=64, lff_output=64, branch_layer_sizes=(64, 64, 32), head_hidden_sizes=(32,))
    return build_backbone("multiscale", width=0, depth=0, multiscale_sigmas=tuple(a.get("sigmas", (0.1, 1.0, 10.0))),
                          use_branch_gates=True, dtype=torch.float32, **cfg)


def residual_ratio(folder: Path, run: Run, n_fresh: int = 8 * 16384, seed: int = 12345) -> dict:
    import torch
    sys.path.insert(0, str(ROOT.parent))
    from fields import load_case2
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    a = json.loads((folder / f"{run.tag}.json").read_text())["args"]
    sd = torch.load(folder / f"net_{run.tag}.pth", map_location="cpu", weights_only=False)
    field, _ = load_case2(run.gamma, realization=a.get("realization", 0), n=128)
    L = field.L
    u = _build(a); u.load_state_dict(sd["unet"] if "unet" in sd else sd); u.eval()
    psi = Qc = None
    if "psinet" in sd:
        psi = _build(a); psi.load_state_dict(sd["psinet"]); psi.eval(); Qc = sd["Qc"].float()

    def density(xy: np.ndarray) -> np.ndarray:
        out = []
        for i in range(0, len(xy), 16384):
            c = xy[i:i + 16384]
            Y, Yx, Yy = field.points(c[:, 0], c[:, 1])
            z = torch.tensor(c, dtype=torch.float32, requires_grad=True)
            xi = z[:, 0:1] / L
            g = torch.autograd.grad(((1 - xi) + xi * (1 - xi) * u(2 * z / L - 1)).sum(), z, create_graph=psi is None)[0]
            if psi is None:                                  # strong form: r = Lap u + grad Y . grad u
                lap = torch.autograd.grad(g[:, 0].sum(), z, retain_graph=True)[0][:, 0] + \
                    torch.autograd.grad(g[:, 1].sum(), z)[0][:, 1]
                r = lap.detach().numpy() + Yx * g[:, 0].detach().numpy() + Yy * g[:, 1].detach().numpy()
                out.append(r ** 2)
            else:                                            # HSF: K |grad u + K^-1 curl psi|^2
                z2 = torch.tensor(c, dtype=torch.float32, requires_grad=True)
                eta = z2[:, 1:2] / L
                gp = torch.autograd.grad((Qc * eta + eta * (1 - eta) * psi(2 * z2 / L - 1)).sum(), z2)[0]
                K = np.exp(Y)
                res = g.detach().numpy() + np.stack([gp[:, 1].numpy(), -gp[:, 0].numpy()], 1) / K[:, None]
                out.append(K * (res ** 2).sum(1))
        return np.concatenate(out)

    pts = folder / f"points_{run.tag}.npz"
    if pts.exists():
        own = np.load(pts)["xy"].astype(float)
    else:                                                    # redrawn run: its step-0 jittered tensor grid
        rng = np.random.default_rng(1000 + (a.get("points_seed") if a.get("points_seed") is not None
                                            else a.get("seed", 0)))
        n = int(round(np.sqrt(run.npts)))
        x = (np.arange(n) + rng.random(n)) * L / n
        y = (np.arange(n) + rng.random(n)) * L / n
        X, Yg = np.meshgrid(x, y)
        own = np.stack([X.ravel(), Yg.ravel()], 1)
    fresh = np.random.default_rng(seed).random((n_fresh, 2)) * L
    f_own, f_fresh = float(density(own).mean()), float(density(fresh).mean())
    return dict(residual_train=f_own, residual_fresh=f_fresh, residual_ratio=f_fresh / f_own)


# ------------------------------------------------------------------------------------------ tables
def aggregate(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
    groups: dict = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for key, rs in groups.items():
        rel = np.array([r["rel_l2"] for r in rs])
        g = dict(zip(keys, key), method_label=rs[0]["method_label"], sampling_label=rs[0]["sampling_label"],
                 n_seeds=len(rs), seeds=[r["seed"] for r in rs], rel_l2_mean=float(rel.mean()),
                 rel_l2_std=float(rel.std(ddof=1)) if len(rs) > 1 else 0.0, rel_l2_min=float(rel.min()),
                 rel_l2_max=float(rel.max()), max_abs_mean=float(np.mean([r["max_abs"] for r in rs])),
                 large_scale_share_mean=float(np.mean([r["large_scale_share"] for r in rs])))
        if all("residual_ratio" in r for r in rs):
            g["residual_ratio_mean"] = float(np.mean([r["residual_ratio"] for r in rs]))
        out.append(g)
    return out


def write_tables(folder: Path, rows: list[dict], summary: list[dict]) -> None:
    for name, data in (("runs.csv", rows), ("summary.csv", summary)):
        if not data:
            continue
        cols = list(dict.fromkeys(k for d in data for k in d))
        with open(folder / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for d in data:
                w.writerow({k: (" ".join(map(str, v)) if isinstance(v, list) else v) for k, v in d.items()})
    (folder / "summary.json").write_text(json.dumps(dict(runs=rows, summary=summary), indent=1))


def tex_number(mean: float, std: float, n: int, bold: bool = False) -> str:
    e = int(np.floor(np.log10(abs(mean)))) if mean > 0 else 0
    m = mean / 10 ** e
    s = f"({m:.2f} \\pm {std / 10 ** e:.2f})\\times10^{{{e}}}" if n > 1 else f"{m:.2f}\\times10^{{{e}}}"
    return f"$\\mathbf{{{s}}}$" if bold else f"${s}$"


def collect(folder: Path, runs: list[Run], residual: bool) -> list[dict]:
    rows = []
    for r in runs:
        if finished(folder, r):
            rows.append(evaluate(folder, r, residual))
            msg = f"  {r.tag:<52s} rL2 {rows[-1]['rel_l2']:.3e}"
            if residual:
                msg += f"  residual fresh/train {rows[-1]['residual_ratio']:.2g}"
            print(msg, flush=True)
        else:
            print(f"  {r.tag:<52s} not finished")
    return rows


def sci(x: float) -> str:
    return "–" if x is None or not np.isfinite(x) else f"{x:.2e}"


def md_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def plot_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "font.size": 9,
                         "axes.labelsize": 9.5, "axes.titlesize": 9.5, "legend.fontsize": 8,
                         "xtick.labelsize": 8.5, "ytick.labelsize": 8.5})
    return plt

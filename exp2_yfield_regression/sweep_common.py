"""Shared pieces of the exp2 sweeps (sweep_*.py): architectures, run tags, a job launcher that skips
finished runs, and the summary tables and figures.  NumPy and matplotlib only (no torch), so the
summaries also run on a machine without torch.

Each run is one call of train_regression.py.  Its files live in the sweep's output folder:
    runs/<tag>.json     arguments, metrics, timing        preds/<tag>.npz   prediction on the 128 x 128 nodes
    weights/<tag>.pth   trained network (state_dict+meta) logs/<tag>.log    training log
The tag is g<gamma>_<arch>_s<seed>[_ep<epochs>...], with <arch> = vanilla<width> or <fourier arch>_nf<n_freq>
(make_tag below; train_regression.py uses the same function).
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
GAMMAS = [0.5, 0.2, 0.1, 0.05, 0.02]
EPOCHS = 50_000
N_FREQ = 64                     # Fourier frequencies per branch (feature dimension 2 * N_FREQ)
DEFAULTS = dict(width=200, depth=3, n_freq=N_FREQ, epochs=EPOCHS, lr=1e-3, realization=0, split_seed=0,
                train_frac=0.8, grid=128, dtype="float32")

# key: (label, train_regression.py --arch, vanilla width)
ARCHS = {
    "vanilla200": ("Vanilla DNN, 3 x 200", "vanilla", 200),
    "vanilla333": ("Vanilla DNN, 3 x 333", "vanilla", 333),
    "concat": ("Ms Fourier, concatenated, B learnable", "concat", None),
    "add_equal": ("Ms Fourier, additive, B learnable", "add_equal", None),
    "add_fixed": ("Ms Fourier, additive, B fixed", "add_fixed", None),
}
FOURIER = [k for k, v in ARCHS.items() if v[1] != "vanilla"]
# Okabe-Ito based; vanilla200 / vanilla333 also differ in line style and marker (CVD-safe with the legend).
STYLE = {
    "vanilla200": dict(color="#CC79A7", ls="--", marker="o", mfc="white"),
    "vanilla333": dict(color="#882255", ls="-", marker="o", mfc=None),
    "concat": dict(color="#0072B2", ls="-", marker="s", mfc=None),
    "add_equal": dict(color="#D55E00", ls="-", marker="^", mfc=None),
    "add_fixed": dict(color="#009E73", ls="-.", marker="D", mfc="white"),
}


def arch_key(arch: str, width: int) -> str:
    return f"vanilla{width}" if arch == "vanilla" else arch


def make_tag(arch: str, gamma: float, seed: int, **kw) -> str:
    """Run tag; parts for settings other than DEFAULTS are appended so no two settings share a tag."""
    o = {**DEFAULTS, **kw}
    if arch == "vanilla":
        a = f"vanilla{o['width']}" + (f"x{o['depth']}" if o["depth"] != 3 else "")
    else:
        a = f"{arch}_nf{o['n_freq']}"
    parts = [f"g{gamma:g}", a, f"s{seed}"]
    if o["epochs"] != EPOCHS:
        parts.append(f"ep{o['epochs']}")
    if o["lr"] != DEFAULTS["lr"]:
        parts.append(f"lr{o['lr']:g}")
    if o["realization"] != 0:
        parts.append(f"r{o['realization']}")
    if o["split_seed"] != 0:
        parts.append(f"split{o['split_seed']}")
    if o["train_frac"] != DEFAULTS["train_frac"]:
        parts.append(f"tr{o['train_frac']:g}")
    if o["grid"] != DEFAULTS["grid"]:
        parts.append(f"n{o['grid']}")
    if o["dtype"] != "float32":
        parts.append(o["dtype"])
    return "_".join(parts)


@dataclass(frozen=True)
class Run:
    arch: str                    # key of ARCHS
    gamma: float
    seed: int = 0
    n_freq: int = N_FREQ
    epochs: int = EPOCHS

    @property
    def tag(self) -> str:
        _, base, width = ARCHS[self.arch]
        kw = dict(epochs=self.epochs)
        if base == "vanilla":
            kw["width"] = width
        else:
            kw["n_freq"] = self.n_freq
        return make_tag(base, self.gamma, self.seed, **kw)

    def train_args(self) -> list[str]:
        _, base, width = ARCHS[self.arch]
        a = ["--gamma", f"{self.gamma:g}", "--arch", base]
        a += ["--width", str(width)] if base == "vanilla" else ["--n-freq", str(self.n_freq)]
        return a + ["--seed", str(self.seed), "--epochs", str(self.epochs)]


def common_parser(description: str, out: str, archs: list[str], arch_default: list[str],
                  seeds_default: list[int]):
    import argparse
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--archs", nargs="+", default=arch_default, choices=archs)
    p.add_argument("--seeds", type=int, nargs="+", default=seeds_default,
                   help="network-initialization seeds, one run per seed (the train/test split is fixed)")
    p.add_argument("--device", default="auto",
                   help="auto | cpu | cuda | cuda:N | mps, or a comma list such as cuda:0,cuda:1 to spread the "
                        "runs over several GPUs")
    p.add_argument("--jobs", type=int, default=None,
                   help="runs at the same time (default: 1, or one per device in a --device list)")
    p.add_argument("--threads", type=int, default=1, help="CPU threads per run (device cpu)")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--out", default=out, help="output folder, relative to this folder")
    p.add_argument("--dry-run", action="store_true", help="print the train_regression.py commands and stop")
    p.add_argument("--summary-only", action="store_true", help="skip training, only summarize finished runs")
    p.add_argument("--no-summary", action="store_true", help="train only")
    p.add_argument("--no-field-plots", action="store_true", help="summary without the best-seed field figures")
    return p


# ------------------------------------------------------------------------------------------ launcher
RUN_FILES = ("runs/{}.json", "preds/{}.npz", "weights/{}.pth", "logs/{}.log")


def finished(folder: Path, run: Run) -> bool:
    j, p = folder / "runs" / f"{run.tag}.json", folder / "preds" / f"{run.tag}.npz"
    if not (j.exists() and p.exists()):
        return False
    try:
        return "test" in json.loads(j.read_text())["metrics"]
    except (ValueError, KeyError):
        return False


def reuse(run: Run, folder: Path, sources: list[Path], copy: bool = True) -> Path | None:
    """Copy a finished identical run (same tag) from another sweep folder instead of training it again."""
    for src in sources:
        if src.resolve() != folder.resolve() and finished(src, run):
            if copy:
                for pattern in RUN_FILES:
                    name = pattern.format(run.tag)
                    if (src / name).exists():
                        (folder / name).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src / name, folder / name)
            return src
    return None


def command(run: Run, out: str, device: str, threads: int) -> list[str]:
    return [sys.executable, "train_regression.py", *run.train_args(), "--device", device,
            "--threads", str(threads), "--out", out]


def launch(runs: list[Run], out: str, device: str, jobs: int | None, threads: int, dry_run: bool,
           reuse_from: list[str] = ()) -> None:
    folder = ROOT / out
    devices = [d.strip() for d in device.split(",") if d.strip()]
    jobs = jobs or len(devices)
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
        for i, r in enumerate(todo):
            print(" ".join(["python"] + command(r, out, devices[i % len(devices)], threads)[1:]))
        print(f"{len(todo)} runs to train, {jobs} at a time")
        return
    (folder / "logs").mkdir(parents=True, exist_ok=True)
    with open(folder / "commands.txt", "a") as fh:            # one block per invocation
        fh.write(f"# {time.strftime('%Y-%m-%d %H:%M:%S')}  {' '.join(sys.argv)}\n")
        for i, r in enumerate(todo):
            fh.write(" ".join(["python"] + command(r, out, devices[i % len(devices)], threads)[1:]) + "\n")
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), PYTHONUNBUFFERED="1")
    running: list[tuple[Run, subprocess.Popen, float, str]] = []
    failed = []
    while todo or running:
        while todo and len(running) < jobs:
            r = todo.pop(0)
            dev = min(devices, key=lambda d: sum(x[3] == d for x in running))   # least busy device
            log = open(folder / "logs" / f"{r.tag}.log", "w")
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


# ------------------------------------------------------------------------------------------ summaries
def load_row(folder: Path, run: Run) -> dict:
    rec = json.loads((folder / "runs" / f"{run.tag}.json").read_text())
    m = rec["metrics"]
    return dict(tag=run.tag, arch=run.arch, label=ARCHS[run.arch][0], gamma=run.gamma, seed=run.seed,
                n_freq=rec.get("n_freq"), sigmas=rec.get("sigmas", []), n_parameters=rec["n_parameters"],
                rl2=m["test"]["rl2"], r2=m["test"]["r2"], max_abs=m["test"]["max_abs_error"],
                rmse=m["test"]["rmse"], psd_rl2=m["psd"]["psd_rl2"], psd_log_rl2=m["psd"]["psd_log_rl2"],
                rl2_all=m["all"]["rl2"], train_seconds=rec.get("train_seconds"), device=rec.get("device"))


def collect(folder: Path, runs: list[Run]) -> list[dict]:
    rows, missing = [], []
    for r in runs:
        if finished(folder, r):
            rows.append(load_row(folder, r))
        else:
            missing.append(r.tag)
    more = f" ... (+{len(missing) - 8})" if len(missing) > 8 else ""
    print(f"{len(rows)} finished runs" + (f", {len(missing)} not finished: {' '.join(missing[:8])}{more}"
                                          if missing else ""))
    return rows


def aggregate(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
    groups: dict = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for key, rs in groups.items():
        rel = np.array([r["rl2"] for r in rs])
        psd = np.array([r["psd_rl2"] for r in rs])
        sd = lambda v: float(v.std(ddof=1)) if len(v) > 1 else 0.0
        out.append(dict(zip(keys, key), label=rs[0]["label"], n_seeds=len(rs), seeds=[r["seed"] for r in rs],
                        n_parameters=rs[0]["n_parameters"], sigmas=rs[0]["sigmas"],
                        rl2_mean=float(rel.mean()), rl2_std=sd(rel), rl2_min=float(rel.min()),
                        rl2_max=float(rel.max()), best_seed=rs[int(rel.argmin())]["seed"],
                        worst_seed=rs[int(rel.argmax())]["seed"],
                        r2_mean=float(np.mean([r["r2"] for r in rs])),
                        max_abs_mean=float(np.mean([r["max_abs"] for r in rs])),
                        rmse_mean=float(np.mean([r["rmse"] for r in rs])),
                        psd_mean=float(psd.mean()), psd_std=sd(psd),
                        train_minutes_mean=float(np.mean([r["train_seconds"] or np.nan for r in rs])) / 60))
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


def tex_number(mean: float, std: float | None = None, bold: bool = False, digits: int = 2) -> str:
    e = int(np.floor(np.log10(abs(mean)))) if mean > 0 else 0
    m = mean / 10 ** e
    s = (f"({m:.{digits}f} \\pm {std / 10 ** e:.{digits}f})\\times10^{{{e}}}" if std is not None
         else f"{m:.{digits}f}\\times10^{{{e}}}")
    return f"$\\mathbf{{{s}}}$" if bold else f"${s}$"


def sci(x: float | None) -> str:
    return "–" if x is None or not np.isfinite(x) else f"{x:.3e}"


def md_table(header: list[str], rows: list[list[str]], align: str | None = None) -> str:
    align = align or "|" + "---|" + "---:|" * (len(header) - 1)
    lines = ["| " + " | ".join(header) + " |", align]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def plot_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "font.size": 9,
                         "axes.labelsize": 9.5, "axes.titlesize": 9.5, "legend.fontsize": 8,
                         "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.spines.top": False,
                         "axes.spines.right": False})
    return plt


def load_pred(folder: Path, tag: str) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    with np.load(folder / "preds" / f"{tag}.npz") as z:
        n = int(z["n"])
        return (np.asarray(z["y_ref"], float).reshape(n, n), np.asarray(z["y_pred"], float).reshape(n, n), n,
                np.asarray(z["idx_test"]))


def plot_field(folder: Path, tag: str, title: str, path: Path, L: float = 0.5) -> None:
    """Reference ln K, prediction and absolute error of one run (error colour scale of its own)."""
    plt = plot_style()
    ref, pred, _, _ = load_pred(folder, tag)
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0), constrained_layout=True)
    lo, hi = float(min(ref.min(), pred.min())), float(max(ref.max(), pred.max()))
    for ax, img, name, kw in ((axes[0], ref, r"reference $\ln K$", dict(vmin=lo, vmax=hi)),
                              (axes[1], pred, r"prediction", dict(vmin=lo, vmax=hi)),
                              (axes[2], np.abs(pred - ref), r"absolute error", dict(vmin=0.0))):
        im = ax.imshow(img, origin="lower", extent=[0, L, 0, L], cmap="rainbow", **kw)
        fig.colorbar(im, ax=ax, shrink=0.9)
        ax.set_title(name)
        ax.set_xlabel(r"$x_1$")
        ax.set_ylabel(r"$x_2$")
        ax.set_aspect("equal")
        for sp in ax.spines.values():
            sp.set_visible(True)
    fig.suptitle(title, fontsize=9.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)

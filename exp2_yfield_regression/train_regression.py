"""One exp2 run: regress the realization-0 ln K field on the 128 x 128 grid with one DNN backbone.

Data: the archived field data/outputs_logT/logT_gamma_<g>_realization_0_N128.npz, split once into 80 % training
and 20 % test nodes (numpy default_rng(--split-seed), the same split for every architecture and seed).
Training: full-batch Adam on the training nodes, --epochs epochs, learning rate --lr with cosine decay to
--lr-min, mean-squared error of ln K normalized to [0, 1] on the training nodes.

Architectures (--arch):
    vanilla    tanh MLP, --depth hidden layers of --width neurons (3 x 200: 81,201 params; 3 x 333: 223,777)
    concat     multi-scale learnable Fourier net: 3 branches, --n-freq frequencies each, branch outputs
               concatenated and passed to a tanh head (235,716 params at 64 frequencies)
    add_equal  additive multi-scale learnable Fourier net, u = sum_k u_k, every branch at the base
               learning rate (223,491 params at 64 frequencies)
    add_fixed  add_equal with the Fourier matrices frozen at their initialization (223,107 trainable params)
The Fourier branch scales are the validated set per gamma (additive.OPTIMAL_SIGMAS).

Seed: --seed sets the network initialization (random, numpy and torch, all devices); the data split has its
own --split-seed.  Device: --device auto | cpu | cuda | cuda:N | mps (auto: cuda, then mps, then cpu).

Output, in --out (created if missing), named by the run tag (sweep_common.make_tag):
    runs/<tag>.json     arguments, sigmas, parameter count, metrics (test, all nodes, radial PSD), timing
    preds/<tag>.npz     xy, n, y_ref, y_pred on all nodes, idx_test
    weights/<tag>.pth   {"state_dict", "meta"}; load with LogTNet(build_backbone(...)).load_state_dict
An interrupted run starts again from epoch 0 (there is no checkpoint).

    python train_regression.py --gamma 0.02 --arch add_equal --seed 0 --device cuda
    python train_regression.py --gamma 0.02 --arch vanilla --width 333 --seed 3 --device cpu --threads 4 \
        --out results/my_runs
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
PKG = BASE.parent
for path in (str(PKG), str(PKG / "data"), str(BASE)):
    if path not in sys.path:
        sys.path.insert(0, path)

from sweep_common import DEFAULTS, arch_key, make_tag  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--gamma", type=float, required=True, help="correlation length of the ln K field")
p.add_argument("--arch", choices=("vanilla", "concat", "add_equal", "add_fixed"), required=True)
p.add_argument("--width", type=int, default=DEFAULTS["width"], help="vanilla: neurons per hidden layer")
p.add_argument("--depth", type=int, default=DEFAULTS["depth"], help="vanilla: hidden layers")
p.add_argument("--n-freq", type=int, default=DEFAULTS["n_freq"],
               help="Fourier: frequencies per branch (feature dimension 2 x n-freq)")
p.add_argument("--seed", type=int, default=0, help="network initialization seed")
p.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
p.add_argument("--lr", type=float, default=DEFAULTS["lr"])
p.add_argument("--lr-min", type=float, default=1e-5, help="end of the cosine decay")
p.add_argument("--realization", type=int, default=DEFAULTS["realization"])
p.add_argument("--grid", type=int, default=DEFAULTS["grid"])
p.add_argument("--train-frac", type=float, default=DEFAULTS["train_frac"])
p.add_argument("--split-seed", type=int, default=DEFAULTS["split_seed"], help="seed of the train/test split")
p.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:N | mps")
p.add_argument("--threads", type=int, default=None, help="CPU threads (torch.set_num_threads)")
p.add_argument("--dtype", choices=("float32", "float64"), default=DEFAULTS["dtype"])
p.add_argument("--out", default="results/single_runs", help="output folder, relative to this folder")
p.add_argument("--overwrite", action="store_true", help="train even if the run is already finished")
p.add_argument("--print-tag", action="store_true", help="print the run tag and exit")
args = p.parse_args()

TAG = make_tag(args.arch, args.gamma, args.seed, width=args.width, depth=args.depth, n_freq=args.n_freq,
               epochs=args.epochs, lr=args.lr, realization=args.realization, split_seed=args.split_seed,
               train_frac=args.train_frac, grid=args.grid, dtype=args.dtype)
if args.print_tag:
    print(TAG)
    sys.exit(0)
if not (args.device in ("auto", "cpu", "cuda", "mps") or args.device.startswith("cuda:")):
    raise SystemExit(f"--device must be auto, cpu, cuda, cuda:N or mps, not {args.device!r}")
OUT = Path(args.out) if Path(args.out).is_absolute() else BASE / args.out
if (OUT / "runs" / f"{TAG}.json").exists() and (OUT / "preds" / f"{TAG}.npz").exists() and not args.overwrite:
    print(f"[{TAG}] already finished in {OUT} (use --overwrite to train again)")
    sys.exit(0)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from helper_functions import (build_backbone, build_field, save_json_atomic, save_network_state,  # noqa: E402
                              seed_everything, select_device, utc_now)
from kle_lognormal_gaussian_separable import radial_spectrum, rfft_power_2d  # noqa: E402
from additive import build_additive, optimal_sigmas  # noqa: E402
from field_data import build_samples  # noqa: E402
from transmissivity import LogTNet  # noqa: E402


def point_metrics(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    ref = np.asarray(ref, dtype=np.float64).reshape(-1)
    res = pred - ref
    centred = ref - ref.mean()
    return {"rl2": float(np.linalg.norm(res) / np.linalg.norm(ref)),
            "r2": float(1.0 - np.dot(res, res) / np.dot(centred, centred)),
            "max_abs_error": float(np.max(np.abs(res))),
            "rmse": float(np.sqrt(np.mean(res ** 2)))}


def psd_metrics(pred: np.ndarray, true: np.ndarray, n: int) -> dict[str, float]:
    """Relative error of the radial power spectrum (Hann window), linear and log10."""
    _, s_pred = radial_spectrum(rfft_power_2d(pred.reshape(n, n), window="hann"), n, n)
    _, s_true = radial_spectrum(rfft_power_2d(true.reshape(n, n), window="hann"), n, n)
    keep = s_true > 1e-12 * s_true.max()
    lp, lt = np.log10(s_pred[keep] + 1e-30), np.log10(s_true[keep] + 1e-30)
    return {"psd_rl2": float(np.linalg.norm(s_pred - s_true) / np.linalg.norm(s_true)),
            "psd_log_rl2": float(np.linalg.norm(lp - lt) / np.linalg.norm(lt))}


def build_net(device: torch.device, dtype: torch.dtype) -> tuple[torch.nn.Module, list[float], list[float]]:
    ff_dim = 2 * args.n_freq
    if args.arch == "vanilla":
        return build_backbone("vanilla", width=args.width, depth=args.depth, device=device, dtype=dtype), [], []
    sigmas = optimal_sigmas(args.gamma)
    if args.arch == "concat":
        net = build_backbone("multiscale", width=200, depth=3, ff_dim=ff_dim, multiscale_sigmas=tuple(sigmas),
                             lff_hidden=128, lff_output=128, branch_layer_sizes=(128, 128, 64),
                             head_hidden_sizes=(64,), fourier_lr_scale=1.0, use_branch_gates=True,
                             device=device, dtype=dtype)
    else:
        net = build_additive(sigmas, ff_dim=ff_dim, lr_scales=[1.0, 1.0, 1.0],
                             fixed_fourier=(args.arch == "add_fixed"), zero_init_out=False,
                             device=device, dtype=dtype)
    return net, sigmas, [1.0, 1.0, 1.0]


def main() -> None:
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    device = select_device(args.device, dtype)
    if args.threads:
        torch.set_num_threads(args.threads)
    seed_everything(args.seed)
    reference = build_field(args.gamma, args.realization, args.grid)
    samples = build_samples(reference, args.train_frac, args.split_seed)
    idx_train, idx_test = samples["idx_train"], samples["idx_test"]
    x_ref, y_ref, n = reference["x_ref"], reference["y_ref"], int(reference["nx"])
    y_train = y_ref[idx_train]
    y_min, y_scale = float(y_train.min()), float(y_train.max() - y_train.min())

    backbone, sigmas, scales = build_net(device, dtype)
    network = LogTNet(backbone, tuple(reference["bbox"]), y_min=y_min, y_scale=y_scale).to(device=device,
                                                                                         dtype=dtype)
    n_parameters = int(sum(q.numel() for q in network.parameters() if q.requires_grad))
    print(f"[{TAG}] device {device}, seed {args.seed}, arch {arch_key(args.arch, args.width)}, "
          f"sigmas {sigmas}, params {n_parameters}, train/test nodes {len(idx_train)}/{len(idx_test)}", flush=True)

    x_train = torch.as_tensor(x_ref[idx_train], device=device, dtype=dtype)
    y_target = torch.as_tensor(y_train[:, None], device=device, dtype=dtype)
    started = time.perf_counter()
    network.train_logTNet(x_train, y_target, epochs=args.epochs, lr=args.lr, batch_size=x_train.shape[0],
                          lbfgs_steps=0, print_every=args.epochs, seed=args.seed, progress=False,
                          lr_scheduler_config_dict={"type": "cosine", "T_max": args.epochs,
                                                    "eta_min": args.lr_min})
    train_seconds = time.perf_counter() - started

    network.eval()
    with torch.inference_mode():
        pred = network.logT(torch.as_tensor(x_ref, device=device, dtype=dtype)).cpu().numpy().reshape(-1)
    pred = pred.astype(np.float64)
    metrics = {"test": point_metrics(pred[idx_test], y_ref[idx_test]), "all": point_metrics(pred, y_ref),
               "psd": psd_metrics(pred, y_ref, n)}

    config = {k.replace("-", "_"): v for k, v in vars(args).items() if k not in ("print_tag", "overwrite")}
    record = dict(tag=TAG, arch=arch_key(args.arch, args.width), base_arch=args.arch, gamma=float(args.gamma),
                  seed=int(args.seed), width=args.width if args.arch == "vanilla" else None,
                  depth=args.depth if args.arch == "vanilla" else None,
                  n_freq=None if args.arch == "vanilla" else args.n_freq,
                  ff_dim=None if args.arch == "vanilla" else 2 * args.n_freq,
                  sigmas=[float(v) for v in sigmas], lr_scales=[float(v) for v in scales],
                  n_parameters=n_parameters, n_train=int(len(idx_train)), n_test=int(len(idx_test)),
                  train_seconds=float(train_seconds), device=str(device), metrics=metrics,
                  files=dict(weights=f"weights/{TAG}.pth", preds=f"preds/{TAG}.npz"), config=config,
                  created_at=utc_now(), torch=torch.__version__, python=platform.python_version())

    save_network_state(network, OUT / "weights" / f"{TAG}.pth",
                       meta={k: record[k] for k in ("tag", "arch", "base_arch", "gamma", "seed", "width", "depth",
                                                    "n_freq", "sigmas", "n_parameters", "config")})
    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "preds" / f"{TAG}.npz", xy=x_ref, n=n, y_ref=y_ref, y_pred=pred, idx_test=idx_test)
    save_json_atomic(record, OUT / "runs" / f"{TAG}.json")         # written last: marks the run finished
    t, ps = metrics["test"], metrics["psd"]
    print(f"[{TAG}] {train_seconds / 60:.1f} min  test rl2={t['rl2']:.3e} r2={t['r2']:.6f} "
          f"max={t['max_abs_error']:.3e} rmse={t['rmse']:.3e} psd={ps['psd_rl2']:.3e}", flush=True)
    print(json.dumps({"tag": TAG, "rl2": t["rl2"]}))


if __name__ == "__main__":
    main()

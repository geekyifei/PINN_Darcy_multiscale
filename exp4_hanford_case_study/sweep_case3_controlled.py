"""
sweep_case3_controlled.py — the four Case 3 PINNs trained under one controlled setup, then evaluated together.

  python sweep_case3_controlled.py --gpus 0 1 2 3          # one run per GPU, in parallel
  python sweep_case3_controlled.py --device cuda           # one after the other on one device
  python sweep_case3_controlled.py --device cpu cpu --threads 4 --methods strong hardD hsf
                                                           # two CPU runs at a time, 4 threads each
  python sweep_case3_controlled.py --gpus 0 1 --seeds 0 1  # 8 runs, queued on 2 GPUs
  python sweep_case3_controlled.py --dry-run               # print the commands and tags only
  python sweep_case3_controlled.py --eval-only             # evaluate finished runs, no training

Run from exp4_hanford_case_study/.  Methods (--methods):
  strong  strong-form PINN, Dirichlet and Neumann conditions as penalties    train_strongform.py --protocol fair
  dd      strong form, 6 subdomain networks with interface penalties         train_dd.py --protocol fair
  hardD   strong form, Dirichlet condition exact, Neumann as a penalty       train_strong_hardD.py
  hsf     HSF-PINN, both conditions built into the trial functions           train_hsf.py --protocol fair
                                                                             --head-arch concat

Common setup (fair.py), passed explicitly to every trainer:
  networks: the concatenated multi-scale learnable Fourier network (sigma = 0.1, 1, 10; 235,716 parameters) for
      every head network, for the HSF stream function too (--hsf-arch add: the additive networks of the
      manuscript HSF-PINN, with branch learning rates 10/3/1).
  Adam, --steps 30,000 steps; learning rate 1e-3 decaying exponentially to 1e-5 at the last step, the same for
      every network weight; only the five HSF void constants (scalars, not network weights) use 10 x, decaying
      by the same factor.
  gradient norm clipped at 2 x the median of the last 100 norms, from step 21.
  4,096 new uniform interior points every step.  Penalty runs: one new uniform point on every Dirichlet and
      Neumann edge every step (piecewise-linear Dirichlet data, the data of the exact-Dirichlet lift and of
      the HSF-PINN); the domain decomposition also draws 512 new interface points every step.
  inverse-Dirichlet loss weights for the penalty terms (capped at 1e6), updated every 100 steps.
  --seed sets the network initialization and the point streams.

Every trainer writes a checkpoint every 1000 steps and resumes from it, so after an interruption run the same
command again: finished runs (results/result_<tag>.npz present) are skipped.  Logs: results/logs/train_<tag>.log.
When all runs of a seed are finished, case3_table_numbers.py evaluates them and writes
results/case3_table_controlled_s<steps>[_seed<k>].{json,md,tex}; results/case3_controlled_s<steps>_runs.json
records the commands.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from training_utils import RESULTS

METHODS = ("strong", "dd", "hardD", "hsf")
LR, LR_FINAL, CLIP, N_COLLOC = 1e-3, 1e-5, 2.0, 4096
FAIR_STEPS = 50000                  # the trainers' default under --protocol fair: tags carry the steps otherwise


def tag(method: str, steps: int, seed: int, hsf_arch: str = "concat") -> str:
    """Result tag the trainer writes for these arguments (the tag rules of the four trainers)."""
    s = f"_seed{seed}" if seed else ""
    a = "_concat" if hsf_arch == "concat" else ""
    n = steps != FAIR_STEPS
    return {"strong": "strong_ID" + (f"_e{steps}" if n else "") + s + "_fair",
            "dd": "dd_ID" + (f"_e{steps}" if n else "") + s + "_fair",
            "hardD": "strong_hardD_ID" + (f"_s{steps}" if n else "") + s + "_fair",
            "hsf": "hsf" + a + s + (f"_s{steps}" if n else "") + "_fair"}[method]


def command(method: str, steps: int, seed: int, device: str, hsf_arch: str = "concat") -> list[str]:
    common = ["--device", device, "--seed", str(seed)]
    return [sys.executable] + {
        "strong": ["train_strongform.py", "--protocol", "fair", "--epochs", str(steps), "--weights", "ID",
                   "--n-colloc", str(N_COLLOC), "--clip", f"{CLIP:g}"],
        "dd": ["train_dd.py", "--protocol", "fair", "--epochs", str(steps), "--weights", "ID",
               "--n-colloc", str(N_COLLOC), "--clip", f"{CLIP:g}"],
        "hardD": ["train_strong_hardD.py", "--steps", str(steps), "--weights", "ID", "--n-colloc", str(N_COLLOC),
                  "--lr", f"{LR:g}", "--lr-final", f"{LR_FINAL:g}", "--clip", f"{CLIP:g}"],
        "hsf": ["train_hsf.py", "--protocol", "fair", "--head-arch", hsf_arch, "--steps", str(steps), "--batch", str(N_COLLOC),
                "--lr", f"{LR:g}", "--clip", f"{CLIP:g}"],
    }[method] + common


def done(t: str) -> bool:
    return (RESULTS / f"result_{t}.npz").exists() and (RESULTS / f"net_{t}.pth").exists()


def run_jobs(jobs, slots, threads):
    """Run jobs [(tag, cmd_without_device)] on the given device slots, at most one job per slot at a time."""
    logs = RESULTS / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    slots = [f"{d}#{i}" for i, d in enumerate(slots)]       # slot ids; the device is the part before '#'
    queue, running, failed = list(jobs), {}, []
    env = os.environ | ({"OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)} if threads else {})
    while queue or running:
        for slot in slots:
            if slot not in running and queue:
                t, cmd = queue.pop(0)
                cmd = [c if c != "@DEVICE" else slot.split("#")[0] for c in cmd]
                f = open(logs / f"train_{t}.log", "a")
                f.write(f"\n# {time.strftime('%Y-%m-%d %H:%M:%S')}  {' '.join(cmd)}\n"); f.flush()
                print(f"[{time.strftime('%H:%M:%S')}] start {t} on {slot.split('#')[0]}  (log: {logs / f'train_{t}.log'})", flush=True)
                running[slot] = (t, subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env), f)
        time.sleep(5)
        for slot, (t, p, f) in list(running.items()):
            if p.poll() is not None:
                f.close(); del running[slot]
                ok = p.returncode == 0 and done(t)
                print(f"[{time.strftime('%H:%M:%S')}] {'finished' if ok else 'FAILED'} {t} "
                      f"(exit {p.returncode})", flush=True)
                if not ok:
                    failed.append(t)
    return failed


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--gpus", nargs="*", default=None, help="GPU ids; one run per GPU at a time")
    ap.add_argument("--device", nargs="+", default=["cuda"],
                    help="device slots when --gpus is not given, one run per slot at a time (e.g. cpu cpu)")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    ap.add_argument("--hsf-arch", default="concat", choices=["concat", "add"],
                    help="HSF u and psi networks: concatenated (as the strong forms) or the manuscript's additive ones")
    ap.add_argument("--threads", type=int, default=None, help="OMP/MKL threads per run (CPU runs)")
    ap.add_argument("--flux-batches", type=int, default=32, help="4096-point batches for the uniform flux errors")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    if not Path("train_strongform.py").exists():
        raise SystemExit("run from exp4_hanford_case_study/")

    slots = [f"cuda:{g}" for g in args.gpus] if args.gpus else list(args.device)
    runs = [dict(method=m, seed=s, tag=tag(m, args.steps, s, args.hsf_arch),
                 cmd=command(m, args.steps, s, "@DEVICE", args.hsf_arch))
            for s in args.seeds for m in args.methods]
    print(f"{len(runs)} runs, {args.steps} steps, lr {LR:g} -> {LR_FINAL:g} (exponential), clip {CLIP:g} x median, "
          f"{N_COLLOC} new interior points per step; device slots {slots}")
    for r in runs:
        state = "done" if done(r["tag"]) else "to run"
        print(f"  {r['tag']:34s} {state:7s} {' '.join(c for c in r['cmd'][1:])}")
    if args.dry_run:
        return
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"case3_controlled_s{args.steps}_runs.json").write_text(json.dumps(
        dict(steps=args.steps, hsf_arch=args.hsf_arch, lr=LR, lr_final=LR_FINAL, clip=CLIP, n_colloc=N_COLLOC,
             runs=[dict(r, cmd=" ".join(r["cmd"][1:])) for r in runs]), indent=1))

    failed = []
    if not args.eval_only:
        todo = [(r["tag"], r["cmd"]) for r in runs if not done(r["tag"])]
        failed = run_jobs(todo, slots, args.threads) if todo else []

    try:
        import skfem  # noqa: F401  (the P2-FEM flux of the evaluation)
    except ImportError:
        print("scikit-fem is not installed in this environment: training done, evaluation skipped.  "
              "Run with --eval-only where scikit-fem is available (pip install scikit-fem).")
        if failed:
            raise SystemExit(f"failed runs: {failed} (see results/logs/train_<tag>.log)")
        return
    from case3_table_numbers import evaluate, write         # after training: loads torch models on the CPU
    for s in args.seeds:
        tags = {r["method"]: r["tag"] for r in runs if r["seed"] == s}
        missing = [t for t in tags.values() if not done(t)]
        if missing:
            print(f"seed {s}: not evaluated, unfinished runs {missing}")
            continue
        name = f"controlled_s{args.steps}" + ("_hsfadd" if args.hsf_arch == "add" else "") + (f"_seed{s}" if s else "")
        note = ("All head and stream-function networks are concatenated multi-scale Fourier feature networks. "
                if args.hsf_arch == "concat" else "") + (
                f"All runs: Adam for ${args.steps:,}$ steps".replace(",", "{,}") +
                r", learning rate $10^{-3}$ decaying exponentially to $10^{-5}$, gradient norm clipped at twice the "
                r"median of the last $100$ norms, and $4{,}096$ new interior points at every step.")
        write(evaluate(tags, args.flux_batches), name, caption_note=note)
    if failed:
        raise SystemExit(f"failed runs: {failed} (see results/logs/train_<tag>.log)")


if __name__ == "__main__":
    main()

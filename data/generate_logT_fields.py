"""Store every archived ``Y = ln K`` realization as its own file.

``data/outputs_logT/kle_gamma_<g>.npz`` holds the separable-KLE basis and the
coefficient seed, not the fields.  This script turns that back into fields --
one file per draw -- so the experiments never have to rebuild the KLE at run
time: they read the ``(logT, head)`` pair for the realization they want.

Files written
    data/outputs_logT/logT_gamma_<g>_realization_<r>_N<n>.npz
        logT (n, n), x, y_top, meta
    data/outputs_logT/logT_manifest.json
        the setup, a per-gamma summary and one row per file

Orientation
    ``logT`` is stored with **row 0 = top** (y descending), the same order the
    MODFLOW head files use, so ``head`` and ``logT`` of the same
    ``(gamma, realization)`` line up elementwise.  ``helper_functions.build_field``
    flips it to y-ascending for the regression sweep, and ``load_logT_field``
    returns both views.

Examples
    python data/generate_logT_fields.py                     # every draw: 5 x 200
    python data/generate_logT_fields.py --realizations 0 1 2
    python data/generate_logT_fields.py --gamma 0.05
    python data/generate_logT_fields.py --grid 256 --overwrite
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent          # data/
PKG_DIR = BASE_DIR.parent                           # repository root
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

from helper_functions import (GAMMAS, LOG_DIR, load_kle_archive, logT_field_path,
                              make_field_ensemble, save_json_atomic,
                              save_logT_field, utc_now)

SETUP = {
    "field": "Y = ln K (physical), separable Gaussian KLE",
    "source": "data/outputs_logT/kle_gamma_<g>.npz (basis + coefficient seed)",
    "domain": "[0, L] x [0, L], L = 0.5",
    "grid": "n x n cell centres, n = 128",
    "options": "mean_y = -3, var_y = 0.81, 200 draws, seed 20240",
    "orientation": "row 0 = top (y descending), MODFLOW node order",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--gamma", type=float, nargs="+", default=list(GAMMAS),
                        help="Correlation length(s) to write.")
    parser.add_argument("--realizations", type=int, nargs="+", default=None,
                        help="Which draws to write (default: all of them).")
    parser.add_argument("--grid", type=int, default=128,
                        help="Cells per side.")
    parser.add_argument("--out_dir", default=str(LOG_DIR))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_manifest(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open() as handle:
        return json.load(handle)


def summarise(entries: list[dict], gamma: float, grid: int) -> dict:
    entries = sorted(entries, key=lambda item: item["realization"])
    values = np.array([item["logT_mean"] for item in entries])
    return {
        "gamma": float(gamma), "grid": int(grid), "count": len(entries),
        "realizations": [item["realization"] for item in entries],
        "logT_range": [float(min(i["logT_min"] for i in entries)),
                       float(max(i["logT_max"] for i in entries))],
        "logT_mean_range": [float(values.min()), float(values.max())],
        "files": entries,
    }


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = PKG_DIR / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "logT_manifest.json"

    print(f"stored Y = ln K fields -> {out_dir}")
    print(f"  grid {args.grid}x{args.grid}, L=0.5, row 0 = top")

    previous = load_manifest(manifest_path)
    entries: dict[tuple[float, int], dict] = {}
    for block in previous.get("gammas", []):
        if int(block.get("grid", -1)) != int(args.grid):
            continue
        for item in block.get("files", []):
            entries[(float(block["gamma"]), int(item["realization"]))] = item

    started_all = time.perf_counter()
    for gamma in args.gamma:
        meta = load_kle_archive(gamma)
        wanted = (args.realizations if args.realizations is not None
                  else list(range(meta["n_real"])))
        todo = [r for r in wanted
                if args.overwrite
                or not (out_dir / logT_field_path(gamma, r, args.grid).name).exists()]
        print(f"\n=== gamma = {gamma:g}: {len(wanted)} requested, "
              f"{len(todo)} to write, {len(wanted) - len(todo)} already on disk")
        if not todo:
            continue

        n = args.grid
        dx = meta["Lx"] / n
        x = (np.arange(n) + 0.5) * dx
        y_ascending = (np.arange(n) + 0.5) * meta["Ly"] / n
        field, coefficients, _ = make_field_ensemble(gamma)

        started = time.perf_counter()
        for done, realization in enumerate(todo, start=1):
            block = coefficients[realization:realization + 1]
            Y = field.evaluate_on_grid(block, x, y_ascending)[0]   # (y, x)
            logT = np.ascontiguousarray(Y[::-1])                   # row 0 = top
            path = out_dir / logT_field_path(gamma, realization, n).name
            record = dict(
                logT=logT, x=x, y_top=y_ascending[::-1],
                meta=dict(gamma=float(gamma), realization=int(realization),
                          n=int(n), L=float(meta["Lx"]),
                          mean_y=float(meta["mean_y"]),
                          var_y=float(meta["var_y"]),
                          field_seed=int(meta["seed"]),
                          n_real=int(meta["n_real"])))
            save_logT_field(record, path)
            entries[(float(gamma), realization)] = dict(
                realization=int(realization), file=path.name,
                logT_min=float(logT.min()), logT_max=float(logT.max()),
                logT_mean=float(logT.mean()))
            if done % 25 == 0 or done == len(todo):
                elapsed = time.perf_counter() - started
                print(f"  {done:4d}/{len(todo)}  {elapsed:6.1f}s  "
                      f"({elapsed / done:.3f} s/file)")

    by_gamma: dict[float, list[dict]] = {}
    for (gamma, _), item in entries.items():
        by_gamma.setdefault(gamma, []).append(item)
    manifest = dict(
        created_at=previous.get("created_at", utc_now()),
        updated_at=utc_now(),
        setup=dict(SETUP, grid=f"{args.grid} x {args.grid} cell centres"),
        gammas=[summarise(items, gamma, args.grid)
                for gamma, items in sorted(by_gamma.items())],
    )
    save_json_atomic(manifest, manifest_path)

    total = sum(block["count"] for block in manifest["gammas"])
    print(f"\nwrote {manifest_path}  ({total} files over "
          f"{len(manifest['gammas'])} gamma, "
          f"{(time.perf_counter() - started_all) / 60:.1f} min this run)")


if __name__ == "__main__":
    main()

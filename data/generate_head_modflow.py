"""Solve the MODFLOW-2005 reference head for every stored ``Y = ln K`` field.

Each output file is the steady-state head driven by the conductivity of the
matching ``data/outputs_logT/logT_gamma_<g>_realization_<r>_N<n>.npz``, solved
through the model builder in ``2d_darcy_modflow_datagen/mf05_lib.py``.  The pair
shares one ``(gamma, realization)`` index, so
``run_pinn_darcy.py --realization r`` reads the field of draw ``r`` and the
head it produces.

Requires ``mf05_lib.py`` and the ``mf2005`` executable.  They are looked for in
``<repo>/2d_darcy_modflow_datagen``; if they live elsewhere, set the
``MODFLOW_DIR`` environment variable:

    MODFLOW_DIR=/path/to/2d_darcy_modflow_datagen python data/generate_head_modflow.py

Problem solved (identical for every file)
    div[ K grad u ] = 0                on [0, L] x [0, L],  L = 0.5
    u = 1 on the left column,  u = 0 on the right column
    no flow on the top and bottom rows

MODFLOW-2005 model
    one layer, unit thickness (top 0, bottom -1)
    1 stress period, 1 time step, steady state
    n x n block-centred cells of equal size, K = exp(logT) per cell
    left/right columns are constant-head (IBOUND = -1) fed by the CHD package
    top/bottom rows are no-flow (no flow package is added)
    PCG solver, MODFLOW defaults (hclose = rclose = 1e-5)

Conventions to keep in mind when reading the archives
    * head is stored with **row 0 = top** (y descending), the order MODFLOW
      uses and the order ``logT`` uses, so the pair lines up elementwise;
      ``helper_functions.load_head_field`` re-orients it for the PINN.
    * the constant-head cells sit at the *cell centres* x1 = dx/2 and
      x1 = L - dx/2, not on the domain edge -- that is the block-centred
      convention, not an error.  It biases the archived head against a
      node-centred solve by O(dx/L) (~2e-3 at 128), below the PINN accuracy
      this reference is used to measure.
    * ``discharge`` is the mid-plane flux sum(C_ij * dh), C from the harmonic
      interblock conductance, per unit thickness.

Files written
    data/output_head/head_gamma_<g>_realization_<r>_N<n>.npz
        head, x, y_top, discharge, meta
    data/output_head/manifest.json
        the setup above, a per-gamma summary, and one row per file

Examples
    python data/generate_head_modflow.py                     # every stored draw
    python data/generate_head_modflow.py --realizations 0 1 2
    python data/generate_head_modflow.py --gamma 0.05
    python data/generate_head_modflow.py --grid 256 --overwrite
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

from helper_functions import (GAMMAS, HEAD_DIR, head_field_path,
                              load_logT_field, logT_field_path,
                              modflow_head_from_cells, save_head_field,
                              save_json_atomic, utc_now)

SETUP = {
    "pde": "div[K grad u] = 0",
    "domain": "[0, L] x [0, L], L = 0.5",
    "dirichlet": "u = 1 on the left column, u = 0 on the right column",
    "neumann": "no flow on the top and bottom rows",
    "model": "MODFLOW-2005, one layer of unit thickness, steady state",
    "solver": "PCG, MODFLOW defaults (hclose = rclose = 1e-5)",
    "conductivity": "K = exp(logT) of the matching outputs_logT file",
    "conventions": {
        "array_order": "row 0 = top (y descending), MODFLOW node order",
        "dirichlet_location": "cell centres x1 = dx/2, x1 = L - dx/2",
        "discharge": "mid-plane sum(C_ij dh), harmonic interblock C",
        "contents": "head only; the conductivity is the logT file",
    },
    "field_source": "data/outputs_logT/logT_gamma_<g>_realization_<r>_N<n>.npz",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--gamma", type=float, nargs="+", default=list(GAMMAS),
                        help="Correlation length(s) to solve.")
    parser.add_argument("--realizations", type=int, nargs="+", default=None,
                        help="Which draws to solve (default: every stored one).")
    parser.add_argument("--grid", type=int, default=128,
                        help="Cells per side; must match the stored logT files.")
    parser.add_argument("--out_dir", default=str(HEAD_DIR))
    parser.add_argument("--logT_dir", default="",
                        help="Where the stored logT fields live "
                             "(default: data/outputs_logT).")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_manifest(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open() as handle:
        return json.load(handle)


def summarise(entries: list[dict], gamma: float, grid: int) -> dict:
    entries = sorted(entries, key=lambda item: item["realization"])
    return {
        "gamma": float(gamma), "grid": int(grid), "count": len(entries),
        "realizations": [item["realization"] for item in entries],
        "head_range": [min(i["head_min"] for i in entries),
                       max(i["head_max"] for i in entries)],
        "discharge_range": [min(i["discharge"] for i in entries),
                            max(i["discharge"] for i in entries)],
        "files": entries,
    }


def available_realizations(gamma: float, n: int, logT_dir=None) -> list[int]:
    """Which draws have a stored logT field for this gamma."""
    prefix = f"logT_gamma_{gamma:g}_realization_"
    suffix = f"_N{n}.npz"
    found = []
    for path in logT_field_path(gamma, 0, n, logT_dir).parent.glob(
            f"{prefix}*{suffix}"):
        middle = path.name[len(prefix):-len(suffix)]
        if middle.isdigit():
            found.append(int(middle))
    return sorted(found)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = PKG_DIR / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    logT_dir = Path(args.logT_dir) if args.logT_dir else None

    print(f"MODFLOW-2005 reference heads -> {out_dir}")
    print(f"  grid {args.grid}x{args.grid}, L=0.5, u_left=1, u_right=0, "
          f"no flow top/bottom")

    previous = load_manifest(manifest_path)
    entries: dict[tuple[float, int], dict] = {}
    for block in previous.get("gammas", []):
        if int(block.get("grid", -1)) != int(args.grid):
            continue
        for item in block.get("files", []):
            entries[(float(block["gamma"]), int(item["realization"]))] = item

    started_all = time.perf_counter()
    for gamma in args.gamma:
        stored = available_realizations(gamma, args.grid, logT_dir)
        if not stored:
            raise FileNotFoundError(
                f"no stored logT files for gamma={gamma:g} on an "
                f"{args.grid}x{args.grid} grid -- run generate_logT_fields.py "
                f"first")
        wanted = stored if args.realizations is None else args.realizations
        missing = [r for r in wanted if r not in stored]
        if missing:
            raise FileNotFoundError(
                f"gamma={gamma:g}: no logT field for realization(s) {missing}; "
                f"run generate_logT_fields.py --gamma {gamma:g} "
                f"--realizations {' '.join(map(str, missing))}")
        todo = [r for r in wanted
                if args.overwrite
                or not (out_dir / head_field_path(gamma, r, args.grid).name).exists()]
        print(f"\n=== gamma = {gamma:g}: {len(wanted)} requested, "
              f"{len(todo)} to solve, {len(wanted) - len(todo)} already on disk")

        started = time.perf_counter()
        for done, realization in enumerate(todo, start=1):
            stored_field = load_logT_field(gamma, realization, args.grid,
                                           logT_dir)
            result = modflow_head_from_cells(
                np.exp(stored_field["logT"]), n=args.grid,
                L=float(stored_field["meta"]["L"]))
            path = out_dir / head_field_path(gamma, realization, args.grid).name
            result["meta"] = dict(
                gamma=float(gamma), realization=int(realization),
                n=int(args.grid), L=float(stored_field["meta"]["L"]),
                u_left=float(result["u_left"]), u_right=float(result["u_right"]))
            save_head_field(result, path)
            head = result["head_top"]
            entries[(float(gamma), realization)] = dict(
                realization=int(realization), file=path.name,
                head_min=float(head.min()), head_max=float(head.max()),
                discharge=float(result["discharge"]))
            if done % 25 == 0 or done == len(todo):
                elapsed = time.perf_counter() - started
                print(f"  {done:4d}/{len(todo)}  {elapsed:6.1f}s  "
                      f"({elapsed / done:.2f} s/file)")

    by_gamma: dict[float, list[dict]] = {}
    for (gamma, _), item in entries.items():
        by_gamma.setdefault(gamma, []).append(item)
    manifest = dict(
        created_at=previous.get("created_at", utc_now()),
        updated_at=utc_now(),
        setup=dict(SETUP, grid=f"{args.grid} x {args.grid} block-centred cells"),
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

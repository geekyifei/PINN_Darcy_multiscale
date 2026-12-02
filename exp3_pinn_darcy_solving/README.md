# exp3 — Case 2: PINNs for the 2-D Darcy problem (Section 4.3: Fig. 6, Table 3)

Solve

\[
-\nabla\cdot(K\nabla u)=0
\]

on `[0, L]^2` (`L = 0.5`) with `u = 1` at `x1 = 0`, `u = 0` at `x1 = L` and no flow at `x2 = 0, L`.  The
conductivity is the realization-0 `ln K` field on 128 × 128 cells
(`data/outputs_logT/logT_gamma_<g>_realization_0_N128.npz`).  Heads are reported in units of `h_l - h_r = 14.19`.
Three methods are compared at five correlation lengths: the vanilla PINN and the Fourier PINN (strong form,
inverse-Dirichlet weights) and the HSF-PINN.

## Scripts

| File | What it does |
|---|---|
| `train_rect.py` | one training run: loss (`--loss l2` strong form, `--loss hsf` HSF-PINN), network, collocation sampling, seed, device; evaluates the head against both references during training and writes the run's files |
| `sweep_case2_controlled.py` | the Case 2 sweep: three methods × five γ × five initializations under one protocol (below), then the summary, Table 3 layout and figures |
| `sweep_common.py` | shared by the sweep: method and sampling definitions, run tags, a job launcher that skips finished runs and resumes interrupted ones, evaluation of finished runs, tables |
| `plot_error_grid.py` | Fig. 6: reference head and absolute head errors of the three methods per γ, against the face reference |
| `plot_loss_curves.py` | unweighted training-loss curves of the three methods, one panel per method, one curve per γ |
| `face_reference.py` | the boundary-consistent reference head (cell-centred TPFA with the Dirichlet conditions on the boundary faces) and the head-error sine spectrum; run on its own, it checks the reference against MODFLOW and a 512² grid → `results/reference_check.json` |
| `fields.py` | loads the realization-0 ln K field and the archived MODFLOW head |
| `adaptive_weights.py` | inverse-Dirichlet (and other) adaptive loss weights for the strong-form terms |
| `error_spectra_and_reference_check/error_spectrum_cn.py` | sine coefficients \|c_k\| of the head error along x1 (k = 1/2, 1, 3/2, …) for the seed-0 runs, and the large-scale share k ≤ 2 → `error_spectra_and_reference_check/results/error_spectrum_cn.json` |

Shared modules from the repository root: `helper_functions.py` (network backbones via
`neural_networks_backbones.py`).

## Results

| File | Content | Used for |
|---|---|---|
| `results/sweep_gamma_with_collocation_redrawn/` | the seed-0 runs of the three methods at five γ (see below) | Table 3, Fig. 6, the \|c_k\| ratios in the Case 2 text |
| `results/reference_check.json` | face reference against MODFLOW (rL2, max) and against a 512² face reference, per γ | choice of reference (table below) |
| `error_spectra_and_reference_check/results/error_spectrum_cn.json` | per run: wavenumbers k, RMS sine coefficients \|c_k\|, large-scale share (1-D and 2-D), RMS error | the \|c_k\| ratios in the Case 2 text |
| `results/sweep_case2_controlled/` | created by `sweep_case2_controlled.py` | |

Inside `results/sweep_gamma_with_collocation_redrawn/`:

| File | Content |
|---|---|
| `g<γ>_<method>_s0_st50000.json` (15) | one run: arguments and training history (losses, errors every 500 steps) |
| `u_g<γ>_<method>_s0_st50000.npz` (15) | the head on the 128 × 128 nodes after 50,000 steps |
| `net_g<γ>_<method>_s0_st50000.pth` (15) | trained network(s) |
| `logs/<tag>.log` (12) | training logs (three runs have none) |
| `runs.csv` | one row per run: rL2, maximum error, large-scale error share (k ≤ 2), final loss, wall time |
| `summary.md`, `summary.csv`, `summary.json`, `summary.tex` | errors per method and γ; `summary.tex` is the rL2 table |
| `figures/error_grid.{png,pdf}` | the error-map grid of Fig. 6 |
| `figures/loss_curves.{png,pdf}` | training-loss curves |

Method tags: `l2_ID_vanilla` (vanilla PINN, tanh MLP 3 × 200), `l2_ID_small` (Fourier PINN, multi-scale Fourier
network `--small`, σ = 0.1, 1, 10), `hsf_small` (HSF-PINN, two `--small` networks and the discharge).

These runs used 50,000 Adam steps, a learning rate decaying exponentially from 1e-3 to 1e-5, a new jittered
64 × 64 tensor grid of points every step (`--redraw-design tensor`, the default) and no gradient clipping.  They
were launched by an earlier driver that was moved out in the cleanup; each run is one `train_rect.py` call
whose arguments are stored in its JSON file.  `error_spectrum_cn.py` still reads them under their earlier names
(`results/u_g<γ>_<method>_st50000.npz`), so point it at `u_g<γ>_<method>_s0_st50000.npz` in this folder before
running it.

Relative L2 errors against the face reference:

| γ | Vanilla PINN (ID) | Fourier PINN (ID) | HSF-PINN |
|---|---|---|---|
| 0.02 | 2.04e-01 | 2.74e-01 | 6.16e-04 |
| 0.05 | 2.48e-02 | 4.91e-02 | 1.54e-04 |
| 0.1 | 6.23e-03 | 9.84e-04 | 5.04e-05 |
| 0.2 | 3.23e-03 | 5.88e-05 | 2.19e-05 |
| 0.5 | 4.76e-04 | 1.03e-05 | 7.96e-06 |

## The controlled sweep (`sweep_case2_controlled.py`)

One protocol for all three methods (`train_rect.py --redraw-design lhs --clip 2`): Adam, 50,000 steps, learning
rate 1e-3 decaying exponentially to 1e-5 (HSF discharge: 10 ×, same decay); a new Latin hypercube of 4,096
interior points at every step (strong form: also 64 stratified no-flow points on each wall); global gradient norm
clipped at 2 × the median of the last 100 norms from step 21; inverse-Dirichlet weights for the strong form.
`--seeds` (default 0–4) sets only the network initialization; the point stream is the same for every seed
(`--points-seed`, default 0).  Tags: `g<γ>_<method>_s<seed>_lhs_clip2_st50000`.

```bash
python sweep_case2_controlled.py --dry-run
python sweep_case2_controlled.py --device cuda:0,cuda:1,cuda:2,cuda:3 --jobs 8     # GPUs, 2 runs per GPU
python sweep_case2_controlled.py --device cpu --jobs 24 --threads 1                # CPU cores
python sweep_case2_controlled.py --summary-only                                    # tables and figures
```

Outputs in `results/sweep_case2_controlled/`: `summary.md` (rL2 and maximum error, mean ± std; ratios to the
HSF-PINN including \|c_k\| at k = 1/2 and 16), `table_case2.tex`, `runs.csv`, `summary.csv/.json`,
`figures/error_grid`, `figures/loss_curves`, and the per-run files listed above.

## One run, seeds and devices

```bash
python train_rect.py --gamma 0.02 --loss hsf --small --redraw-design lhs --clip 2 --seed 1 --device cuda
python train_rect.py --gamma 0.02 --loss l2 --weighting ID --arch vanilla --redraw-design lhs --clip 2 --device cpu --threads 4
python face_reference.py                     # reference check → results/reference_check.json
```

* `--seed s` seeds the network initialization and, unless `--points-seed p` is given, the collocation points.
* `--redraw-design tensor | cell | lhs` chooses how points are redrawn every step; `--fixed-points
  --fixed-design ...` keeps one set for all steps.
* `--device auto | cpu | cuda | cuda:N`; `--threads` for CPU runs; `--resume` continues from `ckpt_<tag>.pth`.

## Reference head

The archived MODFLOW head (`data/output_head`) imposes `u = 1` and `u = 0` in constant-head cells, i.e. at the
first and last cell centres `x1 = h/2` and `x1 = L − h/2`; the PDE and every PINN impose them on the boundary
faces `x1 = 0, L`.  This half-cell offset alone changes the head by `rL2 = 2.3e-3`–`3.3e-3` (max 0.05–0.12),
more than the HSF-PINN error at every γ.  `face_reference.py` therefore builds a boundary-consistent reference
on the same 128 × 128 cells: the same cell-centred two-point-flux scheme as MODFLOW (harmonic-mean interface
conductances, no flow at `x2 = 0, L`) with the Dirichlet conditions on the boundary faces (half-cell conductance
`2K`).  `results/reference_check.json`:

| γ | TPFA with constant-head cells vs MODFLOW | face reference vs MODFLOW (rL2 / max) | 128² vs 512² face reference |
|---|---|---|---|
| 0.5 | 1.1e-5 | 3.11e-3 / 0.050 | 7.1e-6 |
| 0.2 | 8.2e-6 | 2.64e-3 / 0.048 | 1.9e-5 |
| 0.1 | 7.4e-6 | 3.25e-3 / 0.093 | 4.5e-5 |
| 0.05 | 1.1e-5 | 2.28e-3 / 0.083 | 1.4e-4 |
| 0.02 | 1.1e-5 | 3.19e-3 / 0.119 | 3.6e-4 |

The last column is the discretization error of the 128² reference itself; HSF-PINN errors for γ ≥ 0.05 are of
that size.  `train_rect.py` logs both references (`rel_face`, `max_face`, `share_large_face` and the MODFLOW
`rel`).

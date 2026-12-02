# exp4 — Case 3: groundwater flow at the Hanford Site (Section 4.4: Figs. 8–10, Table 4)

The steady 2-D Hanford flow model on the 16x mesh of Yeung et al. (23,600 cells, five voids), with the
Gaussian-process-interpolated ln T field.  Four PINNs (strong form, domain-decomposed strong form, strong form
with exact Dirichlet condition, HSF-PINN) are trained under one protocol and compared against a P2
finite-element reference head.

## Scripts

| File | What it does |
|---|---|
| `sweep_case3_controlled.py` | trains the four PINNs under one protocol (queued on the devices given), then calls `case3_table_numbers.py`; `--eval-only` only evaluates |
| `train_strongform.py` | strong-form PINN; Dirichlet and Neumann conditions as penalties at boundary-edge points (`darcy.py`) |
| `train_dd.py` | strong-form PINN on 3 × 3 blocks of the bounding box (six subdomain networks after merging small blocks) with interface penalties |
| `train_strong_hardD.py` | strong-form PINN with the Dirichlet condition imposed exactly through the HSF lift (`u = G + φ_D N`), Neumann as a penalty |
| `train_hsf.py` | HSF-PINN (`hsf.py`); `--head-arch concat` uses the concatenated network for u and ψ |
| `fair.py` | the common training protocol (`--protocol fair`) used by all four trainers |
| `case3_table_numbers.py` | head and flux errors of the four runs (Table 4) → `results/case3_table_<name>.{json,md,tex}` |
| `case3_fair_summary.py` | reads the training histories (used by `case3_table_numbers.py`); on its own, a short head-error summary |
| `case3_plots.py` | Fig. 8 (`case3_lnT`: reference ln T, ŷ, error) and Fig. 9 (`case3_head`: reference head and head errors) → `figures/` |
| `case3_flux.py` | Fig. 10 (`case3_flux_errors`: reference flux and flux errors) → `figures/`; caches the fluxes in `results/case3_flux_<tags>.npz`; also imported by `case3_table_numbers.py` |
| `case3_lnT_compare.py` | ŷ against a plain tanh MLP of the same size: ln T errors, gradient errors, and the TPFA head change each causes → `figures/case3_lnT_compare.json` |
| `train_logT.py` | fits the frozen ln T network ŷ to the GP field (values and gradients); `--arch vanilla` fits the comparison MLP |
| `fem_reference.py` | P2 finite-element reference head on a Delaunay mesh of the domain → `data/fem_ref_<area>.npz` |
| `data/mat_to_h5py.py` | builds `data/hanford_gp_16x.h5` from the MRST files (mesh, boundary data, GP ln T, TPFA head) |

Modules:

| File | What it is |
|---|---|
| `neural_networks.py` | the multi-scale learnable Fourier network (Section 3.1): concatenated and additive variants |
| `transmissivity.py` | `LogTNet`, the network representation of ln T, and its loader |
| `darcy.py` | strong-form loss (PDE residual and boundary penalties) |
| `hsf.py` | HSF-PINN loss, stream-function boundary lift and void constants |
| `ritz.py` | Deep Ritz energy loss; its Dirichlet lift (`DirichletLift`) and point sampler are used by the HSF-PINN, the exact-Dirichlet PINN, the table script and the FEM reference |
| `adaptive_weights.py` | inverse-Dirichlet (and other) adaptive loss weights |
| `gp_field.py` | the continuous GP-interpolated ln T field (Matérn 5/2 posterior mean of the 1x cell values) and its gradient |
| `irregular_mesh_loader.py` | loads the mesh, boundary edges and fields from `hanford_gp_16x.h5` |
| `tpfa.py` | two-point flux approximation of the flow problem on the cell-centred mesh |
| `metrics.py` | head-error metrics |
| `training_utils.py` | file locations, command line, seeding, device choice, normalization, loading of mesh and FEM reference |

## Protocol (`--protocol fair`, as in the manuscript)

- Every network, i.e. each head network and the HSF stream-function network, is the concatenated multi-scale
  learnable Fourier network (σ = 0.1, 1, 10; 235,716 parameters).
- Adam, 50,000 steps, learning rate 1e-3 → 1e-5 exponential, the same for every network weight; the five HSF void
  constants use 10 × that rate with the same decay.
- Gradient norm clipped at 2 × the median of the last 100 norms, from step 21.
- 4,096 new uniform interior points every step; one new point on every Dirichlet (704) and Neumann (768) edge
  every step for the penalty terms, with piecewise-linear Dirichlet data; 512 new interface points every step (DD).
- Inverse-Dirichlet weights for the penalty terms.  Seed 0.

## Results (`results/`)

| File | Content | Used for |
|---|---|---|
| `result_<tag>.npz` (4) | head at the 23,600 centroids and training history | Table 4, Fig. 9 |
| `net_<tag>.pth` (4) | trained networks (HSF: both networks and the void constants) | flux errors, Fig. 10 |
| `logs/train_<tag>.log` (4), `sweep_s50000.log` | training logs, sweep log | |
| `case3_controlled_s50000_runs.json` | the commands of the four runs | |
| `case3_table_controlled_s50000.{json,md,tex}` | head RMSE, ε∞, ε_h; flux errors; wall-clock time; RMSE change over the last 5,000 steps | Table 4 |
| `case3_flux_s50000.json` | flux errors of the four runs | Table 4, Fig. 10 |
| `case3_flux_strong_ID_fair_dd_ID_fair_hsf_concat_fair.npz` | cached fluxes for `case3_flux.py --figure-only` | Fig. 10 |
| `case3_head_s50000.png`, `case3_flux_errors_s50000.png` | previews of Figs. 9 and 10 | |
| `logTnet.pth`, `logTnet_meta.npz` | the frozen ŷ network used by every PINN, and its scaling | all runs, Fig. 8 |
| `logTnet_vanilla3x343.pth`, `logTnet_vanilla3x343_meta.npz`, `logs/train_logT_vanilla.log` | the comparison MLP (3 × 343, 237,357 parameters) | ŷ paragraph |
| `case3_lnT_compare.json` | ŷ and MLP errors and their effect on the TPFA head | ŷ paragraph |

Run tags: `strong_ID_fair`, `dd_ID_fair`, `strong_hardD_ID_fair`, `hsf_concat_fair`.

## Data (`data/`)

| File | Content |
|---|---|
| `hanford_gp_16x.h5` | 16x mesh, boundary data, GP-interpolated ln T, TPFA head (built by `mat_to_h5py.py`) |
| `fem_ref_1e-06.npz` | P2-FEM reference: head at the centroids (`u16`), mesh (`p`, `t`) and the P2 solution (545,616 DOFs) |
| `geom/geom_{1x,4x,16x}.mat` | MRST mesh geometry at three resolutions (the manuscript uses 16x) |
| `bc/bc_{1x,4x,16x}.mat` | MRST boundary conditions |
| `RF1/conduct_log_RF1_{1x,4x,16x}.mat` | MRST log-transmissivity cell values; the GP field interpolates the 1x values |

## Commands

Run from this folder.

```bash
python sweep_case3_controlled.py --steps 50000 --gpus 0 1 2 3     # the four manuscript runs, one per GPU
python sweep_case3_controlled.py --steps 50000 --dry-run          # commands and run tags only
python sweep_case3_controlled.py --steps 50000 --eval-only        # Table 4 from finished runs

python case3_plots.py --strong strong_ID_fair --dd dd_ID_fair --hsf hsf_concat_fair   # Figs. 8, 9
python case3_flux.py  --strong strong_ID_fair --dd dd_ID_fair --hsf hsf_concat_fair   # Fig. 10
python case3_flux.py  --strong strong_ID_fair --dd dd_ID_fair --hsf hsf_concat_fair --figure-only   # from the cache
python case3_lnT_compare.py --vanilla logTnet_vanilla3x343

python train_logT.py --device cuda                 # ŷ (results/logTnet.*)
python train_logT.py --device cuda --arch vanilla  # comparison MLP (results/logTnet_vanilla3x343.*)
python fem_reference.py 4e-6 1e-6                  # P2-FEM reference at two mesh levels
python data/mat_to_h5py.py --gp 16x                # rebuild data/hanford_gp_16x.h5
```

Finished runs are skipped and unfinished ones resume from their checkpoint.  The trainers' `--device` takes
`cuda`, `cuda:1`, `cpu` or `mps`.  `figures/` is empty until the plotting scripts write into it; the
manuscript's copies are in `draft_pinn_with_Fourier_Scaling/Figures/`.

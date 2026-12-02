# exp1 — spectral bias of a wide tanh network (Section 2.2: Fig. 1, Table 1, Appendix A)

Why a plain tanh network fits short-correlation ln K fields poorly.  The scripts compute the empirical neural
tangent kernel (NTK) of a fully connected network with two tanh hidden layers of width 1000 on the 128 × 128
grid, project the ln K covariance onto its eigenvectors, and compare the resulting linearized prediction with
full-batch gradient-descent training.  `lnk_radial_spectrum.py` also measures the radial ln K spectra from which
the Fourier scales of Case 1 are chosen.

## Scripts

| File | What it does |
|---|---|
| `run_all.sh` | the whole pipeline: stages 1–4 below, then Fig. 1 with the draft's `fig01_spectral_bias_panels.py` (written to `figures/`).  A stage whose archive exists is skipped (`--force` redoes it); `--skip-train` skips stage 4; `--train-device cuda` trains on one GPU |
| `common.py` | shared constants (eigenvalue floor, colour palette) and the thread-pool cap that has to run before NumPy is imported |
| `ntk_spectral_bias.py` | stage 1: empirical NTK of the network at initialization, its eigenvalues, numerical rank and resolvable bandwidth, and the exact projections of the ln K covariance onto its eigenvectors → `results/ntk_spectral_bias_<grid>.npz`, `results/summary_<grid>.json` |
| `ntk_gamma_mse_vs_time.py` | stage 2: predicted residual curves R_γ(t), decay times and the unresolved share R_γ(∞) for each γ → `results/gamma_mse_time_<grid>.{csv,json}` |
| `report_tables.py` | stage 3: prints the numbers of Table 1 as Markdown tables, read from the two archives above |
| `ntk_train_vs_bound.py` | stage 4: trains the same network by full-batch gradient descent and records the measured MSE next to the NTK prediction → `results/train_vs_bound_<grid>_g<γ>.json` (Fig. 1b) |
| `lnk_radial_spectrum.py` | radial power spectra of the ln K ensemble (200-realization average stored in `data/outputs_logT/kle_gamma_<γ>.npz`), the 50/90/99 % energy radii k50/k90/k99 and the resulting σ sets → `results/lnk_radial_spectrum.json` (Fig. 1a, Case 1 scales) |
| `.claude/settings.local.json` | Claude Code permission settings for this folder (not part of the experiment) |

## Results (`results/`)

| File | Content | Used for |
|---|---|---|
| `ntk_spectral_bias_128.npz` | NTK eigenvalues (`ntk_lambda`), rank, resolvable bandwidth, leading 512 eigenvectors, shell overlaps, and per γ the KLE eigenvalues and the energy of each NTK mode | source of `summary_128.json` and stage 2 |
| `summary_128.json` | NTK rank and bandwidth, per-shell learnable share, per-γ projections | Table 1, Section 2.2 text (rank 69) |
| `gamma_mse_time_128.{csv,json}` | per γ: k99, R_γ(∞), decay times T(γ, δ), the predicted residual curves | Table 1, Fig. 1b (prediction) |
| `train_vs_bound_128_g<γ>.json` (5 files) | measured GD training MSE against the NTK prediction, per γ | Fig. 1b |
| `lnk_radial_spectrum.json` | normalized shell spectra, cumulative energy, k50/k90/k99 and σ sets per γ | Fig. 1a, Case 1 σ values |
| `seed_ensemble_128.json`, `ntk_seed_ensemble_128.npz` | NTK at 5 initialization seeds, width 1000: λ1, rank (68–69), bandwidth | Section 2.2 (stability over initializations) |
| `width_scaling_32.json`, `ntk_width_scaling_32.npz` | NTK on a 32 × 32 grid at widths 125–2000, 30 seeds each: cv(λ1), rank, fitted exponent | Appendix A, Table A1 |

The scripts that produced the seed and width archives are no longer in the repository.

## Logs (`logs/`)

`run_all_128.log` (pipeline), `stage1_ntk_128.log`, `stage2_mse_time_128.log`, `stage3_tables_128.log`,
`stage4_train_g<γ>.log` (one per γ), `stage4_merge.log`, `seed_ensemble_128.log`, `width_scaling_32.log`.

`figures/` is empty until `run_all.sh` (or the command below) writes Fig. 1 into it.

## Commands

Run from this folder.

```bash
./run_all.sh                      # all stages and Fig. 1 (CPU, about 18 h)
./run_all.sh --skip-train         # stages 1-3 only
./run_all.sh --train-device cuda  # stage 4 on one GPU

python ntk_spectral_bias.py --ntk-grid 128 --device auto       # stage 1
python ntk_gamma_mse_vs_time.py --grid 128                     # stage 2
python report_tables.py --grid 128                             # stage 3
python ntk_train_vs_bound.py --grid 128 --device auto          # stage 4 (or --gammas 0.1 --tag _g0.1 for one γ)
python lnk_radial_spectrum.py                                  # spectra and σ sets

python ../draft_pinn_with_Fourier_Scaling/Figures_plotting_scripts/fig01_spectral_bias_panels.py \
    --results results --out figures                            # Fig. 1 (without --out: into the draft's Figures/)
```

`ntk_spectral_bias.py --device` and `ntk_train_vs_bound.py --device` take `auto`, `cpu`, `cuda` (and `cuda:N` for
training); the NTK eigendecomposition and projections always run on the CPU.  The KLE ensembles in
`data/outputs_logT/` are made once by `data/kle_lognormal_gaussian_separable.py --ensemble`.

## Main numbers

R_γ(∞), the variance outside the resolved NTK subspace (Table 1):

| γ | 0.5 | 0.2 | 0.1 | 0.05 | 0.02 |
|---:|---:|---:|---:|---:|---:|
| R_γ(∞) | 2.35e-12 | 4.84e-7 | 6.37e-3 | 2.25e-1 | 7.54e-1 |

Measured k50 / k90 / k99 and the Fourier scales used in Case 1 (σ = k / 2.354 for the median radial wavenumber):

| γ | k50 / k90 / k99 | σ1, σ2, σ3 |
|---:|---|---|
| 0.5 | 1 / 1 / 2 | 0.1, 0.291, 0.849 |
| 0.2 | 1 / 2 / 2 | 0.1, 0.291, 0.849 |
| 0.1 | 1 / 3 / 4 | 0.1, 0.412, 1.70 |
| 0.05 | 3 / 5 / 7 | 1.274, 1.947, 2.974 |
| 0.02 | 7 / 12 / 17 | 2.974, 4.634, 7.222 |

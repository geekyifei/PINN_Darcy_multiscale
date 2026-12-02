# exp2 — Case 1: DNN regression of the ln K field (Section 4.2: Fig. 5, Table 2)

Fit the realization-0 log-conductivity field `y = ln K` on the 128 × 128 grid of `[0, 0.5]^2` with five DNN
backbones at five correlation lengths γ = 0.5, 0.2, 0.1, 0.05, 0.02.  Plain regression, no PDE: the experiment
isolates the spectral bias of the backbone.

## Scripts

| File | What it does |
|---|---|
| `train_regression.py` | one training run: one backbone, one γ, one seed; writes the run's JSON, prediction, weights and log |
| `sweep_architecture.py` | the Case 1 sweep: five backbones × five γ × seeds 0–9 (calls `train_regression.py`), then the summary tables and figures |
| `sweep_common.py` | shared by the sweep: architecture definitions, run tags, a job launcher that skips finished runs, summary tables and figures (NumPy and matplotlib only) |
| `plot_regression_error_grid.py` | Fig. 5 (reference ln K and absolute errors of a vanilla DNN and a multi-scale Fourier network per γ); called by the sweep |
| `additive.py` | the additive multi-scale Fourier network and the σ set per γ (`OPTIMAL_SIGMAS`) |
| `field_data.py` | the fixed 80/20 split of the 16,384 grid nodes into training and test nodes |

Shared modules from the repository root: `helper_functions.py` (`build_field` loads the field),
`transmissivity.py` (`LogTNet`, the input/output scaling), `neural_networks.py` (the Fourier networks).

## Results (`results/sweep_architecture/`, 250 runs)

| File | Content |
|---|---|
| `runs/<tag>.json` (250) | one run: arguments, σ, parameter count, metrics on test and all nodes, timing |
| `preds/<tag>.npz` (250) | one run's prediction on all nodes: `xy`, `n`, `y_ref`, `y_pred`, `idx_test` |
| `weights/<tag>.pth` (250) | trained network: `state_dict` + `meta` |
| `logs/<tag>.log` (230) | training logs (20 runs, add_equal and concat at γ = 0.02, have none) |
| `runs.csv` | one row per run: metrics and wall time |
| `summary.md`, `summary.csv`, `summary.json` | per architecture and γ: test rL2 (mean ± std, best and worst seed), mean maximum error, radial-spectrum error, ratios to `add_equal`, ranks.  Source of Table 2 |
| `table_gamma_regression.tex` | Table 2 layout (ε_rℓ2 and ε∞; columns set by `--table-archs`, default vanilla333, add_equal, add_fixed) |
| `table_rl2_all.tex` | test rL2, mean ± std, all five architectures |
| `figures/regression_field_error_grid.{png,pdf}`, `..._runs.json` | Fig. 5 as in the manuscript (vanilla 3 × 200 at its worst seed, `concat` at its best seed) and the seeds shown |
| `figures/regression_field_error_grid_vanilla333_add_equal.{png,pdf}`, `..._runs.json` | the same figure with vanilla 3 × 333 and `add_equal`, best seed for both |
| `figures/metrics_vs_gamma.{png,pdf}` | test rL2, maximum test error and radial-spectrum error against γ for all architectures (mean, min–max band over seeds) |
| `figures/best_<arch>_g<γ>.png` (25) | reference, prediction and error of the best seed of each architecture and γ |

Run tag: `g<γ>_<arch>_s<seed>`, with `<arch>` = `vanilla200`, `vanilla333`, `concat_nf64`, `add_equal_nf64` or
`add_fixed_nf64`; settings other than the defaults add a tag part (`_ep<epochs>`, `_lr..`, `_r<realization>`,
`_split<split seed>`).

## Data and training

* Field: `data/outputs_logT/logT_gamma_<γ>_realization_0_N128.npz`.
* Split: 13,107 training and 3,277 test nodes (`numpy.random.default_rng(0)`), the same for every architecture
  and seed.
* The network maps `[-1, 1]^2` to ln K scaled to `[0, 1]` with the training min/max.
* Full-batch Adam, 50,000 epochs, learning rate 1e-3 with cosine decay to 1e-5, mean-squared error, float32.
* Metrics on the test nodes: rL2, R², maximum absolute error, RMSE; the same on all nodes; and the relative error
  of the radial power spectrum on all nodes (Hann window).

## Architectures

| Key | Network | Trainable params |
|---|---|---:|
| `vanilla200` | tanh MLP, 3 hidden layers × 200 | 81,201 |
| `vanilla333` | tanh MLP, 3 hidden layers × 333 | 223,777 |
| `concat` | multi-scale learnable Fourier network, branch outputs gated and concatenated into a head (Section 3.1) | 235,716 |
| `add_equal` | additive multi-scale learnable Fourier network, `u = Σ_j u_j` | 223,491 |
| `add_fixed` | `add_equal` with the Fourier matrices frozen at initialization | 223,107 |

Each Fourier branch: 64 frequencies (128 features) drawn from N(0, σ²), a 128–128 GELU layer pair, then a tanh
trunk 128–128–64.  Branch scales σ per γ:

| γ | σ₁, σ₂, σ₃ |
|---:|---|
| 0.5, 0.2 | 0.1, 0.291, 0.849 |
| 0.1 | 0.1, 0.412, 1.7 |
| 0.05 | 1.2744, 1.9467, 2.9737 |
| 0.02 | 2.9737, 4.6341, 7.2218 |

## Commands

Run from this folder.  All 250 runs are finished, so the sweep only rebuilds the summaries.

```bash
python sweep_architecture.py --summary-only        # tables and figures (no torch needed)
python sweep_architecture.py --dry-run             # the runs that would be trained
python sweep_architecture.py --device cuda:0,cuda:1,cuda:2,cuda:3
python sweep_architecture.py --archs vanilla333 --gammas 0.02 0.05 --seeds 10 11 12 --device cuda

python train_regression.py --gamma 0.02 --arch add_equal --seed 0 --device cuda --out results/my_runs
python train_regression.py --gamma 0.02 --arch vanilla --width 333 --seed 0 --device cpu --threads 4 --out results/my_runs

python plot_regression_error_grid.py               # Fig. 5 as in the manuscript
python plot_regression_error_grid.py --vanilla vanilla333 --vanilla-seed best --fourier add_equal \
    --out results/sweep_architecture/figures/regression_field_error_grid_vanilla333_add_equal
```

`--seed` sets the network initialization only; `--split-seed` (default 0) sets the split.  `--device` takes
`auto`, `cpu`, `cuda`, `cuda:N` or `mps`; the sweep also takes a comma list and runs one job per device.

## Main numbers

Test rL2, mean ± std over 10 seeds:

| γ | vanilla200 | vanilla333 | concat | add_equal | add_fixed |
|---|---:|---:|---:|---:|---:|
| 0.5 | 4.35e-05 ± 0.59e-05 | 1.64e-05 ± 0.40e-05 | 1.13e-05 ± 0.14e-05 | 1.14e-05 ± 0.12e-05 | 1.98e-05 ± 0.30e-05 |
| 0.2 | 3.21e-04 ± 0.74e-04 | 9.33e-05 ± 1.47e-05 | 3.61e-05 ± 0.25e-05 | 3.58e-05 ± 0.41e-05 | 6.43e-05 ± 0.81e-05 |
| 0.1 | 1.51e-03 ± 0.30e-03 | 4.86e-04 ± 1.45e-04 | 6.40e-05 ± 1.03e-05 | 5.89e-05 ± 0.58e-05 | 1.41e-04 ± 0.17e-04 |
| 0.05 | 3.90e-03 ± 0.76e-03 | 2.63e-03 ± 0.89e-03 | 1.30e-04 ± 0.07e-04 | 1.23e-04 ± 0.10e-04 | 2.35e-04 ± 0.17e-04 |
| 0.02 | 2.09e-02 ± 0.44e-02 | 1.43e-02 ± 0.20e-02 | 7.95e-04 ± 0.61e-04 | 7.34e-04 ± 1.07e-04 | 7.93e-04 ± 0.86e-04 |

## Notes

* The 250 runs were trained with an earlier script, `run_arch_sweep.py`, and moved here on 2026-11-25;
  `train_regression.py` reproduces it exactly (identical weights and metrics in a 300-epoch check).  The runs'
  JSON files carry a `migrated` field, and the `meta` inside their `.pth` files still has the old field names.
* CPU and GPU runs of the same seed agree only to float32 rounding.

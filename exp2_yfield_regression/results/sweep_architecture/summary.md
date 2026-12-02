# exp2 sweep 1 — architectures × γ (ln K regression)

Realization-0 ln K on the 128 × 128 grid, fixed 80/20 node split, full-batch Adam for 50,000 epochs, learning rate 1e-3 with cosine decay to 1e-5.  Fourier nets: 3 branches, 64 frequencies each, validated σ per γ.  Seeds per entry: 10.  All metrics on the 3,277 test nodes except the radial-PSD error (all nodes).  Bold: lowest mean in the row.

## Architectures

| key | description | trainable params |
|---|---|---:|
| vanilla200 | Vanilla DNN, 3 x 200 | 81,201 |
| vanilla333 | Vanilla DNN, 3 x 333 | 223,777 |
| concat | Ms Fourier, concatenated, B learnable | 235,716 |
| add_equal | Ms Fourier, additive, B learnable | 223,491 |
| add_fixed | Ms Fourier, additive, B fixed | 223,107 |


## Test rL2, mean ± std over seeds

| γ | vanilla200 | vanilla333 | concat | add_equal | add_fixed |
|---|---:|---:|---:|---:|---:|
| 0.5 | 4.347e-05 ± 5.9e-06 | 1.639e-05 ± 4.0e-06 | **1.133e-05 ± 1.4e-06** | 1.141e-05 ± 1.2e-06 | 1.982e-05 ± 3.0e-06 |
| 0.2 | 3.213e-04 ± 7.4e-05 | 9.329e-05 ± 1.5e-05 | 3.613e-05 ± 2.5e-06 | **3.577e-05 ± 4.1e-06** | 6.431e-05 ± 8.1e-06 |
| 0.1 | 1.510e-03 ± 3.0e-04 | 4.865e-04 ± 1.5e-04 | 6.404e-05 ± 1.0e-05 | **5.889e-05 ± 5.8e-06** | 1.411e-04 ± 1.7e-05 |
| 0.05 | 3.904e-03 ± 7.6e-04 | 2.629e-03 ± 8.9e-04 | 1.301e-04 ± 7.4e-06 | **1.233e-04 ± 1.0e-05** | 2.355e-04 ± 1.7e-05 |
| 0.02 | 2.087e-02 ± 4.4e-03 | 1.433e-02 ± 2.0e-03 | 7.953e-04 ± 6.1e-05 | **7.337e-04 ± 1.1e-04** | 7.929e-04 ± 8.6e-05 |


## Test rL2, best and worst seed (min / max)

| γ | vanilla200 | vanilla333 | concat | add_equal | add_fixed |
|---|---:|---:|---:|---:|---:|
| 0.5 | 3.13e-05 (s6) / 5.06e-05 (s9) | 1.25e-05 (s9) / 2.32e-05 (s4) | 9.88e-06 (s5) / 1.40e-05 (s7) | 9.28e-06 (s9) / 1.26e-05 (s1) | 1.49e-05 (s9) / 2.37e-05 (s4) |
| 0.2 | 1.91e-04 (s3) / 4.29e-04 (s9) | 8.17e-05 (s0) / 1.29e-04 (s1) | 3.20e-05 (s2) / 4.06e-05 (s6) | 3.01e-05 (s7) / 4.35e-05 (s1) | 5.40e-05 (s6) / 7.96e-05 (s8) |
| 0.1 | 9.65e-04 (s9) / 2.00e-03 (s4) | 2.29e-04 (s6) / 7.01e-04 (s2) | 4.61e-05 (s5) / 7.96e-05 (s7) | 5.19e-05 (s0) / 6.78e-05 (s6) | 1.19e-04 (s4) / 1.77e-04 (s0) |
| 0.05 | 3.24e-03 (s0) / 5.69e-03 (s2) | 1.63e-03 (s5) / 4.77e-03 (s8) | 1.22e-04 (s8) / 1.49e-04 (s6) | 1.10e-04 (s7) / 1.35e-04 (s6) | 2.09e-04 (s0) / 2.59e-04 (s7) |
| 0.02 | 1.67e-02 (s1) / 2.96e-02 (s5) | 1.15e-02 (s3) / 1.84e-02 (s2) | 7.16e-04 (s9) / 9.25e-04 (s8) | 6.62e-04 (s3) / 1.03e-03 (s7) | 6.92e-04 (s4) / 9.28e-04 (s5) |


## Maximum absolute test error, mean over seeds

| γ | vanilla200 | vanilla333 | concat | add_equal | add_fixed |
|---|---:|---:|---:|---:|---:|
| 0.5 | 9.190e-04 | 4.454e-04 | 3.261e-04 | **3.165e-04** | 4.853e-04 |
| 0.2 | 8.866e-03 | 2.020e-03 | 9.072e-04 | **8.384e-04** | 1.469e-03 |
| 0.1 | 5.827e-02 | 1.737e-02 | 1.483e-03 | **1.234e-03** | 3.591e-03 |
| 0.05 | 8.841e-02 | 4.965e-02 | 3.465e-03 | **3.269e-03** | 7.428e-03 |
| 0.02 | 3.846e-01 | 2.726e-01 | 2.849e-02 | 2.751e-02 | **2.649e-02** |


## Radial-PSD relative error, mean over seeds

| γ | vanilla200 | vanilla333 | concat | add_equal | add_fixed |
|---|---:|---:|---:|---:|---:|
| 0.5 | 4.581e-05 | 2.336e-05 | 3.076e-05 | **1.266e-05** | 3.683e-05 |
| 0.2 | 8.128e-05 | 5.223e-05 | 2.931e-05 | **1.271e-05** | 5.804e-05 |
| 0.1 | 1.488e-04 | 3.572e-05 | 2.217e-05 | **8.861e-06** | 6.168e-05 |
| 0.05 | 4.089e-04 | 2.155e-04 | 1.204e-05 | **7.674e-06** | 1.442e-05 |
| 0.02 | 6.533e-03 | 3.818e-03 | 1.030e-04 | 1.044e-04 | **9.759e-05** |


## Mean test rL2 relative to add_equal

| γ | vanilla200 | vanilla333 | concat | add_equal | add_fixed |
|---|---:|---:|---:|---:|---:|
| 0.5 | 3.81 | 1.44 | 0.99 | 1.00 | 1.74 |
| 0.2 | 8.98 | 2.61 | 1.01 | 1.00 | 1.80 |
| 0.1 | 25.64 | 8.26 | 1.09 | 1.00 | 2.40 |
| 0.05 | 31.67 | 21.33 | 1.06 | 1.00 | 1.91 |
| 0.02 | 28.45 | 19.54 | 1.08 | 1.00 | 1.08 |


## Growth of the mean test rL2 from γ = 0.5 to γ = 0.02

| arch | γ = 0.5 | γ = 0.02 | factor |
|---|---:|---:|---:|
| vanilla200 | 4.347e-05 | 2.087e-02 | 480 |
| vanilla333 | 1.639e-05 | 1.433e-02 | 874 |
| concat | 1.133e-05 | 7.953e-04 | 70 |
| add_equal | 1.141e-05 | 7.337e-04 | 64 |
| add_fixed | 1.982e-05 | 7.929e-04 | 40 |


## Mean rank of the mean test rL2 across γ

| arch | mean rank |
|---|---:|
| add_equal | 1.2 |
| concat | 2.0 |
| add_fixed | 3.0 |
| vanilla333 | 3.8 |
| vanilla200 | 5.0 |


## Files

- `runs.csv` (one row per run), `summary.csv` / `summary.json` (one row per architecture and γ)
- `table_rl2_all.tex`: mean ± std test rL2 of every architecture
- `table_gamma_regression.tex`: manuscript layout (rL2 and ε∞), columns vanilla333, add_equal, add_fixed
- `figures/metrics_vs_gamma.png`, `figures/best_<arch>_g<γ>.png`, `figures/regression_field_error_grid.png` (Fig. 5; see its `_runs.json` for the seeds shown)

| Run | Tag | Head RMSE (m) | Head max (m) | eps_h | Flux RMSE | Flux max | eps_q | eps_q (uniform) | eps_qE (uniform) | RMSE change, last 5000 steps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Strong-form | `strong_ID_fair` | 2.286 | 7.65 | 1.979e-02 | 3.536e+05 | 4.917e+06 | 1.59 | 1.53 | 0.556 | +0.2% |
| Strong-form, domain decomposition | `dd_ID_fair` | 2.773 | 8.18 | 2.401e-02 | 3.505e+05 | 5.185e+06 | 1.57 | 1.53 | 0.559 | +0.5% |
| Strong-form, exact Dirichlet BC | `strong_hardD_ID_fair` | 2.736 | 6.35 | 2.368e-02 | 6.831e+05 | 1.133e+07 | 3.07 | 2.92 | 0.937 | +0.2% |
| HSF | `hsf_concat_fair` | 0.025 | 0.36 | 2.183e-04 | 2.688e+04 | 1.230e+06 | 0.121 | 0.136 | 0.105 | -1.6% |

Reference flux at the centroids: RMS 2.226e+05, max 2.159e+06 (units of the flux columns: m^2/day x m per model length unit).

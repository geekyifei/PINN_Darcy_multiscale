# sweep_gamma_with_collocation_redrawn

rL2 of the head against the face reference after 50000 steps, N_r = 4096 redrawn every step; seeds [0] (mean ± std when more than one).

| γ | Vanilla PINN (ID) | Fourier PINN (ID) | HSF-PINN | vanilla / HSF |
|---|---|---|---|---|
| 0.02 | 2.04e-01 | 2.74e-01 | 6.16e-04 | 331× |
| 0.05 | 2.48e-02 | 4.91e-02 | 1.54e-04 | 161× |
| 0.1 | 6.23e-03 | 9.84e-04 | 5.04e-05 | 124× |
| 0.2 | 3.23e-03 | 5.88e-05 | 2.19e-05 | 148× |
| 0.5 | 4.76e-04 | 1.03e-05 | 7.96e-06 | 60× |

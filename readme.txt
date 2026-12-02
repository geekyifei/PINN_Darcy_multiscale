PINN_Darcy_multiscale: code, data and results behind the manuscript in draft_pinn_with_Fourier_Scaling/

shared library   helper_functions.py (fields, heads, backbones) · neural_networks_backbones.py
                 neural_networks.py · transmissivity.py   (exp4 has its own copies of its modules)
data/            kle_lognormal_gaussian_separable.py → outputs_logT/kle_gamma_*.npz
                 generate_logT_fields.py             → outputs_logT/logT_gamma_*_realization_*_N128.npz
                                                       (200 per gamma; the experiments use realization 0)
                 generate_head_modflow.py            → output_head/head_gamma_*.npz
                 reference_head_n2048/               Fig. B.1 (written by the draft's rect_reference.py)
exp1_spectral_bias_theoretical_test/   Section 2.2: empirical NTK, Fig. 1, Table 1, Appendix A  (README.md)
exp2_yfield_regression/                Case 1: ln K regression with five backbones               (README.md)
exp3_pinn_darcy_solving/               Case 2: PINNs for the 2-D Darcy problem                    (README.md)
exp4_hanford_case_study/               Case 3: Hanford Site                                       (README.md)
draft_pinn_with_Fourier_Scaling/       manuscript, figures, plotting scripts (Figures_plotting_scripts/README.md)

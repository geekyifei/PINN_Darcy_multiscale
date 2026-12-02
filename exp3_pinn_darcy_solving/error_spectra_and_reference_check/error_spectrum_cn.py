"""Sine coefficients |c_n| of the head error along the flow direction x1 (Section 2.3 analogue).

e(x1, x2) = u_hat - u vanishes at the Dirichlet ends x1 = 0, L, so on every row x2 = const
    e(x1, x2) = sum_n c_n(x2) sin(n pi x1 / L),   wavenumber k = n/2 (cycles per domain length).
The archived grid is cell-centred, x_i = (i + 1/2) h, so c_n is the DST-II of each row (exactly
orthogonal on these points). |c_n| is reported as the RMS over rows; the large-scale share is
sum_{k<=2} c_n^2 / sum_n c_n^2 (wavelengths of at least half the domain), as in Section 2.3.
A 2-D check (sine in x1, cosine in x2, radial k = sqrt(n^2 + m^2)/2 <= 2) is also printed.
Heads in physical units (h_l - h_r = 14.19).
"""
import json
import numpy as np
from scipy.fft import dst, dct
from fields import load_case2

HL = 14.19
RUNS = [("l2_ID_vanilla", "Vanilla PINN (ID)"), ("l2_ID_small", "Fourier PINN (ID)"),
        ("hsf_small", "HSF-PINN"), ("l2_small", "Fourier PINN (static)")]


def spectra(e):
    N = e.shape[1]
    a = dst(e, type=2, norm="ortho", axis=1)          # rows: x2; columns: n = 1..N
    a[:, -1] *= np.sqrt(2.0)                          # ortho DST-II scales the n = N term by 1/sqrt(2)
    c = np.sqrt(2.0 / N) * a                          # c_n(x2) in head units
    E_n = (a ** 2).sum(0)                             # energy per n (Parseval-exact up to the n=N term)
    k = np.arange(1, N + 1) / 2.0
    share_1d = E_n[k <= 2].sum() / E_n.sum()
    A2 = dct(dst(e, type=2, norm="ortho", axis=1), type=2, norm="ortho", axis=0)   # [m, n]
    n = np.arange(1, N + 1)[None, :]; m = np.arange(0, e.shape[0])[:, None]
    kr = np.sqrt(n ** 2 + m ** 2) / 2.0
    share_2d = (A2[kr <= 2] ** 2).sum() / (A2 ** 2).sum()
    return k, np.sqrt((c ** 2).mean(0)), share_1d, share_2d


out = {}
for g in ["0.5", "0.2", "0.1", "0.05", "0.02"]:
    _, ref = load_case2(float(g)); U = ref["u"] * HL
    for tag, label in RUNS:
        try:
            u = np.load(f"results/u_g{g}_{tag}_st50000.npz")["u"] * HL
        except FileNotFoundError:
            continue
        e = u - U
        k, cn, s1, s2 = spectra(e)
        out[f"g{g}_{tag}"] = dict(label=label, gamma=float(g), k=k.tolist(), cn_rms=cn.tolist(),
                                 share_large_1d=s1, share_large_2d=s2,
                                 rms_err=float(np.sqrt((e ** 2).mean())))
        print(f"g={g:5s} {label:22s} large-scale share (k<=2): rows {100*s1:5.1f}%   2-D radial {100*s2:5.1f}%   "
              f"|c_n| at k=0.5 {cn[0]:.3g}, k=2 {cn[3]:.3g}, k=8 {cn[15]:.3g}, k=16 {cn[31]:.3g}")
    print()
json.dump(out, open("results/error_spectrum_cn.json", "w"))

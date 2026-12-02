"""Additive multi-scale Fourier network options for the 50k sweep.

The additive head is

    u(x) = sum_k u_k(x),

with one single-scale learnable-Fourier MLP per branch and a linear output sum.
This module collects the configuration that was previously spread between the
exp2 architecture sweep and exp4:

* the validated three-branch sigma set per correlation length;
* the six candidate sigma families used for the additive sigma study;
* the network builder, including per-branch learning-rate scales and the
  frozen-Fourier ablation.

The 50k canonical runs use ``zero_init_out=False``; exp4's 20k exploratory runs
used zero-initialised outputs, which is retained as an option but is not the
50k default.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
if str(BASE.parent) not in sys.path:
    sys.path.insert(0, str(BASE.parent))

from neural_networks import AdditiveMultiScaleFourierNet  # noqa: E402
SPECTRUM_JSON = BASE.parent / "exp1_spectral_bias_theoretical_test" / "results" / "lnk_radial_spectrum.json"

K_PER_SIGMA = 2.354

#: Previously validated best three-branch sets for the 50k protocol.
OPTIMAL_SIGMAS = {
    0.5: [0.1, 0.291, 0.849],
    0.2: [0.1, 0.291, 0.849],
    0.1: [0.1, 0.412, 1.7],
    0.05: [1.2744, 1.9467, 2.9737],
    0.02: [2.9737, 4.6341, 7.2218],
}


def optimal_sigmas(gamma: float) -> list[float]:
    key = round(float(gamma), 6)
    if key not in OPTIMAL_SIGMAS:
        raise SystemExit(f"no validated sigma set for gamma={gamma:g}")
    return list(OPTIMAL_SIGMAS[key])


def candidate_sets(gamma: float, spectrum_path: Path = SPECTRUM_JSON
                   ) -> dict[str, list[float]]:
    """Six sigma families from the measured ln K spectrum (exp4 functionality)."""
    if not spectrum_path.exists():
        raise SystemExit(f"{spectrum_path} missing; run exp1 lnk_radial_spectrum.py")
    payload = json.loads(spectrum_path.read_text())
    rec = next(r for r in payload["per_gamma"]
               if abs(float(r["gamma"]) - gamma) < 1e-12)

    k50, k99 = float(rec["k50"]), float(rec["k99"])
    s_high = max(k99 / K_PER_SIGMA, 0.2)
    s_low = 0.1
    targeted_low = max(s_low, k50 / K_PER_SIGMA)
    if targeted_low >= s_high:
        targeted_low = s_high / 2.0
    targeted_mid = math.sqrt(targeted_low * s_high)

    r4 = (s_high / targeted_low) ** (1.0 / 3.0)
    targeted4 = [targeted_low, targeted_low * r4,
                 targeted_low * r4 ** 2, s_high]
    r5 = (s_high / s_low) ** (1.0 / 4.0)
    spectrum5 = [s_low, s_low * r5, s_low * r5 ** 2,
                 s_low * r5 ** 3, s_high]

    def rounded(values):
        return [float(f"{v:.4g}") for v in values]

    return {
        "default": [0.1, 1.0, 10.0],
        "spectrum3": rounded(rec["sigma_3branch"]),
        "spectrum4": rounded(rec["sigma_4branch"]),
        "targeted3": rounded([targeted_low, targeted_mid, s_high]),
        "targeted4": rounded(targeted4),
        "spectrum5": rounded(spectrum5),
    }


def build_additive(sigmas: list[float], *, ff_dim: int = 128,
                   branch_layer_sizes=(128, 128, 64),
                   lr_scales=None, fixed_fourier: bool = False,
                   zero_init_out: bool = False,
                   device=None, dtype=None) -> AdditiveMultiScaleFourierNet:
    """Build one additive head; optionally freeze its Fourier matrices."""
    net = AdditiveMultiScaleFourierNet(
        in_dim=2, out_dim=1, fourier_sigma=list(sigmas), ff_dim=ff_dim,
        branch_layer_sizes=tuple(branch_layer_sizes),
        act_in="tanh", act_hidden="tanh", zero_init_out=zero_init_out,
        lr_scales=lr_scales, device=device, dtype=dtype,
        lff_mlp_hidden_dim=128, lff_mlp_output_dim=128,
        include_2pi=True, fourier_lr_scale=1.0)
    if fixed_fourier:
        for name, param in net.named_parameters():
            if "Wr" in name or "alpha" in name:
                param.requires_grad_(False)
    return net

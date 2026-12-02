"""
gp_field.py — continuous ln T field by Gaussian-process interpolation of the
1x RF1 cell values, following Yeung, Barajas-Solano & Tartakovsky
(arXiv:2108.00037; code: github.com/yeungyh/pickle, notebooks hanford_RF1_4x/16x).

Their construction:
  * Y = ln T - 7 at the 1x cell centroids (`Yfac = 7`), zero-mean GP prior;
  * Matérn 5/2 kernel  k(r) = s2 (1 + sqrt5 r/l + 5 r^2/(3 l^2)) exp(-sqrt5 r/l),
    hyperparameters (s2, l, noise) by maximum marginal likelihood,
    initial s2 = 1, l = 0.1, noise = sqrt(eps);
  * fine-mesh values = noiseless posterior MEAN with the learned kernel and
    noise variance sqrt(eps) (so the mean interpolates the 1x values).

The posterior mean  m(x) = sum_i alpha_i k(|x - x_i|)  is C^2, so ln T and its
gradient are defined everywhere in the domain (`value`, `grad`).
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

SQRT5 = np.sqrt(5.0)
EPS_NOISE = np.sqrt(np.finfo(float).eps)
Y_SHIFT = 7.0            # Yeung et al. `Yfac`


def matern52(r: np.ndarray, s2: float, ell: float) -> np.ndarray:
    a = SQRT5 * r / ell
    return s2 * (1.0 + a + a * a / 3.0) * np.exp(-a)


def matern52_dr(r: np.ndarray, s2: float, ell: float) -> np.ndarray:
    """dk/dr = -s2 (5 r / (3 l^2)) (1 + sqrt5 r/l) exp(-sqrt5 r/l)."""
    a = SQRT5 * r / ell
    return -s2 * (5.0 * r / (3.0 * ell ** 2)) * (1.0 + a) * np.exp(-a)


class MaternGPField:
    """Zero-mean Matérn-5/2 GP on (Y = lnT - 7) at training points X."""

    def __init__(self, X: np.ndarray, lnT: np.ndarray,
                 s2: float = 1.0, ell: float = 0.1, noise: float = EPS_NOISE) -> None:
        self.X = np.asarray(X, float)
        self.y = np.asarray(lnT, float).reshape(-1) - Y_SHIFT
        self.s2, self.ell, self.noise = float(s2), float(ell), float(noise)
        self._D = cdist(self.X, self.X)
        self.alpha: Optional[np.ndarray] = None

    # ------------------------------------------------------------------ #
    def _nll(self, logp: np.ndarray) -> float:
        s2, ell, nz = np.exp(logp)
        K = matern52(self._D, s2, ell) + (nz + 1e-12) * np.eye(len(self.y))
        try:
            c, low = cho_factor(K, lower=True)
        except np.linalg.LinAlgError:
            return 1e25
        a = cho_solve((c, low), self.y)
        return 0.5 * self.y @ a + np.log(np.diag(c)).sum() + 0.5 * len(self.y) * np.log(2 * np.pi)

    def fit(self, optimize: bool = True) -> "MaternGPField":
        """Maximum marginal likelihood for (s2, ell, noise), then the noiseless
        interpolation weights alpha = (K + sqrt(eps) I)^{-1} y."""
        if optimize:
            # The likelihood is badly scaled at (s2=1, l=0.1, noise~0); start
            # from several length scales with the profiled variance and keep
            # the best local optimum.
            best = None
            bounds = [(-10, 10), (np.log(1e-4), np.log(10.0)), (np.log(1e-12), np.log(10.0))]
            for ell0 in np.geomspace(3e-3, 0.3, 9):
                R = matern52(self._D, 1.0, ell0) + 1e-8 * np.eye(len(self.y))
                s20 = float(self.y @ cho_solve(cho_factor(R, lower=True), self.y)) / len(self.y)
                res = minimize(self._nll, np.log([s20, ell0, self.noise]), method="L-BFGS-B", bounds=bounds)
                if best is None or res.fun < best.fun:
                    best = res
            self.s2, self.ell, self.noise = map(float, np.exp(best.x))
            self.nll = float(best.fun)
        K = matern52(self._D, self.s2, self.ell) + EPS_NOISE * np.eye(len(self.y))
        self.alpha = cho_solve(cho_factor(K, lower=True), self.y)
        return self

    # ------------------------------------------------------------------ #
    def value(self, xy: np.ndarray, chunk: int = 8192) -> np.ndarray:
        """Posterior-mean ln T at points xy (N, 2)."""
        out = np.empty(len(xy))
        for i in range(0, len(xy), chunk):
            r = cdist(xy[i:i + chunk], self.X)
            out[i:i + chunk] = matern52(r, self.s2, self.ell) @ self.alpha
        return out + Y_SHIFT

    def grad(self, xy: np.ndarray, chunk: int = 8192) -> np.ndarray:
        """Gradient of the posterior-mean ln T at xy, (N, 2)."""
        out = np.empty((len(xy), 2))
        for i in range(0, len(xy), chunk):
            P = xy[i:i + chunk]
            diff = P[:, None, :] - self.X[None, :, :]
            r = np.sqrt((diff ** 2).sum(-1))
            w = np.where(r > 0, matern52_dr(r, self.s2, self.ell) / np.maximum(r, 1e-300), 0.0)
            out[i:i + chunk] = np.einsum("nm,nmd,m->nd", w, diff, self.alpha)
        return out

    def params(self) -> Tuple[float, float, float]:
        return self.s2, self.ell, self.noise


# ---------------------------------------------------------------------------
def save_gp(h5group, gp: MaternGPField) -> None:
    """Store everything needed to evaluate the field without refitting."""
    h5group.create_dataset("X", data=gp.X)
    h5group.create_dataset("alpha", data=gp.alpha)
    h5group.attrs.update({"s2": gp.s2, "ell": gp.ell, "noise": gp.noise, "y_shift": Y_SHIFT,
                          "kernel": "Matern52", "source": "GP mean fitted to RF1 1x (Yeung et al.)"})


def load_gp(h5_path) -> MaternGPField:
    """Rebuild the continuous ln T field stored by data/mat_to_h5py.py --gp."""
    import h5py
    with h5py.File(h5_path, "r") as f:
        g = f["gp"]
        gp = MaternGPField.__new__(MaternGPField)
        gp.X = np.array(g["X"]); gp.alpha = np.array(g["alpha"])
        gp.s2, gp.ell, gp.noise = (float(g.attrs[k]) for k in ("s2", "ell", "noise"))
        gp.y = None; gp._D = None
    return gp

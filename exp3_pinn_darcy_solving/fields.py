"""Archived realization-0 log K and head fields for the Case 2 PINN runs."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

BASE = Path(__file__).resolve().parent
PKG = BASE.parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from helper_functions import build_field, load_head_field  # noqa: E402


class ArchivedLogK:
    """ln K on the archived N x N grid, with interpolated values/gradients."""

    def __init__(self, gamma: float, realization: int = 0, n: int = 128):
        data = build_field(gamma, realization, n)
        self.gamma = float(gamma)
        self.L = float(data["Lx"])
        self.n = int(n)
        self.Yg = np.asarray(data["y_ref"], dtype=float).reshape(n, n)
        points = np.asarray(data["x_ref"], dtype=float).reshape(n, n, 2)
        x, y = points[0, :, 0], points[:, 0, 1]
        self.x, self.y = x, y
        dY_dy, dY_dx = np.gradient(self.Yg, y, x)
        self._Y = RegularGridInterpolator(
            (y, x), self.Yg, bounds_error=False, fill_value=None)
        self._Yx = RegularGridInterpolator(
            (y, x), dY_dx, bounds_error=False, fill_value=None)
        self._Yy = RegularGridInterpolator(
            (y, x), dY_dy, bounds_error=False, fill_value=None)

    def grid(self, x, y):
        """Y, dY/dx, dY/dy on the tensor grid (len(y), len(x))."""
        X, Y = np.meshgrid(np.asarray(x, float), np.asarray(y, float))
        pts = np.stack([Y.ravel(), X.ravel()], axis=1)
        return (self._Y(pts).reshape(X.shape),
                self._Yx(pts).reshape(X.shape),
                self._Yy(pts).reshape(X.shape))


    def points(self, x, y):
        """Y, dY/dx, dY/dy at scattered points (x[k], y[k])."""
        pts = np.stack([np.asarray(y, float).ravel(), np.asarray(x, float).ravel()], axis=1)
        return self._Y(pts), self._Yx(pts), self._Yy(pts)


def load_case2(gamma: float, realization: int = 0, n: int = 128):
    """Archived log K and the corresponding MODFLOW head, both y-ascending."""
    field = ArchivedLogK(gamma, realization=realization, n=n)
    head = load_head_field(gamma, realization=realization, n=n)
    u = np.asarray(head["u"], dtype=float).T          # [y, x] for imshow/rho
    return field, dict(u=u, x=np.asarray(head["x1d"], float),
                       L=float(head["L"]), Q=float(head["discharge"]))

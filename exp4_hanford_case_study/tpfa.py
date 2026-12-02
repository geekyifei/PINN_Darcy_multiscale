"""
tpfa.py
=======

Two-point flux approximation (TPFA) of steady Darcy flow on the Hanford
cell-centred finite-volume mesh.  This is the single source of truth for the
discrete conservation law used by

* the reference-head solver (``TpfaStencil.solve``, used by
  ``data/mat_to_h5py.py``) -- the TPFA head stored in the dataset,
* the check of the ln T network in ``train_logT.py``.

Discrete conservation law (per cell c, net INFLOW positive):

    R_c(h) = sum_{interior f=(c,d)} T_f (h_d - h_c)
           + sum_{Dirichlet f on c}   tau_f (u_D,f - h_c)
           + sum_{Neumann f on c}     q_f                      = 0

* ht_i  = T_i |f| (n_f . d_i) / |d_i|^2,  d_i = x_f - x_i  (half transmissibility)
* T_f   = ht_a ht_b / (ht_a + ht_b)                         (harmonic mean)
* tau_f = ht_c with the outward normal of the owner cell     (Dirichlet faces)
* q_f   = TOTAL inflow across the Neumann face (the ``bc/value`` convention;
          zero on no-flow faces).

Writing R(h) = -(S h - f) with S symmetric positive definite, the head
h* solving R(h*) = 0 is also the unique minimiser of the discrete Dirichlet
energy

    J(h) = 1/2 sum_f T_f (h_b - h_a)^2 + 1/2 sum_D tau_f (h_c - u_D,f)^2
           - sum_N q_f h_c ,

and  J(h) - J(h*) = 1/2 ||h - h*||_S^2  (energy-norm error).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch

from irregular_mesh_loader import MeshData


class TpfaStencil:
    """Constant TPFA coefficients + BC data for one mesh (torch tensors).

    The stencil is always assembled on the CPU in float64 (MPS has no float64)
    and can then be moved with ``.to(device, dtype)``.
    """

    def __init__(self, mesh: MeshData, log_T: Optional[torch.Tensor] = None) -> None:
        cpu, dt = torch.device("cpu"), torch.float64
        cc = mesh.cells.centroids.detach().to(cpu, dt)
        logT = (mesh.cells.log_T if log_T is None else log_T).detach().to(cpu, dt).reshape(-1)
        T = torch.exp(logT)
        nbr = mesh.faces.neighbors.detach().to(cpu, torch.long)
        int_ext = mesh.faces.int_ext.detach().to(cpu)
        nrm = mesh.faces.normals.detach().to(cpu, dt)
        mid = mesh.faces.midpoints.detach().to(cpu, dt)
        area = mesh.faces.areas.detach().to(cpu, dt)

        # ---- interior faces: normal oriented a -> b ----
        intf = torch.where(int_ext)[0]
        a, b = nbr[intf, 0], nbr[intf, 1]
        n = nrm[intf].clone()
        n[(n * (cc[b] - cc[a])).sum(1) < 0] *= -1.0
        ca, cb = mid[intf] - cc[a], mid[intf] - cc[b]
        ht_a = T[a] * area[intf] * (n * ca).sum(1) / ca.pow(2).sum(1)
        ht_b = T[b] * area[intf] * (-n * cb).sum(1) / cb.pow(2).sum(1)
        if (ht_a <= 0).any() or (ht_b <= 0).any():
            raise RuntimeError("Non-positive interior half-transmissibility (mesh orientation).")

        # ---- boundary faces: outward normal of the owner cell ----
        bf = torch.where(~int_ext)[0]
        owner = torch.where(nbr[bf, 0] >= 0, nbr[bf, 0], nbr[bf, 1])
        n_out = nrm[bf].clone()
        n_out[(n_out * (mid[bf] - cc[owner])).sum(1) < 0] *= -1.0

        # match the loader's BC groups back to boundary faces (by midpoint)
        def _match(group_mid: torch.Tensor) -> torch.Tensor:
            if group_mid.shape[0] == 0:
                return torch.zeros(0, dtype=torch.long)
            return torch.cdist(group_mid.to(cpu, dt), mid[bf]).argmin(dim=1)

        dir_pos = _match(mesh.faces.bnd_midpoints["dirichlet"])
        neu_pos = _match(mesh.faces.bnd_midpoints["neumann"])

        own_d = owner[dir_pos]
        cd = mid[bf[dir_pos]] - cc[own_d]
        ht_d = T[own_d] * area[bf[dir_pos]] * (n_out[dir_pos] * cd).sum(1) / cd.pow(2).sum(1)
        if (ht_d <= 0).any():
            raise RuntimeError("Non-positive Dirichlet half-transmissibility (normal orientation).")

        self.num_cells = int(cc.shape[0])
        self.centroids = cc
        self.face_a, self.face_b, self.face_Tf = a, b, ht_a * ht_b / (ht_a + ht_b)
        self.dir_owner = own_d
        self.dir_ht = ht_d
        self.dir_value = mesh.faces.bnd_values["dirichlet"].detach().to(cpu, dt)
        self.dir_xy = mid[bf[dir_pos]]
        self.neu_owner = owner[neu_pos]
        self.neu_value = mesh.faces.bnd_values["neumann"].detach().to(cpu, dt)

    # ------------------------------------------------------------------ #
    TENSOR_FIELDS = ("centroids", "face_a", "face_b", "face_Tf", "dir_owner", "dir_ht",
                     "dir_value", "dir_xy", "neu_owner", "neu_value")

    def to(self, device=None, dtype=None) -> "TpfaStencil":
        """Move float tensors to (device, dtype); index tensors only to device."""
        for k in self.TENSOR_FIELDS:
            v = getattr(self, k)
            if v.is_floating_point():
                setattr(self, k, v.to(device=device or v.device, dtype=dtype or v.dtype))
            else:
                setattr(self, k, v.to(device=device or v.device))
        return self



    # ------------------------------------------------------------------ #
    #  Sparse linear system (reference solves, diagnostics)
    # ------------------------------------------------------------------ #
    def assemble_system(self):
        """Sparse SPD system  S h = f  (scipy CSR, float64) with R(h) = f - S h."""
        import scipy.sparse as sp

        N = self.num_cells
        a, b = self.face_a.cpu().numpy(), self.face_b.cpu().numpy()
        Tf = self.face_Tf.detach().cpu().double().numpy()
        od, hd = self.dir_owner.cpu().numpy(), self.dir_ht.detach().cpu().double().numpy()
        vd = self.dir_value.detach().cpu().double().numpy()
        on, qn = self.neu_owner.cpu().numpy(), self.neu_value.detach().cpu().double().numpy()
        rows = np.concatenate([a, a, b, b, od])
        cols = np.concatenate([a, b, b, a, od])
        data = np.concatenate([Tf, -Tf, Tf, -Tf, hd])
        S = sp.csr_matrix((data, (rows, cols)), shape=(N, N))
        f = np.zeros(N)
        np.add.at(f, od, hd * vd)
        np.add.at(f, on, qn)
        return S, f

    def solve(self) -> np.ndarray:
        """Reference head h* (float64 numpy) by a sparse direct solve."""
        import scipy.sparse.linalg as spla
        S, f = self.assemble_system()
        return spla.spsolve(S.tocsc(), f)

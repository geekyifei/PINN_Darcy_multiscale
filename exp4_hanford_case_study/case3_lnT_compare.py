"""
case3_lnT_compare.py — ln T reconstruction of the multi-scale learnable Fourier network ŷ (results/logTnet, used by
every Case 3 PINN) against a plain tanh MLP with about the same number of parameters trained the same way
(train_logT.py --arch vanilla: results/logTnet_vanilla3x343).

Errors at the 23,600 cell centroids against the GP-interpolated ln T (the reference of Fig. case3_lnT):
    rel_l2 = ||ŷ − y|| / ||y||  (the manuscript's eps_rl2),  max_abs = max |ŷ − y|,  rmse,
    rel_l2_anomaly = ||ŷ − y|| / ||y − mean y||,  grad_rel_l2 = ||∇ŷ − ∇y|| / ||∇y||  (∇y of the GP field);
and the change of the 16x TPFA head when ŷ replaces y (how much the ln T fit alone limits any PINN).
Writes figures/case3_lnT_compare.json.

  python case3_lnT_compare.py [--vanilla logTnet_vanilla3x343]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gp_field import load_gp
from training_utils import DATA, MESH_FILE, RESULTS, load_case3_mesh
from transmissivity import LOGT_NET, LogTNet, make_logT_net


def load(prefix: Path, mesh):
    meta = dict(np.load(f"{prefix}_meta.npz"))
    arch = str(meta.get("ARCH", "concat"))
    if arch == "vanilla":
        w, d = int(meta["WIDTH"]), int(meta["DEPTH"])
        sizes = [2] + [w] * d + [1]
        layers = []
        for i in range(len(sizes) - 1):
            layers.append(torch.nn.Linear(sizes[i], sizes[i + 1]))
            if i < len(sizes) - 2:
                layers.append(torch.nn.Tanh())
        net = LogTNet(torch.nn.Sequential(*layers), mesh)
    else:
        net = make_logT_net(mesh)
    net.load_state_dict(torch.load(f"{prefix}.pth", map_location="cpu"))
    net.eval()
    return net, float(meta["Y_MIN"]), float(meta["Y_SCALE"]), arch, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--vanilla", default="logTnet_vanilla3x343")
    args = ap.parse_args()
    mesh = load_case3_mesh(dtype=torch.float32)
    mesh64 = load_case3_mesh(dtype=torch.float64)
    xy = mesh64.cells.centroids.numpy().astype(float)
    y = mesh64.cells.log_T.numpy().astype(float).reshape(-1)
    g = load_gp(DATA / f"{MESH_FILE[0]}_{MESH_FILE[1]}.h5").grad(xy)
    out = {}
    for name, prefix in (("multiscale", LOGT_NET), ("vanilla", RESULTS / args.vanilla)):
        net, y_min, y_scale, arch, meta = load(prefix, mesh)
        x = torch.as_tensor(xy, dtype=torch.float32)
        with torch.no_grad():
            yh = net.logT(x).reshape(-1).double().numpy() * y_scale + y_min
        gh = net.grad_logT(x).double().numpy() * y_scale
        e = yh - y
        out[name] = dict(arch=arch, params=int(sum(q.numel() for q in net.parameters())),
                         rmse=float(np.sqrt(np.mean(e ** 2))), max_abs=float(np.abs(e).max()),
                         rel_l2=float(np.linalg.norm(e) / np.linalg.norm(y)),
                         rel_l2_anomaly=float(np.linalg.norm(e) / np.linalg.norm(y - y.mean())),
                         grad_rel_l2=float(np.linalg.norm(gh - g) / np.linalg.norm(g)),
                         train_seconds=float(meta["SECONDS"]) if "SECONDS" in meta else None)
        from tpfa import TpfaStencil                      # head solved with ŷ in place of y (16x TPFA)
        u_ref = mesh64.cells.u.numpy()
        u_net = np.asarray(TpfaStencil(mesh64, log_T=torch.as_tensor(yh)).solve()).ravel()
        out[name].update(tpfa_head_rmse_m=float(np.sqrt(np.mean((u_net - u_ref) ** 2))),
                         tpfa_head_max_m=float(np.abs(u_net - u_ref).max()))
        o = out[name]
        print(f"{name:10s} {o['params']:7d} params  rL2 {o['rel_l2']:.3e}  max {o['max_abs']:.4f}  RMSE {o['rmse']:.4f}"
              f"  rL2(anomaly) {o['rel_l2_anomaly']:.3e}  grad rL2 {o['grad_rel_l2']:.3e}  TPFA head with ŷ: RMS "
              f"{o['tpfa_head_rmse_m']:.4f} m, max {o['tpfa_head_max_m']:.4f} m")
    Path("figures").mkdir(exist_ok=True)
    Path("figures/case3_lnT_compare.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

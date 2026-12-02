"""metrics.py — head-error metrics (not dominated by the ~115 m datum)."""
from typing import Dict, Union

import numpy as np
import torch

ArrayLike = Union[np.ndarray, torch.Tensor]


def to_np(ts: torch.Tensor) -> np.ndarray:
    return ts.detach().cpu().numpy()


def head_metrics(pred: ArrayLike, ref: ArrayLike) -> Dict[str, float]:
    """Head-error metrics that are not dominated by the ~115 m datum.

    rmse_m, max_m       : RMS and max absolute error (m)
    rl2_anomaly         : ||e|| / ||ref - mean(ref)||
    r2                  : 1 - SSE / SST
    rl2_abs             : ||e|| / ||ref||  (old metric, for comparison only)
    """
    p = to_np(pred) if isinstance(pred, torch.Tensor) else np.asarray(pred)
    r = to_np(ref) if isinstance(ref, torch.Tensor) else np.asarray(ref)
    p, r = p.reshape(-1).astype(np.float64), r.reshape(-1).astype(np.float64)
    e = p - r
    sst = np.sum((r - r.mean()) ** 2)
    return dict(rmse_m=float(np.sqrt(np.mean(e ** 2))), max_m=float(np.abs(e).max()),
                rl2_anomaly=float(np.linalg.norm(e) / np.sqrt(sst)),
                r2=float(1.0 - np.sum(e ** 2) / sst),
                rl2_abs=float(np.linalg.norm(e) / np.linalg.norm(r)))


def format_head_metrics(m: Dict[str, float]) -> str:
    return (f"RMS={m['rmse_m']:.3f} m, max={m['max_m']:.2f} m, "
            f"rL2(anomaly)={m['rl2_anomaly']:.3e}, R2={m['r2']:.4f}")

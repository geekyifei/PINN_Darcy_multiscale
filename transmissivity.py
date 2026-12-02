"""
Transmissivity field representation for the Hanford PINN.
"""

from __future__ import annotations
from typing import Optional, Tuple, List, Dict, Any
from tqdm import trange
import time
import math
import torch # type: ignore
import torch.nn as nn # type: ignore

class LogTNet(nn.Module):
    """
    MLP for ln(T)(x, y) within bounding box.
    """

    def __init__(self, net: nn.Module, bbox: Tuple[float, float, float, float],
                 y_min: float = 0.0, y_scale: float = 1.0) -> None:
        super().__init__()
        self.logTnet = net
        xmin, xmax, ymin, ymax = bbox
        self.register_buffer("xmin", torch.tensor(float(xmin)))
        self.register_buffer("xmax", torch.tensor(float(xmax)))
        self.register_buffer("ymin", torch.tensor(float(ymin)))
        self.register_buffer("ymax", torch.tensor(float(ymax)))

        # ln(K) is fit in normalized space y_n = (y - y_min) / y_scale; these
        # buffers let logT()/T() return *physical* values (defaults are identity).
        self.register_buffer("y_min", torch.tensor(float(y_min)))
        self.register_buffer("y_scale", torch.tensor(float(y_scale)))

    def normalize(self, xy: torch.Tensor) -> torch.Tensor:
        # Normalize data to [-1, 1]
        x = 2.0 * (xy[..., 0:1] - self.xmin) / (self.xmax - self.xmin) - 1.0
        y = 2.0 * (xy[..., 1:2] - self.ymin) / (self.ymax - self.ymin) - 1.0
        return torch.cat([x, y], dim=-1)

    def logT_norm(self, xy: torch.Tensor) -> torch.Tensor:
        """Raw network output: normalized ln(K), y_n = (ln K - y_min) / y_scale."""
        return self.logTnet(self.normalize(xy)).reshape(*xy.shape[:-1], 1)

    def logT(self, xy: torch.Tensor) -> torch.Tensor:
        """Physical ln(K) = y_n * y_scale + y_min."""
        return self.logT_norm(xy) * self.y_scale + self.y_min

    def T(self, xy: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.logT(xy))

    def freeze(self) -> None:
        for p in self.logTnet.parameters():
            p.requires_grad_(False)
        self.eval()

    def train_logTNet(
        self,
        coords,
        target,
        epochs: int = 5000,
        lr: float = 1e-3,
        batch_size: int = 256,
        lbfgs_steps: int = 0,
        print_every: int = 500,
        seed: int = 0,
        lr_scheduler_config_dict: Optional[Dict[str, Any]] = None,
        progress: bool = True,
    ) -> List:
        """
        Args:
            target: physical ln(K) values; normalized internally with the
                y_min / y_scale buffers before fitting.
            progress: draw the tqdm bar.  Turn it off when stdout is not a
                terminal: tqdm then emits one line per epoch, which floods a
                redirected log.
            lr_scheduler_config_dict: LR config, if None then no scheduling.
                Example：
                - ExponentialLR: {"type": "exponential", "gamma": 0.99}
                - StepLR: {"type": "stepLR", "step_size": 1000, "gamma": 0.1}
                - CosineAnnealingLR: {"type": "cosine", "T_max": 40000,
                                      "eta_min": 1e-5}
        """

        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        coords = coords.to(device=device, dtype=dtype)
        target = target.to(device=device, dtype=dtype)
        # `target` is physical ln(K); fit the network in normalized space.
        target_n = (target - self.y_min) / self.y_scale

        # per-parameter-group learning rate 
        # The Fourier-feature frequencies (B matrix)/ spectral-act parameters (STAF act params)
        # live on a very different scale from ordinary MLP weights.
        # With fourier_lr_scale=1.0 the two groups get the same LR
        if hasattr(self.logTnet, "fourier_param_groups"):
            opt = torch.optim.Adam(self.logTnet.fourier_param_groups(lr))
        else:
            opt = torch.optim.Adam(self.logTnet.parameters(), lr=lr)
        scheduler = None
        if lr_scheduler_config_dict is not None:
            sched_type = lr_scheduler_config_dict.get("type")
            gamma = lr_scheduler_config_dict.get("gamma", 0.99)
            
            if sched_type == 'exponential':
                scheduler = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=gamma)
                print(f" Using ExponentialLR with gamma={gamma}")
            elif sched_type == 'stepLR':
                step_size = lr_scheduler_config_dict.get("step_size", 1000)
                scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=step_size, gamma=gamma)
                print(f" Using StepLR with step_size={step_size}, gamma={gamma}")
            elif sched_type == 'cosine':
                # One scheduler step per epoch (see the end of the epoch loop),
                # so T_max defaults to the full run: lr sweeps lr -> eta_min once.
                t_max = int(lr_scheduler_config_dict.get("T_max", epochs))
                eta_min = float(lr_scheduler_config_dict.get("eta_min", 0.0))
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt, T_max=t_max, eta_min=eta_min)
                print(f" Using CosineAnnealingLR with T_max={t_max}, eta_min={eta_min}")
            else:
                print(f"Unknown lr_scheduler type: {sched_type}")

        torch.manual_seed(seed)
        n = coords.shape[0]
        history = []

        since = time.time()
        pbar = trange(epochs, desc="Adam Training", leave=False,
                  disable=not progress)
        print(f"\n[train_log_T] Starting {epochs} epochs of Adam...")
        n_batches = math.ceil(n / batch_size)

        for ep in pbar:
            perm = torch.randperm(n, device=device)
            running_loss = 0.0
            
            for i in range(n_batches):
                idx = perm[i * batch_size:(i + 1) * batch_size]
                opt.zero_grad(set_to_none=True)
                pred = self.logT_norm(coords[idx])
                loss = ((pred - target_n[idx]) ** 2).mean()
                loss.backward()
                opt.step()
                running_loss += float(loss.detach())
            
            epoch_loss = running_loss / n_batches
            current_lr = opt.param_groups[0]['lr']
            pbar.set_postfix(mse=f"{epoch_loss:.4e}", lr=f"{current_lr:.2e}")

            if ep == 0 or (ep + 1) % print_every == 0: 
                history.append((ep + 1, epoch_loss))
                pbar.set_postfix({"ep":f"{(ep+1):5d}", "mse":f"{epoch_loss:.4e}"})

            # upadte lr at the end of each epoch 
            if scheduler is not None:
                scheduler.step()

        adam_time = time.time() - since
        print(f"[train_log_T] Adam completed in {adam_time//60:.0f}m {adam_time%60:.0f}s | ")
        print(f"final mse={epoch_loss:.4e}")

        if lbfgs_steps > 0:
            lbfgs = torch.optim.LBFGS(
                self.logTnet.parameters(),
                max_iter=lbfgs_steps,
                tolerance_grad=1e-8,
                tolerance_change=1e-10,
                line_search_fn="strong_wolfe",
            )

            def closure():
                lbfgs.zero_grad(set_to_none=True)
                pred = self.logT_norm(coords)
                loss = ((pred - target_n) ** 2).mean()
                loss.backward()
                return loss

            lbfgs.step(closure)
            with torch.no_grad():
                loss_final = float(((self.logT_norm(coords) - target_n) ** 2).mean())

            history.append(("lbfgs", loss_final))
            print(f"[train_log_T] L-BFGS final mse={loss_final:.4e}")

        return history


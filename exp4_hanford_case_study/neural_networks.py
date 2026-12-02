"""
neural_networks.py — the multi-scale learnable Fourier feature network (Section 3.1).

make_multiscale_net("concat"): three branches (σ = 0.1, 1, 10) concatenated -> tanh MLP head
make_multiscale_net("add")   : u = Σ_k u_k, one linear output per branch, per-branch learning rates
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def fourier_features(x, W, include_2pi=True, norm=1.0):
    """norm * [cos(2pi x W^T), sin(2pi x W^T)]  (2pi optional), shape (N, 2*W.shape[0])."""
    if include_2pi:
        x = (2.0 * math.pi) * x
    proj = x @ W.t()
    return norm * torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)


def split_param_groups(module, special_params, base_lr, lr_scale):
    """Two Adam param groups: `special_params` at base_lr*lr_scale, the rest at base_lr."""
    ids = {id(p) for p in special_params}
    others = [p for p in module.parameters() if id(p) not in ids]
    return [
        {'params': list(special_params), 'lr': base_lr * lr_scale},
        {'params': others, 'lr': base_lr},
    ]


class ActFunc(nn.Module):

    def __init__(self, actName='linear'):
        super().__init__()
        self.actName = actName.lower()

    def forward(self, x):
        if self.actName == 'linear':
            return x
        if self.actName == 'relu':
            return F.relu(x)
        if self.actName == 'leaky_relu':
            return F.leaky_relu(x)
        if self.actName == 'tanh':
            return torch.tanh(x)
        if self.actName == 'srelu':
            return F.relu(x) * F.relu(1 - x)
        if self.actName == 'elu':
            return F.elu(x)
        if self.actName == 'sin':
            return torch.sin(x)
        if self.actName == 'fourier':
            return torch.cat([torch.sin(x), torch.cos(x)], dim=-1)
        if self.actName == 'sigmoid':
            return torch.sigmoid(x)
        if self.actName == 'gelu':
            return F.gelu(x)
        raise ValueError(f"Unknown activation name: {self.actName}")


class _ParallelLFFBranch(nn.Module):
    """
    One subnetwork branch of multi-scale LFFDNN

    Input:
        x: (N, in_dim)
    Output:
        h: (N, branch_out_dim)

    Parameters
    ----------
    scaled_base : bool
        If True, uses ``Wr = diag(alpha) @ Wr0`` instead of a free Wr.
    fourier_lr_scale : float
        Stored for use by the parent's ``fourier_param_groups``.
    """

    def __init__(
        self,
        in_dim,
        ff_dim,
        lff_mlp_hidden_dim,
        lff_mlp_output_dim,
        branch_layer_sizes,
        act_in="tanh",
        act_hidden="tanh",
        act_out="linear",
        include_2pi=True,
        fourier_sigma=1.0,
        scaled_base=False,
        use_resnet=False,
        device=None,
        dtype=torch.float32,
    ):
        super().__init__()

        if ff_dim % 2 != 0:
            raise ValueError("ff_dim must be even.")
        if len(branch_layer_sizes) < 1:
            raise ValueError("branch_layer_sizes must contain at least one output width.")

        self.in_dim = int(in_dim)
        self.ff_dim = int(ff_dim)
        self.act_in = ActFunc(act_in)
        self.act_hidden = ActFunc(act_hidden)
        self.act_out = ActFunc(act_out)
        self.include_2pi = bool(include_2pi)
        self.scaled_base = bool(scaled_base)
        self.use_resnet = bool(use_resnet)
        self.norm = 1.0 / math.sqrt(self.ff_dim)

        Wr0 = torch.empty(self.ff_dim // 2, self.in_dim, device=device, dtype=dtype)
        Wr0.normal_(mean=0.0, std=fourier_sigma)

        if self.scaled_base:
            self.register_buffer('Wr0', Wr0)
            self.alpha = nn.Parameter(torch.ones(self.ff_dim // 2, device=device, dtype=dtype))
        else:
            self.Wr = nn.Parameter(Wr0)

        self.ff_mlp = nn.Sequential(
            nn.Linear(self.ff_dim, lff_mlp_hidden_dim, device=device, dtype=dtype),
            nn.GELU(),
            nn.Linear(lff_mlp_hidden_dim, lff_mlp_output_dim, device=device, dtype=dtype),
        )

        # Branch MLP
        dims = [lff_mlp_output_dim] + list(branch_layer_sizes)
        layers = nn.ModuleList()
        for i in range(len(dims) - 1):
            layers.append(
                nn.Linear(
                    dims[i],
                    dims[i + 1],
                    device=device,
                    dtype=dtype,
                )
            )
        self.layers = layers

    def forward(self, x):
        Wr = self.alpha.unsqueeze(-1) * self.Wr0 if self.scaled_base else self.Wr
        h = self.ff_mlp(fourier_features(x, Wr, self.include_2pi, self.norm))
        for i, layer in enumerate(self.layers):
            h_prev = h
            h = layer(h)
            is_last = (i == len(self.layers) - 1)
            if not is_last:
                if i == 0:
                    h = self.act_in(h)
                else:
                    h = self.act_hidden(h)
                if self.use_resnet and (h.shape[-1] == h_prev.shape[-1]):
                    h = h + h_prev
            else:
                if self.act_out.actName != "linear":
                    h = self.act_out(h)
        return h


class ParallelLearnableFourierFeatureMLP(nn.Module):

    """
    Parallel learnable Fourier embedding network.
    Structure:
        x
         -> branch_1: learnable Fourier embedding + branch MLP
         -> branch_2: learnable Fourier embedding + branch MLP
         -> ...
         -> branch_K: learnable Fourier embedding + branch MLP
        concatenate all branch outputs (optionally gated / normalised)
        final head -> y

    Parameters
    ----------
    in_dim : int
        Input dimension.
    out_dim : int
        Output dimension.
    branch_layer_sizes : list[int]
        Hidden/output sizes for each branch trunk.
        Example: [128, 128, 64] means each branch ends with 64-d output.
    head_hidden_sizes : list[int] or None
        Hidden sizes of final aggregation head.
        Example: [64, 64]. If None or [], directly map concat -> out_dim.
    scaled_base : bool
        If True, each branch uses ``Wr = diag(alpha) @ Wr0`` instead of a
        free Wr matrix.  Keeps the spectral prior while reducing Fourier
        parameters to ``ff_dim//2`` per branch.
    fourier_lr_scale : float
        Multiplicative LR factor for all branch Fourier parameters.
        Use ``fourier_param_groups(base_lr)`` when building the optimizer.
    branch_norm : bool
        If True, apply a LayerNorm to each branch output before concatenation.
        Prevents one branch from dominating the head by magnitude.
    use_branch_gates : bool
        If True, learn a scalar gate g_k per branch (initialised to 1).
        Branch outputs are scaled as ``g_k * h_k`` before concatenation,
        allowing the model to suppress irrelevant scale branches.
        i.e.  h = concat(g_1 h_1, ..., g_K h_K)
    """

    def __init__(
        self,
        in_dim,
        out_dim,
        num_branches=4,
        ff_dim=128,
        lff_mlp_hidden_dim=128,
        lff_mlp_output_dim=128,
        branch_layer_sizes=(128, 128, 64),
        head_hidden_sizes=None,
        act_in="tanh",
        act_hidden="tanh",
        act_out="linear",
        include_2pi=True,
        fourier_sigma=1.0,
        scaled_base=False,
        fourier_lr_scale=1.0,
        use_resnet=False,
        branch_norm=False,
        use_branch_gates=False,
        device=None,
        dtype=torch.float32,
    ):
        super().__init__()

        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.num_branches = int(num_branches)
        self.include_2pi = bool(include_2pi)
        self.use_resnet = bool(use_resnet)
        self.scaled_base = bool(scaled_base)
        self.fourier_lr_scale = float(fourier_lr_scale)
        self.branch_norm = bool(branch_norm)
        self.use_branch_gates = bool(use_branch_gates)

        if isinstance(ff_dim, int):
            ff_dims = [ff_dim] * self.num_branches
        else:
            ff_dims = list(ff_dim)
            if len(ff_dims) != self.num_branches:
                raise ValueError("If ff_dim is a list, its length must equal num_branches.")

        if fourier_sigma is None:
            sigmas = [0.1 * (10.0 ** k) for k in range(self.num_branches)]
        elif isinstance(fourier_sigma, (float, int)):
            sigmas = [float(fourier_sigma)] * self.num_branches
        else:
            sigmas = list(fourier_sigma)
            if len(sigmas) != self.num_branches:
                raise ValueError("If fourier_sigma is a list, its length must equal num_branches.")

        branch_layer_sizes = list(branch_layer_sizes)
        if len(branch_layer_sizes) < 1:
            raise ValueError("branch_layer_sizes must contain at least one output width.")

        branch_out_dim = branch_layer_sizes[-1]

        # Build branches
        self.branches = nn.ModuleList()
        for k in range(self.num_branches):
            branch = _ParallelLFFBranch(
                in_dim=self.in_dim,
                ff_dim=ff_dims[k],
                lff_mlp_hidden_dim=lff_mlp_hidden_dim,
                lff_mlp_output_dim=lff_mlp_output_dim,
                branch_layer_sizes=branch_layer_sizes,
                act_in=act_in,
                act_hidden=act_hidden,
                act_out="linear",
                include_2pi=include_2pi,
                fourier_sigma=sigmas[k],
                scaled_base=scaled_base,
                use_resnet=use_resnet,
                device=device,
                dtype=dtype,
            )
            self.branches.append(branch)

        # Optional per-branch LayerNorm
        if self.branch_norm:
            self.branch_norms = nn.ModuleList([
                nn.LayerNorm(branch_out_dim, device=device, dtype=dtype)
                for _ in range(self.num_branches)
            ])

        # Optional per-branch scalar gates (initialised to 1)
        if self.use_branch_gates:
            self.branch_gates = nn.ParameterList([
                nn.Parameter(torch.ones(1, device=device, dtype=dtype))
                for _ in range(self.num_branches)
            ])

        head_hidden_sizes = [] if head_hidden_sizes is None else list(head_hidden_sizes)
        head_dims = [self.num_branches * branch_out_dim] + head_hidden_sizes + [self.out_dim]

        self.head_layers = nn.ModuleList()
        for i in range(len(head_dims) - 1):
            self.head_layers.append(
                nn.Linear(
                    head_dims[i],
                    head_dims[i + 1],
                    device=device,
                    dtype=dtype,
                )
            )

        self.head_act_hidden = ActFunc(act_hidden)
        self.head_act_out = ActFunc(act_out)

    def fourier_param_groups(self, base_lr: float):
        """Return optimizer param-group list with scaled LR for branch Fourier params.

        Usage::
            optimizer = torch.optim.Adam(model.fourier_param_groups(1e-3))
        """
        fourier_params = [b.alpha if b.scaled_base else b.Wr for b in self.branches]
        return split_param_groups(self, fourier_params, base_lr, self.fourier_lr_scale)

    def forward(self, x, return_branch_outputs=False):
        branch_outputs = []
        for k, branch in enumerate(self.branches):
            h_k = branch(x)
            if self.branch_norm:
                h_k = self.branch_norms[k](h_k)
            if self.use_branch_gates:
                h_k = self.branch_gates[k] * h_k
            branch_outputs.append(h_k)

        h = torch.cat(branch_outputs, dim=-1)
        for i, layer in enumerate(self.head_layers):
            h_prev = h
            h = layer(h)
            is_last = (i == len(self.head_layers) - 1)
            if not is_last:
                h = self.head_act_hidden(h)
                if self.use_resnet and (h.shape[-1] == h_prev.shape[-1]):
                    h = h + h_prev
            else:
                if self.head_act_out.actName != "linear":
                    h = self.head_act_out(h)
        if return_branch_outputs:
            return h, branch_outputs, torch.cat(branch_outputs, dim=-1)
        return h


class AdditiveMultiScaleFourierNet(nn.Module):
    """u(x) = Σ_k u_k(x): one single-branch learnable-Fourier network per scale
    σ_k, each ending in a linear map to `out_dim`, combined by plain summation
    (no nonlinear mixing head).  Each scale is a separate parameter group, so
    it can get its own learning rate (lr_scales, coarse -> fine), and its output
    is available on its own (`branch_outputs`).

    zero_init_out: start every branch at u_k ≡ 0 (last layer zero)."""

    def __init__(self, in_dim=2, out_dim=1, fourier_sigma=(0.1, 1.0, 10.0), ff_dim=128,
                 branch_layer_sizes=(128, 128, 64), act_in="tanh", act_hidden="tanh",
                 zero_init_out=True, lr_scales=None, device=None, dtype=torch.float32, **kw):
        super().__init__()
        self.sigmas = list(fourier_sigma)
        self.lr_scales = list(lr_scales) if lr_scales else [1.0] * len(self.sigmas)
        self.branches = nn.ModuleList([
            ParallelLearnableFourierFeatureMLP(
                in_dim=in_dim, out_dim=out_dim, num_branches=1, ff_dim=ff_dim,
                branch_layer_sizes=branch_layer_sizes, head_hidden_sizes=[],
                act_in=act_in, act_hidden=act_hidden, act_out="linear",
                fourier_sigma=[s], use_branch_gates=False, device=device, dtype=dtype, **kw)
            for s in self.sigmas])
        if zero_init_out:
            for b in self.branches:
                nn.init.zeros_(b.head_layers[-1].weight); nn.init.zeros_(b.head_layers[-1].bias)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # checkpoints saved before the coarse-first switch was removed carry an "active" buffer
        state_dict.pop(prefix + "active", None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def branch_outputs(self, x):
        return [b(x) for b in self.branches]

    def forward(self, x):
        return torch.stack(self.branch_outputs(x), 0).sum(0)

    def param_groups(self, lr, lr_scales=None):
        lr_scales = lr_scales or self.lr_scales
        return [{"params": list(b.parameters()), "lr": lr * s} for b, s in zip(self.branches, lr_scales)]

    def fourier_param_groups(self, base_lr):
        """Per-branch groups with lr = base_lr * lr_scales[k] (picked up by
        training_utils.param_groups, so every trainer uses them)."""
        return self.param_groups(base_lr)


def make_multiscale_net(arch="concat", lr_scales=None, out_dim=1, device=None, dtype=torch.float32):
    """The multi-scale learnable Fourier network used throughout (σ = 0.1, 1, 10).
    arch="concat": branches concatenated -> tanh MLP head (ParallelLearnableFourierFeatureMLP)
    arch="add"   : u = Σ_k u_k, one linear output per branch (AdditiveMultiScaleFourierNet),
                   optional per-branch learning-rate factors lr_scales (coarse -> fine)."""
    if arch == "concat":
        if lr_scales:
            raise ValueError("per-branch learning rates need arch='add'")
        return ParallelLearnableFourierFeatureMLP(
            in_dim=2, out_dim=out_dim, num_branches=3, ff_dim=128,
            branch_layer_sizes=(128, 128, 64), head_hidden_sizes=[64],
            act_in="tanh", act_hidden="tanh", act_out="linear",
            fourier_sigma=[0.1, 1.0, 10.0], use_branch_gates=True, device=device, dtype=dtype)
    if arch == "add":
        return AdditiveMultiScaleFourierNet(out_dim=out_dim, fourier_sigma=(0.1, 1.0, 10.0),
                                            lr_scales=lr_scales, device=device, dtype=dtype)
    raise ValueError(f"unknown arch {arch!r}")


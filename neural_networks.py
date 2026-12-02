import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

###################### Shared helpers #######################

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


def _mlp_tail(dims, act_in, act_hidden, act_out, device, dtype):
    """Linear layers over `dims` with act_in after the first, act_hidden after
    the others, act_out (if not linear) after the last."""
    layers = []
    n = len(dims) - 1
    for i in range(n):
        layers.append(nn.Linear(dims[i], dims[i + 1], device=device, dtype=dtype))
        if i < n - 1:
            layers.append(act_in if i == 0 else act_hidden)
        elif act_out.actName != "linear":
            layers.append(act_out)
    return nn.Sequential(*layers)


###################### The Activation Function Warehouse #######################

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

class SirenAct(nn.Module):

    def __init__(self, omega_0 = 30.0):
        super().__init__()
        self.omega_0 = float(omega_0)

    def forward(self, x):
        return torch.sin(self.omega_0 * x)

class StafAct(nn.Module):

    """
    STAF activation (shared across per layer):
        y = sum_{j=1..N_s} A_j * sin(w_j * z + phi_j)
    Notes on STAF init (per paper Thm 3.1):
      - phi_j ~ Uniform(-pi, pi)
      - A_j sampled so that |A_j| ~ Rayleigh(sigma=1/sqrt(N_s)) with random sign
        (equivalently f(A)= (N_s|A|/2) exp(-N_s A^2/2))
      - w_j can be initialized (heuristically) in a bounded range; unlike SIREN,
        the stability argument mainly hinges on (phi, A) distribution.
    Shapes:
        x: (..., D)
        w, phi, A: (N_s,)
        y: (..., D)
    """

    def __init__(self, N_s, device=None, dtype=torch.float32):
        super().__init__()
        self.N_s = int(N_s)
        self.omega = nn.Parameter(torch.empty(self.N_s, device=device, dtype=dtype))
        self.phi = nn.Parameter(torch.empty(self.N_s, device=device, dtype=dtype))
        self.A = nn.Parameter(torch.empty(self.N_s, device=device, dtype=dtype))

    def forward(self, x):
        # x: (..., D)
        x_e = x.unsqueeze(-1)  # (..., D, 1)
        # Broadcast params to (..., D, N_s)
        omega = self.omega.view(*([1] * x.dim()), self.N_s)
        phi = self.phi.view(*([1] * x.dim()), self.N_s)
        A = self.A.view(*([1] * x.dim()), self.N_s)

        return (A * torch.sin(omega * x_e + phi)).sum(dim=-1)  # (..., D)

############################################################################
###################### The NN Architecture Warehouse #######################
############################################################################

############################## Vanilla DNN #################################

class VanillaMLP(nn.Module):

    def __init__(self,
                layer_sizes,
                act_in='tanh',
                act_hidden='tanh',
                act_out='linear',
                device=None,
                dtype=torch.float32
    ):
        super().__init__()
        self.act_in = ActFunc(act_in)
        self.act_hidden = ActFunc(act_hidden)
        self.act_out = ActFunc(act_out)
        self.net = _mlp_tail(list(layer_sizes), self.act_in, self.act_hidden, self.act_out,
                             device, dtype)

    def forward(self, x):
        return self.net(x)

############################## SIREN DNN #################################

class SirenMLP(nn.Module):

    """
    SIREN network (Sitzmann et al., 2020).
    layer_sizes: [in_dim, h1, h2, ..., out_dim]
    omega_0: frequency scale for the first layer
    omega_hidden: frequency scale for hidden layers (often = omega_0)
    last_linear: if True, the output layer has no sine activations
    """

    def __init__(self,
                layer_sizes,
                omega_0= 30.0,
                omega_hidden = 30.0,
                device=None,
                dtype= torch.float32,
    ):
        super().__init__()
        assert len(layer_sizes) >= 2

        self.layer_sizes = list(layer_sizes)
        self.omega_0 = float(omega_0)
        self.omega_hidden = float(omega_0 if omega_hidden is None else omega_hidden)
        self.layers = []

        first_linear = nn.Linear(
                    self.layer_sizes[0],
                    self.layer_sizes[1],
                    device=device,
                    dtype=dtype,
        )
        self._siren_init_first(first_linear)
        self.layers.append(first_linear)
        self.layers.append(SirenAct(self.omega_0))

        for i in range(1, len(self.layer_sizes) - 1):
            lin = nn.Linear(
                    self.layer_sizes[i],
                    self.layer_sizes[i + 1],
                    device=device,
                    dtype=dtype,
            )

            if i == len(self.layer_sizes) - 2: # output layer
                self._siren_init_hidden(lin, omega=self.omega_hidden)
                self.layers.append(lin)
            else:
                self._siren_init_hidden(lin, omega=self.omega_hidden)
                self.layers.append(lin)
                self.layers.append(SirenAct(self.omega_hidden))
        self.net = nn.Sequential(*self.layers)

    @staticmethod
    def _siren_init_first(layer):
        in_dim = layer.in_features
        bound = 1.0 / in_dim
        with torch.no_grad():
            layer.weight.uniform_(-bound, bound)
            if layer.bias is not None:
                layer.bias.uniform_(-bound, bound)

    @staticmethod
    def _siren_init_hidden(layer, omega):
        in_dim = layer.in_features
        bound = math.sqrt(6.0 / in_dim) / omega
        with torch.no_grad():
            layer.weight.uniform_(-bound, bound)
            if layer.bias is not None:
                layer.bias.uniform_(-bound, bound)

    def forward(self, x):
        return self.net(x)


############################## Trainable SIREN (STAF) DNN #########################

class StafMLP(nn.Module):

    """
    Parameters
    ----------
    fourier_lr_scale : float
        Multiplicative LR factor for STAF activation parameters (omega, phi, A).
        Pass to ``fourier_param_groups(base_lr)`` when building the optimizer.
        Default 1.0 (no scaling).
    """

    def __init__(
        self,
        layer_sizes,
        N_s=5,
        omega_0 = 30.,
        outermost_linear=True,
        fourier_lr_scale=1.0,
        device=None,
        dtype=torch.float32,
    ):
        super().__init__()
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes must be at least [d_in, d_out].")
        self.layer_sizes = list(layer_sizes)
        self.N_s = int(N_s)
        self.omega_0 = omega_0
        self.fourier_lr_scale = float(fourier_lr_scale)
        layers = []

        for i in range(len(self.layer_sizes) - 1):
            in_d, out_d = self.layer_sizes[i], self.layer_sizes[i + 1]
            lin = nn.Linear(in_d, out_d, device=device, dtype=dtype)
            is_last = (i == len(self.layer_sizes) - 2)
            layers.append(lin)
            if (not is_last) or (not outermost_linear):
                act = StafAct(N_s=self.N_s, device=device, dtype=dtype)
                self._staf_init_act(act, omega=self.omega_0)
                layers.append(act)
        self.net = nn.Sequential(*layers)

    @staticmethod
    def _staf_init_act(act: StafAct, omega: float):
        """
          phi ~ Uniform(-pi, pi)
          A  ~ signed Rayleigh(sigma=1/sqrt(K))  (matches f_C(c) in the paper)
          omega  ~ Uniform(0, omega)  (heuristic; feel free to switch to symmetric/log-uniform)
        omega is only used to scale the initial frequency range.
        """
        N_s = act.N_s
        device = act.omega.device
        dtype = act.omega.dtype
        with torch.no_grad():
            act.omega.copy_(float(omega) * torch.rand(N_s, device=device, dtype=dtype))
            act.phi.copy_(-math.pi + 2.0 * math.pi * torch.rand(N_s, device=device, dtype=dtype))
            sigma = 1.0 / math.sqrt(float(N_s))
            u = torch.rand(N_s, device=device, dtype=dtype).clamp_min(1e-12)
            r = sigma * torch.sqrt(-2.0 * torch.log(u))  # Rayleigh magnitude
            s = torch.where(
                torch.rand(N_s, device=device, dtype=dtype) < 0.5,
                torch.tensor(-1.0, device=device, dtype=dtype),
                torch.tensor(1.0, device=device, dtype=dtype),
            )
            act.A.copy_(s * r)

    def fourier_param_groups(self, base_lr: float):
        """Return optimizer param-group list with scaled LR for STAF activation params.

        Usage::
            optimizer = torch.optim.Adam(model.fourier_param_groups(1e-3))
        """
        staf_params = []
        staf_ids = set()
        for module in self.net.modules():
            if isinstance(module, StafAct):
                for p in module.parameters():
                    if id(p) not in staf_ids:
                        staf_ids.add(id(p))
                        staf_params.append(p)
        return split_param_groups(self, staf_params, base_lr, self.fourier_lr_scale)

    def forward(self, x):
        return self.net(x)

############################## FourierFeatureDNN #########################

class FourierFeatureMLP(nn.Module):
    """
    layer_sizes is [d_in, h1, ..., d_out]
    d_in will be mapped to ff_dim // 2 before h1
    Fourier Feature MLP:
      proj = (2*pi*inputs) @ B^T
      Z = [sin(proj), cos(proj)]
      then an MLP over Z.
    Shapes:
      inputs: (N_batch, d_in)
      B:      (ff_dim//2, d_in)
      proj:   (N_batch, ff_dim//2)
      Z:      (N_batch, ff_dim)

    Parameters
    ----------
    if_train : bool
        If True, B is a learnable parameter.
    scaled_base : bool
        Only used when ``if_train=True``.  If True, replaces the full free
        parameter B with the factored form ``B = diag(alpha) @ B0``, where B0
        is a fixed (non-learnable) random matrix and alpha is a learnable
        vector of shape ``(ff_dim//2,)`` initialised to ones.  This anchors
        the spectral distribution to the chosen ``fourier_sigma`` while still
        allowing per-frequency amplitude adaptation.
    fourier_lr_scale : float
        Multiplicative LR factor for the Fourier parameter (B or alpha).
        Use ``fourier_param_groups(base_lr)`` when building the optimizer.
    """

    def __init__(self, layer_sizes,
                 ff_dim,
                 if_train = False,
                 scaled_base = False,
                 fourier_lr_scale = 1.0,
                 act_in="tanh",
                 act_hidden="tanh",
                 act_out="linear",
                 include_2pi=True,
                 fourier_sigma=1.0,
                 device=None,
                 dtype=torch.float32,
    ):
        super().__init__()

        self.include_2pi = bool(include_2pi)
        self.if_train = bool(if_train)
        self.scaled_base = bool(scaled_base) and bool(if_train)
        self.fourier_lr_scale = float(fourier_lr_scale)

        if ff_dim % 2 != 0:
            raise ValueError("ff_dim must be even.")
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes must be at least [d_in, d_out].")

        B0 = fourier_sigma * torch.randn(
            int(ff_dim / 2), layer_sizes[0], dtype=dtype, device=device
        )

        if self.scaled_base:
            # Fixed base matrix + learnable per-frequency scale
            self.register_buffer('B0', B0)
            self.alpha = nn.Parameter(torch.ones(int(ff_dim / 2), dtype=dtype, device=device))
        elif if_train:
            self.B = nn.Parameter(B0)
        else:
            self.register_buffer('B', B0)

        self.act_in = ActFunc(act_in)
        self.act_hidden = ActFunc(act_hidden)
        self.act_out = ActFunc(act_out)
        self.norm = 1.0 / math.sqrt(ff_dim)

        self.net = _mlp_tail([ff_dim] + list(layer_sizes[1:]), self.act_in, self.act_hidden,
                             self.act_out, device, dtype)

    def fourier_param_groups(self, base_lr: float):
        """Return optimizer param-group list with scaled LR for Fourier params.

        Usage::
            optimizer = torch.optim.Adam(model.fourier_param_groups(1e-3))
        """
        if self.scaled_base:
            fourier_params = [self.alpha]
        elif self.if_train:
            fourier_params = [self.B]
        else:
            fourier_params = []
        return split_param_groups(self, fourier_params, base_lr, self.fourier_lr_scale)

    def forward(self, x):
        if self.include_2pi:
            x = (2.0 * math.pi) * x
        if self.scaled_base:
            B = self.alpha.unsqueeze(-1) * self.B0  # (ff_dim//2, d_in)
        else:
            B = self.B
        proj = x @ B.t()  # (N_batch, ff_dim//2)
        Z = self.norm * torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)
        return self.net(Z)

############################## LFFDNN #################################

class LearnableFourierFeatureMLP(nn.Module):
    """
    Input:
      X: (N_batch, layer_sizes[0])
    Equations:
      proj = X W_r^T (N_batch, ff_dim // 2)
      Z = (1/sqrt(ff_dim)) [cos(proj), sin(proj)] (N_batch, ff_dim)
      PE = (Z) (N_batch, lff_mlp_output_dim)
      output = NET(PE)

    Parameters
    ----------
    scaled_base : bool
        If True, replaces the full free parameter Wr with ``Wr = diag(alpha) @ Wr0``,
        where Wr0 is a fixed random matrix and alpha (shape ``ff_dim//2``) is the
        only learnable Fourier parameter.  Anchors the spectrum to ``fourier_sigma``
        while keeping the number of Fourier parameters small.
    fourier_lr_scale : float
        Multiplicative LR factor for Fourier parameters (Wr or alpha).
        Use ``fourier_param_groups(base_lr)`` when building the optimizer.
    """

    def __init__(self, layer_sizes,
                ff_dim,
                lff_mlp_hidden_dim,
                lff_mlp_output_dim,
                act_in="tanh",
                act_hidden="tanh",
                act_out="linear",
                include_2pi=True,
                fourier_sigma=1.0,
                scaled_base=False,
                fourier_lr_scale=1.0,
                device=None,
                dtype=torch.float32
    ):
        super().__init__()

        if ff_dim % 2 != 0:
            raise ValueError("ff_dim must be even.")
        if len(layer_sizes) < 2:
            raise ValueError("must be at least 2 layers.")

        self.include_2pi = bool(include_2pi)
        self.scaled_base = bool(scaled_base)
        self.fourier_lr_scale = float(fourier_lr_scale)
        self.act_in = ActFunc(act_in)
        self.act_hidden = ActFunc(act_hidden)
        self.act_out = ActFunc(act_out)
        self.norm = 1.0 / math.sqrt(ff_dim)

        Wr0 = torch.empty(ff_dim // 2, layer_sizes[0], device=device, dtype=dtype)
        Wr0.normal_(mean=0.0, std=fourier_sigma)

        if self.scaled_base:
            # Fixed base + learnable per-frequency amplitude
            self.register_buffer('Wr0', Wr0)
            self.alpha = nn.Parameter(torch.ones(ff_dim // 2, device=device, dtype=dtype))
        else:
            self.Wr = nn.Parameter(Wr0)

        self.ff_mlp = nn.Sequential(
            nn.Linear(ff_dim,
                    lff_mlp_hidden_dim,
                    device=device,
                    dtype=dtype
            ),
            nn.GELU(),
            nn.Linear(lff_mlp_hidden_dim,
                    lff_mlp_output_dim,
                    device=device,
                    dtype=dtype
            ),
        )

        self.net = _mlp_tail([lff_mlp_output_dim] + list(layer_sizes[1:]), self.act_in,
                             self.act_hidden, self.act_out, device, dtype)

    def fourier_param_groups(self, base_lr: float):
        """Return optimizer param-group list with scaled LR for Fourier params.

        Usage::
            optimizer = torch.optim.Adam(model.fourier_param_groups(1e-3))
        """
        fourier_params = [self.alpha] if self.scaled_base else [self.Wr]
        return split_param_groups(self, fourier_params, base_lr, self.fourier_lr_scale)

    def forward(self, x):
        Wr = self.alpha.unsqueeze(-1) * self.Wr0 if self.scaled_base else self.Wr
        z = self.ff_mlp(fourier_features(x, Wr, self.include_2pi, self.norm))
        return self.net(z)


############################## multi-scale LFFDNN #################################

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
    (no nonlinear mixing head).  Each scale is then a separate parameter group,
    so it can get its own learning rate, be switched on later
    (`set_active`), or be penalised on its own (`branch_outputs`).

    zero_init_out: start every branch at u_k ≡ 0 (last layer zero), so a branch
    switched on during training does not inject a random function."""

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
        self.register_buffer("active", torch.ones(len(self.sigmas), dtype=torch.bool))

    def set_active(self, n_active: int) -> None:
        """Use only the first n_active branches (ordered coarse -> fine)."""
        self.active[:] = torch.arange(len(self.sigmas)) < n_active

    def branch_outputs(self, x):
        return [b(x) for b, a in zip(self.branches, self.active) if a]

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

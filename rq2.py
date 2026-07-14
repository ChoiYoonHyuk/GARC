#!/usr/bin/env python3
"""Run the RQ2 iso-parameter experiment in this dataset order:
Roman-empire, Amazon-ratings, Actor, then Texas.

Each dataset/method pair is trained exactly once for exactly 200 epochs.
There is no seed sweep, repeated-run aggregation, standard deviation, RQ3,
or RQ4 logic.

RQ2 methods
-----------
- FreeMLP
- EnergyMLP
- RatioMLP
- ConstrainedEvenMLP
- GARC

Expected companion file
-----------------------
Place this script next to the supplied ``main.py`` (or pass ``--main``).
The supplied file must expose the PyG dataset/graph utilities used by the
original project plus the exact GARC model: ``HeterophilousGraphDataset``,
``Actor``, ``WebKB``, ``to_undirected``, ``add_remaining_self_loops``, and
``GARCNet``.  The GARC
row below instantiates ``main.py``'s class directly, so its architecture and
parameter initialization cannot drift from the standalone implementation.

Example
-------
python rq2_roman_amazon_actor_texas_once.py --main main.py --device cuda
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.machinery
import importlib.util
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib import pyplot as plt
from torch import Tensor


# -----------------------------------------------------------------------------
# Fixed experiment definition
# -----------------------------------------------------------------------------

ROMAN_ID = 0
AMAZON_ID = 2
ACTOR_ID = 5
TEXAS_ID = 7

# The outer training loop follows this list exactly.
DATASETS = [ROMAN_ID, AMAZON_ID, ACTOR_ID, TEXAS_ID]
DATASET_ID_TO_NAME = {
    ROMAN_ID: "Roman",
    AMAZON_ID: "Amazon",
    ACTOR_ID: "Actor",
    TEXAS_ID: "Texas",
}
DATASET_NAMES = [DATASET_ID_TO_NAME[data_id] for data_id in DATASETS]

RQ2_VARIANTS = [
    "FreeMLP",
    "EnergyMLP",
    "RatioMLP",
    "ConstrainedEvenMLP",
    "GARC",
]
EPOCHS = 200
FIXED_SEED = 0  # Internal reproducibility only; no seed sweep or seed column.


@dataclass(frozen=True)
class CoreConfig:
    """Training/model settings shared by every RQ2 comparison."""

    epochs: int = EPOCHS
    eval_every: int = 1
    lr: float = 1e-3
    weight_decay: float = 5e-4
    cosine: bool = True
    grad_clip: float = 5.0

    hidden: int = 64
    layers: int = 2
    ports: int = 4
    dropout: float = 0.5
    dropedge: float = 0.0
    label_smooth: float = 0.0

    bz: float = 5.0
    b_soft: float = 3.0
    delta_max: float = math.pi / 6
    gamma_max: float = 1.0
    gamma_init: float = 0.2
    lambda0: float = 1.0
    eps_g: float = 1e-6
    beta_init: float = 0.5
    detune_hidden: int = 8

    lambda_imp: float = 1e-4
    lambda_ac: float = 0.0
    eta_range: float = 1.0
    tau_cap: float = 1.0
    tau_kappa: float = 0.05

    undirected: bool = True
    self_loops: bool = True


@dataclass(frozen=True)
class VariantSpec:
    name: str
    coefficient_variant: str = "garc"  # garc, free, energy, ratio, constrained_even


VARIANT_SPECS: dict[str, VariantSpec] = {
    "GARC": VariantSpec("GARC", coefficient_variant="garc"),
    "FreeMLP": VariantSpec("FreeMLP", coefficient_variant="free"),
    "EnergyMLP": VariantSpec("EnergyMLP", coefficient_variant="energy"),
    "RatioMLP": VariantSpec("RatioMLP", coefficient_variant="ratio"),
    "ConstrainedEvenMLP": VariantSpec(
        "ConstrainedEvenMLP", coefficient_variant="constrained_even"
    ),
}


# -----------------------------------------------------------------------------
# General utilities
# -----------------------------------------------------------------------------


def set_seed(seed: int = FIXED_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def accuracy(logits: Tensor, y: Tensor, mask: Tensor) -> float:
    mask = mask.bool()
    if mask.sum().item() == 0:
        return 0.0
    pred = logits.argmax(dim=-1)
    return float((pred[mask] == y[mask]).float().mean().item())


def assert_finite(name: str, x: Tensor) -> None:
    if torch.isfinite(x).all():
        return
    finite = torch.isfinite(x.detach())
    if finite.any():
        lo = float(x.detach()[finite].min().item())
        hi = float(x.detach()[finite].max().item())
        raise FloatingPointError(
            f"{name} contains NaN/Inf; finite range=[{lo:.4e}, {hi:.4e}]"
        )
    raise FloatingPointError(f"{name} contains NaN/Inf; no finite entries")


def sanitize_features(x: Tensor) -> Tensor:
    return torch.nan_to_num(x.float(), nan=0.0, posinf=1.0, neginf=-1.0)


def label_smoothed_cross_entropy(
    logits: Tensor, target: Tensor, smoothing: float
) -> Tensor:
    if logits.numel() == 0 or target.numel() == 0:
        raise ValueError("training mask selected zero nodes")
    if not 0.0 <= smoothing < 1.0:
        raise ValueError("label smoothing must satisfy 0 <= smoothing < 1")
    assert_finite("masked logits before CE", logits)
    if smoothing <= 0.0:
        return F.cross_entropy(logits, target)

    classes = logits.size(-1)
    if classes <= 1:
        return F.cross_entropy(logits, target)

    log_probs = F.log_softmax(logits, dim=-1)
    with torch.no_grad():
        target_dist = torch.full_like(
            log_probs, smoothing / max(1, classes - 1)
        )
        target_dist.scatter_(1, target.unsqueeze(1), 1.0 - smoothing)
    return torch.sum(-target_dist * log_probs, dim=-1).mean()


def dropedge(edge_index: Tensor, p: float, training: bool) -> Tensor:
    if p <= 0.0 or not training or edge_index.numel() == 0:
        return edge_index
    if not 0.0 <= p < 1.0:
        raise ValueError("dropedge must satisfy 0 <= p < 1")
    src, dst = edge_index
    self_loop = src == dst
    keep = (torch.rand(edge_index.size(1), device=edge_index.device) > p) | self_loop
    return edge_index[:, keep]


def parameter_count(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_python_source(path: Path) -> ModuleType:
    """Load the supplied main source even if its suffix is not .py."""
    if not path.exists():
        raise FileNotFoundError(f"main source not found: {path}")

    module_name = f"garc_user_main_{file_sha256(path)[:12]}"
    loader = importlib.machinery.SourceFileLoader(module_name, str(path))
    spec = importlib.util.spec_from_loader(module_name, loader)
    if spec is None:
        raise ImportError(f"cannot create import spec for {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    loader.exec_module(module)

    required = [
        "HeterophilousGraphDataset",
        "Actor",
        "WebKB",
        "to_undirected",
        "add_remaining_self_loops",
        "GARCNet",
    ]
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise AttributeError(
            "The supplied main source is missing required names: "
            + ", ".join(missing)
        )
    return module


def clone_state_dict_cpu(module: nn.Module) -> dict[str, Tensor]:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def to_device_state(
    state: dict[str, Tensor], device: torch.device
) -> dict[str, Tensor]:
    return {k: v.to(device=device) for k, v in state.items()}


def atomic_write_dataframe(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(temp, index=False)
    os.replace(temp, path)


# -----------------------------------------------------------------------------
# Dataset loading: Roman, Amazon, Actor, and Texas in the requested order
# -----------------------------------------------------------------------------


def load_dataset_for_run(
    base: ModuleType,
    data_id: int,
    split_index: int,
    config: CoreConfig,
    device: torch.device,
):
    if data_id == ROMAN_ID:
        dataset = base.HeterophilousGraphDataset(
            root="/tmp/Roman-empire", name="Roman-empire"
        )
    elif data_id == AMAZON_ID:
        dataset = base.HeterophilousGraphDataset(
            root="/tmp/Amazon-ratings", name="Amazon-ratings"
        )
    elif data_id == ACTOR_ID:
        dataset = base.Actor(root="/tmp/Actor")
    elif data_id == TEXAS_ID:
        dataset = base.WebKB(root="/tmp/Texas", name="Texas")
    else:
        raise ValueError(f"unsupported dataset id: {data_id}")

    raw = dataset[0]
    data = raw.clone() if hasattr(raw, "clone") else copy.deepcopy(raw)
    # main.py moves the graph to the selected device before graph preprocessing.
    # Mirroring that order also avoids CPU/CUDA edge-order drift in GARC runs.
    data = data.to(device)

    selected_split = 0
    if data.train_mask.dim() == 2:
        split_count = int(data.train_mask.size(1))
        if not 0 <= split_index < split_count:
            raise ValueError(
                f"split_index must be in [0, {split_count - 1}], "
                f"but received {split_index}"
            )
        selected_split = int(split_index)
        data.train_mask = data.train_mask[:, selected_split]
        data.val_mask = data.val_mask[:, selected_split]
        data.test_mask = data.test_mask[:, selected_split]

    if config.undirected:
        data.edge_index = base.to_undirected(
            data.edge_index, num_nodes=data.num_nodes
        )
    if config.self_loops:
        data.edge_index, _ = base.add_remaining_self_loops(
            data.edge_index, num_nodes=data.num_nodes
        )

    data.edge_index = data.edge_index.long().to(device)
    data.x = sanitize_features(data.x).to(device)
    data.y = data.y.long().to(device)
    data.train_mask = data.train_mask.bool().to(device)
    data.val_mask = data.val_mask.bool().to(device)
    data.test_mask = data.test_mask.bool().to(device)

    if data.train_mask.sum().item() == 0:
        raise ValueError("train_mask is empty")
    if data.val_mask.sum().item() == 0:
        raise ValueError("val_mask is empty")
    if data.test_mask.sum().item() == 0:
        raise ValueError("test_mask is empty")

    return dataset, data, selected_split


# -----------------------------------------------------------------------------
# RQ2 model
# -----------------------------------------------------------------------------


class PortScalarMLP(nn.Module):
    def __init__(
        self, ports: int, hidden: int = 8, out_bias_init: float = -2.0
    ):
        super().__init__()
        self.ports = int(ports)
        self.hidden = int(hidden)
        self.w1 = nn.Parameter(torch.empty(ports, hidden))
        self.b1 = nn.Parameter(torch.zeros(ports, hidden))
        self.w2 = nn.Parameter(torch.empty(ports, hidden))
        self.b2 = nn.Parameter(torch.full((ports,), float(out_bias_init)))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.w1)
        nn.init.xavier_uniform_(self.w2)
        nn.init.zeros_(self.b1)

    def forward(self, d: Tensor) -> Tensor:
        h = torch.tanh(
            d.unsqueeze(-1) * self.w1.unsqueeze(0) + self.b1.unsqueeze(0)
        )
        return (h * self.w2.unsqueeze(0)).sum(dim=-1) + self.b2.unsqueeze(0)


class PortEdgeMLP(nn.Module):
    """Budget-matched learned coefficient head used by RQ2 baselines."""

    def __init__(
        self,
        dim: int,
        ports: int,
        feature_mode: str,
        hidden: int,
        outputs: int = 3,
    ):
        super().__init__()
        if feature_mode not in {"free", "ratio", "energy"}:
            raise ValueError(f"unknown feature mode: {feature_mode}")

        self.dim = int(dim)
        self.ports = int(ports)
        self.feature_mode = feature_mode
        self.hidden = int(hidden)
        self.outputs = int(outputs)

        self.u = nn.Parameter(torch.empty(ports, dim))
        self.v = nn.Parameter(torch.empty(ports, dim))
        self.input_features = 5 if feature_mode == "free" else 3
        self.w1 = nn.Parameter(
            torch.empty(ports, self.input_features, hidden)
        )
        self.b1 = nn.Parameter(torch.zeros(ports, hidden))
        self.w2 = nn.Parameter(torch.empty(ports, hidden, outputs))
        self.b2 = nn.Parameter(torch.zeros(ports, outputs))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.u)
        nn.init.xavier_uniform_(self.v)
        for p in range(self.ports):
            nn.init.xavier_uniform_(self.w1[p])
            nn.init.xavier_uniform_(self.w2[p])
        nn.init.zeros_(self.b1)
        nn.init.zeros_(self.b2)
        with torch.no_grad():
            self.b2[:, 0].fill_(0.0)
            self.b2[:, 1].fill_(
                1.5 if self.feature_mode != "energy" else -1.5
            )
            self.b2[:, 2].fill_(-1.5)

    def forward(
        self,
        h_src_norm: Tensor,
        h_dst_norm: Tensor,
        zeta_src: Tensor,
        zeta_dst: Tensor,
        d: Tensor,
    ) -> Tensor:
        abs_diff = torch.abs(h_dst_norm - h_src_norm)
        product = h_dst_norm * h_src_norm
        g_abs = abs_diff @ self.u.t()
        g_prod = product @ self.v.t()

        if self.feature_mode == "free":
            features = torch.stack(
                [g_abs, g_prod, zeta_src, zeta_dst, d], dim=-1
            )
        else:
            features = torch.stack([g_abs, g_prod, d], dim=-1)

        hidden = torch.tanh(
            torch.einsum("epk,pkh->eph", features, self.w1)
            + self.b1.unsqueeze(0)
        )
        return (
            torch.einsum("eph,pho->epo", hidden, self.w2)
            + self.b2.unsqueeze(0)
        )


class ConstrainedEvenHead(nn.Module):
    """Matched-budget gate plus an even log-ratio coefficient MLP.

    The participation gate uses the same symmetric endpoint features as GARC.
    The source and contrast coefficients use only
    ``d = |log(z_i / z_j)|`` and therefore remain unchanged under endpoint
    reversal and common impedance rescaling.  A zero-at-match envelope enforces
    ``omega(0) = 1`` and ``alpha(0) = 0`` exactly, while keeping
    ``omega in [0, 1]`` and ``alpha in [0, sqrt(2)]``.
    """

    def __init__(self, dim: int, ports: int, hidden: int):
        super().__init__()
        if hidden <= 0:
            raise ValueError("hidden must be positive")

        self.dim = int(dim)
        self.ports = int(ports)
        self.hidden = int(hidden)

        # Participation: identical feature family to the GARC gate.
        self.u_q = nn.Parameter(torch.empty(ports, dim))
        self.v_q = nn.Parameter(torch.empty(ports, dim))
        self.a_q = nn.Parameter(torch.zeros(ports))
        self.b_q = nn.Parameter(torch.zeros(ports))

        # Coefficients: scalar d-only MLP with two outputs per port.  Omitting
        # an output bias and learning one envelope scale per port makes the
        # default hidden width exactly parameter-matched to GARC's detuning
        # head when detune_hidden is divisible by four (8 -> 6).
        self.w1 = nn.Parameter(torch.empty(ports, hidden))
        self.b1 = nn.Parameter(torch.zeros(ports, hidden))
        self.w2 = nn.Parameter(torch.empty(ports, hidden, 2))
        self.raw_envelope_scale = nn.Parameter(torch.empty(ports))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.u_q)
        nn.init.xavier_uniform_(self.v_q)
        nn.init.xavier_uniform_(self.w1)
        for p in range(self.ports):
            nn.init.xavier_uniform_(self.w2[p])
        nn.init.zeros_(self.a_q)
        nn.init.zeros_(self.b_q)
        nn.init.zeros_(self.b1)

        # softplus(inverse_softplus(1)) = 1, so the initial envelope is
        # 1 - exp(-d).
        inverse_softplus_one = math.log(math.expm1(1.0))
        nn.init.constant_(self.raw_envelope_scale, inverse_softplus_one)

    def forward(
        self,
        h_src_norm: Tensor,
        h_dst_norm: Tensor,
        d: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        abs_diff = torch.abs(h_dst_norm - h_src_norm)
        product = h_dst_norm * h_src_norm
        q_logits = (
            abs_diff @ self.u_q.t()
            + product @ self.v_q.t()
            + d * self.a_q.unsqueeze(0)
            + self.b_q.unsqueeze(0)
        )
        q = torch.sigmoid(q_logits)

        hidden = torch.tanh(
            d.unsqueeze(-1) * self.w1.unsqueeze(0) + self.b1.unsqueeze(0)
        )
        raw = torch.einsum("eph,pho->epo", hidden, self.w2)

        scale = F.softplus(self.raw_envelope_scale).unsqueeze(0) + 1e-6
        envelope = -torch.expm1(-scale * d)
        envelope = envelope.clamp(0.0, 1.0)

        omega = 1.0 - envelope * torch.sigmoid(raw[..., 0])
        alpha = math.sqrt(2.0) * envelope * torch.sigmoid(raw[..., 1])
        return q, omega.clamp(0.0, 1.0), alpha.clamp(0.0, math.sqrt(2.0))


def choose_constrained_even_hidden(detune_hidden: int) -> int:
    """Choose the closest head budget: 4*h_even ~= 3*h_detune."""
    if detune_hidden <= 0:
        raise ValueError("detune_hidden must be positive")

    candidates = range(1, max(8, detune_hidden * 2) + 1)
    return min(candidates, key=lambda hidden: abs(4 * hidden - 3 * detune_hidden))


def choose_budget_matched_hidden(
    dim: int, ports: int, detune_hidden: int, feature_mode: str
) -> int:
    target = 3 * ports * dim + 3 * ports * detune_hidden + 4 * ports
    input_features = 5 if feature_mode == "free" else 3

    best_hidden = 1
    best_error = float("inf")
    for hidden in range(1, max(64, detune_hidden * 8) + 1):
        count = (
            3 * ports * dim
            + ports * hidden * (input_features + 4)
            + 4 * ports
        )
        error = abs(count - target)
        if error < best_error:
            best_error = error
            best_hidden = hidden
    return best_hidden


class ResearchGARCLayer(nn.Module):
    def __init__(
        self, dim: int, ports: int, config: CoreConfig, spec: VariantSpec
    ):
        super().__init__()
        if ports <= 0:
            raise ValueError("ports must be positive")
        if config.bz <= 0:
            raise ValueError("bz must be positive")
        if not (0.0 < config.delta_max <= math.pi / 6 + 1e-12):
            raise ValueError("delta_max must satisfy 0 < delta_max <= pi/6")
        if config.gamma_max <= 0:
            raise ValueError("gamma_max must be positive")
        if config.eps_g <= 0:
            raise ValueError("eps_g must be positive")
        if config.lambda0 <= 0:
            raise ValueError("lambda0 must be positive")

        self.dim = int(dim)
        self.ports = int(ports)
        self.config = config
        self.spec = spec
        self.eps = 1e-12

        self.coeff_norm = nn.LayerNorm(dim)
        self.out_norm = nn.LayerNorm(dim)
        self.impedance = nn.Linear(dim, ports)

        self.learned_head: Optional[PortEdgeMLP] = None
        self.constrained_even_head: Optional[ConstrainedEvenHead] = None

        if spec.coefficient_variant == "garc":
            self.detune = PortScalarMLP(
                ports, hidden=config.detune_hidden
            )
            self.u_q = nn.Parameter(torch.empty(ports, dim))
            self.v_q = nn.Parameter(torch.empty(ports, dim))
            self.a_q = nn.Parameter(torch.zeros(ports))
            self.b_q = nn.Parameter(torch.zeros(ports))
        elif spec.coefficient_variant == "constrained_even":
            hidden = choose_constrained_even_hidden(config.detune_hidden)
            self.constrained_even_head = ConstrainedEvenHead(
                dim=dim, ports=ports, hidden=hidden
            )
            self.detune = None
            self.register_parameter("u_q", None)
            self.register_parameter("v_q", None)
            self.register_parameter("a_q", None)
            self.register_parameter("b_q", None)
        else:
            hidden = choose_budget_matched_hidden(
                dim=dim,
                ports=ports,
                detune_hidden=config.detune_hidden,
                feature_mode=spec.coefficient_variant,
            )
            self.learned_head = PortEdgeMLP(
                dim=dim,
                ports=ports,
                feature_mode=spec.coefficient_variant,
                hidden=hidden,
                outputs=3,
            )
            self.detune = None
            self.register_parameter("u_q", None)
            self.register_parameter("v_q", None)
            self.register_parameter("a_q", None)
            self.register_parameter("b_q", None)

        self.W_T = nn.Parameter(torch.empty(ports, dim, dim))
        self.W_C = nn.Parameter(torch.empty(ports, dim, dim))

        gamma_ratio = min(
            max(config.gamma_init / config.gamma_max, 1e-4),
            1.0 - 1e-4,
        )
        self.raw_gamma = nn.Parameter(
            torch.full(
                (ports,),
                math.log(gamma_ratio / (1.0 - gamma_ratio)),
            )
        )
        beta_init = min(max(config.beta_init, 1e-4), 1.0 - 1e-4)
        self.raw_beta = nn.Parameter(
            torch.tensor(math.log(beta_init / (1.0 - beta_init)))
        )

        self.last_zeta: Optional[Tensor] = None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.impedance.weight)
        nn.init.zeros_(self.impedance.bias)
        if self.spec.coefficient_variant == "garc":
            assert self.u_q is not None and self.v_q is not None
            assert self.a_q is not None and self.b_q is not None
            nn.init.xavier_uniform_(self.u_q)
            nn.init.xavier_uniform_(self.v_q)
            nn.init.zeros_(self.a_q)
            nn.init.zeros_(self.b_q)
        for p in range(self.ports):
            nn.init.xavier_uniform_(self.W_T[p])
            nn.init.xavier_uniform_(self.W_C[p])

    @property
    def gamma(self) -> Tensor:
        return self.config.gamma_max * torch.sigmoid(self.raw_gamma)

    @property
    def beta(self) -> Tensor:
        return torch.sigmoid(self.raw_beta)

    def _log_impedance(self, h_norm: Tensor) -> Tensor:
        raw = self.impedance(h_norm)
        return self.config.bz * torch.tanh(raw / self.config.bz)

    def _structured_coefficients(
        self, zeta: Tensor, edge_index: Tensor, h_norm: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        src, dst = edge_index
        zeta_src = zeta[src]
        zeta_dst = zeta[dst]
        kappa = zeta_dst - zeta_src
        d = torch.abs(kappa)

        h_src_norm = h_norm[src]
        h_dst_norm = h_norm[dst]
        abs_diff = torch.abs(h_dst_norm - h_src_norm)
        product = h_dst_norm * h_src_norm

        assert self.u_q is not None and self.v_q is not None
        assert self.a_q is not None and self.b_q is not None
        q_logits = (
            abs_diff @ self.u_q.t()
            + product @ self.v_q.t()
            + d * self.a_q.unsqueeze(0)
            + self.b_q.unsqueeze(0)
        )
        q = torch.sigmoid(q_logits)

        rho = -torch.tanh(0.25 * kappa)
        assert self.detune is not None
        delta_logits = self.detune(d)
        delta = (
            math.pi / 2
            + self.config.delta_max * torch.sigmoid(delta_logits)
        )

        rho2 = rho.pow(2)
        cos_delta = torch.cos(delta)
        sin_delta = torch.sin(delta)
        denominator = (
            (1.0 - rho2).pow(2)
            + 4.0 * rho2 * cos_delta.pow(2)
        )
        sqrt_denominator = torch.sqrt(
            torch.clamp(denominator, min=self.eps)
        )
        external_r = (
            2.0 * rho * cos_delta / sqrt_denominator
        ).clamp(-1.0, 1.0)
        omega = (
            (1.0 - rho2) / sqrt_denominator
        ).clamp(0.0, 1.0)
        chi = (
            2.0 * rho * sin_delta / (1.0 + rho2 + self.eps)
        ).clamp(-1.0, 1.0)
        alpha_sq = external_r.pow(2) + chi.pow(2)
        alpha = torch.sqrt(alpha_sq + self.eps) - math.sqrt(self.eps)
        alpha = alpha.clamp(0.0, math.sqrt(2.0))
        return q, omega, alpha, d

    def _constrained_even_coefficients(
        self, zeta: Tensor, edge_index: Tensor, h_norm: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        src, dst = edge_index
        d = torch.abs(zeta[dst] - zeta[src])

        assert self.constrained_even_head is not None
        q, omega, alpha = self.constrained_even_head(
            h_src_norm=h_norm[src],
            h_dst_norm=h_norm[dst],
            d=d,
        )
        return q, omega, alpha, d

    def _learned_coefficients(
        self, zeta: Tensor, edge_index: Tensor, h_norm: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        src, dst = edge_index
        zeta_src = zeta[src]
        zeta_dst = zeta[dst]
        d = torch.abs(zeta_dst - zeta_src)

        assert self.learned_head is not None
        output = self.learned_head(
            h_src_norm=h_norm[src],
            h_dst_norm=h_norm[dst],
            zeta_src=zeta_src,
            zeta_dst=zeta_dst,
            d=d,
        )
        q = torch.sigmoid(output[..., 0])

        if self.spec.coefficient_variant == "energy":
            theta = 0.5 * math.pi * torch.sigmoid(output[..., 1])
            omega = torch.cos(theta).clamp(0.0, 1.0)
            alpha = math.sqrt(2.0) * torch.sigmoid(output[..., 2])
        else:
            omega = torch.sigmoid(output[..., 1])
            alpha = math.sqrt(2.0) * torch.sigmoid(output[..., 2])

        return q, omega, alpha, d

    def forward(self, h: Tensor, edge_index: Tensor) -> Tensor:
        src, dst = edge_index
        num_nodes = h.size(0)
        h_norm = self.coeff_norm(h)
        zeta = self._log_impedance(h_norm)
        self.last_zeta = zeta

        if self.spec.coefficient_variant == "garc":
            q, omega, alpha, _ = self._structured_coefficients(
                zeta, edge_index, h_norm
            )
        elif self.spec.coefficient_variant == "constrained_even":
            q, omega, alpha, _ = self._constrained_even_coefficients(
                zeta, edge_index, h_norm
            )
        else:
            q, omega, alpha, _ = self._learned_coefficients(
                zeta, edge_index, h_norm
            )

        T_all = torch.einsum("nd,pod->npo", h, self.W_T)
        C_all = torch.einsum("nd,pod->npo", h, self.W_C)
        aggregate = h.new_zeros((num_nodes, self.dim))
        gate_mass = h.new_zeros((num_nodes,))
        gamma = self.gamma

        for p in range(self.ports):
            source = omega[:, p].unsqueeze(-1) * T_all[src, p, :]
            contrast = gamma[p] * alpha[:, p].unsqueeze(-1) * (
                C_all[dst, p, :] - C_all[src, p, :]
            )
            message = q[:, p].unsqueeze(-1) * (source + contrast)
            aggregate.index_add_(0, dst, message)

        gate_mass.index_add_(0, dst, q.sum(dim=1))
        denominator = (
            self.config.eps_g + gate_mass + self.config.lambda0
        )
        h_bar = (
            self.config.lambda0 * h + aggregate
        ) / denominator.unsqueeze(-1)

        mixed = (1.0 - self.beta) * h + self.beta * h_bar
        return self.out_norm(mixed)

    def regularization_terms(
        self, edge_index: Tensor
    ) -> tuple[Tensor, Tensor]:
        if self.last_zeta is None:
            zero = next(self.parameters()).new_tensor(0.0)
            return zero, zero

        zeta = self.last_zeta
        center = zeta.mean(dim=0).pow(2).mean()
        range_penalty = F.relu(
            torch.abs(zeta) - self.config.b_soft
        ).pow(2).mean()
        l_imp = center + self.config.eta_range * range_penalty

        src, dst = edge_index
        nonself = src != dst
        if nonself.any():
            d = torch.abs(zeta[dst[nonself]] - zeta[src[nonself]])
            m_hat = torch.clamp(
                d, max=self.config.tau_cap
            ).mean(dim=0)
            l_ac = F.relu(
                self.config.tau_kappa - m_hat
            ).pow(2).mean()
        else:
            l_ac = zeta.new_tensor(0.0)
        return l_imp, l_ac


class ResearchGARCNet(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_classes: int,
        config: CoreConfig,
        spec: VariantSpec,
    ):
        super().__init__()
        self.dropout = float(config.dropout)
        self.config = config
        self.spec = spec
        self.encoder = nn.Linear(in_dim, hidden_dim)
        self.encoder_norm = nn.LayerNorm(hidden_dim)
        self.layers = nn.ModuleList(
            [
                ResearchGARCLayer(
                    hidden_dim, config.ports, config, spec
                )
                for _ in range(config.layers)
            ]
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.encoder.weight)
        nn.init.zeros_(self.encoder.bias)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = self.encoder(h)
        h = self.encoder_norm(h)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)

        for idx, layer in enumerate(self.layers):
            h = layer(h, edge_index)
            if idx + 1 < len(self.layers):
                h = F.dropout(
                    h, p=self.dropout, training=self.training
                )

        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.classifier(h)

    def regularization_terms(
        self, edge_index: Tensor
    ) -> tuple[Tensor, Tensor]:
        imp_terms: list[Tensor] = []
        ac_terms: list[Tensor] = []
        for layer in self.layers:
            l_imp, l_ac = layer.regularization_terms(edge_index)
            imp_terms.append(l_imp)
            ac_terms.append(l_ac)
        return torch.stack(imp_terms).mean(), torch.stack(ac_terms).mean()


# -----------------------------------------------------------------------------
# Training: exactly 200 epochs, no early stopping
# -----------------------------------------------------------------------------


@torch.no_grad()
def evaluate_model(
    model: nn.Module, data
) -> tuple[float, float, float]:
    model.eval()
    logits = model(data.x, data.edge_index)
    return (
        accuracy(logits, data.y, data.train_mask),
        accuracy(logits, data.y, data.val_mask),
        accuracy(logits, data.y, data.test_mask),
    )


def finite_check_parameters(module: nn.Module) -> None:
    for name, parameter in module.named_parameters():
        if not torch.isfinite(parameter).all():
            raise FloatingPointError(
                f"parameter {name} became non-finite"
            )


def train_exactly_200_epochs(
    model: nn.Module,
    data,
    config: CoreConfig,
    device: torch.device,
    use_main_garc: bool,
) -> dict[str, Any]:
    if config.epochs != EPOCHS:
        raise ValueError(
            f"This script is fixed to exactly {EPOCHS} epochs"
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    scheduler = None
    if config.cosine:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=EPOCHS,
            eta_min=config.lr * 0.1,
        )

    best_val = -1.0
    best_train = -1.0
    best_epoch = 0
    best_state: Optional[dict[str, Tensor]] = None
    last_loss = float("nan")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        train_edge_index = dropedge(
            data.edge_index, config.dropedge, training=True
        )
        logits = model(data.x, train_edge_index)
        assert_finite("logits", logits)

        ce = label_smoothed_cross_entropy(
            logits[data.train_mask],
            data.y[data.train_mask],
            config.label_smooth,
        )
        if use_main_garc:
            # Match main.py's GARC regularization call, including configurable
            # eta/tau values rather than relying on method defaults.
            l_imp, l_ac = model.regularization_terms(
                edge_index=data.edge_index,
                eta_range=config.eta_range,
                tau_cap=config.tau_cap,
                tau_kappa=config.tau_kappa,
            )
        else:
            l_imp, l_ac = model.regularization_terms(data.edge_index)
        loss = ce + config.lambda_imp * l_imp + config.lambda_ac * l_ac

        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"non-finite loss at epoch {epoch}: "
                f"ce={ce.item()} imp={l_imp.item()} ac={l_ac.item()}"
            )

        loss.backward()
        if config.grad_clip > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=config.grad_clip,
                error_if_nonfinite=False,
            )
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(
                    f"non-finite gradient at epoch {epoch}"
                )

        optimizer.step()
        finite_check_parameters(model)
        if scheduler is not None:
            scheduler.step()
        last_loss = float(loss.detach().item())

        train_acc, val_acc, _ = evaluate_model(model, data)
        # main.py keeps the first checkpoint that reaches a validation score.
        # Preserve the original RQ2 tie-break for the learned baselines.
        improved = (
            val_acc > best_val
            if use_main_garc
            else (val_acc, train_acc) > (best_val, best_train)
        )
        if improved:
            best_val = val_acc
            best_train = train_acc
            best_epoch = epoch
            best_state = clone_state_dict_cpu(model)

        if epoch == 1 or epoch % 20 == 0 or epoch == EPOCHS:
            print(
                f"    epoch={epoch:03d}/{EPOCHS} "
                f"loss={last_loss:.4f} "
                f"train={train_acc * 100:.2f} "
                f"val={val_acc * 100:.2f}"
            )

    if best_state is None:
        raise RuntimeError("training completed without a valid checkpoint")

    model.load_state_dict(to_device_state(best_state, device))
    train_acc, val_acc, test_acc = evaluate_model(model, data)
    return {
        "train": train_acc,
        "val": val_acc,
        "test": test_acc,
        "best_epoch": int(best_epoch),
        "last_loss": last_loss,
    }


def build_model(
    base: ModuleType,
    dataset,
    config: CoreConfig,
    spec: VariantSpec,
    device: torch.device,
) -> nn.Module:
    if spec.coefficient_variant == "garc":
        # Do not maintain a second copy of GARC in this RQ2 script.  Importing
        # main.py's class makes the layer equations, forward path, and default
        # nn.Linear initialization exactly the same as the standalone run.
        return base.GARCNet(
            in_dim=int(dataset.num_node_features),
            hidden_dim=config.hidden,
            num_classes=int(dataset.num_classes),
            layers=config.layers,
            ports=config.ports,
            dropout=config.dropout,
            bz=config.bz,
            b_soft=config.b_soft,
            delta_max=config.delta_max,
            gamma_max=config.gamma_max,
            gamma_init=config.gamma_init,
            lambda0=config.lambda0,
            eps_g=config.eps_g,
            beta_init=config.beta_init,
            detune_hidden=config.detune_hidden,
            fixed_quarter=False,
            no_contrast=False,
            no_participation=False,
        ).to(device)

    # The four learned alternatives remain inside the shared RQ2 skeleton.
    return ResearchGARCNet(
        in_dim=int(dataset.num_node_features),
        hidden_dim=config.hidden,
        num_classes=int(dataset.num_classes),
        config=config,
        spec=spec,
    ).to(device)


def run_once(
    base: ModuleType,
    data_id: int,
    split_index: int,
    config: CoreConfig,
    spec: VariantSpec,
    device: torch.device,
) -> dict[str, Any]:
    # Reset to the same fixed state before every dataset/method pair.
    set_seed(FIXED_SEED)

    dataset, data, selected_split = load_dataset_for_run(
        base=base,
        data_id=data_id,
        split_index=split_index,
        config=config,
        device=device,
    )
    model = build_model(base, dataset, config, spec, device)

    start = time.perf_counter()
    training = train_exactly_200_epochs(
        model=model,
        data=data,
        config=config,
        device=device,
        use_main_garc=(spec.coefficient_variant == "garc"),
    )
    elapsed = time.perf_counter() - start

    return {
        "dataset": DATASET_ID_TO_NAME[data_id],
        "method": spec.name,
        "split": selected_split,
        "epochs": EPOCHS,
        "parameters": parameter_count(model),
        "train_accuracy": 100.0 * training["train"],
        "val_accuracy": 100.0 * training["val"],
        "test_accuracy": 100.0 * training["test"],
        "best_epoch": training["best_epoch"],
        "last_loss": training["last_loss"],
        "seconds": elapsed,
    }


# -----------------------------------------------------------------------------
# Output
# -----------------------------------------------------------------------------


def plot_results(df: pd.DataFrame, figures_dir: Path) -> list[Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    datasets = DATASET_NAMES
    methods = RQ2_VARIANTS

    pivot = (
        df.pivot(index="dataset", columns="method", values="test_accuracy")
        .reindex(index=datasets, columns=methods)
    )
    if pivot.isna().any().any():
        raise ValueError("result table is incomplete")

    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    x = np.arange(len(datasets), dtype=float)
    width = 0.18
    offsets = (
        np.arange(len(methods)) - (len(methods) - 1) / 2.0
    ) * width

    for index, method in enumerate(methods):
        ax.bar(
            x + offsets[index],
            pivot[method].to_numpy(dtype=float),
            width=width,
            label=method,
        )

    ax.set_ylabel("Test accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.set_title(
        "RQ2: Roman, Amazon, Actor, Texas (single run, 200 epochs)"
    )
    ax.grid(axis="y", linewidth=0.5, alpha=0.35)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()

    paths: list[Path] = []
    for extension in ("png", "pdf"):
        path = figures_dir / f"rq2_roman_amazon_actor_texas_once.{extension}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run RQ2 once on Roman, Amazon, Actor, and Texas "
            "for exactly 200 epochs."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--main",
        type=Path,
        default=Path("main.py"),
        help="supplied main.py source",
    )
    parser.add_argument(
        "--split",
        type=int,
        default=0,
        help="single split column used for all four datasets",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results_rq2_roman_amazon_actor_texas"),
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("Figures"),
    )

    # Model/training hyperparameters remain configurable, but epochs are fixed.
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--no-cosine", action="store_true")
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--ports", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--dropedge", type=float, default=0.0)
    parser.add_argument("--label-smooth", type=float, default=0.0)
    parser.add_argument("--bz", type=float, default=5.0)
    parser.add_argument("--b-soft", type=float, default=3.0)
    parser.add_argument("--delta-max", type=float, default=math.pi / 6)
    parser.add_argument("--gamma-max", type=float, default=1.0)
    parser.add_argument("--gamma-init", type=float, default=0.2)
    parser.add_argument("--lambda0", type=float, default=1.0)
    parser.add_argument("--eps-g", type=float, default=1e-6)
    parser.add_argument("--beta-init", type=float, default=0.5)
    parser.add_argument("--detune-hidden", type=int, default=8)
    parser.add_argument("--lambda-imp", type=float, default=1e-4)
    parser.add_argument("--lambda-ac", type=float, default=0.0)
    parser.add_argument("--eta-range", type=float, default=1.0)
    parser.add_argument("--tau-cap", type=float, default=1.0)
    parser.add_argument("--tau-kappa", type=float, default=0.05)
    parser.add_argument("--no-undirected", action="store_true")
    parser.add_argument("--no-self-loops", action="store_true")
    return parser


def config_from_args(args: argparse.Namespace) -> CoreConfig:
    return CoreConfig(
        epochs=EPOCHS,
        eval_every=1,
        lr=args.lr,
        weight_decay=args.weight_decay,
        cosine=not args.no_cosine,
        grad_clip=args.grad_clip,
        hidden=args.hidden,
        layers=args.layers,
        ports=args.ports,
        dropout=args.dropout,
        dropedge=args.dropedge,
        label_smooth=args.label_smooth,
        bz=args.bz,
        b_soft=args.b_soft,
        delta_max=args.delta_max,
        gamma_max=args.gamma_max,
        gamma_init=args.gamma_init,
        lambda0=args.lambda0,
        eps_g=args.eps_g,
        beta_init=args.beta_init,
        detune_hidden=args.detune_hidden,
        lambda_imp=args.lambda_imp,
        lambda_ac=args.lambda_ac,
        eta_range=args.eta_range,
        tau_cap=args.tau_cap,
        tau_kappa=args.tau_kappa,
        undirected=not args.no_undirected,
        self_loops=not args.no_self_loops,
    )


def validate_args(args: argparse.Namespace, config: CoreConfig) -> None:
    if args.split < 0:
        raise ValueError("split must be nonnegative")
    if config.epochs != EPOCHS:
        raise ValueError(f"epochs must remain fixed at {EPOCHS}")
    if config.hidden <= 0 or config.layers <= 0 or config.ports <= 0:
        raise ValueError("hidden, layers, and ports must be positive")
    if not 0.0 <= config.dropout < 1.0:
        raise ValueError("dropout must be in [0, 1)")
    if not 0.0 <= config.dropedge < 1.0:
        raise ValueError("dropedge must be in [0, 1)")
    if not 0.0 <= config.label_smooth < 1.0:
        raise ValueError("label-smooth must be in [0, 1)")
    if config.lambda0 <= 0:
        raise ValueError("lambda0 must be positive")
    if config.eps_g <= 0:
        raise ValueError("eps-g must be positive")


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    config = config_from_args(args)
    validate_args(args, config)

    device = torch.device(args.device)
    base = load_python_source(args.main)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    print(f"device={device}")
    print(f"datasets={DATASET_NAMES}")
    print(f"split={args.split}")
    print(f"epochs={EPOCHS} (fixed; no early stopping)")
    print(f"methods={RQ2_VARIANTS}")
    print(
        f"runs={len(DATASETS) * len(RQ2_VARIANTS)} total: "
        f"{len(DATASETS)} datasets x {len(RQ2_VARIANTS)} methods x 1 run"
    )

    rows: list[dict[str, Any]] = []
    for data_id in DATASETS:
        dataset_name = DATASET_ID_TO_NAME[data_id]
        for method in RQ2_VARIANTS:
            print(f"\n[RQ2] {dataset_name} / {method}")
            result = run_once(
                base=base,
                data_id=data_id,
                split_index=args.split,
                config=config,
                spec=VARIANT_SPECS[method],
                device=device,
            )
            rows.append(result)
            print(
                f"  completed -> test={result['test_accuracy']:.2f}% "
                f"val={result['val_accuracy']:.2f}% "
                f"best_epoch={result['best_epoch']} "
                f"seconds={result['seconds']:.1f}"
            )

    results = pd.DataFrame(rows)
    csv_path = args.results_dir / "rq2_roman_amazon_actor_texas_once.csv"
    atomic_write_dataframe(results, csv_path)

    config_path = args.results_dir / "rq2_roman_amazon_actor_texas_config.json"
    config_payload = {
        "main": str(args.main.resolve()),
        "main_sha256": file_sha256(args.main),
        "datasets": DATASET_NAMES,
        "methods": RQ2_VARIANTS,
        "runs_per_dataset_method": 1,
        "epochs": EPOCHS,
        "split": args.split,
        "core_config": asdict(config),
    }
    config_path.write_text(
        json.dumps(config_payload, indent=2), encoding="utf-8"
    )

    figure_paths = plot_results(results, args.figures_dir)

    print("\nFinal results:")
    print(
        results[
            [
                "dataset",
                "method",
                "test_accuracy",
                "val_accuracy",
                "best_epoch",
                "parameters",
            ]
        ].to_string(index=False)
    )
    print(f"\nCSV: {csv_path}")
    print(f"Config: {config_path}")
    for path in figure_paths:
        print(f"Figure: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

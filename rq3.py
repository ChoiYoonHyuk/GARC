#!/usr/bin/env python3
"""Run only the GARC RQ3 component-ablation experiment.

Every dataset-variant combination is trained exactly once. Training always runs
for exactly 200 epochs; there is no early stopping, repeated execution,
or uncertainty aggregation.

Outputs
-------
results_rq3/rq3_runs.csv
results_rq3/rq3_ablation.csv
results_rq3/config.json
Figures/rq3_component_ablation.pdf
Figures/rq3_component_ablation.png

Example
-------
python rq3_ablation_200epochs.py --main main.py --datasets roman,amazon,actor,texas --split 0 --device cuda

Requirements
------------
torch, torch_geometric, numpy, pandas, matplotlib, tqdm (optional)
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
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from torch import Tensor

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover - optional dependency
    tqdm = None

EPOCHS = 200
FIXED_SEED = 0  # Match the fixed per-run seed used by RQ2.

DATASET_ID_TO_NAME = {
    0: "Roman.",
    1: "Amazon.",
    2: "Actor",
    3: "Texas",
}
NAME_TO_DATASET_ID = {
    "roman": 0,
    "roman.": 0,
    "roman-empire": 0,
    "roman_empire": 0,
    "amazon": 1,
    "amazon.": 1,
    "amazon-ratings": 1,
    "amazon_ratings": 1,
    "actor": 2,
    "texas": 3,
}
PAPER_DATASET_ORDER = [
    "Roman.",
    "Amazon.",
    "Actor",
    "Texas",
]
EXPERIMENT_DATASET_IDS = [0, 1, 2, 3]
ALL_DATASET_IDS = list(EXPERIMENT_DATASET_IDS)

RQ3_VARIANTS = [
    "GARC",
    "DirectT",
    "NoParticipation",
    "NoContrast",
    "NoQCT",
    "FixedNorm",
]

ONE_COLUMN_IN = 3.25


@dataclass(frozen=True)
class CoreConfig:
    """Training and model settings shared by every RQ3 ablation."""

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
    """One RQ3 component ablation."""

    name: str
    direct_t: bool = False
    no_participation: bool = False
    no_contrast: bool = False
    no_qct: bool = False
    fixed_quarter: bool = False
    endpoint_detuning: bool = False
    no_self_anchor: bool = False
    fixed_norm: bool = False
    no_log_bound: bool = False
    ports_override: Optional[int] = None


VARIANT_SPECS: dict[str, VariantSpec] = {
    "GARC": VariantSpec("GARC"),
    "DirectT": VariantSpec("DirectT", direct_t=True),
    "NoParticipation": VariantSpec("NoParticipation", no_participation=True),
    "NoContrast": VariantSpec("NoContrast", no_contrast=True),
    "NoQCT": VariantSpec("NoQCT", no_qct=True),
    "FixedNorm": VariantSpec("FixedNorm", fixed_norm=True),
}


def set_seed(seed: int = FIXED_SEED) -> None:
    """Reset every RNG before each dataset/variant run, as in RQ2."""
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
        raise FloatingPointError(f"{name} contains NaN/Inf; finite range=[{lo:.4e}, {hi:.4e}]")
    raise FloatingPointError(f"{name} contains NaN/Inf; no finite entries")

def sanitize_features(x: Tensor) -> Tensor:
    return torch.nan_to_num(x.float(), nan=0.0, posinf=1.0, neginf=-1.0)

def label_smoothed_cross_entropy(logits: Tensor, target: Tensor, smoothing: float) -> Tensor:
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
        target_dist = torch.full_like(log_probs, smoothing / max(1, classes - 1))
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

def parse_csv_list(spec: str) -> list[str]:
    return [item.strip() for item in str(spec).split(",") if item.strip()]

def parse_datasets(spec: str) -> list[int]:
    value = str(spec).strip().lower()
    if value in {"all", "hetero", "heterophilic", "rq3", "default"}:
        return list(ALL_DATASET_IDS)

    output: list[int] = []
    for token in parse_csv_list(value):
        if token.lstrip("-").isdigit():
            idx = int(token)
            if idx not in DATASET_ID_TO_NAME:
                raise ValueError(f"unknown dataset id: {idx}")
        else:
            if token.lower() not in NAME_TO_DATASET_ID:
                raise ValueError(f"unknown dataset name: {token}")
            idx = NAME_TO_DATASET_ID[token.lower()]
        if idx not in output:
            output.append(idx)
    if not output:
        raise ValueError("at least one dataset is required")
    return output

def ordered_present(values: Iterable[str], preferred: Sequence[str]) -> list[str]:
    observed = list(dict.fromkeys(str(v) for v in values))
    return [x for x in preferred if x in observed] + [x for x in observed if x not in preferred]

def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def load_python_source(path: Path) -> ModuleType:
    """Load a Python source file even when its suffix is not .py."""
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

def to_device_state(state: dict[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    return {k: v.to(device=device) for k, v in state.items()}

def atomic_write_dataframe(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(temp, index=False)
    os.replace(temp, path)

def load_dataset_for_run(
    base: ModuleType,
    data_id: int,
    split_index: int,
    config: CoreConfig,
    device: torch.device,
):
    """Load one dataset while preserving access to multi-column split masks."""
    heterophilous_dataset = base.HeterophilousGraphDataset
    actor_dataset = base.Actor
    webkb_dataset = base.WebKB
    make_undirected = base.to_undirected
    add_self_loops = base.add_remaining_self_loops

    if data_id == 0:
        dataset = heterophilous_dataset(
            root="/tmp/Roman-empire", name="Roman-empire"
        )
    elif data_id == 1:
        dataset = heterophilous_dataset(
            root="/tmp/Amazon-ratings", name="Amazon-ratings"
        )
    elif data_id == 2:
        dataset = actor_dataset(root="/tmp/Actor")
    elif data_id == 3:
        dataset = webkb_dataset(root="/tmp/Texas", name="Texas")
    else:
        raise ValueError(f"unsupported dataset id: {data_id}")

    raw = dataset[0]
    data = raw.clone() if hasattr(raw, "clone") else copy.deepcopy(raw)
    # RQ2/main.py move the graph to the selected device before graph
    # preprocessing. Keeping the same order avoids CPU/CUDA edge-order drift.
    data = data.to(device)

    selected_split = 0
    if data.train_mask.dim() == 2:
        split_count = int(data.train_mask.size(1))
        if not 0 <= int(split_index) < split_count:
            raise ValueError(
                f"split_index must be in [0, {split_count - 1}], "
                f"but received {split_index}"
            )
        selected_split = int(split_index)
        data.train_mask = data.train_mask[:, selected_split]
        data.val_mask = data.val_mask[:, selected_split]
        data.test_mask = data.test_mask[:, selected_split]

    if config.undirected:
        data.edge_index = make_undirected(data.edge_index, num_nodes=data.num_nodes)
    if config.self_loops:
        data.edge_index, _ = add_self_loops(data.edge_index, num_nodes=data.num_nodes)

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

    data.edge_is_noise = torch.zeros(data.edge_index.size(1), dtype=torch.bool, device=device)
    return dataset, data, selected_split

class PortScalarMLP(nn.Module):
    def __init__(self, ports: int, hidden: int = 8, out_bias_init: float = -2.0):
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
        h = torch.tanh(d.unsqueeze(-1) * self.w1.unsqueeze(0) + self.b1.unsqueeze(0))
        return (h * self.w2.unsqueeze(0)).sum(dim=-1) + self.b2.unsqueeze(0)

class ResearchGARCLayer(nn.Module):

    def __init__(self, dim: int, ports: int, config: CoreConfig, spec: VariantSpec):
        super().__init__()
        if ports <= 0:
            raise ValueError('ports must be positive')
        if config.bz <= 0:
            raise ValueError('bz must be positive')
        if not 0.0 < config.delta_max <= math.pi / 6 + 1e-12:
            raise ValueError('delta_max must satisfy 0 < delta_max <= pi/6')
        if config.gamma_max <= 0:
            raise ValueError('gamma_max must be positive')
        if config.eps_g <= 0:
            raise ValueError('eps_g must be positive')
        if not spec.no_self_anchor and config.lambda0 <= 0:
            raise ValueError('lambda0 must be positive except for NoSelfAnchor')
        self.dim = int(dim)
        self.ports = int(ports)
        self.config = config
        self.spec = spec
        self.eps = 1e-12
        self.coeff_norm = nn.LayerNorm(dim)
        self.out_norm = nn.LayerNorm(dim)
        self.impedance = nn.Linear(dim, ports)
        self.detune = PortScalarMLP(ports, hidden=config.detune_hidden)
        self.u_q = nn.Parameter(torch.empty(ports, dim))
        self.v_q = nn.Parameter(torch.empty(ports, dim))
        self.a_q = nn.Parameter(torch.zeros(ports))
        self.b_q = nn.Parameter(torch.zeros(ports))
        if spec.endpoint_detuning:
            self.u_phi = nn.Parameter(torch.empty(ports, dim))
            self.v_phi = nn.Parameter(torch.empty(ports, dim))
        else:
            self.register_parameter('u_phi', None)
            self.register_parameter('v_phi', None)
        self.W_T = nn.Parameter(torch.empty(ports, dim, dim))
        self.W_C = nn.Parameter(torch.empty(ports, dim, dim))
        gamma_ratio = min(max(config.gamma_init / config.gamma_max, 0.0001), 1.0 - 0.0001)
        self.raw_gamma = nn.Parameter(torch.full((ports,), math.log(gamma_ratio / (1.0 - gamma_ratio))))
        beta_init = min(max(config.beta_init, 0.0001), 1.0 - 0.0001)
        self.raw_beta = nn.Parameter(torch.tensor(math.log(beta_init / (1.0 - beta_init))))
        self.last_zeta: Optional[Tensor] = None
        self.last_coefficients: dict[str, float] = {}
        self.capture_tensors = False
        self.captured: dict[str, Tensor] = {}
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.impedance.weight)
        nn.init.zeros_(self.impedance.bias)
        assert self.u_q is not None and self.v_q is not None
        nn.init.xavier_uniform_(self.u_q)
        nn.init.xavier_uniform_(self.v_q)
        nn.init.zeros_(self.a_q)
        nn.init.zeros_(self.b_q)
        if self.u_phi is not None and self.v_phi is not None:
            nn.init.xavier_uniform_(self.u_phi)
            nn.init.xavier_uniform_(self.v_phi)
        for p in range(self.ports):
            nn.init.xavier_uniform_(self.W_T[p])
            nn.init.xavier_uniform_(self.W_C[p])

    @property
    def gamma(self) -> Tensor:
        return self.config.gamma_max * torch.sigmoid(self.raw_gamma)

    @property
    def beta(self) -> Tensor:
        return torch.sigmoid(self.raw_beta)

    @property
    def anchor(self) -> float:
        return 0.0 if self.spec.no_self_anchor else float(self.config.lambda0)

    def set_capture(self, enabled: bool) -> None:
        self.capture_tensors = bool(enabled)
        if enabled:
            self.captured = {}

    def _log_impedance(self, h_norm: Tensor) -> Tensor:
        raw = self.impedance(h_norm)
        if self.spec.no_log_bound:
            return raw
        return self.config.bz * torch.tanh(raw / self.config.bz)

    def _structured_coefficients(self, zeta: Tensor, edge_index: Tensor, h_norm: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor], Optional[Tensor]]:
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
        q_logits = abs_diff @ self.u_q.t() + product @ self.v_q.t() + d * self.a_q.unsqueeze(0) + self.b_q.unsqueeze(0)
        q = torch.sigmoid(q_logits)
        if self.spec.direct_t:
            half = torch.clamp(0.5 * kappa, min=-20.0, max=20.0)
            omega = torch.reciprocal(torch.cosh(half)).clamp(0.0, 1.0)
            direct_r = -torch.tanh(half)
            alpha = direct_r.abs().clamp(0.0, 1.0)
            delta = None
            external_r = direct_r
        else:
            rho = -torch.tanh(0.25 * kappa)
            if self.spec.fixed_quarter:
                delta = torch.full_like(d, math.pi / 2)
            else:
                assert self.detune is not None
                delta_logits = self.detune(d)
                if self.spec.endpoint_detuning:
                    assert self.u_phi is not None and self.v_phi is not None
                    delta_logits = delta_logits + abs_diff @ self.u_phi.t() + product @ self.v_phi.t()
                delta = math.pi / 2 + self.config.delta_max * torch.sigmoid(delta_logits)
            rho2 = rho.pow(2)
            cos_delta = torch.cos(delta)
            sin_delta = torch.sin(delta)
            denominator = (1.0 - rho2).pow(2) + 4.0 * rho2 * cos_delta.pow(2)
            sqrt_denominator = torch.sqrt(torch.clamp(denominator, min=self.eps))
            external_r = (2.0 * rho * cos_delta / sqrt_denominator).clamp(-1.0, 1.0)
            omega = ((1.0 - rho2) / sqrt_denominator).clamp(0.0, 1.0)
            chi = (2.0 * rho * sin_delta / (1.0 + rho2 + self.eps)).clamp(-1.0, 1.0)
            if self.spec.no_qct:
                alpha_sq = external_r.pow(2)
            else:
                alpha_sq = external_r.pow(2) + chi.pow(2)
            alpha = torch.sqrt(alpha_sq + self.eps) - math.sqrt(self.eps)
            alpha = alpha.clamp(0.0, math.sqrt(2.0))
        if self.spec.no_participation:
            q = torch.ones_like(q)
        return (q, omega, alpha, d, delta, external_r)

    def forward(self, h: Tensor, edge_index: Tensor) -> Tensor:
        src, dst = edge_index
        num_nodes = h.size(0)
        h_norm = self.coeff_norm(h)
        zeta = self._log_impedance(h_norm)
        self.last_zeta = zeta
        q, omega, alpha, d, delta, external_r = self._structured_coefficients(zeta, edge_index, h_norm)
        T_all = torch.einsum('nd,pod->npo', h, self.W_T)
        C_all = torch.einsum('nd,pod->npo', h, self.W_C)
        aggregate = h.new_zeros((num_nodes, self.dim))
        gate_mass = h.new_zeros((num_nodes,))
        gamma = self.gamma
        source_norm_acc = h.new_tensor(0.0)
        contrast_norm_acc = h.new_tensor(0.0)
        edge_count = max(1, int(edge_index.size(1) * self.ports))
        for p in range(self.ports):
            source = omega[:, p].unsqueeze(-1) * T_all[src, p, :]
            contrast = gamma[p] * alpha[:, p].unsqueeze(-1) * (C_all[dst, p, :] - C_all[src, p, :])
            branch = source if self.spec.no_contrast else source + contrast
            message = q[:, p].unsqueeze(-1) * branch
            aggregate.index_add_(0, dst, message)
            if self.capture_tensors:
                source_norm_acc = source_norm_acc + source.norm(dim=-1).sum()
                contrast_norm_acc = contrast_norm_acc + contrast.norm(dim=-1).sum()
        gate_mass.index_add_(0, dst, q.sum(dim=1))
        if self.spec.fixed_norm:
            degree = h.new_zeros((num_nodes,))
            degree.index_add_(0, dst, torch.ones_like(dst, dtype=h.dtype))
            denominator = (degree * float(self.ports)).clamp_min(1.0)
            h_bar = aggregate / denominator.unsqueeze(-1)
        else:
            anchor = self.anchor
            denominator = self.config.eps_g + gate_mass + anchor
            h_bar = (anchor * h + aggregate) / denominator.unsqueeze(-1)
        mixed = (1.0 - self.beta) * h + self.beta * h_bar
        output = self.out_norm(mixed)
        with torch.no_grad():
            self.last_coefficients = {'q_mean': float(q.detach().mean().item()) if q.numel() else 0.0, 'omega_mean': float(omega.detach().mean().item()) if omega.numel() else 0.0, 'alpha_c_mean': float(alpha.detach().mean().item()) if alpha.numel() else 0.0, 'd_mean': float(d.detach().mean().item()) if d.numel() else 0.0, 'denominator_mean': float(denominator.detach().mean().item()), 'gamma_mean': float(gamma.detach().mean().item()), 'beta': float(self.beta.detach().item())}
            if delta is not None and delta.numel():
                self.last_coefficients['delta_mean'] = float(delta.detach().mean().item())
        if self.capture_tensors:
            captured: dict[str, Tensor] = {'q': q.detach().cpu(), 'omega': omega.detach().cpu(), 'alpha': alpha.detach().cpu(), 'd': d.detach().cpu(), 'gamma': gamma.detach().cpu(), 'denominator': denominator.detach().cpu(), 'zeta': zeta.detach().cpu(), 'edge_index': edge_index.detach().cpu(), 'source_branch_norm_mean': (source_norm_acc / edge_count).detach().cpu(), 'contrast_branch_norm_mean': (contrast_norm_acc / edge_count).detach().cpu()}
            if delta is not None:
                captured['delta'] = delta.detach().cpu()
            if external_r is not None:
                captured['external_r'] = external_r.detach().cpu()
            self.captured = captured
        return output

    def regularization_terms(self, edge_index: Tensor) -> tuple[Tensor, Tensor]:
        if self.last_zeta is None:
            zero = next(self.parameters()).new_tensor(0.0)
            return (zero, zero)
        zeta = self.last_zeta
        center = zeta.mean(dim=0).pow(2).mean()
        if self.spec.no_log_bound:
            range_penalty = zeta.new_tensor(0.0)
        else:
            range_penalty = F.relu(torch.abs(zeta) - self.config.b_soft).pow(2).mean()
        l_imp = center + self.config.eta_range * range_penalty
        src, dst = edge_index
        nonself = src != dst
        if nonself.any():
            d = torch.abs(zeta[dst[nonself]] - zeta[src[nonself]])
            m_hat = torch.clamp(d, max=self.config.tau_cap).mean(dim=0)
            l_ac = F.relu(self.config.tau_kappa - m_hat).pow(2).mean()
        else:
            l_ac = zeta.new_tensor(0.0)
        return (l_imp, l_ac)

class ResearchGARCNet(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int, config: CoreConfig, spec: VariantSpec):
        super().__init__()
        ports = int(spec.ports_override if spec.ports_override is not None else config.ports)
        self.dropout = float(config.dropout)
        self.config = config
        self.spec = spec
        self.encoder = nn.Linear(in_dim, hidden_dim)
        self.encoder_norm = nn.LayerNorm(hidden_dim)
        self.layers = nn.ModuleList(
            [ResearchGARCLayer(hidden_dim, ports, config, spec) for _ in range(config.layers)]
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)
        # Do not reinitialize encoder/classifier here. main.GARCNet uses the
        # native nn.Linear initialization, and RQ2 deliberately preserves it.

    def reset_parameters(self) -> None:
        """Reset only the linear endpoints with native nn.Linear semantics."""
        self.encoder.reset_parameters()
        self.classifier.reset_parameters()

    def set_capture(self, enabled: bool) -> None:
        for layer in self.layers:
            layer.set_capture(enabled)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = self.encoder(h)
        h = self.encoder_norm(h)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        for idx, layer in enumerate(self.layers):
            h = layer(h, edge_index)
            if idx + 1 < len(self.layers):
                h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.classifier(h)

    def regularization_terms(self, edge_index: Tensor) -> tuple[Tensor, Tensor]:
        imp_terms: list[Tensor] = []
        ac_terms: list[Tensor] = []
        for layer in self.layers:
            l_imp, l_ac = layer.regularization_terms(edge_index)
            imp_terms.append(l_imp)
            ac_terms.append(l_ac)
        if not imp_terms:
            zero = next(self.parameters()).new_tensor(0.0)
            return zero, zero
        return torch.stack(imp_terms).mean(), torch.stack(ac_terms).mean()

@torch.no_grad()
def evaluate_model(model: nn.Module, data) -> tuple[float, float, float]:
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
            raise FloatingPointError(f"parameter {name} became non-finite")

def can_use_main_garc(spec: VariantSpec) -> bool:
    """Whether main.GARCNet can express this variant through native flags."""
    return not any(
        (
            spec.direct_t,
            spec.no_qct,
            spec.endpoint_detuning,
            spec.no_self_anchor,
            spec.fixed_norm,
            spec.no_log_bound,
        )
    )


def build_model(
    base: ModuleType,
    dataset,
    config: CoreConfig,
    spec: VariantSpec,
    device: torch.device,
) -> tuple[nn.Module, bool]:
    ports = int(
        spec.ports_override if spec.ports_override is not None else config.ports
    )

    if can_use_main_garc(spec):
        # RQ2 obtains its reported GARC score from main.py's exact class. Reuse
        # that implementation instead of maintaining a drifting RQ3 copy.
        # The same native path is also safe for flags implemented by main.py.
        model = base.GARCNet(
            in_dim=int(dataset.num_node_features),
            hidden_dim=config.hidden,
            num_classes=int(dataset.num_classes),
            layers=config.layers,
            ports=ports,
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
            fixed_quarter=spec.fixed_quarter,
            no_contrast=spec.no_contrast,
            no_participation=spec.no_participation,
        ).to(device)
        return model, True

    model = ResearchGARCNet(
        in_dim=int(dataset.num_node_features),
        hidden_dim=config.hidden,
        num_classes=int(dataset.num_classes),
        config=config,
        spec=spec,
    ).to(device)
    return model, False

def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 7.5,
            "axes.labelsize": 7.5,
            "axes.titlesize": 8.0,
            "xtick.labelsize": 6.7,
            "ytick.labelsize": 6.7,
            "legend.fontsize": 6.4,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.2,
            "lines.markersize": 4.0,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "figure.dpi": 160,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for extension in ("pdf", "png"):
        path = output_dir / f"{stem}.{extension}"
        fig.savefig(path)
        paths.append(path)
    plt.close(fig)
    return paths


def train_model(
    model: nn.Module,
    data: Any,
    config: CoreConfig,
    device: torch.device,
    use_main_garc: bool,
) -> dict[str, Any]:
    """Train for exactly 200 epochs and restore the best validation checkpoint."""
    if config.epochs != EPOCHS:
        raise ValueError(f"RQ3 training is fixed to exactly {EPOCHS} epochs")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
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
    best_test = 0.0
    best_epoch = 0
    best_state: Optional[dict[str, Tensor]] = None
    last_loss = float("nan")

    iterator: Iterable[int] = range(1, EPOCHS + 1)
    if tqdm is not None and sys.stderr.isatty():
        iterator = tqdm(iterator, desc="train", leave=False, dynamic_ncols=True)

    for epoch in iterator:
        model.train()
        set_capture = getattr(model, "set_capture", None)
        if callable(set_capture):
            set_capture(False)
        optimizer.zero_grad(set_to_none=True)
        train_edge_index = dropedge(data.edge_index, config.dropedge, training=True)
        logits = model(data.x, train_edge_index)
        assert_finite("logits", logits)
        ce = label_smoothed_cross_entropy(
            logits[data.train_mask], data.y[data.train_mask], config.label_smooth
        )
        if use_main_garc:
            # Match RQ2's call exactly instead of depending on main.py's
            # regularization defaults.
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
                model.parameters(), max_norm=config.grad_clip, error_if_nonfinite=False
            )
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(f"non-finite gradient at epoch {epoch}")
        optimizer.step()
        finite_check_parameters(model)
        if scheduler is not None:
            scheduler.step()
        last_loss = float(loss.detach().item())

        do_eval = (epoch % config.eval_every == 0) or (epoch == EPOCHS)
        if do_eval:
            train_acc, val_acc, test_acc = evaluate_model(model, data)
            # RQ2's GARC keeps the first checkpoint reaching a validation
            # maximum. Use the same rule for every RQ3 component so ties cannot
            # give an ablation a different checkpoint policy.
            if val_acc > best_val:
                best_val = val_acc
                best_train = train_acc
                best_test = test_acc
                best_epoch = epoch
                best_state = clone_state_dict_cpu(model)

    if best_state is None:
        raise RuntimeError("training completed without a valid checkpoint")

    model.load_state_dict(to_device_state(best_state, device))
    train_acc, val_acc, test_acc = evaluate_model(model, data)
    return {
        "train_accuracy": train_acc,
        "val_accuracy": val_acc,
        "test_accuracy": test_acc,
        "best_epoch": int(best_epoch),
        "best_val_during_training": float(best_val),
        "test_at_best_val": float(best_test),
        "last_loss": last_loss,
    }


def run_single_training(
    base: ModuleType,
    data_id: int,
    split_index: int,
    config: CoreConfig,
    spec: VariantSpec,
    device: torch.device,
) -> dict[str, Any]:
    # RQ2 resets the same fixed seed before every dataset/method pair. Without
    # this, RQ3 initialization and dropout depend on the preceding run order.
    set_seed(FIXED_SEED)

    dataset, data, selected_split = load_dataset_for_run(
        base=base,
        data_id=data_id,
        split_index=split_index,
        config=config,
        device=device,
    )
    model, use_main_garc = build_model(base, dataset, config, spec, device)
    params = parameter_count(model)
    start = time.perf_counter()
    training = train_model(
        model,
        data,
        config,
        device,
        use_main_garc=use_main_garc,
    )
    elapsed = time.perf_counter() - start
    return {
        "dataset": DATASET_ID_TO_NAME[data_id],
        "dataset_id": data_id,
        "split": selected_split,
        "variant": spec.name,
        "parameters": params,
        **training,
        "seconds": elapsed,
    }


RUN_COLUMNS = [
    "status",
    "error",
    "dataset",
    "dataset_id",
    "split",
    "variant",
    "parameters",
    "train_accuracy",
    "val_accuracy",
    "test_accuracy",
    "best_epoch",
    "best_val_during_training",
    "test_at_best_val",
    "last_loss",
    "seconds",
]


def selected_rq3_variants(spec: str) -> list[str]:
    names = RQ3_VARIANTS if str(spec).strip().lower() == "all" else parse_csv_list(spec)
    names = list(dict.fromkeys(names))
    unknown = [name for name in names if name not in VARIANT_SPECS]
    if unknown:
        raise ValueError(f"unknown RQ3 variants: {unknown}")
    if "GARC" not in names:
        raise ValueError("RQ3 requires GARC as the reference variant")
    return names


def run_rq3_once(
    base: ModuleType,
    datasets: list[int],
    split_index: int,
    config: CoreConfig,
    variants: list[str],
    device: torch.device,
    raw_path: Path,
    fail_fast: bool,
) -> pd.DataFrame:
    """Run each dataset-variant combination once, with no retry or repetition."""
    raw_df = pd.DataFrame(columns=RUN_COLUMNS)
    atomic_write_dataframe(raw_df, raw_path)

    for dataset_id in datasets:
        for variant in variants:
            prefix = (
                f"[rq3] {DATASET_ID_TO_NAME[dataset_id]} "
                f"split={split_index} {variant} epochs={EPOCHS}"
            )
            print(prefix)
            try:
                output = run_single_training(
                    base=base,
                    data_id=dataset_id,
                    split_index=split_index,
                    config=config,
                    spec=VARIANT_SPECS[variant],
                    device=device,
                )
                row = {"status": "ok", "error": "", **output}
                print(
                    f"{prefix} -> val={output['val_accuracy'] * 100:.2f} "
                    f"test={output['test_accuracy'] * 100:.2f} "
                    f"best_epoch={output['best_epoch']} params={output['parameters']:,}"
                )
            except Exception as exc:
                error_text = "".join(
                    traceback.format_exception_only(type(exc), exc)
                ).strip()
                row = {
                    "status": "error",
                    "error": error_text,
                    "dataset": DATASET_ID_TO_NAME[dataset_id],
                    "dataset_id": dataset_id,
                    "split": split_index,
                    "variant": variant,
                }
                print(f"{prefix} -> ERROR: {error_text}", file=sys.stderr)

            clean_row = {column: row.get(column, np.nan) for column in RUN_COLUMNS}
            raw_df.loc[len(raw_df)] = clean_row
            atomic_write_dataframe(raw_df, raw_path)

            if row["status"] == "error" and fail_fast:
                raise RuntimeError(row["error"])

    return raw_df


def build_ablation_table(raw_df: pd.DataFrame) -> pd.DataFrame:
    successful = raw_df[raw_df["status"] == "ok"].copy()
    if successful.empty:
        raise ValueError("no successful RQ3 runs are available")

    numeric = [
        "dataset_id",
        "split",
        "parameters",
        "train_accuracy",
        "val_accuracy",
        "test_accuracy",
        "best_epoch",
        "seconds",
    ]
    for column in numeric:
        successful[column] = pd.to_numeric(successful[column], errors="coerce")

    successful["train_accuracy_percent"] = 100.0 * successful["train_accuracy"]
    successful["val_accuracy_percent"] = 100.0 * successful["val_accuracy"]
    successful["test_accuracy_percent"] = 100.0 * successful["test_accuracy"]

    garc = (
        successful[successful["variant"] == "GARC"]
        .set_index("dataset")["test_accuracy_percent"]
        .to_dict()
    )
    successful["delta_vs_garc_pp"] = [
        float(row.test_accuracy_percent) - float(garc.get(str(row.dataset), np.nan))
        for row in successful.itertuples(index=False)
    ]

    columns = [
        "dataset",
        "dataset_id",
        "split",
        "variant",
        "train_accuracy_percent",
        "val_accuracy_percent",
        "test_accuracy_percent",
        "delta_vs_garc_pp",
        "best_epoch",
        "parameters",
        "seconds",
    ]
    return successful[columns].sort_values(
        ["dataset_id", "variant"], kind="stable"
    ).reset_index(drop=True)


def plot_rq3(df: pd.DataFrame, output_dir: Path) -> list[Path]:
    required = {"dataset", "variant", "test_accuracy_percent"}
    if not required.issubset(df.columns):
        raise ValueError(f"RQ3 CSV missing columns: {sorted(required - set(df.columns))}")

    datasets = ordered_present(df["dataset"].astype(str), PAPER_DATASET_ORDER)
    observed = ordered_present(df["variant"].astype(str), RQ3_VARIANTS)
    if "GARC" not in observed:
        raise ValueError("RQ3 requires a GARC reference row")
    variants = [variant for variant in observed if variant != "GARC"]

    pivot = df.pivot(index="variant", columns="dataset", values="test_accuracy_percent")
    datasets = [dataset for dataset in datasets if dataset in pivot.columns]
    variants = [variant for variant in variants if variant in pivot.index]
    if "GARC" not in pivot.index or not variants or not datasets:
        raise ValueError("RQ3 results are insufficient to build the ablation figure")

    delta = pivot.loc[variants, datasets].subtract(pivot.loc["GARC", datasets], axis=1)
    values = delta.to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("RQ3 has no finite ablation deltas")

    vmin, vmax = float(finite.min()), float(finite.max())
    if vmin < 0 < vmax:
        norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
    elif vmax <= 0:
        norm = plt.Normalize(vmin=vmin, vmax=max(vmax, 1e-9))
    else:
        norm = plt.Normalize(vmin=min(vmin, 0.0), vmax=vmax)

    height = max(2.7, 0.27 * len(variants) + 0.9)
    fig, ax = plt.subplots(figsize=(ONE_COLUMN_IN, height))
    image = ax.imshow(values, aspect="auto", norm=norm)
    ax.set_xticks(np.arange(len(datasets)))
    ax.set_xticklabels(datasets, rotation=30, ha="right")
    ax.set_yticks(np.arange(len(variants)))
    ax.set_yticklabels(variants)

    scale = max(abs(vmin), abs(vmax), 1e-9)
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = values[row, col]
            label = "--" if not np.isfinite(value) else f"{value:+.1f}"
            ax.text(
                col,
                row,
                label,
                ha="center",
                va="center",
                fontsize=5.6,
                alpha=0.95 if np.isfinite(value) and abs(value) >= 0.45 * scale else 0.78,
            )

    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    colorbar.set_label("Test accuracy change vs. GARC (pp)")
    ax.set_xlabel("Dataset")
    fig.tight_layout()
    return save_figure(fig, output_dir, "rq3_component_ablation")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run only RQ3 component ablations. Every dataset-variant combination "
            "is trained once for exactly 200 epochs."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--main", type=Path, default=Path("main.py"), help="supplied main.py source")
    parser.add_argument(
        "--datasets",
        type=str,
        default="roman,amazon,actor,texas",
        help="all, ids (0-3), or names: roman, amazon, actor, texas",
    )
    parser.add_argument("--split", type=int, default=0, help="single dataset split index")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--results-dir", type=Path, default=Path("results_rq3"))
    parser.add_argument("--figures-dir", type=Path, default=Path("Figures"))
    parser.add_argument("--rq3-variants", type=str, default="all")
    parser.add_argument("--fail-fast", action="store_true", help="stop after the first failed combination")

    parser.add_argument("--eval-every", type=int, default=1)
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
        eval_every=args.eval_every,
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
        raise ValueError(f"epochs must be fixed to {EPOCHS}")
    if config.eval_every <= 0:
        raise ValueError("eval-every must be positive")
    if config.hidden <= 0 or config.layers <= 0 or config.ports <= 0:
        raise ValueError("hidden, layers, and ports must be positive")
    if not 0.0 <= config.dropout < 1.0:
        raise ValueError("dropout must be in [0,1)")
    if not 0.0 <= config.dropedge < 1.0:
        raise ValueError("dropedge must be in [0,1)")
    if not 0.0 <= config.label_smooth < 1.0:
        raise ValueError("label-smooth must be in [0,1)")
    if config.lambda0 <= 0:
        raise ValueError("lambda0 must be positive for the GARC reference")
    if config.eps_g <= 0:
        raise ValueError("eps-g must be positive")


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    config = config_from_args(args)
    validate_args(args, config)

    datasets = parse_datasets(args.datasets)
    variants = selected_rq3_variants(args.rq3_variants)
    device = torch.device(args.device)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    base = load_python_source(args.main)
    config_payload = {
        "main": str(args.main.resolve()),
        "main_sha256": file_sha256(args.main),
        "core_config": asdict(config),
        "fixed_seed": FIXED_SEED,
        "garc_reference_implementation": "main.GARCNet",
        "datasets": datasets,
        "split": args.split,
        "variants": variants,
        "execution_rule": "one run per dataset-variant combination",
    }
    config_path = args.results_dir / "config.json"
    config_path.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    raw_path = args.results_dir / "rq3_runs.csv"
    print(f"device={device}")
    print(f"datasets={[DATASET_ID_TO_NAME[x] for x in datasets]}")
    print(f"split={args.split}")
    print(f"epochs={EPOCHS} (fixed, no early stopping)")
    print(f"fixed_seed={FIXED_SEED} (reset before every run)")
    print("GARC reference implementation=main.GARCNet")
    print("Each dataset-variant combination will be executed exactly once.")

    raw_df = run_rq3_once(
        base=base,
        datasets=datasets,
        split_index=args.split,
        config=config,
        variants=variants,
        device=device,
        raw_path=raw_path,
        fail_fast=args.fail_fast,
    )

    ablation_df = build_ablation_table(raw_df)
    ablation_path = args.results_dir / "rq3_ablation.csv"
    atomic_write_dataframe(ablation_df, ablation_path)

    configure_matplotlib()
    created = plot_rq3(ablation_df, args.figures_dir)

    print("Created:")
    print(f"  {raw_path}")
    print(f"  {ablation_path}")
    print(f"  {config_path}")
    for path in created:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

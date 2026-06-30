"""
GARC: Graph Anti-Reflection Coating for heterophilic message passing.

Run examples
------------
    python main.py 0                  # Cora
    python main.py 3 --epochs 500     # Chameleon

Dataset id mapping is intentionally kept compatible with the attached code:
0=Cora, 1=Citeseer, 2=Pubmed, 3=Chameleon, 4=Squirrel,
5=Actor, 6=Cornell, 7=Texas, else=Wisconsin.

Requires: torch, torch_geometric, tqdm(optional)
"""

import argparse
import copy
import math
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from torch_geometric.datasets import Planetoid, WikipediaNetwork, Actor, WebKB
from torch_geometric.utils import add_remaining_self_loops, to_undirected

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover - tqdm is optional
    tqdm = None


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def accuracy(logits: Tensor, y: Tensor, mask: Tensor) -> float:
    mask = mask.bool()
    if mask.sum().item() == 0:
        return 0.0
    pred = logits.argmax(dim=-1)
    return (pred[mask] == y[mask]).float().mean().item()


def assert_finite(name: str, x: Tensor) -> None:
    """Fail early with a useful message instead of silently poisoning parameters."""
    if not torch.isfinite(x).all():
        detached = x.detach()
        finite = torch.isfinite(detached)
        if finite.any():
            lo = detached[finite].min().item()
            hi = detached[finite].max().item()
            msg = f"{name} contains NaN/Inf; finite range=[{lo:.4e}, {hi:.4e}]"
        else:
            msg = f"{name} contains NaN/Inf; no finite entries"
        raise FloatingPointError(msg)


def safe_mean(x: Tensor) -> float:
    """Mean for diagnostics that stays finite when DropEdge removes all edges."""
    if x.numel() == 0:
        return 0.0
    return x.detach().mean().item()


def sanitize_features(x: Tensor) -> Tensor:
    """Convert features to float and replace dataset-level NaN/Inf values."""
    x = x.float()
    return torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)


PLANETOID_HOMOPHILIC_IDS = {0, 1, 2}


def is_planetoid_homophilic(data_id: int) -> bool:
    """Dataset ids 0, 1, and 2 are Cora/Citeseer/Pubmed in this script."""
    return int(data_id) in PLANETOID_HOMOPHILIC_IDS


def _parse_float_grid(text: str, default: Tuple[float, ...]) -> Tuple[float, ...]:
    if text is None or str(text).strip() == "":
        return default
    values = []
    for item in str(text).split(','):
        item = item.strip()
        if item:
            values.append(float(item))
    return tuple(values) if values else default


def _parse_int_grid(text: str, default: Tuple[int, ...]) -> Tuple[int, ...]:
    if text is None or str(text).strip() == "":
        return default
    values = []
    for item in str(text).split(','):
        item = item.strip()
        if item:
            values.append(int(item))
    return tuple(values) if values else default


def _normalize_probability_rows(scores: Tensor, eps: float = 1e-12) -> Tensor:
    scores = torch.nan_to_num(scores, nan=0.0, posinf=1.0, neginf=0.0)
    scores = torch.clamp(scores, min=0.0)
    denom = scores.sum(dim=-1, keepdim=True).clamp_min(eps)
    return scores / denom


def normalized_adj_matmul(edge_index: Tensor, x: Tensor, num_nodes: int, eps: float = 1e-12) -> Tensor:
    """Symmetric normalized adjacency multiplication: A_hat x.

    edge_index is interpreted as source->target.  The main script already makes
    Planetoid graphs undirected and adds self-loops unless disabled, so this is
    the usual GCN/APPNP propagation operator for Cora/Citeseer/Pubmed.
    """
    if edge_index.numel() == 0:
        return x.new_zeros((num_nodes, x.size(-1)))
    src, dst = edge_index
    one = x.new_ones(src.size(0))
    deg = x.new_zeros((num_nodes,))
    deg.index_add_(0, dst, one)
    deg_inv_sqrt = deg.clamp_min(eps).pow(-0.5)
    norm = deg_inv_sqrt[src] * deg_inv_sqrt[dst]
    out = x.new_zeros((num_nodes, x.size(-1)))
    out.index_add_(0, dst, x[src] * norm.unsqueeze(-1))
    return out


@torch.no_grad()
def propagate_probabilities(
    seed: Tensor,
    edge_index: Tensor,
    num_nodes: int,
    alpha: float,
    steps: int,
    clamp_mask: Optional[Tensor] = None,
    clamp_values: Optional[Tensor] = None,
) -> Tensor:
    """APPNP-style propagation on class probabilities.

    The routine is used only as a Planetoid post-processing/calibration tool.
    Row normalization after each step keeps the output interpretable as class
    probabilities even with symmetric adjacency normalization.
    """
    alpha = float(alpha)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("homophily propagation alpha must satisfy 0 <= alpha <= 1")
    steps = max(0, int(steps))
    anchor = _normalize_probability_rows(seed)
    out = anchor.clone()
    if clamp_mask is not None:
        clamp_mask = clamp_mask.bool()
        if clamp_values is None:
            raise ValueError("clamp_values must be provided when clamp_mask is used")
        clamp_values = _normalize_probability_rows(clamp_values)
        out[clamp_mask] = clamp_values[clamp_mask]
        anchor[clamp_mask] = clamp_values[clamp_mask]
    for _ in range(steps):
        propagated = normalized_adj_matmul(edge_index, out, num_nodes)
        out = alpha * anchor + (1.0 - alpha) * propagated
        if clamp_mask is not None:
            out[clamp_mask] = clamp_values[clamp_mask]
        out = _normalize_probability_rows(out)
    return out


@torch.no_grad()
def build_train_label_prior(
    data,
    num_classes: int,
    alpha: float,
    steps: int,
    train_strength: float = 1.0,
    clamp_train: bool = True,
) -> Tensor:
    """Diffuse only training labels to make a homophily prior.

    Validation/test labels are never injected.  This prior is later mixed with
    model predictions and the mixture weight is selected by validation accuracy.
    """
    num_nodes = data.x.size(0)
    train_mask = data.train_mask.bool()
    train_strength = float(train_strength)
    if not 0.0 <= train_strength <= 1.0:
        raise ValueError("hom_lp_train_strength values must satisfy 0 <= strength <= 1")

    uniform = data.x.new_full((num_nodes, num_classes), 1.0 / max(1, num_classes))
    seed = uniform.clone()
    labels = F.one_hot(data.y.long().clamp(min=0), num_classes=num_classes).to(dtype=seed.dtype, device=seed.device)
    if train_mask.any():
        seed[train_mask] = (1.0 - train_strength) * uniform[train_mask] + train_strength * labels[train_mask]
    clamp_values = seed.clone()
    if clamp_train and train_mask.any():
        clamp_values[train_mask] = labels[train_mask]
    return propagate_probabilities(
        seed=seed,
        edge_index=data.edge_index,
        num_nodes=num_nodes,
        alpha=alpha,
        steps=steps,
        clamp_mask=train_mask if clamp_train else None,
        clamp_values=clamp_values if clamp_train else None,
    )


@torch.no_grad()
def prepare_homophily_priors(args: argparse.Namespace, data, num_classes: int) -> List[Tuple[str, Tensor]]:
    """Precompute train-label priors for Planetoid-only validation calibration."""
    alphas = _parse_float_grid(args.hom_lp_alpha, (0.05, 0.10, 0.20))
    steps_grid = _parse_int_grid(args.hom_lp_steps, (20, 50))
    strengths = _parse_float_grid(args.hom_lp_train_strength, (1.0,))
    priors: List[Tuple[str, Tensor]] = []
    for steps in steps_grid:
        for alpha in alphas:
            for strength in strengths:
                name = f"lp_s{steps}_a{alpha:g}_w{strength:g}"
                prior = build_train_label_prior(
                    data=data,
                    num_classes=num_classes,
                    alpha=alpha,
                    steps=steps,
                    train_strength=strength,
                    clamp_train=not args.hom_lp_no_clamp,
                )
                priors.append((name, prior))
    return priors


@torch.no_grad()
def select_homophily_calibrated_logits(
    logits: Tensor,
    data,
    num_classes: int,
    priors: List[Tuple[str, Tensor]],
    args: argparse.Namespace,
) -> Tuple[Tensor, Dict[str, float]]:
    """Validation-selected Planetoid output calibration.

    Raw logits are always included as a candidate.  Therefore this calibration
    can only replace the raw prediction when it improves validation accuracy for
    the current epoch/checkpoint.  It is intentionally applied only to dataset
    ids 0, 1, and 2 by main().
    """
    eps = 1e-12
    raw_train = accuracy(logits, data.y, data.train_mask)
    raw_val = accuracy(logits, data.y, data.val_mask)
    raw_test = accuracy(logits, data.y, data.test_mask)

    best_logits = logits
    best_val = raw_val
    best_train = raw_train
    best_test = raw_test
    best_name = "raw"

    if priors:
        temps = _parse_float_grid(args.hom_lp_temp, (0.7, 1.0, 1.5))
        blends = _parse_float_grid(args.hom_lp_blend, (0.15, 0.30, 0.45, 0.60))
        use_mix = args.hom_lp_mode in ("mix", "both")
        use_poe = args.hom_lp_mode in ("poe", "both")

        for temp in temps:
            temp = max(float(temp), eps)
            base = F.softmax(logits / temp, dim=-1)
            base = _normalize_probability_rows(base)
            log_base = torch.log(base.clamp_min(eps))
            for prior_name, prior in priors:
                prior = prior.to(device=logits.device, dtype=base.dtype)
                log_prior = torch.log(prior.clamp_min(eps))
                for blend in blends:
                    blend = float(blend)
                    if not 0.0 <= blend <= 1.0:
                        raise ValueError("hom_lp_blend values must satisfy 0 <= blend <= 1")
                    if use_mix:
                        probs = _normalize_probability_rows((1.0 - blend) * base + blend * prior)
                        cand_logits = torch.log(probs.clamp_min(eps))
                        val = accuracy(cand_logits, data.y, data.val_mask)
                        if val > best_val:
                            best_logits = cand_logits
                            best_val = val
                            best_train = accuracy(cand_logits, data.y, data.train_mask)
                            best_test = accuracy(cand_logits, data.y, data.test_mask)
                            best_name = f"mix:{prior_name}:T{temp:g}:b{blend:g}"
                    if use_poe:
                        cand_logits = (1.0 - blend) * log_base + blend * log_prior
                        val = accuracy(cand_logits, data.y, data.val_mask)
                        if val > best_val:
                            best_logits = cand_logits
                            best_val = val
                            best_train = accuracy(cand_logits, data.y, data.train_mask)
                            best_test = accuracy(cand_logits, data.y, data.test_mask)
                            best_name = f"poe:{prior_name}:T{temp:g}:b{blend:g}"

    if args.hom_pred_smooth != 'off':
        temps = _parse_float_grid(args.hom_pred_smooth_temp, (1.0,))
        smooth_alphas = _parse_float_grid(args.hom_pred_smooth_alpha, (0.10, 0.20, 0.40))
        smooth_steps = _parse_int_grid(args.hom_pred_smooth_steps, (2, 4, 8))
        smooth_blends = _parse_float_grid(args.hom_pred_smooth_blend, (0.50, 1.0))
        for temp in temps:
            temp = max(float(temp), eps)
            base = _normalize_probability_rows(F.softmax(logits / temp, dim=-1))
            for steps in smooth_steps:
                for alpha in smooth_alphas:
                    smoothed = propagate_probabilities(
                        seed=base,
                        edge_index=data.edge_index,
                        num_nodes=data.x.size(0),
                        alpha=alpha,
                        steps=steps,
                    )
                    for blend in smooth_blends:
                        blend = float(blend)
                        probs = _normalize_probability_rows((1.0 - blend) * base + blend * smoothed)
                        cand_logits = torch.log(probs.clamp_min(eps))
                        val = accuracy(cand_logits, data.y, data.val_mask)
                        if val > best_val:
                            best_logits = cand_logits
                            best_val = val
                            best_train = accuracy(cand_logits, data.y, data.train_mask)
                            best_test = accuracy(cand_logits, data.y, data.test_mask)
                            best_name = f"smooth:s{steps}:a{alpha:g}:T{temp:g}:b{blend:g}"

    diag: Dict[str, float] = {
        "raw_train": float(raw_train),
        "raw_val": float(raw_val),
        "raw_test": float(raw_test),
        "hom_train": float(best_train),
        "hom_val": float(best_val),
        "hom_test": float(best_test),
    }
    # Keep the selected candidate in a separate printable field because it is a string.
    diag["hom_selected_is_raw"] = 1.0 if best_name == "raw" else 0.0
    select_homophily_calibrated_logits.last_choice = best_name  # type: ignore[attr-defined]
    return best_logits, diag


def cross_entropy_with_label_smoothing(logits: Tensor, target: Tensor, smoothing: float = 0.0) -> Tensor:
    if logits.numel() == 0 or target.numel() == 0:
        raise ValueError("training mask selected zero nodes; cannot compute cross entropy")
    if not 0.0 <= smoothing < 1.0:
        raise ValueError("label smoothing must satisfy 0 <= smoothing < 1")
    assert_finite("masked logits before CE", logits)

    if smoothing <= 0.0:
        return F.cross_entropy(logits, target)
    num_classes = logits.size(-1)
    if num_classes <= 1:
        return F.cross_entropy(logits, target)
    log_probs = F.log_softmax(logits, dim=-1)
    with torch.no_grad():
        true_dist = torch.zeros_like(log_probs)
        true_dist.fill_(smoothing / max(1, num_classes - 1))
        true_dist.scatter_(1, target.unsqueeze(1), 1.0 - smoothing)
    return torch.mean(torch.sum(-true_dist * log_probs, dim=-1))


def dropedge(edge_index: Tensor, p: float, training: bool) -> Tensor:
    """Simple edge dropout compatible with the attached training style."""
    if p <= 0.0 or not training or edge_index.numel() == 0:
        return edge_index
    if not 0.0 <= p < 1.0:
        raise ValueError("dropedge must satisfy 0 <= p < 1")
    src, dst = edge_index
    self_loop = src == dst
    keep = (torch.rand(edge_index.size(1), device=edge_index.device) > p) | self_loop
    return edge_index[:, keep]


# -----------------------------------------------------------------------------
# Dataset loading: same data_id mapping as the attached code
# -----------------------------------------------------------------------------


def load_dataset(data_id: int, device: Optional[torch.device] = None):
    if data_id == 0:
        dataset = Planetoid(root='/tmp/Cora', name='Cora')
    elif data_id == 1:
        dataset = Planetoid(root='/tmp/Citeseer', name='Citeseer')
    elif data_id == 2:
        dataset = Planetoid(root='/tmp/Pubmed', name='Pubmed')
    elif data_id == 3:
        dataset = WikipediaNetwork(root='/tmp/Chameleon', name='chameleon')
    elif data_id == 4:
        dataset = WikipediaNetwork(root='/tmp/Squirrel', name='squirrel')
    elif data_id == 5:
        dataset = Actor(root='/tmp/Actor')
    elif data_id == 6:
        dataset = WebKB(root='/tmp/Cornell', name='Cornell')
    elif data_id == 7:
        dataset = WebKB(root='/tmp/Texas', name='Texas')
    else:
        dataset = WebKB(root='/tmp/Wisconsin', name='Wisconsin')

    data = dataset[0]
    if device is not None:
        data = data.to(device)

    # Many heterophily benchmarks provide 10 split masks.  The attached code
    # uses the first split, so this implementation does the same.
    if data.train_mask.dim() == 2:
        data.train_mask = data.train_mask[:, 0]
        data.val_mask = data.val_mask[:, 0]
        data.test_mask = data.test_mask[:, 0]
    return dataset, data


# -----------------------------------------------------------------------------
# GARC layer
# -----------------------------------------------------------------------------


class PortScalarMLP(nn.Module):
    """Port-wise scalar MLP g_{phi,p}(d) used for the detuning magnitude."""

    def __init__(self, ports: int, hidden: int = 8, out_bias_init: float = -2.0):
        super().__init__()
        self.ports = ports
        self.hidden = hidden
        self.w1 = nn.Parameter(torch.empty(ports, hidden))
        self.b1 = nn.Parameter(torch.zeros(ports, hidden))
        self.w2 = nn.Parameter(torch.empty(ports, hidden))
        self.b2 = nn.Parameter(torch.full((ports,), float(out_bias_init)))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.w1)
        nn.init.xavier_uniform_(self.w2)
        nn.init.zeros_(self.b1)
        # b2 is initialized in __init__ to keep delta close to pi/2 at start.

    def forward(self, d: Tensor) -> Tensor:
        # d: [E, P]
        h = torch.tanh(d.unsqueeze(-1) * self.w1.unsqueeze(0) + self.b1.unsqueeze(0))
        return (h * self.w2.unsqueeze(0)).sum(dim=-1) + self.b2.unsqueeze(0)


class GARCLayer(nn.Module):
    """
    One GARC message-passing layer.

    For each directed edge (j -> i) and port p, this layer computes
        q_{ji,p}, omega_{ji,p}, alpha^C_{ji,p}
    and aggregates
        q * (omega * W_T h_j + gamma * alpha^C * W_C(h_i - h_j))
    with self-anchored gated normalization.
    """

    def __init__(
        self,
        dim: int,
        ports: int = 4,
        bz: float = 5.0,
        b_soft: float = 3.0,
        delta_max: float = math.pi / 6,
        gamma_max: float = 1.0,
        gamma_init: float = 0.2,
        lambda0: float = 1.0,
        eps_g: float = 1e-6,
        beta_init: float = 0.5,
        detune_hidden: int = 8,
        fixed_quarter: bool = False,
        no_contrast: bool = False,
        no_participation: bool = False,
        eps: float = 1e-12,
    ):
        super().__init__()
        if ports <= 0:
            raise ValueError("ports must be positive")
        if bz <= 0:
            raise ValueError("bz must be positive")
        if not (0.0 < delta_max <= math.pi / 6 + 1e-12):
            raise ValueError("delta_max must satisfy 0 < delta_max <= pi/6")
        if gamma_max <= 0:
            raise ValueError("gamma_max must be positive")
        if lambda0 <= 0:
            raise ValueError("lambda0 must be positive")
        if eps_g <= 0:
            raise ValueError("eps_g must be positive")

        self.dim = dim
        self.ports = ports
        self.bz = float(bz)
        self.b_soft = float(b_soft)
        self.delta_max = float(delta_max)
        self.gamma_max = float(gamma_max)
        self.lambda0 = float(lambda0)
        self.eps_g = float(eps_g)
        self.fixed_quarter = fixed_quarter
        self.no_contrast = no_contrast
        self.no_participation = no_participation
        self.eps = float(eps)

        self.coeff_norm = nn.LayerNorm(dim)
        self.out_norm = nn.LayerNorm(dim)

        self.impedance = nn.Linear(dim, ports)
        self.detune = PortScalarMLP(ports, hidden=detune_hidden)

        # Gate parameters: u_q,p^T |LN(h_i)-LN(h_j)| + v_q,p^T (LN(h_i) * LN(h_j))
        self.u_q = nn.Parameter(torch.empty(ports, dim))
        self.v_q = nn.Parameter(torch.empty(ports, dim))
        self.a_q = nn.Parameter(torch.zeros(ports))
        self.b_q = nn.Parameter(torch.zeros(ports))

        # Per-port source and contrast maps W_T,p and W_C,p.
        self.W_T = nn.Parameter(torch.empty(ports, dim, dim))
        self.W_C = nn.Parameter(torch.empty(ports, dim, dim))

        gamma_ratio = min(max(gamma_init / gamma_max, 1e-4), 1.0 - 1e-4)
        self.raw_gamma = nn.Parameter(torch.full((ports,), math.log(gamma_ratio / (1.0 - gamma_ratio))))

        beta_init = min(max(beta_init, 1e-4), 1.0 - 1e-4)
        self.raw_beta = nn.Parameter(torch.tensor(math.log(beta_init / (1.0 - beta_init))))

        self.last_zeta: Optional[Tensor] = None
        self.last_coefficients = {}

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.impedance.weight)
        nn.init.zeros_(self.impedance.bias)
        nn.init.xavier_uniform_(self.u_q)
        nn.init.xavier_uniform_(self.v_q)
        nn.init.zeros_(self.a_q)
        nn.init.zeros_(self.b_q)
        for p in range(self.ports):
            nn.init.xavier_uniform_(self.W_T[p])
            nn.init.xavier_uniform_(self.W_C[p])

    @property
    def gamma(self) -> Tensor:
        return self.gamma_max * torch.sigmoid(self.raw_gamma)

    @property
    def beta(self) -> Tensor:
        return torch.sigmoid(self.raw_beta)

    def _bounded_log_impedance(self, h_norm: Tensor) -> Tensor:
        raw = self.impedance(h_norm)
        return self.bz * torch.tanh(raw / self.bz)

    def _coefficients(self, zeta: Tensor, edge_index: Tensor, h_norm: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return q, omega, alpha_c, d for all directed edges and ports."""
        src, dst = edge_index  # source j, target i
        zeta_src = zeta[src]  # [E, P]
        zeta_dst = zeta[dst]  # [E, P]

        # Virtual coating z_c=sqrt(z_j z_i) implies
        #   rho = (z_j - z_c) / (z_j + z_c)
        #       = -tanh((log z_i - log z_j) / 4).
        # Computing rho directly from the log-ratio avoids exp overflow and Inf-Inf.
        kappa = zeta_dst - zeta_src
        rho = -torch.tanh(0.25 * kappa)
        d = torch.abs(kappa)

        if self.fixed_quarter:
            delta = torch.full_like(d, math.pi / 2)
        else:
            delta_logits = self.detune(d)
            delta = math.pi / 2 + self.delta_max * torch.sigmoid(delta_logits)

        rho2 = rho.pow(2)
        cos_delta = torch.cos(delta)
        sin_delta = torch.sin(delta)
        D = (1.0 - rho2).pow(2) + 4.0 * rho2 * cos_delta.pow(2)
        sqrt_D = torch.sqrt(torch.clamp(D, min=self.eps))

        bar_r = 2.0 * rho * cos_delta / sqrt_D
        bar_r = torch.clamp(bar_r, min=-1.0, max=1.0)
        omega = (1.0 - rho2) / sqrt_D
        omega = torch.clamp(omega, min=0.0, max=1.0)

        chi = 2.0 * rho * sin_delta / (1.0 + rho2 + self.eps)
        chi = torch.clamp(chi, min=-1.0, max=1.0)

        # sqrt(x) has an infinite derivative at x=0.  Self-loops have
        # kappa=rho=bar_r=chi=0, so the original sqrt(bar_r^2+chi^2) can
        # produce NaN gradients even though the forward loss is finite.
        # The shifted safe norm preserves alpha_c=0 at exact zero.
        alpha_sq = bar_r.pow(2) + chi.pow(2)
        sqrt_eps = math.sqrt(self.eps)
        alpha_c = torch.sqrt(alpha_sq + self.eps) - sqrt_eps
        alpha_c = torch.clamp(alpha_c, min=0.0, max=math.sqrt(2.0))

        # Participation gate q.
        if self.no_participation:
            q = torch.ones_like(d)
        else:
            h_src_norm = h_norm[src]
            h_dst_norm = h_norm[dst]
            abs_diff = torch.abs(h_dst_norm - h_src_norm)
            prod = h_dst_norm * h_src_norm
            g_u = abs_diff @ self.u_q.t()
            g_v = prod @ self.v_q.t()
            q = torch.sigmoid(g_u + g_v + d * self.a_q.unsqueeze(0) + self.b_q.unsqueeze(0))

        self.last_coefficients = {
            "q_mean": safe_mean(q),
            "omega_mean": safe_mean(omega),
            "alpha_c_mean": safe_mean(alpha_c),
            "d_mean": safe_mean(d),
        }
        return q, omega, alpha_c, d

    def forward(self, h: Tensor, edge_index: Tensor) -> Tensor:
        src, dst = edge_index
        num_nodes = h.size(0)

        h_norm = self.coeff_norm(h)
        zeta = self._bounded_log_impedance(h_norm)
        self.last_zeta = zeta

        q, omega, alpha_c, _ = self._coefficients(zeta, edge_index, h_norm)

        # Precompute node-wise branch projections for all ports.
        # Shape: [N, P, D]
        T_all = torch.einsum("nd,pod->npo", h, self.W_T)
        C_all = torch.einsum("nd,pod->npo", h, self.W_C)

        agg = h.new_zeros((num_nodes, self.dim))
        gate_mass = h.new_zeros((num_nodes,))
        gamma = self.gamma

        # Port loop avoids materializing an [E, P, D] tensor, which is large on Squirrel/Pubmed.
        for p in range(self.ports):
            t_msg = T_all[src, p, :]
            c_msg = C_all[dst, p, :] - C_all[src, p, :]
            if self.no_contrast:
                branch = omega[:, p].unsqueeze(-1) * t_msg
            else:
                branch = (
                    omega[:, p].unsqueeze(-1) * t_msg
                    + gamma[p] * alpha_c[:, p].unsqueeze(-1) * c_msg
                )
            msg = q[:, p].unsqueeze(-1) * branch
            agg.index_add_(0, dst, msg)

        gate_mass.index_add_(0, dst, q.sum(dim=1))
        denom = self.lambda0 + self.eps_g + gate_mass
        h_bar = (self.lambda0 * h + agg) / denom.unsqueeze(-1)
        mixed = (1.0 - self.beta) * h + self.beta * h_bar
        return self.out_norm(mixed)

    def regularization_terms(
        self,
        edge_index: Tensor,
        eta_range: float = 1.0,
        tau_cap: float = 1.0,
        tau_kappa: float = 0.05,
    ) -> Tuple[Tensor, Tensor]:
        """Return (L_imp, L_ac) for this layer using the latest forward pass."""
        if self.last_zeta is None:
            zero = next(self.parameters()).new_tensor(0.0)
            return zero, zero

        zeta = self.last_zeta
        # L_imp: center the common impedance scale and softly discourage extremes.
        center = zeta.mean(dim=0).pow(2).mean()
        range_pen = F.relu(torch.abs(zeta) - self.b_soft).pow(2).mean()
        l_imp = center + eta_range * range_pen

        # L_ac: weak anti-collapse penalty on edge log-ratio mass.
        src, dst = edge_index
        mask = src != dst
        if mask.any():
            d = torch.abs(zeta[dst[mask]] - zeta[src[mask]])
            m_hat = torch.clamp(d, max=tau_cap).mean(dim=0)
            l_ac = F.relu(tau_kappa - m_hat).pow(2).mean()
        else:
            l_ac = zeta.new_tensor(0.0)
        return l_imp, l_ac


class GARCNet(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_classes: int,
        layers: int = 2,
        ports: int = 4,
        dropout: float = 0.5,
        bz: float = 5.0,
        b_soft: float = 3.0,
        delta_max: float = math.pi / 6,
        gamma_max: float = 1.0,
        gamma_init: float = 0.2,
        lambda0: float = 1.0,
        eps_g: float = 1e-6,
        beta_init: float = 0.5,
        detune_hidden: int = 8,
        fixed_quarter: bool = False,
        no_contrast: bool = False,
        no_participation: bool = False,
    ):
        super().__init__()
        self.dropout = float(dropout)
        self.encoder = nn.Linear(in_dim, hidden_dim)
        self.encoder_norm = nn.LayerNorm(hidden_dim)
        self.layers = nn.ModuleList([
            GARCLayer(
                dim=hidden_dim,
                ports=ports,
                bz=bz,
                b_soft=b_soft,
                delta_max=delta_max,
                gamma_max=gamma_max,
                gamma_init=gamma_init,
                lambda0=lambda0,
                eps_g=eps_g,
                beta_init=beta_init,
                detune_hidden=detune_hidden,
                fixed_quarter=fixed_quarter,
                no_contrast=no_contrast,
                no_participation=no_participation,
            )
            for _ in range(layers)
        ])
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = self.encoder(h)
        h = self.encoder_norm(h)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)

        for layer_idx, layer in enumerate(self.layers):
            h = layer(h, edge_index)
            if layer_idx + 1 < len(self.layers):
                h = F.dropout(h, p=self.dropout, training=self.training)

        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.classifier(h)

    def regularization_terms(
        self,
        edge_index: Tensor,
        eta_range: float = 1.0,
        tau_cap: float = 1.0,
        tau_kappa: float = 0.05,
    ) -> Tuple[Tensor, Tensor]:
        l_imp_total = None
        l_ac_total = None
        for layer in self.layers:
            l_imp, l_ac = layer.regularization_terms(
                edge_index=edge_index,
                eta_range=eta_range,
                tau_cap=tau_cap,
                tau_kappa=tau_kappa,
            )
            l_imp_total = l_imp if l_imp_total is None else l_imp_total + l_imp
            l_ac_total = l_ac if l_ac_total is None else l_ac_total + l_ac
        if l_imp_total is None:
            zero = next(self.parameters()).new_tensor(0.0)
            return zero, zero
        scale = 1.0 / max(1, len(self.layers))
        return l_imp_total * scale, l_ac_total * scale

    @torch.no_grad()
    def diagnostics(self) -> dict:
        if len(self.layers) == 0:
            return {}
        out = {}
        for k in ["q_mean", "omega_mean", "alpha_c_mean", "d_mean"]:
            vals = [layer.last_coefficients.get(k) for layer in self.layers if k in layer.last_coefficients]
            if vals:
                out[k] = float(sum(vals) / len(vals))
        if self.layers:
            gammas = torch.cat([layer.gamma.detach().cpu() for layer in self.layers])
            betas = torch.stack([layer.beta.detach().cpu() for layer in self.layers])
            out["gamma_mean"] = float(gammas.mean().item())
            out["beta_mean"] = float(betas.mean().item())
        return out


# -----------------------------------------------------------------------------
# Training / evaluation
# -----------------------------------------------------------------------------


@torch.no_grad()
def evaluate(
    model: nn.Module,
    data,
    num_classes: Optional[int] = None,
    hom_priors: Optional[List[Tuple[str, Tensor]]] = None,
    args: Optional[argparse.Namespace] = None,
) -> Tuple[float, float, float, Dict[str, float], str]:
    model.eval()
    logits = model(data.x, data.edge_index)
    choice = "raw"
    eval_diag: Dict[str, float] = {}
    if hom_priors is not None and args is not None and num_classes is not None:
        logits, eval_diag = select_homophily_calibrated_logits(
            logits=logits,
            data=data,
            num_classes=num_classes,
            priors=hom_priors,
            args=args,
        )
        choice = getattr(select_homophily_calibrated_logits, "last_choice", "raw")
    train_acc = accuracy(logits, data.y, data.train_mask)
    val_acc = accuracy(logits, data.y, data.val_mask)
    test_acc = accuracy(logits, data.y, data.test_mask)
    return train_acc, val_acc, test_acc, eval_diag, choice


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GARC: Graph Anti-Reflection Coating")
    parser.add_argument('data', type=int, help='0=Cora,1=Citeseer,2=Pubmed,3=Chameleon,4=Squirrel,5=Actor,6=Cornell,7=Texas,else=Wisconsin')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=42)

    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--patience', type=int, default=200)
    parser.add_argument('--eval_every', type=int, default=1)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--no_cosine', action='store_true', help='disable cosine LR schedule')
    parser.add_argument('--grad_clip', type=float, default=5.0)

    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--ports', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--dropedge', type=float, default=0.0)
    parser.add_argument('--label_smooth', type=float, default=0.0)

    parser.add_argument('--bz', type=float, default=5.0, help='bounded log-impedance range B_z')
    parser.add_argument('--b_soft', type=float, default=3.0, help='soft range threshold B_soft')
    parser.add_argument('--delta_max', type=float, default=math.pi / 6)
    parser.add_argument('--gamma_max', type=float, default=1.0)
    parser.add_argument('--gamma_init', type=float, default=0.2)
    parser.add_argument('--lambda0', type=float, default=1.0, help='self-anchor weight')
    parser.add_argument('--eps_g', type=float, default=1e-6, help='gated denominator epsilon')
    parser.add_argument('--beta_init', type=float, default=0.5)
    parser.add_argument('--detune_hidden', type=int, default=8)

    parser.add_argument('--lambda_imp', type=float, default=1e-4)
    parser.add_argument('--lambda_ac', type=float, default=0.0)
    parser.add_argument('--eta_range', type=float, default=1.0)
    parser.add_argument('--tau_cap', type=float, default=1.0)
    parser.add_argument('--tau_kappa', type=float, default=0.05)

    parser.add_argument('--fixed_quarter', action='store_true', help='ablation: force delta=pi/2')
    parser.add_argument('--no_contrast', action='store_true', help='ablation: remove contrast branch')
    parser.add_argument('--no_participation', action='store_true', help='ablation: set q=1')
    parser.add_argument('--no_self_loops', action='store_true', help='do not add remaining self loops')
    parser.add_argument('--no_undirected', action='store_true', help='do not convert edge_index to undirected')
    parser.add_argument('--save_path', type=str, default='', help='optional path to save best model state_dict')

    # Cora/Citeseer/Pubmed-only output calibration.  This does not change the
    # GARC backbone and is never applied to heterophilic dataset ids >= 3.
    parser.add_argument('--hom_lp_calibration', type=str, default='auto', choices=['auto', 'on', 'off'], help='validation-selected train-label prior calibration for data ids 0,1,2')
    parser.add_argument('--hom_lp_steps', type=str, default='20,50', help='comma-separated label-prior propagation steps for data ids 0,1,2')
    parser.add_argument('--hom_lp_alpha', type=str, default='0.05,0.10,0.20', help='comma-separated APPNP teleport alphas for train-label priors')
    parser.add_argument('--hom_lp_train_strength', type=str, default='1.0', help='comma-separated strengths for injected training labels')
    parser.add_argument('--hom_lp_blend', type=str, default='0.15,0.30,0.45,0.60', help='comma-separated model/prior blend weights selected by validation')
    parser.add_argument('--hom_lp_temp', type=str, default='0.7,1.0,1.5', help='comma-separated softmax temperatures selected by validation')
    parser.add_argument('--hom_lp_mode', type=str, default='both', choices=['mix', 'poe', 'both'], help='mix probabilities, product-of-experts logits, or both')
    parser.add_argument('--hom_lp_no_clamp', action='store_true', help='do not clamp training nodes while building the label prior')
    parser.add_argument('--hom_pred_smooth', type=str, default='auto', choices=['auto', 'on', 'off'], help='also validation-search raw prediction smoothing on data ids 0,1,2')
    parser.add_argument('--hom_pred_smooth_steps', type=str, default='2,4,8')
    parser.add_argument('--hom_pred_smooth_alpha', type=str, default='0.10,0.20,0.40')
    parser.add_argument('--hom_pred_smooth_blend', type=str, default='0.50,1.0')
    parser.add_argument('--hom_pred_smooth_temp', type=str, default='1.0')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(args.device)
    dataset, data = load_dataset(args.data, device=device)

    if not args.no_undirected:
        data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
    if not args.no_self_loops:
        data.edge_index, _ = add_remaining_self_loops(data.edge_index, num_nodes=data.num_nodes)
    data.edge_index = data.edge_index.to(device)
    data.x = sanitize_features(data.x).to(device)
    data.y = data.y.long().to(device)
    data.train_mask = data.train_mask.bool().to(device)
    data.val_mask = data.val_mask.bool().to(device)
    data.test_mask = data.test_mask.bool().to(device)
    if data.train_mask.sum().item() == 0:
        raise ValueError("train_mask is empty after split selection")
    if data.y[data.train_mask].min().item() < 0 or data.y[data.train_mask].max().item() >= dataset.num_classes:
        raise ValueError("training labels are outside [0, num_classes)")

    # Strictly limit the new calibration path to the homophilic Planetoid ids.
    # Dataset ids >= 3 keep the original training/evaluation path even if a user
    # accidentally leaves the homophily flags at their defaults.
    use_hom_lp = is_planetoid_homophilic(args.data) and args.hom_lp_calibration != 'off'
    hom_priors = prepare_homophily_priors(args, data, dataset.num_classes) if use_hom_lp else None
    if use_hom_lp:
        print(
            f"[homophily] enabled Planetoid validation calibration with "
            f"{len(hom_priors) if hom_priors is not None else 0} train-label priors; "
            f"prediction_smooth={args.hom_pred_smooth}"
        )

    model = GARCNet(
        in_dim=dataset.num_node_features,
        hidden_dim=args.hidden,
        num_classes=dataset.num_classes,
        layers=args.layers,
        ports=args.ports,
        dropout=args.dropout,
        bz=args.bz,
        b_soft=args.b_soft,
        delta_max=args.delta_max,
        gamma_max=args.gamma_max,
        gamma_init=args.gamma_init,
        lambda0=args.lambda0,
        eps_g=args.eps_g,
        beta_init=args.beta_init,
        detune_hidden=args.detune_hidden,
        fixed_quarter=args.fixed_quarter,
        no_contrast=args.no_contrast,
        no_participation=args.no_participation,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = None
    if not args.no_cosine:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.1)

    best_val = -1.0
    best_test_at_best_val = 0.0
    best_epoch = 0
    best_state = None
    bad_count = 0

    iterator = range(1, args.epochs + 1)
    if tqdm is not None:
        iterator = tqdm(iterator, desc='train', dynamic_ncols=True)

    for epoch in iterator:
        model.train()
        optimizer.zero_grad(set_to_none=True)

        train_edge_index = dropedge(data.edge_index, args.dropedge, training=True)
        logits = model(data.x, train_edge_index)
        assert_finite("logits", logits)
        ce = cross_entropy_with_label_smoothing(
            logits[data.train_mask],
            data.y[data.train_mask],
            smoothing=args.label_smooth,
        )
        l_imp, l_ac = model.regularization_terms(
            edge_index=data.edge_index,
            eta_range=args.eta_range,
            tau_cap=args.tau_cap,
            tau_kappa=args.tau_kappa,
        )
        loss = ce + args.lambda_imp * l_imp + args.lambda_ac * l_ac

        if not torch.isfinite(loss):
            diag = model.diagnostics()
            raise FloatingPointError(
                f"non-finite loss at epoch {epoch}: "
                f"ce={ce.item()} imp={l_imp.item()} ac={l_ac.item()} diag={diag}"
            )

        loss.backward()
        if args.grad_clip > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=args.grad_clip, error_if_nonfinite=False
            )
            if not torch.isfinite(grad_norm):
                optimizer.zero_grad(set_to_none=True)
                diag = model.diagnostics()
                raise FloatingPointError(
                    f"non-finite gradient at epoch {epoch}; grad_norm={grad_norm.item()} diag={diag}"
                )
        else:
            grad_norm_sq = None
            for param in model.parameters():
                if param.grad is not None:
                    g = param.grad.detach()
                    if not torch.isfinite(g).all():
                        raise FloatingPointError(f"non-finite gradient at epoch {epoch}")
                    term = g.norm(2).pow(2)
                    grad_norm_sq = term if grad_norm_sq is None else grad_norm_sq + term
            grad_norm = torch.sqrt(grad_norm_sq) if grad_norm_sq is not None else loss.new_tensor(0.0)
        optimizer.step()
        for name, param in model.named_parameters():
            if not torch.isfinite(param).all():
                raise FloatingPointError(f"parameter {name} became non-finite after epoch {epoch}")
        if scheduler is not None:
            scheduler.step()

        do_eval = (epoch % args.eval_every == 0) or (epoch == args.epochs)
        if do_eval:
            train_acc, val_acc, test_acc, eval_diag, hom_choice = evaluate(
                model, data, num_classes=dataset.num_classes, hom_priors=hom_priors, args=args
            )
            if val_acc > best_val:
                best_val = val_acc
                best_test_at_best_val = test_acc
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                bad_count = 0
            else:
                bad_count += args.eval_every

            diag = model.diagnostics()
            diag_str = " ".join([f"{k}={v:.4f}" for k, v in diag.items()])
            eval_diag_str = ""
            if eval_diag:
                eval_diag_str = (
                    f" raw_val={eval_diag.get('raw_val', 0.0):.4f} "
                    f"raw_test={eval_diag.get('raw_test', 0.0):.4f} "
                    f"hom_choice={hom_choice}"
                )
            lr_now = optimizer.param_groups[0]['lr']
            print(
                f"[{epoch:04d}] loss={loss.item():.4f} ce={ce.item():.4f} "
                f"imp={l_imp.item():.4f} ac={l_ac.item():.4f} lr={lr_now:.2e} | "
                f"train={train_acc:.4f} val={val_acc:.4f} test={test_acc:.4f} | "
                f"best_val={best_val:.4f} test@best_val={best_test_at_best_val:.4f} "
                f"epoch={best_epoch} | {diag_str}{eval_diag_str}"
            )

            if bad_count >= args.patience:
                print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    train_acc, val_acc, test_acc, eval_diag, hom_choice = evaluate(
        model, data, num_classes=dataset.num_classes, hom_priors=hom_priors, args=args
    )
    print("=" * 80)
    print(f"Dataset: {dataset.__class__.__name__} | num_nodes={data.num_nodes} | num_edges={data.edge_index.size(1)}")
    print(f"Best epoch={best_epoch}")
    print(f"Best Val Acc={best_val:.4f}, Test Acc@BestVal={best_test_at_best_val:.4f}")
    if eval_diag:
        print(
            f"Loaded-best Raw Val={eval_diag.get('raw_val', 0.0):.4f}, "
            f"Raw Test={eval_diag.get('raw_test', 0.0):.4f}, HomChoice={hom_choice}"
        )
    print(f"Loaded-best Final Train={train_acc:.4f}, Val={val_acc:.4f}, Test={test_acc:.4f}")

    if args.save_path:
        torch.save({
            'model_state_dict': model.state_dict(),
            'args': vars(args),
            'best_epoch': best_epoch,
            'best_val': best_val,
            'test_at_best_val': best_test_at_best_val,
        }, args.save_path)
        print(f"Saved best checkpoint to {args.save_path}")


if __name__ == "__main__":
    main()

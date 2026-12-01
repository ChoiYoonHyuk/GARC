"""Full-batch GARC for the nine public node-classification benchmarks.

Run: python main.py 3 --split 0 --seed 42 --data-root ./data
Dependencies: numpy, torch, torch-geometric, scikit-learn.
"""

import argparse
import json
import math
import os
import random
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import Data, download_url
from torch_geometric.datasets import Actor, HeterophilousGraphDataset, WebKB
from torch_geometric.utils import remove_self_loops, to_undirected


DATASETS = ("Roman-empire", "Minesweeper", "Amazon-ratings", "Chameleon",
            "Squirrel", "Actor", "Cornell", "Texas", "Wisconsin")
CACHE_DIRS = ("RomanEmpire", "Minesweeper", "AmazonRatings", "ChameleonFilteredDirected",
              "SquirrelFilteredDirected", "Actor", "Cornell", "Texas", "Wisconsin")
DEFAULT_ROOT = Path(__file__).resolve().parent / "data"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def safe_mean(x: Tensor) -> float:
    return x.detach().mean().item() if x.numel() else 0.0


@torch.no_grad()
def accuracy(logits: Tensor, y: Tensor, mask: Tensor) -> float:
    mask = mask.bool()
    if not mask.any():
        raise ValueError("Accuracy mask is empty.")
    return (logits[mask].argmax(-1) == y[mask]).float().mean().item()


@torch.no_grad()
def binary_roc_auc(logits: Tensor, y: Tensor, mask: Tensor) -> float:
    mask = mask.bool()
    labels = y[mask].detach().cpu().numpy()
    if np.unique(labels).size != 2:
        raise ValueError("ROC AUC requires both classes in the selected mask.")
    selected = logits[mask]
    if selected.ndim == 2 and selected.size(1) == 2:
        scores = selected[:, 1] - selected[:, 0]
    elif selected.ndim == 1 or (selected.ndim == 2 and selected.size(1) == 1):
        scores = selected.reshape(-1)
    else:
        raise ValueError(f"Invalid binary logit shape: {tuple(logits.shape)}")
    return float(roc_auc_score(labels, scores.detach().cpu().numpy()))


class FilteredWikipediaDataset:
    def __init__(self, root: str, name: str):
        name = name.lower()
        if name not in ('chameleon', 'squirrel'):
            raise ValueError(f'unsupported dataset: {name}')

        root_path = Path(root)
        root_path.mkdir(parents=True, exist_ok=True)
        # Use the duplicate-filtered graph and its published masks.
        filename = f'{name}_filtered_directed.npz'
        path = root_path / filename

        if not path.exists():
            url = (
                'https://raw.githubusercontent.com/'
                'yandex-research/heterophilous-graphs/a431395582e929d88271309716bea4fe24ce6318/data/'
                f'{filename}'
            )
            path = Path(download_url(url, str(root_path)))

        with np.load(path, allow_pickle=False) as arrays:
            x = torch.from_numpy(arrays['node_features']).float()
            y = torch.from_numpy(arrays['node_labels']).long().view(-1)
            edge_index = torch.from_numpy(arrays['edges']).long().t().contiguous()
            train_mask = torch.from_numpy(arrays['train_masks']).bool()
            val_mask = torch.from_numpy(arrays['val_masks']).bool()
            test_mask = torch.from_numpy(arrays['test_masks']).bool()

        if train_mask.dim() == 2 and train_mask.size(0) != x.size(0):
            train_mask = train_mask.t().contiguous()
            val_mask = val_mask.t().contiguous()
            test_mask = test_mask.t().contiguous()

        expected_nodes = {'chameleon': 890, 'squirrel': 2223}
        if x.size(0) != expected_nodes[name]:
            raise ValueError(
                f"{filename} has {x.size(0)} nodes; expected "
                f"{expected_nodes[name]} for the official duplicate-filtered dataset"
            )

        self.data = Data(
            x=x,
            y=y,
            edge_index=edge_index,
            train_mask=train_mask,
            val_mask=val_mask,
            test_mask=test_mask,
            num_nodes=x.size(0),
        )
        self.name = name
        self.source_filename = filename
        self.is_duplicate_filtered = True
        self.is_directed_source = True
        self.num_node_features = x.size(1)
        self.num_classes = int(y.max().item()) + 1

    def __len__(self):
        return 1

    def __getitem__(self, index):
        if index not in (0, -1):
            raise IndexError(index)
        return self.data


def load_dataset(data_id: int, device=None, split_idx: int = 0, root=DEFAULT_ROOT):
    if data_id not in range(len(DATASETS)):
        raise ValueError(f"Unknown dataset ID {data_id}")
    name = DATASETS[data_id]
    cache = str(Path(root).expanduser() / CACHE_DIRS[data_id])
    if data_id < 3:
        dataset = HeterophilousGraphDataset(root=cache, name=name)
    elif data_id in (3, 4):
        dataset = FilteredWikipediaDataset(cache, name)
    elif data_id == 5:
        dataset = Actor(root=cache)
    else:
        dataset = WebKB(root=cache, name=name)

    data = dataset[0]
    data.x = data.x.float()
    data.y = data.y.long().reshape(-1)
    if not torch.isfinite(data.x).all():
        raise ValueError(f"{name} has non-finite features.")
    for key in ("train_mask", "val_mask", "test_mask"):
        mask = data[key]
        if mask.ndim == 2 and 0 <= split_idx < mask.size(1):
            mask = mask[:, split_idx]
        elif mask.ndim != 1 or split_idx != 0:
            raise ValueError(f"Unavailable split {split_idx} for {name} ({key}).")
        if mask.numel() != data.num_nodes or not mask.any():
            raise ValueError(f"Invalid {key} on {name}.")
        data[key] = mask.bool().contiguous()
    if ((data.train_mask & data.val_mask) | (data.train_mask & data.test_mask)
            | (data.val_mask & data.test_mask)).any():
        raise ValueError("Training, validation, and test masks must be disjoint.")
    # The target anchor is handled explicitly in the layer.
    edges, _ = remove_self_loops(data.edge_index)
    data.edge_index = to_undirected(edges, num_nodes=data.num_nodes)
    if device is not None:
        data = data.to(device)
    return dataset, data


class PortScalarMLP(nn.Module):
    """Independent detuning head for each port."""

    def __init__(self, ports: int, hidden: int = 8, out_bias_init: float = 0.0):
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

    def forward(self, d: Tensor) -> Tensor:
        h = torch.tanh(d.unsqueeze(-1) * self.w1.unsqueeze(0) + self.b1.unsqueeze(0))
        return (h * self.w2.unsqueeze(0)).sum(dim=-1) + self.b2.unsqueeze(0)

class GARCLayer(nn.Module):
    """Gated source and contrast messages with an explicit target anchor."""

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

        self.u_q = nn.Parameter(torch.empty(ports, dim))
        self.v_q = nn.Parameter(torch.empty(ports, dim))
        self.a_q = nn.Parameter(torch.zeros(ports))
        self.b_q = nn.Parameter(torch.zeros(ports))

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
        src, dst = edge_index
        zeta_src = zeta[src]
        zeta_dst = zeta[dst]

        kappa = zeta_dst - zeta_src
        rho = -torch.tanh(0.25 * kappa)
        d = torch.abs(kappa)

        if self.fixed_quarter:
            offset = torch.zeros_like(d)
        else:
            offset = self.delta_max * torch.tanh(self.detune(d)).square()
        # Evaluate sin and cos of pi/2 + offset exactly at zero offset.
        cos_delta = -torch.sin(offset)
        sin_delta = torch.cos(offset)
        one_minus_rho2 = 1.0 - rho.square()
        reflected = 2.0 * rho * cos_delta
        denominator = torch.sqrt((one_minus_rho2.square() + reflected.square()).clamp_min(self.eps))
        omega = one_minus_rho2 / denominator
        bar_r = reflected / denominator
        chi = -torch.tanh(0.5 * kappa) * sin_delta
        alpha_c = torch.linalg.vector_norm(torch.stack((bar_r, chi), dim=-1), dim=-1)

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

        T_all = torch.einsum("nd,pod->npo", h, self.W_T)
        C_all = torch.einsum("nd,pod->npo", h, self.W_C)

        agg = h.new_zeros((num_nodes, self.dim))
        gate_mass = h.new_zeros((num_nodes,))
        gamma = self.gamma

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

        center = zeta.mean(dim=0).pow(2).mean()
        range_pen = F.relu(torch.abs(zeta) - self.b_soft).pow(2).mean()
        l_imp = center + eta_range * range_pen

        src, dst = edge_index
        if src.numel():
            d = (zeta[dst] - zeta[src]).abs()
            m_hat = d.clamp(max=tau_cap).mean(dim=0)
            l_ac = F.relu(tau_kappa - m_hat).square().mean()
        else:
            l_ac = zeta.new_zeros(())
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
        if layers < 1 or hidden_dim < 1 or not 0 <= dropout < 1:
            raise ValueError("Invalid network dimensions or dropout.")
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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=int, choices=range(9), help=", ".join(
        f"{idx}={name}" for idx, name in enumerate(DATASETS)))
    parser.add_argument("--data-root", "--data_root", default=str(DEFAULT_ROOT))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=200)
    parser.add_argument("--eval_every", "--eval-every", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--grad_clip", type=float, default=5.0)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--ports", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--bz", type=float, default=5.0)
    parser.add_argument("--b_soft", type=float, default=3.0)
    parser.add_argument("--delta_max", type=float, default=math.pi / 6)
    parser.add_argument("--gamma_max", type=float, default=1.0)
    parser.add_argument("--gamma_init", type=float, default=0.2)
    parser.add_argument("--lambda0", type=float, default=1.0)
    parser.add_argument("--eps_g", type=float, default=1e-6)
    parser.add_argument("--beta_init", type=float, default=0.5)
    parser.add_argument("--detune_hidden", type=int, default=8)
    parser.add_argument("--lambda_imp", type=float, default=1e-4)
    parser.add_argument("--lambda_ac", type=float, default=0.01)
    parser.add_argument("--eta_range", type=float, default=1.0)
    parser.add_argument("--tau_cap", type=float, default=1.0)
    parser.add_argument("--tau_kappa", type=float, default=0.05)
    parser.add_argument("--fixed_quarter", action="store_true")
    parser.add_argument("--no_contrast", action="store_true")
    parser.add_argument("--no_participation", action="store_true")
    parser.add_argument("--save_path", "--save-path", help="Optional validation-selected checkpoint.")
    args = parser.parse_args(argv)
    if min(args.epochs, args.patience, args.eval_every, args.detune_hidden) < 1:
        parser.error("Epochs, patience, evaluation interval, and detuning width must be positive.")
    if args.lr <= 0 or args.grad_clip <= 0 or args.tau_cap <= 0:
        parser.error("The learning rate, gradient clip, and mismatch cap must be positive.")
    if min(args.weight_decay, args.lambda_imp, args.lambda_ac, args.eta_range,
           args.tau_kappa, args.b_soft) < 0:
        parser.error("Regularization settings must be nonnegative.")
    return args


def fit(args, dataset, data):
    model = GARCNet(
        data.x.size(1), args.hidden, dataset.num_classes, layers=args.layers,
        ports=args.ports, dropout=args.dropout, bz=args.bz, b_soft=args.b_soft,
        delta_max=args.delta_max, gamma_max=args.gamma_max, gamma_init=args.gamma_init,
        lambda0=args.lambda0, eps_g=args.eps_g, beta_init=args.beta_init,
        detune_hidden=args.detune_hidden, fixed_quarter=args.fixed_quarter,
        no_contrast=args.no_contrast, no_participation=args.no_participation,
    ).to(data.x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr / 10.0)
    score = binary_roc_auc if args.data == 1 else accuracy
    best_score = -math.inf
    best_epoch = 0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(data.x, data.edge_index)
        ce = F.cross_entropy(logits[data.train_mask], data.y[data.train_mask])
        imp, ac = model.regularization_terms(data.edge_index, args.eta_range, args.tau_cap, args.tau_kappa)
        loss = ce + args.lambda_imp * imp + args.lambda_ac * ac
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at epoch {epoch}.")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if epoch % args.eval_every != 0 and epoch != args.epochs:
            continue
        model.eval()
        with torch.no_grad():
            val_score = score(model(data.x, data.edge_index), data.y, data.val_mask)
        if val_score > best_score:
            best_score, best_epoch = val_score, epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        if epoch - best_epoch >= args.patience:
            break
    if best_state is None:
        raise RuntimeError("Validation produced no usable checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_score = score(model(data.x, data.edge_index), data.y, data.test_mask)
    result = {
        "dataset": DATASETS[args.data], "split": args.split, "seed": args.seed,
        "metric": "roc_auc" if args.data == 1 else "accuracy", "score_unit": "fraction",
        "best_epoch": best_epoch, "epochs_run": epoch, "validation_score": best_score,
        "test_score": test_score,
    }
    if args.save_path:
        path = Path(args.save_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"model_state_dict": best_state, "args": vars(args), "best_val": best_score,
                   "test_at_best_val": test_score, **result}
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as out:
            temporary = Path(out.name)
        try:
            torch.save(payload, temporary)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return result


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)
    dataset, data = load_dataset(args.data, torch.device(args.device), args.split, args.data_root)
    print(json.dumps(fit(args, dataset, data), allow_nan=False))


if __name__ == "__main__":
    main()

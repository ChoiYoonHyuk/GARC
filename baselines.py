#!/usr/bin/env python3
"""
Run every non-GARC baseline in the accompanying GARC manuscript from one file.

Examples
--------
    python all_baselines.py 0
    python all_baselines.py 3 --runs 10 --device cuda
    python all_baselines.py 1 --models MLP,GCN,GAT,GCNII --quick
    python all_baselines.py --self-test

Dataset ids (kept from the supplied main code)
-----------------------------------------------
0=RomanEmpire, 1=Minesweeper, 2=AmazonRatings, 3=Chameleon(filtered),
4=Squirrel(filtered), 5=Actor, 6=Cornell, 7=Texas, else=Wisconsin.

The file intentionally contains the loader, model definitions, method-specific graph
precomputation, training/evaluation, and reporting.  The source audit printed at startup
is important: most methods are direct ports of the cited paper/official source, whereas
methods whose indispensable artifacts were not publicly available are explicitly marked
ADAPTED or RECONSTRUCTED rather than silently presented as bit-for-bit reproductions.

Core dependencies
-----------------
torch, numpy, scipy, scikit-learn, torch-geometric (only for dataset loading)
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import math
import os
import random
import sys
import time
import traceback
import urllib.request
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

try:
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
except Exception as exc:  # pragma: no cover
    raise RuntimeError("scipy is required: pip install scipy") from exc

try:
    from sklearn.decomposition import TruncatedSVD
    from sklearn.metrics import roc_auc_score
    from sklearn.neighbors import NearestNeighbors
    from sklearn.utils.extmath import randomized_svd
except Exception as exc:  # pragma: no cover
    raise RuntimeError("scikit-learn is required: pip install scikit-learn") from exc


# -----------------------------------------------------------------------------
# Reproducibility/source audit
# -----------------------------------------------------------------------------

SOURCE_AUDIT: Dict[str, Dict[str, str]] = {
    "MLP": {
        "paper": "standard feature-only MLP control",
        "source": "PC-Conv official models.py MLP + benchmark protocol",
        "status": "OFFICIAL_PORT",
        "note": "Two-layer feature-only MLP; graph is not used.",
    },
    "GCN": {
        "paper": "Kipf & Welling, Semi-Supervised Classification with GCNs",
        "source": "LUOyk1999/tunedGNN, commit 23f9604, medium_graph/model.py",
        "status": "OFFICIAL_PORT",
        "note": "Deep tuned residual/normalization profile for modern benchmarks.",
    },
    "GAT": {
        "paper": "Velickovic et al., Graph Attention Networks",
        "source": "LUOyk1999/tunedGNN, commit 23f9604 + original GAT equations",
        "status": "OFFICIAL_PORT",
        "note": "Sparse multi-head destination-normalized attention.",
    },
    "GCNII": {
        "paper": "Chen et al., Simple and Deep GCNs",
        "source": "chennnM/GCNII, commit ca91f56, model.py",
        "status": "OFFICIAL_PORT",
        "note": "Initial residual and identity mapping schedule are preserved.",
    },
    "H2GCN": {
        "paper": "Zhu et al., Beyond Homophily in GNNs",
        "source": "GemsLab/H2GCN, commit f45c45b, h2gcn/models/H2GCN.py",
        "status": "OFFICIAL_PORT",
        "note": "Strict 1-hop/2-hop neighborhoods, ego-neighbor separation, JK concatenation.",
    },
    "Geom-GCN": {
        "paper": "Pei et al., Geom-GCN",
        "source": "bingzhewei/geom-gcn, commit 1124af1, utils_layers.py/utils_data.py",
        "status": "ADAPTED_PREPROCESS",
        "note": "Official relation-channel layer is ported; unavailable precomputed latent relation files are rebuilt deterministically with a 2-D spectral embedding.",
    },
    "GPRGNN": {
        "paper": "Chien et al., Adaptive Universal Generalized PageRank GNN",
        "source": "jianhao2016/GPRGNN and uestclbh/PC-Conv official ports",
        "status": "OFFICIAL_PORT",
        "note": "Signed unconstrained GPR coefficients with PPR initialization.",
    },
    "FAGCN": {
        "paper": "Bo et al., Beyond Low-frequency Information in GCNs",
        "source": "alexfanjn/FAGCN_PyG, commit 7b9e2ec, model.py",
        "status": "OFFICIAL_PORT",
        "note": "Tanh edge gate, symmetric degree normalization, epsilon raw residual.",
    },
    "ACM-GCN": {
        "paper": "Luan et al., Revisiting Heterophily for GNNs",
        "source": "SitaoLuan/ACM-GNN, commit 75b4853, ACM-Geometric",
        "status": "OFFICIAL_PORT",
        "note": "Low/high/identity channels and node-wise channel attention are preserved.",
    },
    "GloGNN": {
        "paper": "Li et al., Finding Global Homophily in GNNs",
        "source": "official GloGNN small-scale MLP_NORM implementation",
        "status": "OFFICIAL_PORT",
        "note": "Default norm_func_id=2 and orders_func_id=3 path is preserved.",
    },
    "GBK-GNN": {
        "paper": "Du et al., Gated Bi-Kernel GNN",
        "source": "Xzh0u/GBK-GNN, commit f218e91, models/gcn.py",
        "status": "OFFICIAL_PORT",
        "note": "Positive source kernel, negative target kernel, pair gate, and gate supervision are preserved.",
    },
    "Auto-HeG": {
        "paper": "Zheng et al., Auto-HeG",
        "source": "Amanda-Zheng/Auto-HeG, commit b716ce9, search space + finetune model",
        "status": "ADAPTED_SEARCH",
        "note": "Official operation/skip/layer-aggregation search space is used with an in-process validation search; the multi-stage progressive supernet pipeline is not bundled.",
    },
    "PCNet": {
        "paper": "Li et al., PCNet / Poisson-Charlier graph convolution",
        "source": "uestclbh/PC-Conv, commit 3307b4f, PCpro.py/models.py/bestHyperparams.py",
        "status": "OFFICIAL_PORT",
        "note": "Poisson-Charlier recurrence and method-specific optimizer groups are preserved.",
    },
    "TFE-GNN": {
        "paper": "Manuscript describes a three-filter spectral ensemble (citation key duan2024unifying)",
        "source": "No matching public heterophily paper/code could be uniquely resolved",
        "status": "RECONSTRUCTED",
        "note": "Implemented as a learned identity/low-pass/high-pass three-filter ensemble. Use --strict-sources to exclude it.",
    },
    "CGNN": {
        "paper": "Zhuo et al., Commute Graph Neural Networks, ICML 2025",
        "source": "Paper equations and pseudocode (arXiv:2407.01635v7)",
        "status": "PAPER_EXACT_PORT",
        "note": "Similarity rewiring, weighted DiLap, rank-5 randomized SVD, commute proximity, and in/out aggregation are implemented.",
    },
    "L2DGCN": {
        "paper": "Ding et al., L2DGCN, NeurIPS 2025",
        "source": "Paper equations; no official public implementation was located",
        "status": "PAPER_EQUATION_PORT",
        "note": "Soft-label teacher, degree pruning, dynamic cosine KNN enhancement, pseudo-label selection, and prototype contrast are implemented.",
    },
    "GESC": {
        "paper": "Choi et al., Gauge-Equivariant Self-Interference Cancellation",
        "source": "ChoiYoonHyuk/GESC, current official gesc.py",
        "status": "OFFICIAL_PORT",
        "note": "Complex U(1) transport, projection cancellation, sign-aware residual gate, attention, JS consistency, and C&S/LP postprocessing are implemented; checkpoint selection is validation-only.",
    },
}

ALL_MODELS: Tuple[str, ...] = tuple(SOURCE_AUDIT.keys())
DATASET_NAMES = {
    0: "RomanEmpire",
    1: "Minesweeper",
    2: "AmazonRatings",
    3: "ChameleonFiltered",
    4: "SquirrelFiltered",
    5: "Actor",
    6: "Cornell",
    7: "Texas",
    8: "Wisconsin",
}


def canonical_model_name(name: str) -> str:
    key = name.strip().lower().replace("_", "-")
    aliases = {
        "mlp": "MLP", "gcn": "GCN", "gat": "GAT", "gcnii": "GCNII",
        "h2gcn": "H2GCN", "h2-gcn": "H2GCN", "geomgcn": "Geom-GCN",
        "geom-gcn": "Geom-GCN", "gprgnn": "GPRGNN", "fagcn": "FAGCN",
        "acmgcn": "ACM-GCN", "acm-gcn": "ACM-GCN", "glognn": "GloGNN",
        "gbk": "GBK-GNN", "gbk-gnn": "GBK-GNN", "autoheg": "Auto-HeG",
        "auto-heg": "Auto-HeG", "pcnet": "PCNet", "tfe": "TFE-GNN",
        "tfe-gnn": "TFE-GNN", "cgnn": "CGNN", "l2dgcn": "L2DGCN",
        "gesc": "GESC",
    }
    if key not in aliases:
        raise ValueError(f"Unknown model {name!r}; available: {', '.join(ALL_MODELS)}")
    return aliases[key]


def print_source_audit(models: Sequence[str]) -> None:
    print("=" * 110)
    print("Baseline source audit")
    print("=" * 110)
    for name in models:
        meta = SOURCE_AUDIT[name]
        print(f"{name:10s} | {meta['status']:20s} | {meta['note']}")
    print("=" * 110)


# -----------------------------------------------------------------------------
# General utilities
# -----------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sanitize_features(x: Tensor) -> Tensor:
    return torch.nan_to_num(x.float(), nan=0.0, posinf=1.0, neginf=-1.0)


def row_normalize_features(x: Tensor, eps: float = 1e-12) -> Tensor:
    return x / x.abs().sum(dim=-1, keepdim=True).clamp_min(eps)


def coalesce_edge_index(edge_index: Tensor, num_nodes: int) -> Tensor:
    if edge_index.numel() == 0:
        return edge_index.long().reshape(2, 0)
    edge_index = edge_index.long()
    flat = edge_index[0] * int(num_nodes) + edge_index[1]
    flat = torch.unique(flat, sorted=True)
    return torch.stack([flat.div(int(num_nodes), rounding_mode="floor"), flat.remainder(int(num_nodes))], dim=0)


def remove_self_loops(edge_index: Tensor) -> Tensor:
    return edge_index[:, edge_index[0] != edge_index[1]]


def to_undirected_edges(edge_index: Tensor, num_nodes: int) -> Tensor:
    return coalesce_edge_index(torch.cat([edge_index, edge_index.flip(0)], dim=1), num_nodes)


def add_remaining_self_loops(edge_index: Tensor, num_nodes: int) -> Tensor:
    device = edge_index.device
    edge_index = coalesce_edge_index(edge_index, num_nodes)
    present = torch.zeros(num_nodes, dtype=torch.bool, device=device)
    src, dst = edge_index
    mask = src == dst
    if mask.any():
        present[src[mask]] = True
    missing = torch.nonzero(~present, as_tuple=False).view(-1)
    if missing.numel() > 0:
        loops = torch.stack([missing, missing], dim=0)
        edge_index = coalesce_edge_index(torch.cat([edge_index, loops], dim=1), num_nodes)
    return edge_index


def dropedge(edge_index: Tensor, p: float, training: bool, preserve_loops: bool = True) -> Tensor:
    if not training or p <= 0.0 or edge_index.numel() == 0:
        return edge_index
    if not 0.0 <= p < 1.0:
        raise ValueError("dropedge must be in [0,1)")
    keep = torch.rand(edge_index.size(1), device=edge_index.device) >= p
    if preserve_loops:
        keep |= edge_index[0] == edge_index[1]
    return edge_index[:, keep]


def dropedge_with_mask(edge_index: Tensor, p: float, training: bool) -> Tuple[Tensor, Tensor]:
    if not training or p <= 0.0:
        mask = torch.ones(edge_index.size(1), dtype=torch.bool, device=edge_index.device)
        return edge_index, mask
    mask = torch.rand(edge_index.size(1), device=edge_index.device) >= p
    mask |= edge_index[0] == edge_index[1]
    return edge_index[:, mask], mask


def gcn_norm(edge_index: Tensor, num_nodes: int, dtype: torch.dtype, add_loops: bool = True) -> Tuple[Tensor, Tensor]:
    if add_loops:
        edge_index = add_remaining_self_loops(edge_index, num_nodes)
    src, dst = edge_index
    weight = torch.ones(src.numel(), dtype=dtype, device=edge_index.device)
    deg = torch.zeros(num_nodes, dtype=dtype, device=edge_index.device)
    deg.index_add_(0, dst, weight)
    inv = deg.clamp_min(1.0).pow(-0.5)
    return edge_index, inv[src] * weight * inv[dst]


def row_norm(edge_index: Tensor, num_nodes: int, dtype: torch.dtype, by: str = "dst") -> Tensor:
    src, dst = edge_index
    index = dst if by == "dst" else src
    weight = torch.ones(src.numel(), dtype=dtype, device=edge_index.device)
    deg = torch.zeros(num_nodes, dtype=dtype, device=edge_index.device)
    deg.index_add_(0, index, weight)
    return weight / deg[index].clamp_min(1.0)


def propagate(x: Tensor, edge_index: Tensor, edge_weight: Optional[Tensor] = None, reduce: str = "sum") -> Tensor:
    src, dst = edge_index
    msg = x[src]
    if edge_weight is not None:
        msg = msg * edge_weight.to(dtype=x.dtype).view(-1, *([1] * (msg.dim() - 1)))
    out = x.new_zeros((x.size(0),) + x.shape[1:])
    out.index_add_(0, dst, msg)
    if reduce == "mean":
        deg = x.new_zeros(x.size(0))
        deg.index_add_(0, dst, torch.ones(dst.numel(), device=x.device, dtype=x.dtype))
        out = out / deg.clamp_min(1.0).view(-1, *([1] * (out.dim() - 1)))
    elif reduce != "sum":
        raise ValueError(f"unsupported reduction: {reduce}")
    return out


def segment_softmax(logits: Tensor, index: Tensor, num_nodes: int) -> Tensor:
    """Softmax over entries sharing a destination; logits may be [E] or [E,H]."""
    original_dim = logits.dim()
    if original_dim == 1:
        logits = logits.unsqueeze(-1)
    h = logits.size(1)
    expanded = index.view(-1, 1).expand(-1, h)
    max_per = logits.new_full((num_nodes, h), -torch.inf)
    max_per.scatter_reduce_(0, expanded, logits, reduce="amax", include_self=True)
    stable = logits - max_per[index]
    exp = torch.exp(stable)
    denom = logits.new_zeros((num_nodes, h))
    denom.index_add_(0, index, exp)
    out = exp / denom[index].clamp_min(1e-12)
    return out.squeeze(-1) if original_dim == 1 else out


def one_hot(y: Tensor, num_classes: int, dtype: torch.dtype = torch.float32) -> Tensor:
    return F.one_hot(y.long(), num_classes=num_classes).to(dtype=dtype, device=y.device)


def normalize_probs(p: Tensor, eps: float = 1e-12) -> Tensor:
    p = torch.nan_to_num(p, nan=0.0, posinf=1.0, neginf=0.0).clamp_min(eps)
    return p / p.sum(dim=-1, keepdim=True).clamp_min(eps)


def metric_name(data_id: int) -> str:
    return "roc_auc" if int(data_id) == 1 else "accuracy"


@torch.no_grad()
def score_metric(scores: Tensor, y: Tensor, mask: Tensor, data_id: int) -> float:
    mask = mask.bool()
    if mask.sum().item() == 0:
        return float("nan")
    if int(data_id) == 1:
        masked = scores[mask]
        if masked.dim() == 2 and masked.size(1) == 2:
            pred_score = (masked[:, 1] - masked[:, 0]).detach().cpu().numpy()
        elif masked.dim() == 2 and masked.size(1) == 1:
            pred_score = masked[:, 0].detach().cpu().numpy()
        else:
            pred_score = masked.reshape(-1).detach().cpu().numpy()
        target = y[mask].detach().cpu().numpy()
        if np.unique(target).size < 2:
            return float("nan")
        return float(roc_auc_score(target, pred_score))
    pred = scores.argmax(dim=-1)
    return float((pred[mask] == y[mask]).float().mean().item())


def scipy_csr_from_edges(edge_index: Tensor, num_nodes: int, values: Optional[np.ndarray] = None) -> sp.csr_matrix:
    ei = edge_index.detach().cpu().numpy()
    if values is None:
        values = np.ones(ei.shape[1], dtype=np.float64)
    return sp.coo_matrix((values, (ei[0], ei[1])), shape=(num_nodes, num_nodes)).tocsr()


def scipy_to_torch_edges(matrix: sp.spmatrix, device: Optional[torch.device] = None,
                         dtype: torch.dtype = torch.float32) -> Tuple[Tensor, Tensor]:
    coo = matrix.tocoo()
    edge_index = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long)
    edge_weight = torch.tensor(coo.data, dtype=dtype)
    if device is not None:
        edge_index = edge_index.to(device)
        edge_weight = edge_weight.to(device)
    return edge_index, edge_weight


# -----------------------------------------------------------------------------
# Dataset loading: intentionally follows the supplied main code mapping
# -----------------------------------------------------------------------------

@dataclass
class GraphData:
    data_id: int
    name: str
    split_idx: int
    num_splits: int
    x: Tensor
    y: Tensor
    edge_index: Tensor
    train_mask: Tensor
    val_mask: Tensor
    test_mask: Tensor
    num_nodes: int
    num_features: int
    num_classes: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to(self, device: torch.device) -> "GraphData":
        return GraphData(
            data_id=self.data_id,
            name=self.name,
            split_idx=self.split_idx,
            num_splits=self.num_splits,
            x=self.x.to(device),
            y=self.y.to(device),
            edge_index=self.edge_index.to(device),
            train_mask=self.train_mask.to(device),
            val_mask=self.val_mask.to(device),
            test_mask=self.test_mask.to(device),
            num_nodes=self.num_nodes,
            num_features=self.num_features,
            num_classes=self.num_classes,
            metadata=dict(self.metadata),
        )


class FilteredWikipediaDataset:
    """Official Yandex duplicate-filtered directed Chameleon/Squirrel arrays."""

    def __init__(self, root: str, name: str):
        name = name.lower()
        if name not in ("chameleon", "squirrel"):
            raise ValueError(f"unsupported filtered Wikipedia dataset: {name}")
        root_path = Path(root)
        root_path.mkdir(parents=True, exist_ok=True)
        filename = f"{name}_filtered_directed.npz"
        path = root_path / filename
        if not path.exists():
            url = (
                "https://raw.githubusercontent.com/yandex-research/heterophilous-graphs/main/data/"
                + filename
            )
            print(f"[download] {url} -> {path}")
            urllib.request.urlretrieve(url, path)
        with np.load(path, allow_pickle=False) as arrays:
            self.x = torch.from_numpy(arrays["node_features"]).float()
            self.y = torch.from_numpy(arrays["node_labels"]).long().view(-1)
            self.edge_index = torch.from_numpy(arrays["edges"]).long().t().contiguous()
            self.train_mask = torch.from_numpy(arrays["train_masks"]).bool()
            self.val_mask = torch.from_numpy(arrays["val_masks"]).bool()
            self.test_mask = torch.from_numpy(arrays["test_masks"]).bool()
        if self.train_mask.dim() == 2 and self.train_mask.size(0) != self.x.size(0):
            self.train_mask = self.train_mask.t().contiguous()
            self.val_mask = self.val_mask.t().contiguous()
            self.test_mask = self.test_mask.t().contiguous()
        expected = {"chameleon": 890, "squirrel": 2223}
        if self.x.size(0) != expected[name]:
            raise ValueError(f"{filename}: expected {expected[name]} nodes, got {self.x.size(0)}")
        self.num_node_features = int(self.x.size(1))
        self.num_classes = int(self.y.max().item()) + 1
        self.source_filename = filename
        self.name = name


def _import_pyg_datasets():
    try:
        from torch_geometric.datasets import HeterophilousGraphDataset, Actor, WebKB
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "torch-geometric is needed for dataset loading. Install a build matching your PyTorch, "
            "for example: pip install torch-geometric"
        ) from exc
    return HeterophilousGraphDataset, Actor, WebKB


def _select_mask(mask: Tensor, split_idx: int, num_nodes: int) -> Tuple[Tensor, int]:
    if mask.dim() == 1:
        return mask.bool(), 1
    if mask.size(0) != num_nodes and mask.size(1) == num_nodes:
        mask = mask.t().contiguous()
    num_splits = int(mask.size(1))
    if not 0 <= split_idx < num_splits:
        raise ValueError(f"split_idx={split_idx} outside [0,{num_splits})")
    return mask[:, split_idx].bool(), num_splits


def load_graph(data_id: int, split_idx: int = 0, root: str = "/tmp/garc_baselines") -> GraphData:
    """Load exactly the supplied id mapping, then apply the manuscript benchmark graph protocol."""
    data_id = int(data_id)
    HeterophilousGraphDataset, Actor, WebKB = _import_pyg_datasets()
    root_path = Path(root)
    if data_id == 0:
        dataset = HeterophilousGraphDataset(root=str(root_path / "RomanEmpire"), name="Roman-empire")
        data = dataset[0]
        name = "RomanEmpire"
    elif data_id == 1:
        dataset = HeterophilousGraphDataset(root=str(root_path / "Minesweeper"), name="Minesweeper")
        data = dataset[0]
        name = "Minesweeper"
    elif data_id == 2:
        dataset = HeterophilousGraphDataset(root=str(root_path / "AmazonRatings"), name="Amazon-ratings")
        data = dataset[0]
        name = "AmazonRatings"
    elif data_id == 3:
        dataset = FilteredWikipediaDataset(str(root_path / "ChameleonFilteredDirected"), "chameleon")
        data = dataset
        name = "ChameleonFiltered"
    elif data_id == 4:
        dataset = FilteredWikipediaDataset(str(root_path / "SquirrelFilteredDirected"), "squirrel")
        data = dataset
        name = "SquirrelFiltered"
    elif data_id == 5:
        dataset = Actor(root=str(root_path / "Actor"))
        data = dataset[0]
        name = "Actor"
    elif data_id == 6:
        dataset = WebKB(root=str(root_path / "Cornell"), name="Cornell")
        data = dataset[0]
        name = "Cornell"
    elif data_id == 7:
        dataset = WebKB(root=str(root_path / "Texas"), name="Texas")
        data = dataset[0]
        name = "Texas"
    else:
        dataset = WebKB(root=str(root_path / "Wisconsin"), name="Wisconsin")
        data = dataset[0]
        name = "Wisconsin"
        data_id = 8

    x = sanitize_features(data.x)
    y = data.y.long().view(-1)
    edge_index = data.edge_index.long().contiguous()
    num_nodes = int(x.size(0))
    train_mask, n1 = _select_mask(data.train_mask, split_idx, num_nodes)
    val_mask, n2 = _select_mask(data.val_mask, split_idx, num_nodes)
    test_mask, n3 = _select_mask(data.test_mask, split_idx, num_nodes)
    num_splits = max(n1, n2, n3)

    # The paper benchmark path is undirected/bidirectional and self-looped.
    edge_index = to_undirected_edges(edge_index, num_nodes)
    edge_index = add_remaining_self_loops(edge_index, num_nodes)
    num_classes = int(getattr(dataset, "num_classes", int(y.max().item()) + 1))
    num_features = int(x.size(1))
    metadata = {
        "source_filename": getattr(dataset, "source_filename", None),
        "benchmark_protocol": "bidirectional+self_loops",
        "metric": metric_name(data_id),
    }
    return GraphData(
        data_id=data_id,
        name=name,
        split_idx=int(split_idx),
        num_splits=num_splits,
        x=x,
        y=y,
        edge_index=edge_index,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        num_nodes=num_nodes,
        num_features=num_features,
        num_classes=num_classes,
        metadata=metadata,
    )


def synthetic_graph(seed: int = 0) -> GraphData:
    set_seed(seed)
    n, f, c = 36, 10, 3
    x = torch.randn(n, f)
    y = torch.arange(n) % c
    src = torch.randint(0, n, (140,))
    dst = torch.randint(0, n, (140,))
    edge = add_remaining_self_loops(to_undirected_edges(torch.stack([src, dst]), n), n)
    perm = torch.randperm(n)
    train = torch.zeros(n, dtype=torch.bool); train[perm[:18]] = True
    val = torch.zeros(n, dtype=torch.bool); val[perm[18:27]] = True
    test = ~(train | val)
    return GraphData(8, "Synthetic", 0, 1, x, y, edge, train, val, test, n, f, c, {"metric": "accuracy"})


# -----------------------------------------------------------------------------
# Common sparse layers
# -----------------------------------------------------------------------------

class SparseGCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, bias: bool = True):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=bias)

    def forward(self, x: Tensor, edge_index: Tensor, edge_weight: Tensor) -> Tensor:
        return propagate(self.linear(x), edge_index, edge_weight)


class SparseGATLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, heads: int = 1, concat: bool = True,
                 dropout: float = 0.0, negative_slope: float = 0.2, bias: bool = True):
        super().__init__()
        if concat and out_dim % heads != 0:
            raise ValueError(f"out_dim={out_dim} must be divisible by heads={heads}")
        self.heads = int(heads)
        self.concat = bool(concat)
        self.head_dim = out_dim // heads if concat else out_dim
        self.output_dim = out_dim if concat else out_dim
        self.linear = nn.Linear(in_dim, self.heads * self.head_dim, bias=False)
        self.att_src = nn.Parameter(torch.empty(self.heads, self.head_dim))
        self.att_dst = nn.Parameter(torch.empty(self.heads, self.head_dim))
        self.dropout = float(dropout)
        self.negative_slope = float(negative_slope)
        self.bias = nn.Parameter(torch.zeros(self.output_dim)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        n = x.size(0)
        z = self.linear(x).view(n, self.heads, self.head_dim)
        src, dst = edge_index
        logits = (z[src] * self.att_src).sum(-1) + (z[dst] * self.att_dst).sum(-1)
        logits = F.leaky_relu(logits, self.negative_slope)
        alpha = segment_softmax(logits, dst, n)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        msg = z[src] * alpha.unsqueeze(-1)
        out = z.new_zeros((n, self.heads, self.head_dim))
        out.index_add_(0, dst, msg)
        if self.concat:
            out = out.reshape(n, self.heads * self.head_dim)
        else:
            out = out.mean(dim=1)
        if self.bias is not None:
            out = out + self.bias
        return out


class MeanSAGELayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin_self = nn.Linear(in_dim, out_dim)
        self.lin_neigh = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        neigh = propagate(x, edge_index, reduce="mean")
        return self.lin_self(x) + self.lin_neigh(neigh)


class GINLayer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.eps = nn.Parameter(torch.tensor(0.0))
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        agg = propagate(x, edge_index)
        return self.mlp((1.0 + self.eps) * x + agg)


class ChebLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, k: int = 5):
        super().__init__()
        self.k = int(k)
        self.weights = nn.Parameter(torch.empty(self.k + 1, in_dim, out_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        nn.init.xavier_uniform_(self.weights)

    def forward(self, x: Tensor, edge_index: Tensor, edge_weight: Tensor) -> Tensor:
        # Chebyshev recurrence on normalized adjacency, equivalent up to the common
        # rescaling used by localized Cheb filters.
        t0 = x
        out = t0 @ self.weights[0]
        if self.k == 0:
            return out + self.bias
        t1 = propagate(x, edge_index, edge_weight)
        out = out + t1 @ self.weights[1]
        for i in range(2, self.k + 1):
            t2 = 2.0 * propagate(t1, edge_index, edge_weight) - t0
            out = out + t2 @ self.weights[i]
            t0, t1 = t1, t2
        return out + self.bias


# -----------------------------------------------------------------------------
# Baseline models: MLP, GCN, GAT, GCNII, H2GCN
# -----------------------------------------------------------------------------

class MLPNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int, classes: int, dropout: float = 0.5, layers: int = 2):
        super().__init__()
        layers = max(1, int(layers))
        dims = [in_dim] + ([hidden] * (layers - 1)) + [classes]
        self.layers = nn.ModuleList([nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])])
        self.dropout = float(dropout)

    def forward(self, graph: GraphData) -> Tensor:
        h = graph.x
        for layer in self.layers[:-1]:
            h = F.dropout(h, p=self.dropout, training=self.training)
            h = F.relu(layer(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.layers[-1](h)


class TunedMPNN(nn.Module):
    """Architecture used by the tunedGNN GCN/GAT baselines."""

    def __init__(self, graph: GraphData, hidden: int, classes: int, local_layers: int,
                 dropout: float, kind: str, pre_linear: bool = False, residual: bool = False,
                 norm: str = "none", heads: int = 1, jk: bool = False):
        super().__init__()
        self.dropout = float(dropout)
        self.pre_linear = bool(pre_linear)
        self.residual = bool(residual)
        self.norm_kind = norm
        self.kind = kind
        self.jk = bool(jk)
        self.input_linear = nn.Linear(graph.num_features, hidden)
        self.convs = nn.ModuleList()
        self.res_lins = nn.ModuleList()
        self.norms = nn.ModuleList()
        in_dim = hidden if pre_linear else graph.num_features
        for _ in range(int(local_layers)):
            if kind == "gcn":
                conv = SparseGCNLayer(in_dim, hidden, bias=True)
            elif kind == "gat":
                conv = SparseGATLayer(in_dim, hidden, heads=heads, concat=True, dropout=dropout, bias=False)
            else:
                raise ValueError(kind)
            self.convs.append(conv)
            self.res_lins.append(nn.Linear(in_dim, hidden))
            if norm == "bn":
                self.norms.append(nn.BatchNorm1d(hidden))
            elif norm == "ln":
                self.norms.append(nn.LayerNorm(hidden))
            else:
                self.norms.append(nn.Identity())
            in_dim = hidden
        self.classifier = nn.Linear(hidden, classes)

    def forward(self, graph: GraphData) -> Tensor:
        x = graph.x
        if self.pre_linear:
            x = self.input_linear(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        edge_index, edge_weight = gcn_norm(graph.edge_index, graph.num_nodes, x.dtype, add_loops=False)
        x_final = None
        for conv, res_lin, norm in zip(self.convs, self.res_lins, self.norms):
            if self.kind == "gcn":
                h = conv(x, edge_index, edge_weight)
            else:
                h = conv(x, edge_index)
            if self.residual:
                h = h + res_lin(x)
            h = norm(h)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            x = h
            x_final = h if x_final is None or not self.jk else x_final + h
        return self.classifier(x if x_final is None else x_final)


class GCNIIConv(nn.Module):
    def __init__(self, dim: int, variant: bool = False):
        super().__init__()
        self.variant = variant
        self.weight = nn.Parameter(torch.empty(dim * (2 if variant else 1), dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: Tensor, h0: Tensor, edge_index: Tensor, edge_weight: Tensor,
                alpha: float, lam: float, layer_idx: int) -> Tensor:
        theta = math.log(lam / float(layer_idx) + 1.0)
        hi = propagate(x, edge_index, edge_weight)
        if self.variant:
            support = torch.cat([hi, h0], dim=1)
            residual = (1.0 - alpha) * hi + alpha * h0
        else:
            support = (1.0 - alpha) * hi + alpha * h0
            residual = support
        return theta * (support @ self.weight) + (1.0 - theta) * residual


class GCNIIModel(nn.Module):
    def __init__(self, graph: GraphData, hidden: int = 64, classes: Optional[int] = None,
                 layers: int = 64, dropout: float = 0.6, alpha: float = 0.1, lam: float = 0.5):
        super().__init__()
        classes = graph.num_classes if classes is None else classes
        self.dropout = float(dropout)
        self.alpha = float(alpha)
        self.lam = float(lam)
        self.lin_in = nn.Linear(graph.num_features, hidden)
        self.convs = nn.ModuleList([GCNIIConv(hidden) for _ in range(int(layers))])
        self.lin_out = nn.Linear(hidden, classes)

    def forward(self, graph: GraphData) -> Tensor:
        edge_index, edge_weight = gcn_norm(graph.edge_index, graph.num_nodes, graph.x.dtype, add_loops=False)
        x = F.dropout(graph.x, p=self.dropout, training=self.training)
        h0 = F.relu(self.lin_in(x))
        h = h0
        for idx, conv in enumerate(self.convs, start=1):
            h = F.dropout(h, p=self.dropout, training=self.training)
            h = F.relu(conv(h, h0, edge_index, edge_weight, self.alpha, self.lam, idx))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin_out(h)


def strict_hop_edges(graph: GraphData, max_hop: int = 2) -> List[Tuple[Tensor, Tensor]]:
    base = remove_self_loops(graph.edge_index).detach().cpu()
    a = scipy_csr_from_edges(base, graph.num_nodes)
    a.data[:] = 1.0
    a = ((a + a.T) > 0).astype(np.float64).tocsr()
    a.setdiag(0); a.eliminate_zeros()
    seen = sp.eye(graph.num_nodes, format="csr") + a
    current = a.copy()
    outputs: List[Tuple[Tensor, Tensor]] = []
    for hop in range(1, max_hop + 1):
        if hop == 1:
            strict = a.copy()
        else:
            current = current @ a
            current.data[:] = 1.0
            strict = current - current.multiply(seen > 0)
            strict.data = np.where(strict.data > 0, 1.0, 0.0)
            strict.eliminate_zeros()
            seen = ((seen + strict) > 0).astype(np.float64).tocsr()
        rowsum = np.asarray(strict.sum(1)).reshape(-1)
        inv = np.zeros_like(rowsum)
        nz = rowsum > 0
        inv[nz] = 1.0 / rowsum[nz]
        normed = sp.diags(inv) @ strict
        # scipy row i,col j means aggregate j into i -> edge j->i.
        coo = normed.tocoo()
        ei = torch.tensor(np.vstack([coo.col, coo.row]), dtype=torch.long)
        ew = torch.tensor(coo.data, dtype=torch.float32)
        outputs.append((ei, ew))
    return outputs


class H2GCNModel(nn.Module):
    def __init__(self, graph: GraphData, hidden: int = 64, layers: int = 2, dropout: float = 0.5):
        super().__init__()
        self.hidden = int(hidden)
        self.depth = int(layers)
        self.dropout = float(dropout)
        hops = strict_hop_edges(graph, 2)
        self.register_buffer("hop1_edge", hops[0][0])
        self.register_buffer("hop1_weight", hops[0][1])
        self.register_buffer("hop2_edge", hops[1][0])
        self.register_buffer("hop2_weight", hops[1][1])
        self.embed = nn.Linear(graph.num_features, hidden)
        final_dim = hidden * (2 ** (self.depth + 1) - 1)
        self.classifier = nn.Linear(final_dim, graph.num_classes)

    def forward(self, graph: GraphData) -> Tensor:
        x = row_normalize_features(graph.x)
        h = F.relu(self.embed(x))
        h = F.dropout(h, p=self.dropout, training=self.training)
        representations = [h]
        current = h
        for _ in range(self.depth):
            h1 = propagate(current, self.hop1_edge, self.hop1_weight)
            h2 = propagate(current, self.hop2_edge, self.hop2_weight)
            current = torch.cat([h1, h2], dim=-1)
            representations.append(current)
        z = torch.cat(representations, dim=-1)
        z = F.dropout(z, p=self.dropout, training=self.training)
        return self.classifier(z)

# -----------------------------------------------------------------------------
# Geom-GCN, GPRGNN, FAGCN, ACM-GCN, GloGNN, GBK-GNN
# -----------------------------------------------------------------------------


def build_geom_relations(graph: GraphData, bins: int = 8, random_state: int = 0) -> Tuple[Tensor, Tensor]:
    """Rebuild Geom-GCN relation labels when the official relation files are unavailable."""
    edge = remove_self_loops(graph.edge_index).detach().cpu()
    a = scipy_csr_from_edges(edge, graph.num_nodes)
    a.data[:] = 1.0
    a = ((a + a.T) > 0).astype(np.float64).tocsr()
    deg = np.asarray(a.sum(1)).reshape(-1)
    inv = np.zeros_like(deg)
    nz = deg > 0
    inv[nz] = 1.0 / np.sqrt(deg[nz])
    normalized = sp.diags(inv) @ a @ sp.diags(inv)
    try:
        emb = TruncatedSVD(n_components=2, random_state=random_state, n_iter=7).fit_transform(normalized)
    except Exception:
        rng = np.random.default_rng(random_state)
        emb = rng.standard_normal((graph.num_nodes, 2))
    ei_np = edge.numpy()
    delta = emb[ei_np[1]] - emb[ei_np[0]]
    angles = np.mod(np.arctan2(delta[:, 1], delta[:, 0]), 2.0 * np.pi)
    rel = np.floor(angles / (2.0 * np.pi / bins)).astype(np.int64)
    loops = torch.arange(graph.num_nodes, dtype=torch.long)
    full_edge = torch.cat([edge, torch.stack([loops, loops], dim=0)], dim=1)
    full_rel = torch.cat([torch.from_numpy(rel), torch.full((graph.num_nodes,), bins, dtype=torch.long)])
    return full_edge, full_rel


class GeomRelationLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_relations: int, merge: str = "cat"):
        super().__init__()
        self.merge = merge
        self.num_relations = int(num_relations)
        self.transforms = nn.ModuleList([nn.Linear(in_dim, out_dim, bias=False) for _ in range(num_relations)])
        self.bias = nn.Parameter(torch.zeros(out_dim * num_relations if merge == "cat" else out_dim))

    def forward(self, x: Tensor, edge_index: Tensor, relation: Tensor) -> Tensor:
        src_all, dst_all = edge_index
        n = x.size(0)
        deg = x.new_zeros(n)
        deg.index_add_(0, dst_all, torch.ones(dst_all.numel(), dtype=x.dtype, device=x.device))
        inv = deg.clamp_min(1.0).pow(-0.5)
        outs: List[Tensor] = []
        for rid, transform in enumerate(self.transforms):
            mask = relation == rid
            z = transform(x)
            if mask.any():
                src, dst = src_all[mask], dst_all[mask]
                w = inv[src] * inv[dst]
                out = z.new_zeros((n, z.size(1)))
                out.index_add_(0, dst, z[src] * w.unsqueeze(-1))
            else:
                out = z.new_zeros((n, z.size(1)))
            outs.append(out)
        if self.merge == "cat":
            result = torch.cat(outs, dim=-1)
        elif self.merge == "mean":
            result = torch.stack(outs, dim=0).mean(dim=0)
        else:
            raise ValueError(self.merge)
        return result + self.bias


class GeomGCNModel(nn.Module):
    def __init__(self, graph: GraphData, hidden_per_relation: int = 16, dropout: float = 0.5,
                 bins: int = 8, seed: int = 0):
        super().__init__()
        edge, rel = build_geom_relations(graph, bins=bins, random_state=seed)
        self.register_buffer("relation_edge", edge)
        self.register_buffer("relation_id", rel)
        relations = bins + 1
        self.layer1 = GeomRelationLayer(graph.num_features, hidden_per_relation, relations, merge="cat")
        self.layer2 = GeomRelationLayer(hidden_per_relation * relations, graph.num_classes, relations, merge="mean")
        self.dropout = float(dropout)

    def forward(self, graph: GraphData) -> Tensor:
        h = row_normalize_features(graph.x)
        h = F.relu(self.layer1(h, self.relation_edge, self.relation_id))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.layer2(h, self.relation_edge, self.relation_id)


class GPRPropagation(nn.Module):
    def __init__(self, k: int = 10, alpha: float = 0.1, init: str = "PPR"):
        super().__init__()
        self.k = int(k)
        if init.upper() == "PPR":
            coeff = alpha * (1.0 - alpha) ** np.arange(self.k + 1)
            coeff[-1] = (1.0 - alpha) ** self.k
        elif init.upper() == "SGC":
            coeff = np.zeros(self.k + 1); coeff[-1] = 1.0
        elif init.upper() == "NPPR":
            coeff = alpha ** np.arange(self.k + 1)
            coeff = coeff / np.abs(coeff).sum()
        else:
            bound = math.sqrt(3.0 / (self.k + 1))
            coeff = np.random.uniform(-bound, bound, self.k + 1)
            coeff = coeff / np.abs(coeff).sum()
        self.temp = nn.Parameter(torch.tensor(coeff, dtype=torch.float32))

    def forward(self, x: Tensor, edge_index: Tensor, edge_weight: Tensor) -> Tensor:
        out = self.temp[0].to(x.dtype) * x
        h = x
        for k in range(self.k):
            h = propagate(h, edge_index, edge_weight)
            out = out + self.temp[k + 1].to(x.dtype) * h
        return out


class GPRGNNModel(nn.Module):
    def __init__(self, graph: GraphData, hidden: int = 64, dropout: float = 0.5,
                 dprate: float = 0.5, k: int = 10, alpha: float = 0.1):
        super().__init__()
        self.lin1 = nn.Linear(graph.num_features, hidden)
        self.lin2 = nn.Linear(hidden, graph.num_classes)
        self.prop = GPRPropagation(k=k, alpha=alpha, init="PPR")
        self.dropout = float(dropout)
        self.dprate = float(dprate)

    def forward(self, graph: GraphData) -> Tensor:
        edge, weight = gcn_norm(graph.edge_index, graph.num_nodes, graph.x.dtype, add_loops=False)
        x = F.dropout(graph.x, p=self.dropout, training=self.training)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lin2(x)
        x = F.dropout(x, p=self.dprate, training=self.training)
        return self.prop(x, edge, weight)

    def optimizer_groups(self, config: "TrainConfig") -> List[Dict[str, Any]]:
        return [
            {"params": self.lin1.parameters(), "lr": config.lr, "weight_decay": config.weight_decay},
            {"params": self.lin2.parameters(), "lr": config.lr, "weight_decay": config.weight_decay},
            {"params": self.prop.parameters(), "lr": config.lr, "weight_decay": 0.0},
        ]


class FALayer(nn.Module):
    def __init__(self, hidden: int, dropout: float):
        super().__init__()
        self.gate = nn.Linear(2 * hidden, 1)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_normal_(self.gate.weight, gain=1.414)

    def forward(self, h: Tensor, edge_index: Tensor, num_nodes: int) -> Tensor:
        row, col = edge_index
        degree = h.new_zeros(num_nodes)
        degree.index_add_(0, row, torch.ones(row.numel(), device=h.device, dtype=h.dtype))
        inv = degree.clamp_min(1.0).pow(-0.5)
        g = torch.tanh(self.gate(torch.cat([h[row], h[col]], dim=-1))).squeeze(-1)
        norm = self.dropout(g * inv[row] * inv[col])
        out = h.new_zeros(h.shape)
        out.index_add_(0, col, h[row] * norm.unsqueeze(-1))
        return out


class FAGCNModel(nn.Module):
    def __init__(self, graph: GraphData, hidden: int = 64, dropout: float = 0.5,
                 eps: float = 0.1, layers: int = 2):
        super().__init__()
        self.t1 = nn.Linear(graph.num_features, hidden)
        self.t2 = nn.Linear(hidden, graph.num_classes)
        self.layers = nn.ModuleList([FALayer(hidden, dropout) for _ in range(int(layers))])
        self.dropout = float(dropout)
        self.eps = float(eps)
        nn.init.xavier_normal_(self.t1.weight, gain=1.414)
        nn.init.xavier_normal_(self.t2.weight, gain=1.414)

    def forward(self, graph: GraphData) -> Tensor:
        h = F.dropout(graph.x, p=self.dropout, training=self.training)
        h = F.relu(self.t1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        raw = h
        for layer in self.layers:
            h = layer(h, graph.edge_index, graph.num_nodes)
            h = self.eps * raw + h
        return self.t2(h)


class ACMGraphConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, use_layer_norm: bool = False):
        super().__init__()
        self.weight_low = nn.Parameter(torch.empty(in_dim, out_dim))
        self.weight_high = nn.Parameter(torch.empty(in_dim, out_dim))
        self.weight_mlp = nn.Parameter(torch.empty(in_dim, out_dim))
        self.att_low = nn.Parameter(torch.empty(out_dim, 1))
        self.att_high = nn.Parameter(torch.empty(out_dim, 1))
        self.att_mlp = nn.Parameter(torch.empty(out_dim, 1))
        self.att_vec = nn.Parameter(torch.empty(3, 3))
        self.norm_low = nn.LayerNorm(out_dim) if use_layer_norm else nn.Identity()
        self.norm_high = nn.LayerNorm(out_dim) if use_layer_norm else nn.Identity()
        self.norm_mlp = nn.LayerNorm(out_dim) if use_layer_norm else nn.Identity()
        self.reset_parameters()

    def reset_parameters(self) -> None:
        std = 1.0 / math.sqrt(self.weight_mlp.size(1))
        for p in (self.weight_low, self.weight_high, self.weight_mlp):
            nn.init.uniform_(p, -std, std)
        for p in (self.att_low, self.att_high, self.att_mlp, self.att_vec):
            nn.init.uniform_(p, -std, std)

    def forward(self, x: Tensor, edge_index: Tensor, row_weight: Tensor) -> Tensor:
        low_raw = x @ self.weight_low
        high_raw = x @ self.weight_high
        mlp_raw = x @ self.weight_mlp
        low = F.relu(propagate(low_raw, edge_index, row_weight))
        high = F.relu(high_raw - propagate(high_raw, edge_index, row_weight))
        mlp = F.relu(mlp_raw)
        low_n, high_n, mlp_n = self.norm_low(low), self.norm_high(high), self.norm_mlp(mlp)
        features = torch.cat([low_n @ self.att_low, high_n @ self.att_high, mlp_n @ self.att_mlp], dim=1)
        att = torch.softmax(torch.sigmoid(features) @ self.att_vec / 3.0, dim=1)
        return 3.0 * (att[:, 0:1] * low + att[:, 1:2] * high + att[:, 2:3] * mlp)


class ACMGCNModel(nn.Module):
    def __init__(self, graph: GraphData, hidden: int = 64, dropout: float = 0.5,
                 use_layer_norm: bool = False):
        super().__init__()
        self.conv1 = ACMGraphConv(graph.num_features, hidden, use_layer_norm)
        self.conv2 = ACMGraphConv(hidden, graph.num_classes, use_layer_norm)
        self.dropout = float(dropout)

    def forward(self, graph: GraphData) -> Tensor:
        x = row_normalize_features(graph.x)
        w = row_norm(graph.edge_index, graph.num_nodes, x.dtype, by="dst")
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv1(x, graph.edge_index, w)
        x = F.dropout(F.relu(x), p=self.dropout, training=self.training)
        return self.conv2(x, graph.edge_index, w)


class GloGNNModel(nn.Module):
    """Direct port of the default MLP_NORM path (dead dense-z calculation omitted)."""

    def __init__(self, graph: GraphData, hidden: int = 16, dropout: float = 0.5,
                 alpha: float = 0.1, beta: float = 0.1, gamma: float = 0.2,
                 delta: float = 1.0, norm_layers: int = 2, orders: int = 2):
        super().__init__()
        self.fc1 = nn.Linear(graph.num_features, hidden)
        self.fc2 = nn.Linear(hidden, graph.num_classes)
        self.fc3 = nn.Linear(graph.num_nodes, hidden)
        self.dropout = float(dropout)
        self.alpha = float(alpha); self.beta = float(beta); self.gamma = float(gamma); self.delta = float(delta)
        self.norm_layers = int(norm_layers); self.orders = int(orders)
        self.orders_weight = nn.Parameter(torch.ones(orders, 1) / max(1, orders))
        self.orders_weight_matrix = nn.Parameter(torch.empty(graph.num_classes, orders))
        self.orders_weight_matrix2 = nn.Parameter(torch.empty(orders, orders))
        self.diag_weight = nn.Parameter(torch.ones(graph.num_classes, 1) / graph.num_classes)
        nn.init.kaiming_normal_(self.orders_weight_matrix, mode="fan_out")
        nn.init.kaiming_normal_(self.orders_weight_matrix2, mode="fan_out")

    def _order_func3(self, x: Tensor, res: Tensor, edge_index: Tensor, edge_weight: Tensor) -> Tensor:
        orders_para = torch.relu(x @ self.orders_weight_matrix) @ self.orders_weight_matrix2
        orders_para = orders_para.t()
        tmp = propagate(res, edge_index, edge_weight)
        total = orders_para[0].unsqueeze(1) * tmp
        for i in range(1, self.orders):
            tmp = propagate(tmp, edge_index, edge_weight)
            total = total + orders_para[i].unsqueeze(1) * tmp
        return total

    def _norm_func2(self, x: Tensor, h0: Tensor, edge_index: Tensor, edge_weight: Tensor) -> Tensor:
        coe = 1.0 / (self.alpha + self.beta)
        coe1 = 1.0 - self.gamma
        coe2 = 1.0 / coe1
        gram = x.t() @ x
        eye = torch.eye(x.size(1), device=x.device, dtype=x.dtype)
        inv = torch.linalg.inv(coe2 * coe2 * eye + coe * gram)
        res = inv @ gram
        res = (coe1 * coe * x - coe1 * coe * coe * (x @ res)) * self.diag_weight.t().to(x.dtype)
        tmp = self.diag_weight.to(x.dtype) * (x.t() @ res)
        sum_orders = self._order_func3(x, res, edge_index, edge_weight)
        # The official source computes an O(N^2) matrix z after this line but never uses it.
        return coe1 * (x @ tmp) + self.beta * sum_orders - self.gamma * coe1 * (h0 @ tmp) + self.gamma * h0

    def forward(self, graph: GraphData) -> Tensor:
        dtype = self.fc1.weight.dtype
        x = row_normalize_features(graph.x).to(dtype)
        x_x = self.fc1(x)
        if self.delta != 1.0:
            # Only reachable for non-default ablations; constructing dense adjacency is expensive.
            adj_dense = x.new_zeros((graph.num_nodes, graph.num_nodes))
            adj_dense[graph.edge_index[0], graph.edge_index[1]] = 1.0
            x_a = self.fc3(adj_dense)
            h = F.relu(self.delta * x_x + (1.0 - self.delta) * x_a)
        else:
            h = F.relu(x_x)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.fc2(h)
        h0 = h
        edge, weight = gcn_norm(graph.edge_index, graph.num_nodes, h.dtype, add_loops=False)
        # Official preprocessing uses row-normalized A+I, not symmetric GCN weights.
        weight = row_norm(edge, graph.num_nodes, h.dtype, by="dst")
        for _ in range(self.norm_layers):
            h = self._norm_func2(h, h0, edge, weight)
        return h


class GBKConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, negative_slope: float = 0.2):
        super().__init__()
        self.gate_linear = nn.Linear(in_dim, out_dim, bias=False)
        self.att_l = nn.Parameter(torch.empty(1, out_dim))
        self.att_r = nn.Parameter(torch.empty(1, out_dim))
        self.weight_p = nn.Parameter(torch.empty(in_dim, out_dim))
        self.weight_n = nn.Parameter(torch.empty(in_dim, out_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.negative_slope = float(negative_slope)
        self.last_sigma: Optional[Tensor] = None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for p in (self.gate_linear.weight, self.att_l, self.att_r, self.weight_p, self.weight_n):
            nn.init.xavier_uniform_(p)
        nn.init.zeros_(self.bias)

    def forward(self, x: Tensor, edge_index: Tensor, edge_weight: Tensor) -> Tensor:
        z = self.gate_linear(x)
        sigma_l = (z * self.att_l).sum(dim=-1)
        sigma_r = (z * self.att_r).sum(dim=-1)
        x_p, x_n = x @ self.weight_p, x @ self.weight_n
        src, dst = edge_index
        sigma = torch.sigmoid(F.leaky_relu(sigma_l[src] + sigma_r[dst], self.negative_slope))
        self.last_sigma = sigma
        msg = edge_weight.unsqueeze(-1) * (
            x_p[src] * sigma.unsqueeze(-1) + x_n[dst] * (1.0 - sigma).unsqueeze(-1)
        )
        out = x_p.new_zeros((x.size(0), x_p.size(1)))
        out.index_add_(0, dst, msg)
        return out + self.bias


class GBKGNNModel(nn.Module):
    def __init__(self, graph: GraphData, hidden: int = 16, dropout: float = 0.5, lamda: float = 1.84):
        super().__init__()
        self.conv1 = GBKConv(graph.num_features, hidden)
        self.conv2 = GBKConv(hidden, graph.num_classes)
        self.dropout = float(dropout)
        self.lamda = float(lamda)

    def forward(self, graph: GraphData) -> Tensor:
        edge, weight = gcn_norm(graph.edge_index, graph.num_nodes, graph.x.dtype, add_loops=False)
        x = F.relu(self.conv1(graph.x, edge, weight))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge, weight)

    def extra_loss(self, graph: GraphData, logits: Tensor, epoch: int) -> Tensor:
        del logits, epoch
        src, dst = graph.edge_index
        train_edge = graph.train_mask[src] & graph.train_mask[dst]
        if not train_edge.any():
            return graph.x.new_tensor(0.0)
        target = (graph.y[src] == graph.y[dst]).long()[train_edge]
        losses = []
        for conv in (self.conv1, self.conv2):
            if conv.last_sigma is None:
                continue
            sigma = conv.last_sigma[train_edge].clamp(1e-7, 1.0 - 1e-7)
            two_class = torch.stack([1.0 - sigma, sigma], dim=1)
            losses.append(F.nll_loss(two_class.log(), target))
        return self.lamda * torch.stack(losses).sum() if losses else graph.x.new_tensor(0.0)

# -----------------------------------------------------------------------------
# Auto-HeG compact official-search-space port
# -----------------------------------------------------------------------------

class AutoOperation(nn.Module):
    def __init__(self, name: str, hidden: int):
        super().__init__()
        self.name = name
        if name == "gcn":
            self.op = SparseGCNLayer(hidden, hidden)
        elif name == "gat":
            self.op = SparseGATLayer(hidden, hidden, heads=1, concat=True, dropout=0.5)
        elif name == "sage":
            self.op = MeanSAGELayer(hidden, hidden)
        elif name == "gin":
            self.op = GINLayer(hidden)
        elif name == "fagcn":
            self.op = FALayer(hidden, 0.5)
        elif name == "gcnii":
            self.op = GCNIIConv(hidden)
        elif name == "cheb":
            self.op = ChebLayer(hidden, hidden, k=5)
        elif name == "gprgnn":
            self.op = GPRPropagation(k=2, alpha=1.0, init="PPR")
        elif name in ("appnp", "sgc"):
            self.op = nn.Identity()
        else:
            raise ValueError(f"unsupported Auto-HeG op: {name}")

    def forward(self, x: Tensor, x0: Tensor, edge_index: Tensor, layer_idx: int) -> Tensor:
        edge, weight = gcn_norm(edge_index, x.size(0), x.dtype, add_loops=True)
        if self.name == "gcn":
            return self.op(x, edge, weight)
        if self.name == "gat":
            return self.op(x, edge)
        if self.name in ("sage", "gin"):
            return self.op(x, edge)
        if self.name == "fagcn":
            return self.op(x, edge, x.size(0)) + 0.1 * x0
        if self.name == "gcnii":
            return self.op(x, x0, edge, weight, alpha=0.5, lam=0.5, layer_idx=layer_idx + 1)
        if self.name == "cheb":
            return self.op(x, edge, weight)
        if self.name == "gprgnn":
            return self.op(x, edge, weight)
        if self.name == "appnp":
            h = x
            for _ in range(2):
                h = 0.5 * propagate(h, edge, weight) + 0.5 * x
            return h
        if self.name == "sgc":
            return propagate(x, edge, weight)
        raise RuntimeError(self.name)


def autoheg_mixhop_edges(graph: GraphData, layers: int = 3) -> List[Tensor]:
    cache_key = f"autoheg_mixhop_{layers}"
    cached = graph.metadata.get(cache_key)
    if cached is not None:
        return cached
    hops = strict_hop_edges(graph, max_hop=layers)
    out = []
    for edge, _ in hops:
        out.append(add_remaining_self_loops(edge, graph.num_nodes))
    while len(out) < layers:
        out.append(graph.edge_index.detach().cpu())
    graph.metadata[cache_key] = out
    return out


AUTOHEG_GENOTYPES: Tuple[str, ...] = (
    "gcn||fagcn||gprgnn||skip||skip||skip||l_concat",
    "fagcn||gcnii||gprgnn||skip||skip||skip||l_concat",
    "gat||sage||gcn||skip||skip||skip||l_max",
    "gin||gcn||fagcn||skip||none||skip||l_concat",
    "appnp||gprgnn||gcnii||skip||skip||skip||l_max",
    "cheb||fagcn||sage||skip||skip||skip||l_concat",
    "sgc||gcn||gat||skip||skip||skip||l_max",
    "gprgnn||fagcn||gin||skip||skip||skip||l_concat",
)


class AutoHeGModel(nn.Module):
    def __init__(self, graph: GraphData, genotype: str, hidden: int = 64, layers: int = 3,
                 in_dropout: float = 0.5, out_dropout: float = 0.5):
        super().__init__()
        self.genotype = genotype
        self.layers_count = int(layers)
        self.in_dropout = float(in_dropout)
        self.out_dropout = float(out_dropout)
        parts = genotype.split("||")
        if len(parts) != 2 * layers + 1:
            raise ValueError(f"invalid Auto-HeG genotype: {genotype}")
        self.op_names = parts[:layers]
        self.skip_names = parts[layers:2 * layers]
        self.layer_agg = parts[-1]
        self.lin_in = nn.Linear(graph.num_features, hidden)
        self.ops = nn.ModuleList([AutoOperation(name, hidden) for name in self.op_names])
        mixhop = autoheg_mixhop_edges(graph, layers)
        for i, edge in enumerate(mixhop):
            self.register_buffer(f"mixhop_{i}", edge)
        if self.layer_agg == "l_concat":
            self.agg_proj = nn.Linear(hidden * layers, hidden)
        else:
            self.agg_proj = nn.Linear(hidden, hidden)
        self.classifier = nn.Linear(hidden, graph.num_classes)

    def forward(self, graph: GraphData) -> Tensor:
        x = self.lin_in(graph.x)
        x = F.dropout(x, p=self.in_dropout, training=self.training)
        x0 = x
        kept: List[Tensor] = []
        for i, (op, skip_name) in enumerate(zip(self.ops, self.skip_names)):
            edge = getattr(self, f"mixhop_{i}")
            x = F.relu(op(x, x0, edge, i))
            x = F.dropout(x, p=self.in_dropout, training=self.training)
            kept.append(x if skip_name == "skip" else torch.zeros_like(x))
        if all(name == "none" for name in self.skip_names):
            kept[-1] = x
        if self.layer_agg == "l_concat":
            h = self.agg_proj(torch.cat(kept, dim=-1))
        elif self.layer_agg == "l_max":
            h = self.agg_proj(torch.stack(kept, dim=1).max(dim=1).values)
        else:
            h = self.agg_proj(torch.stack(kept, dim=1).mean(dim=1))
        h = F.dropout(F.relu(h), p=self.out_dropout, training=self.training)
        return self.classifier(h)


# -----------------------------------------------------------------------------
# PCNet official Poisson-Charlier propagation
# -----------------------------------------------------------------------------

PCNET_PARAMS: Dict[int, Dict[str, float]] = {
    3: dict(conv_layer=6, n_poly=4, alpha=0.5, a=2.0, b=1.8, c=0.35,
            dpb1=0.8, dpt1=0.05, dpb2=0.9, lr1=0.1, lr2=0.05, lr3=0.005,
            wd1=0.001, wd2=0.0005, wd3=0.001, early_stop=200),
    4: dict(conv_layer=5, n_poly=4, alpha=0.5, a=1.7, b=1.8, c=0.45,
            dpb1=0.85, dpt1=0.0, dpb2=0.0, lr1=0.1, lr2=0.1, lr3=0.005,
            wd1=5e-5, wd2=5e-6, wd3=5e-5, early_stop=300),
    5: dict(conv_layer=6, n_poly=6, alpha=2.0, a=0.0, b=1.0, c=0.75,
            dpb1=0.0, dpt1=0.0, dpb2=0.85, lr1=0.1, lr2=0.1, lr3=0.05,
            wd1=0.005, wd2=5e-6, wd3=0.001, early_stop=300),
    6: dict(conv_layer=4, n_poly=4, alpha=0.5, a=3.7, b=8.3, c=0.65,
            dpb1=0.05, dpt1=0.15, dpb2=0.8, lr1=0.05, lr2=0.005, lr3=0.005,
            wd1=0.002, wd2=0.005, wd3=0.0001, early_stop=200),
    7: dict(conv_layer=4, n_poly=5, alpha=2.0, a=0.0, b=1.3, c=0.8,
            dpb1=0.1, dpt1=0.15, dpb2=0.7, lr1=0.01, lr2=0.01, lr3=0.01,
            wd1=0.002, wd2=5e-5, wd3=5e-6, early_stop=300),
    8: dict(conv_layer=5, n_poly=4, alpha=0.5, a=1.6, b=7.3, c=0.8,
            dpb1=0.0, dpt1=0.05, dpb2=0.7, lr1=0.05, lr2=0.05, lr3=0.005,
            wd1=0.001, wd2=0.0001, wd3=0.0001, early_stop=300),
}


def charlier_values(max_degree: int, x: int, lam: float) -> List[float]:
    vals = [1.0]
    if max_degree <= 1:
        return vals
    vals.append(float(x) - lam)
    for n in range(2, max_degree):
        vals.append((float(x) - n - lam + 1.0) * vals[-1] - (n - 1.0) * lam * vals[-2])
    return vals


class PCPropagation(nn.Module):
    def __init__(self, conv_layer: int, n_poly: int, alpha: float, a: float, b: float, c: float):
        super().__init__()
        self.k = int(conv_layer)
        self.n_poly = int(n_poly)
        self.a, self.b, self.c = float(a), float(b), float(c)
        self.temp = nn.Parameter(torch.full((self.k + 1,), float(alpha)))

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        n = x.size(0)
        loops = torch.arange(n, device=x.device)
        # Official PCpro.py calls add_self_loops twice (not add_remaining_self_loops).
        edge0 = torch.cat([edge_index, torch.stack([loops, loops])], dim=1)
        row, col = edge0
        one = x.new_ones(row.numel())
        deg1 = x.new_zeros(n); deg1.index_add_(0, row, one)
        deg2 = x.new_zeros(n); deg2.index_add_(0, col, one)
        norm = deg1.clamp_min(1.0).pow(-self.c)[row] * deg2.clamp_min(1.0).pow(-self.c)[col]
        edge1 = torch.cat([edge0, torch.stack([loops, loops])], dim=1)
        norm1 = torch.cat([-norm, x.new_full((n,), self.b)])
        powers = [x]
        h = x
        for _ in range(self.n_poly):
            h = propagate(-h, edge1, norm1)
            powers.append(h)
        out = self.temp[0].to(x.dtype) * x
        for i in range(1, self.k + 1):
            coeffs = charlier_values(self.n_poly, i, self.a)
            basis = x.new_zeros(x.shape)
            for j in range(self.n_poly):
                basis = basis + (coeffs[j] / math.factorial(j)) * powers[j]
            out = out + self.temp[i].to(x.dtype) * basis
        return out


class PCNetModel(nn.Module):
    def __init__(self, graph: GraphData, params: Mapping[str, float]):
        super().__init__()
        self.params_cfg = dict(params)
        self.lin1 = nn.Linear(graph.num_features, 64)
        self.lin2 = nn.Linear(64, graph.num_classes)
        self.prop = PCPropagation(
            int(params["conv_layer"]), int(params["n_poly"]), float(params["alpha"]),
            float(params["a"]), float(params["b"]), float(params["c"]),
        )
        self.dropout1 = float(params["dpb1"])
        self.dropout2 = float(params["dpb2"])
        self.dprate = float(params["dpt1"])

    def forward(self, graph: GraphData) -> Tensor:
        x = F.dropout(graph.x, p=self.dropout1, training=self.training)
        x = self.lin1(x)
        # Official non-Penn94 PCNet1 path intentionally has no ReLU here.
        x = F.dropout(x, p=self.dropout2, training=self.training)
        x = self.lin2(x)
        x = F.dropout(x, p=self.dprate, training=self.training)
        return self.prop(x, graph.edge_index)

    def optimizer_groups(self, config: "TrainConfig") -> List[Dict[str, Any]]:
        p = self.params_cfg
        return [
            {"params": self.lin1.parameters(), "lr": float(p["lr1"]), "weight_decay": float(p["wd1"])},
            {"params": self.lin2.parameters(), "lr": float(p["lr3"]), "weight_decay": float(p["wd3"])},
            {"params": self.prop.parameters(), "lr": float(p["lr2"]), "weight_decay": float(p["wd2"])},
        ]


# -----------------------------------------------------------------------------
# TFE-GNN manuscript-description reconstruction
# -----------------------------------------------------------------------------

class TFEGNNModel(nn.Module):
    """Learned fusion of identity, low-pass, and high-pass graph filters."""

    def __init__(self, graph: GraphData, hidden: int = 64, dropout: float = 0.5):
        super().__init__()
        self.encoder = nn.Linear(graph.num_features, hidden)
        self.channel_maps = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(3)])
        self.gate = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.ReLU(), nn.Linear(hidden, 3))
        self.classifier = nn.Linear(hidden, graph.num_classes)
        self.dropout = float(dropout)

    def forward(self, graph: GraphData) -> Tensor:
        edge, weight = gcn_norm(graph.edge_index, graph.num_nodes, graph.x.dtype, add_loops=False)
        z = F.relu(self.encoder(F.dropout(graph.x, p=self.dropout, training=self.training)))
        low1 = propagate(z, edge, weight)
        low2 = propagate(low1, edge, weight)
        channels = [z, 0.5 * (low1 + low2), z - low1]
        transformed = [F.relu(layer(h)) for layer, h in zip(self.channel_maps, channels)]
        gate = torch.softmax(self.gate(torch.cat(transformed, dim=-1)), dim=-1)
        fused = sum(gate[:, i:i+1] * transformed[i] for i in range(3))
        fused = F.dropout(fused, p=self.dropout, training=self.training)
        return self.classifier(fused)


# -----------------------------------------------------------------------------
# CGNN: commute-time precomputation and message passing
# -----------------------------------------------------------------------------


def _stationary_distribution(p: sp.csr_matrix, max_iter: int = 10000, tol: float = 1e-13) -> np.ndarray:
    n = p.shape[0]
    pi = np.full(n, 1.0 / n, dtype=np.float64)
    for _ in range(max_iter):
        new = np.asarray(p.T @ pi).reshape(-1)
        new = np.maximum(new, 1e-300)
        new /= new.sum()
        if np.linalg.norm(new - pi, ord=1) < tol:
            return new
        pi = new
    return pi


def cgnn_proximity(graph: GraphData, rank: int = 5, random_state: int = 0) -> Tuple[Tensor, Tensor, Tensor]:
    x = graph.x.detach().cpu().numpy().astype(np.float64, copy=False)
    edge_original = graph.edge_index.detach().cpu()
    n = graph.num_nodes
    anchor = x.mean(axis=0)
    denom = np.linalg.norm(x, axis=1) * max(np.linalg.norm(anchor), 1e-12)
    similarity = (x @ anchor) / np.maximum(denom, 1e-12)
    order = np.argsort(similarity)
    chain_src = np.concatenate([order[:-1], order[1:]])
    chain_dst = np.concatenate([order[1:], order[:-1]])
    loops = np.arange(n)
    extra = torch.tensor(np.vstack([np.concatenate([chain_src, loops]), np.concatenate([chain_dst, loops])]), dtype=torch.long)
    rewired = coalesce_edge_index(torch.cat([edge_original, extra], dim=1), n)
    src = rewired[0].numpy(); dst = rewired[1].numpy()
    outdeg = np.bincount(src, minlength=n).astype(np.float64)
    transition_weight = 1.0 / np.maximum(outdeg[src], 1.0)
    p = sp.coo_matrix((transition_weight, (src, dst)), shape=(n, n)).tocsr()
    pi = _stationary_distribution(p)

    # T = B diag(P_ij) B^T, expanded without materializing B.
    rows = np.concatenate([src, dst, src, dst])
    cols = np.concatenate([src, dst, dst, src])
    vals = np.concatenate([transition_weight, transition_weight, -transition_weight, -transition_weight])
    t = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    weighted_t = sp.diags(pi) @ t
    q = max(1, min(int(rank), n - 1))
    try:
        u, s, vt = randomized_svd(weighted_t, n_components=q, n_iter=7, random_state=random_state)
    except Exception:
        # Dense fallback is only intended for tiny/self-test graphs.
        dense = weighted_t.toarray()
        u0, s0, vt0 = np.linalg.svd(dense, full_matrices=False)
        u, s, vt = u0[:, :q], s0[:q], vt0[:q]
    inv_s = 1.0 / np.maximum(s, 1e-12)
    left = u * inv_s.reshape(1, -1)
    right = vt.T
    diag = np.sum(left * right, axis=1)

    e = edge_original.numpy()
    u_idx, v_idx = e[0], e[1]
    t_uv = np.sum(left[u_idx] * right[v_idx], axis=1)
    t_vu = np.sum(left[v_idx] * right[u_idx], axis=1)
    sqrt_pi = np.sqrt(np.maximum(pi[u_idx] * pi[v_idx], 1e-300))
    commute = diag[v_idx] / np.maximum(pi[v_idx], 1e-300) + diag[u_idx] / np.maximum(pi[u_idx], 1e-300)
    commute -= (t_uv + t_vu) / sqrt_pi
    commute = np.nan_to_num(commute, nan=50.0, posinf=50.0, neginf=0.0)
    commute = np.clip(commute, 0.0, 50.0)
    prox = np.exp(-commute)

    src_t, dst_t = edge_original
    prox_t = torch.tensor(prox, dtype=torch.float32)
    out_max = torch.zeros(n, dtype=torch.float32)
    in_max = torch.zeros(n, dtype=torch.float32)
    out_max.scatter_reduce_(0, src_t, prox_t, reduce="amax", include_self=True)
    in_max.scatter_reduce_(0, dst_t, prox_t, reduce="amax", include_self=True)
    out_weight = prox_t / out_max[src_t].clamp_min(1e-12)
    in_weight = prox_t / in_max[dst_t].clamp_min(1e-12)
    return edge_original, in_weight, out_weight


class CGNNLayer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.in_transform = nn.Linear(hidden, hidden, bias=False)
        self.out_transform = nn.Linear(hidden, hidden, bias=False)

    def forward(self, h: Tensor, edge_index: Tensor, in_weight: Tensor, out_weight: Tensor) -> Tensor:
        src, dst = edge_index
        in_msg = self.in_transform(h)[src] * in_weight.to(h.dtype).unsqueeze(-1)
        m_in = h.new_zeros(h.shape); m_in.index_add_(0, dst, in_msg)
        in_deg = h.new_zeros(h.size(0)); in_deg.index_add_(0, dst, torch.ones(dst.numel(), dtype=h.dtype, device=h.device))
        m_in = m_in / in_deg.clamp_min(1.0).unsqueeze(-1)

        # For an original outgoing edge i->j, aggregate transformed h_j back to central i.
        out_msg = self.out_transform(h)[dst] * out_weight.to(h.dtype).unsqueeze(-1)
        m_out = h.new_zeros(h.shape); m_out.index_add_(0, src, out_msg)
        out_deg = h.new_zeros(h.size(0)); out_deg.index_add_(0, src, torch.ones(src.numel(), dtype=h.dtype, device=h.device))
        m_out = m_out / out_deg.clamp_min(1.0).unsqueeze(-1)
        return (h + m_in + m_out) / 3.0


class CGNNModel(nn.Module):
    def __init__(self, graph: GraphData, hidden: int = 64, layers: int = 2,
                 dropout: float = 0.5, rank: int = 5, seed: int = 0):
        super().__init__()
        edge, in_w, out_w = cgnn_proximity(graph, rank=rank, random_state=seed)
        self.register_buffer("commute_edge", edge)
        self.register_buffer("commute_in_weight", in_w)
        self.register_buffer("commute_out_weight", out_w)
        self.encoder = nn.Linear(graph.num_features, hidden)
        self.layers = nn.ModuleList([CGNNLayer(hidden) for _ in range(int(layers))])
        self.mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, graph.num_classes))
        self.dropout = float(dropout)

    def forward(self, graph: GraphData) -> Tensor:
        h = F.relu(self.encoder(graph.x))
        for layer in self.layers:
            h = F.relu(layer(h, self.commute_edge, self.commute_in_weight, self.commute_out_weight))
            h = F.dropout(h, p=self.dropout, training=self.training)
        return self.mlp(h)


# -----------------------------------------------------------------------------
# L2DGCN paper-equation port
# -----------------------------------------------------------------------------

class L2DGCNModel(nn.Module):
    def __init__(self, graph: GraphData, hidden: int = 64, steps: int = 10,
                 alpha: float = 0.1, beta: float = 0.1, beta_w: float = 0.2,
                 knn_p: int = 10, mu: float = 0.9, pseudo_weight: float = 1.0,
                 contrast_weight: float = 0.1, temperature: float = 0.5,
                 refresh_interval: int = 10):
        super().__init__()
        self.w1 = nn.Linear(graph.num_features, hidden)
        self.w2 = nn.Linear(hidden, graph.num_classes)
        self.steps = int(steps)
        self.alpha = float(alpha); self.beta = float(beta); self.beta_w = float(beta_w)
        self.knn_p = int(knn_p); self.mu = float(mu)
        self.pseudo_weight = float(pseudo_weight); self.contrast_weight = float(contrast_weight)
        self.temperature = float(temperature); self.refresh_interval = int(refresh_interval)
        self.register_buffer("enhanced_edge", graph.edge_index.detach().clone())
        self.register_buffer("enhanced_weight", row_norm(graph.edge_index, graph.num_nodes, graph.x.dtype, by="dst"))
        self.teacher_probs: Optional[Tensor] = None
        self.last_hidden: Optional[Tensor] = None
        self.last_student_probs: Optional[Tensor] = None

    @torch.no_grad()
    def _enhance_graph(self, graph: GraphData, representation: Tensor) -> None:
        base = remove_self_loops(graph.edge_index).detach().cpu()
        src, dst = base
        deg = torch.zeros(graph.num_nodes)
        deg.index_add_(0, src, torch.ones(src.numel()))
        m = max(1, min(graph.num_nodes, int(round((1.0 - self.beta_w) * graph.num_nodes))))
        selected_idx = torch.topk(deg, k=m, largest=True).indices
        selected = torch.zeros(graph.num_nodes, dtype=torch.bool); selected[selected_idx] = True
        keep = selected[src] | selected[dst]
        kept_edge = base[:, keep]
        unselected = torch.nonzero(~selected, as_tuple=False).view(-1).numpy()
        added: List[np.ndarray] = []
        if unselected.size > 1 and self.knn_p > 0:
            rep = representation.detach().cpu().float().numpy()[unselected]
            neighbors = min(self.knn_p + 1, unselected.size)
            nn_index = NearestNeighbors(n_neighbors=neighbors, metric="cosine", algorithm="brute")
            nn_index.fit(rep)
            _, indices = nn_index.kneighbors(rep)
            for row_i, local_neighbors in enumerate(indices):
                i = int(unselected[row_i])
                for local_j in local_neighbors[1:]:
                    j = int(unselected[int(local_j)])
                    added.append(np.array([[i, j], [j, i]], dtype=np.int64).T)
        if added:
            new_edges = torch.from_numpy(np.concatenate(added, axis=1)).long()
            enhanced = torch.cat([kept_edge, new_edges], dim=1)
        else:
            enhanced = kept_edge
        enhanced = add_remaining_self_loops(to_undirected_edges(enhanced, graph.num_nodes), graph.num_nodes)
        self.enhanced_edge = enhanced.to(graph.x.device)
        self.enhanced_weight = row_norm(self.enhanced_edge, graph.num_nodes, graph.x.dtype, by="dst")

    @torch.no_grad()
    def _teacher(self, graph: GraphData) -> Tensor:
        y0 = torch.zeros(graph.num_nodes, graph.num_classes, device=graph.x.device, dtype=graph.x.dtype)
        y0[graph.train_mask] = one_hot(graph.y[graph.train_mask], graph.num_classes, graph.x.dtype)
        h = y0
        for _ in range(self.steps):
            h = (1.0 - self.alpha) * propagate(h, self.enhanced_edge, self.enhanced_weight) + self.alpha * y0
        return normalize_probs(h)

    @torch.no_grad()
    def on_epoch_start(self, graph: GraphData, epoch: int) -> None:
        if epoch == 1 or (self.refresh_interval > 0 and epoch % self.refresh_interval == 0):
            representation = self.last_hidden if self.last_hidden is not None else graph.x
            self._enhance_graph(graph, representation)
            self.teacher_probs = self._teacher(graph)

    def _propagate_restart(self, x: Tensor) -> Tensor:
        h0 = x
        h = x
        for _ in range(self.steps):
            h = (1.0 - self.beta) * propagate(h, self.enhanced_edge, self.enhanced_weight) + self.beta * h0
        return h

    def forward(self, graph: GraphData) -> Tensor:
        x_prop = self._propagate_restart(graph.x)
        hidden = F.relu(self.w1(x_prop))
        logits = self.w2(hidden)
        y0 = self.w2(F.relu(self.w1(graph.x)))
        y_prop = self._propagate_restart(y0)
        self.last_hidden = hidden
        self.last_student_probs = torch.softmax(y_prop, dim=-1)
        return logits

    def extra_loss(self, graph: GraphData, logits: Tensor, epoch: int) -> Tensor:
        del epoch
        if self.teacher_probs is None or self.last_student_probs is None or self.last_hidden is None:
            return logits.new_tensor(0.0)
        student_conf, student_pred = self.last_student_probs.max(dim=-1)
        teacher_pred = self.teacher_probs.argmax(dim=-1)
        pseudo_mask = (~graph.train_mask) & (student_conf >= self.mu)
        extra = logits.new_tensor(0.0)
        if pseudo_mask.any():
            extra = extra + self.pseudo_weight * F.cross_entropy(logits[pseudo_mask], teacher_pred[pseudo_mask])
        reliable = graph.train_mask | pseudo_mask
        if reliable.sum().item() > 1:
            labels = graph.y.clone()
            labels[pseudo_mask] = teacher_pred[pseudo_mask]
            z = F.normalize(self.last_hidden[reliable], p=2, dim=-1)
            rel_y = labels[reliable]
            prototypes = []
            valid_classes = []
            for c in range(graph.num_classes):
                mask = rel_y == c
                if mask.any():
                    prototypes.append(F.normalize(z[mask].mean(dim=0, keepdim=True), p=2, dim=-1).squeeze(0))
                    valid_classes.append(c)
            if len(prototypes) >= 2:
                proto = torch.stack(prototypes)
                target_map = {c: i for i, c in enumerate(valid_classes)}
                target = torch.tensor([target_map[int(v)] for v in rel_y.tolist()], device=z.device)
                contrast_logits = z @ proto.t() / max(self.temperature, 1e-6)
                extra = extra + self.contrast_weight * F.cross_entropy(contrast_logits, target)
        return extra


# -----------------------------------------------------------------------------
# GESC official complex-valued SIC architecture
# -----------------------------------------------------------------------------


def complex_nan_to_num(x: Tensor) -> Tensor:
    if torch.is_complex(x):
        real = torch.view_as_real(x)
        real = torch.nan_to_num(real, nan=0.0, posinf=0.0, neginf=0.0)
        return torch.view_as_complex(real)
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def complex_norm(x: Tensor, dim: int = -1, keepdim: bool = False, eps: float = 1e-12) -> Tensor:
    return torch.sqrt(torch.clamp((x.real.square() + x.imag.square()).sum(dim=dim, keepdim=keepdim), min=eps))


class ComplexLinear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_dim, in_dim, dtype=torch.cfloat))
        self.bias = nn.Parameter(torch.zeros(out_dim, dtype=torch.cfloat)) if bias else None
        scale = 1.0 / math.sqrt(max(1, in_dim))
        with torch.no_grad():
            self.weight.real.uniform_(-scale, scale)
            self.weight.imag.uniform_(-scale, scale)

    def forward(self, x: Tensor) -> Tensor:
        out = x @ self.weight.t()
        return out + self.bias if self.bias is not None else out


class ComplexModReLU(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = float(eps)

    def forward(self, z: Tensor) -> Tensor:
        mag = torch.abs(z)
        return complex_nan_to_num(F.relu(mag + self.bias) * (z / (mag + self.eps)))


class ComplexNodeNorm(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)

    def forward(self, x: Tensor) -> Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        centered = x - mean
        var = (centered.real.square() + centered.imag.square()).mean(dim=-1, keepdim=True)
        return complex_nan_to_num(centered / (torch.sqrt(var.clamp_min(0.0)) + self.eps))


class GESCLayer(nn.Module):
    def __init__(self, dim: int, heads: int = 4, gamma: float = 0.1,
                 attn_dropout: float = 0.2, activation: bool = True,
                 eps: float = 1e-6, attn_lambda: float = 1.0):
        super().__init__()
        self.dim = int(dim); self.heads = int(heads); self.attn_dropout = float(attn_dropout)
        self.eps = float(eps); self.attn_lambda = float(attn_lambda)
        self.w = nn.ModuleList([ComplexLinear(dim, dim, bias=False) for _ in range(heads)])
        self.q = nn.ModuleList([ComplexLinear(dim, dim, bias=False) for _ in range(heads)])
        self.sign_c = nn.Parameter(torch.ones(heads))
        self.sign_d = nn.Parameter(torch.zeros(heads))
        self.res_gate_a = nn.Parameter(torch.zeros(heads, 3))
        self.log_gamma = nn.Parameter(torch.full((heads,), math.log(max(gamma, 1e-12))))
        self.norm = ComplexNodeNorm(eps)
        self.act = ComplexModReLU(dim, eps) if activation else nn.Identity()

    def forward(self, h: Tensor, edge_index: Tensor, sic_strength: float,
                edge_phase: Optional[Tensor]) -> Tensor:
        src, dst = edge_index
        n = h.size(0)
        h_src, h_dst = h[src], h[dst]
        denom = (h_dst.real.square() + h_dst.imag.square()).sum(dim=1, keepdim=True) + self.eps
        total = torch.zeros((n, self.dim), dtype=torch.cfloat, device=h.device)
        lam = min(1.0, max(0.0, self.attn_lambda))
        if edge_phase is not None:
            transport_phase = torch.polar(torch.ones_like(edge_phase), edge_phase).unsqueeze(-1).to(torch.cfloat)
        else:
            transport_phase = None
        for m in range(self.heads):
            transported = self.w[m](h_src)
            if transport_phase is not None:
                transported = transported * transport_phase
            transported = complex_nan_to_num(transported)
            projection_coeff = (torch.conj(h_dst) * transported).sum(dim=1, keepdim=True) / denom
            residual = complex_nan_to_num(transported - sic_strength * h_dst * projection_coeff)
            qh = complex_nan_to_num(self.q[m](h_dst))
            inner = complex_nan_to_num((torch.conj(qh) * residual).sum(dim=1))
            rho = torch.real(inner / (complex_norm(qh, 1) * complex_norm(residual, 1) + self.eps))
            xi = torch.sigmoid(self.sign_c[m] * rho + self.sign_d[m])
            signed_residual = complex_nan_to_num(xi.unsqueeze(-1).to(torch.cfloat) * residual)
            gate_features = torch.stack([
                torch.log1p(complex_norm(signed_residual, 1)),
                torch.log1p(complex_norm(transported, 1)),
                torch.log1p(torch.abs(inner)),
            ], dim=-1)
            g = torch.sigmoid((gate_features * self.res_gate_a[m]).sum(dim=-1))
            mixed = complex_nan_to_num(g.unsqueeze(-1).to(torch.cfloat) * signed_residual +
                                       (1.0 - g).unsqueeze(-1).to(torch.cfloat) * transported)
            aligned = complex_nan_to_num((torch.conj(qh) * mixed).sum(dim=1))
            norm_align = torch.real(aligned / (complex_norm(qh, 1) * complex_norm(mixed, 1) + self.eps))
            gamma_m = torch.exp(self.log_gamma[m])
            attention_logits = gamma_m * (lam * torch.abs(aligned) / math.sqrt(self.dim) + (1.0 - lam) * norm_align)
            alpha = segment_softmax(torch.nan_to_num(attention_logits), dst, n)
            alpha = F.dropout(alpha, p=self.attn_dropout, training=self.training)
            msg = complex_nan_to_num(alpha.unsqueeze(-1).to(torch.cfloat) * mixed)
            total.index_add_(0, dst, msg)
        return self.act(self.norm(complex_nan_to_num(h + total)))


class GESCModel(nn.Module):
    def __init__(self, graph: GraphData, hidden: int = 64, heads: int = 4,
                 gamma: float = 0.1, attn_dropout: float = 0.2, feat_dropout: float = 0.5,
                 layers: int = 2, sic_first: float = 1.5, alpha_skip: float = 0.1,
                 jk: str = "concat", consistency_weight: float = 0.1,
                 consistency_temp: float = 2.0, warmup: int = 50,
                 dropedge_rate: float = 0.0, use_edge_transport: bool = True,
                 use_postprocess: bool = True):
        super().__init__()
        self.encoder = ComplexLinear(graph.num_features, hidden, bias=True)
        self.layers = nn.ModuleList([
            GESCLayer(hidden, heads, gamma, attn_dropout, activation=i < layers - 1)
            for i in range(layers)
        ])
        self.sic_values = [float(sic_first)] + [0.0] * (layers - 1)
        self.alpha_skip = float(alpha_skip); self.jk = jk; self.feat_dropout = float(feat_dropout)
        self.consistency_weight = float(consistency_weight); self.consistency_temp = float(consistency_temp)
        self.warmup = int(warmup); self.dropedge_rate = float(dropedge_rate)
        self.use_postprocess = bool(use_postprocess)
        self.edge_phase = nn.Parameter(torch.zeros(graph.edge_index.size(1))) if use_edge_transport else None
        cls_dim = hidden * 2 * (layers if jk == "concat" else 1)
        self.cls_norm = nn.LayerNorm(cls_dim)
        self.cls_drop = nn.Dropout(0.5)
        self.classifier = nn.Linear(cls_dim, graph.num_classes)

    def _forward(self, graph: GraphData, edge_index: Tensor, edge_mask: Optional[Tensor] = None) -> Tensor:
        x = F.dropout(graph.x, p=self.feat_dropout, training=self.training).to(torch.cfloat)
        h = self.encoder(x)
        h0 = h.detach()
        states = []
        phase = None
        if self.edge_phase is not None:
            phase = self.edge_phase if edge_mask is None else self.edge_phase[edge_mask]
        for layer, sic in zip(self.layers, self.sic_values):
            h_new = layer(h, edge_index, sic, phase)
            h = (1.0 - self.alpha_skip) * h_new + self.alpha_skip * h0
            states.append(h)
        h_out = torch.cat(states, dim=-1) if self.jk == "concat" else torch.stack(states, dim=0).mean(dim=0)
        real = torch.view_as_real(h_out).reshape(h_out.size(0), -1)
        return self.classifier(self.cls_drop(self.cls_norm(real)))

    def forward(self, graph: GraphData) -> Tensor:
        return self._forward(graph, graph.edge_index)

    def training_loss(self, graph: GraphData, epoch: int) -> Tuple[Tensor, Tensor]:
        edge1, mask1 = dropedge_with_mask(graph.edge_index, self.dropedge_rate, True)
        edge2, mask2 = dropedge_with_mask(graph.edge_index, self.dropedge_rate, True)
        logits1 = self._forward(graph, edge1, mask1)
        logits2 = self._forward(graph, edge2, mask2)
        ce = F.cross_entropy(logits1[graph.train_mask], graph.y[graph.train_mask])
        t = max(self.consistency_temp, 1e-6)
        p1 = torch.softmax(logits1 / t, dim=-1)
        p2 = torch.softmax(logits2.detach() / t, dim=-1)
        m = 0.5 * (p1 + p2)
        js = 0.5 * (F.kl_div((p1 + 1e-12).log(), m, reduction="batchmean") +
                    F.kl_div((p2 + 1e-12).log(), m, reduction="batchmean")) * (t * t)
        loss = ce + self.consistency_weight * js
        if epoch <= self.warmup:
            loss = loss * (epoch / max(1, self.warmup))
        return loss, logits1

    @torch.no_grad()
    def postprocess(self, logits: Tensor, graph: GraphData) -> Tensor:
        if not self.use_postprocess:
            return logits
        edge = graph.edge_index
        weight = row_norm(edge, graph.num_nodes, logits.dtype, by="dst")
        probs = torch.softmax(logits, dim=-1)
        labels = one_hot(graph.y, graph.num_classes, logits.dtype)
        residual0 = torch.zeros_like(probs)
        residual0[graph.train_mask] = labels[graph.train_mask] - probs[graph.train_mask]
        residual = residual0
        for _ in range(50):
            residual = 0.5 * propagate(residual, edge, weight) + 0.5 * residual0
        if graph.train_mask.any():
            src_mag = residual0[graph.train_mask].abs().sum(-1).mean()
            dst_mag = residual[graph.train_mask].abs().sum(-1).mean().clamp_min(1e-12)
            residual = residual * (src_mag / dst_mag).clamp(max=10.0)
        corrected = normalize_probs(probs + residual)
        smooth0 = corrected
        smooth = corrected
        for _ in range(50):
            smooth = 0.2 * smooth0 + 0.8 * propagate(smooth, edge, weight)
            smooth[graph.train_mask] = labels[graph.train_mask]
        smooth = normalize_probs(smooth)
        lp0 = torch.zeros_like(probs); lp0[graph.train_mask] = labels[graph.train_mask]
        lp = lp0
        for _ in range(50):
            lp = 0.9 * propagate(lp, edge, weight) + 0.1 * lp0
        lp = normalize_probs(lp)
        return torch.log(normalize_probs(0.8 * smooth + 0.2 * lp).clamp_min(1e-12))

# -----------------------------------------------------------------------------
# Method configurations and model factory
# -----------------------------------------------------------------------------

@dataclass
class TrainConfig:
    epochs: int = 1000
    patience: int = 200
    lr: float = 0.01
    weight_decay: float = 5e-4
    optimizer: str = "adam"
    scheduler: str = "none"
    hidden: int = 64
    layers: int = 2
    dropout: float = 0.5
    grad_clip: float = 5.0
    eval_every: int = 1
    extras: Dict[str, Any] = field(default_factory=dict)


def model_config(name: str, data_id: int, quick: bool = False,
                 epochs_override: Optional[int] = None,
                 patience_override: Optional[int] = None) -> TrainConfig:
    cfg = TrainConfig()
    if name == "MLP":
        if data_id in (0, 2):
            cfg = TrainConfig(2500, 300, 1e-3, 0.0, hidden=512, layers=3, dropout=0.5)
        elif data_id == 1:
            cfg = TrainConfig(2000, 250, 1e-2, 0.0, hidden=64, layers=3, dropout=0.2)
        else:
            cfg = TrainConfig(1000, 200, 1e-2, 5e-4, hidden=64, layers=2, dropout=0.5)
    elif name in ("GCN", "GAT"):
        table: Dict[Tuple[str, int], Dict[str, Any]] = {
            ("GCN", 0): dict(epochs=2500, lr=1e-3, weight_decay=0.0, hidden=512, layers=9, dropout=0.5, pre_linear=True, residual=True, norm="bn", heads=1),
            ("GAT", 0): dict(epochs=2500, lr=1e-3, weight_decay=0.0, hidden=512, layers=10, dropout=0.3, pre_linear=True, residual=True, norm="bn", heads=1),
            ("GCN", 1): dict(epochs=2000, lr=1e-2, weight_decay=0.0, hidden=64, layers=12, dropout=0.2, pre_linear=False, residual=True, norm="bn", heads=1),
            ("GAT", 1): dict(epochs=2000, lr=1e-2, weight_decay=0.0, hidden=64, layers=15, dropout=0.2, pre_linear=False, residual=True, norm="bn", heads=1),
            ("GCN", 2): dict(epochs=2500, lr=1e-3, weight_decay=0.0, hidden=512, layers=4, dropout=0.5, pre_linear=False, residual=True, norm="bn", heads=1),
            ("GAT", 2): dict(epochs=2500, lr=1e-3, weight_decay=0.0, hidden=512, layers=4, dropout=0.5, pre_linear=False, residual=True, norm="bn", heads=1),
            ("GCN", 3): dict(epochs=1000, lr=5e-3, weight_decay=1e-3, hidden=512, layers=5, dropout=0.2, pre_linear=False, residual=True, norm="bn", heads=1),
            ("GAT", 3): dict(epochs=1000, lr=1e-2, weight_decay=5e-4, hidden=256, layers=2, dropout=0.7, pre_linear=False, residual=True, norm="bn", heads=1),
            ("GCN", 4): dict(epochs=1000, lr=1e-2, weight_decay=5e-4, hidden=256, layers=4, dropout=0.7, pre_linear=False, residual=True, norm="bn", heads=1),
            ("GAT", 4): dict(epochs=1000, lr=5e-3, weight_decay=5e-4, hidden=512, layers=7, dropout=0.5, pre_linear=False, residual=True, norm="bn", heads=1),
        }
        item = table.get((name, data_id), dict(epochs=1000, lr=1e-2, weight_decay=5e-4, hidden=64, layers=2, dropout=0.5, pre_linear=False, residual=False, norm="none", heads=(8 if name == "GAT" else 1)))
        cfg = TrainConfig(item.pop("epochs"), 250, item.pop("lr"), item.pop("weight_decay"),
                          hidden=item.pop("hidden"), layers=item.pop("layers"), dropout=item.pop("dropout"), extras=item)
    elif name == "GCNII":
        cfg = TrainConfig(1000, 200, 1e-2, 5e-4, hidden=64, layers=64, dropout=0.6,
                          extras={"alpha": 0.1, "lam": 0.5})
    elif name == "H2GCN":
        cfg = TrainConfig(1000, 200, 1e-2, 5e-4, hidden=64, layers=2, dropout=0.5)
    elif name == "Geom-GCN":
        cfg = TrainConfig(1000, 200, 1e-2, 5e-4, hidden=16, layers=2, dropout=0.5,
                          extras={"bins": 8})
    elif name == "GPRGNN":
        cfg = TrainConfig(1000, 200, 1e-2, 5e-4, hidden=64, layers=10, dropout=0.5,
                          extras={"dprate": 0.5, "alpha": 0.1})
    elif name == "FAGCN":
        cfg = TrainConfig(1000, 200, 1e-2, 5e-4, hidden=64, layers=2, dropout=0.5,
                          extras={"eps": 0.1})
    elif name == "ACM-GCN":
        cfg = TrainConfig(1000, 200, 1e-2, 5e-4, hidden=64, layers=2, dropout=0.5)
    elif name == "GloGNN":
        cfg = TrainConfig(1000, 40, 1e-2, 5e-4, hidden=16, layers=2, dropout=0.5,
                          extras={"alpha": 0.1, "beta": 0.1, "gamma": 0.2, "delta": 1.0, "orders": 2})
    elif name == "GBK-GNN":
        cfg = TrainConfig(500, 200, 1e-3, 1e-2, hidden=16, layers=2, dropout=0.5,
                          extras={"lamda": 1.84})
    elif name == "Auto-HeG":
        cfg = TrainConfig(1000, 200, 5e-3, 3e-4, hidden=64, layers=3, dropout=0.5)
    elif name == "PCNet":
        p = PCNET_PARAMS.get(data_id, {})
        cfg = TrainConfig(1500, int(p.get("early_stop", 200)), 1e-2, 5e-4,
                          hidden=64, layers=int(p.get("conv_layer", 6)), dropout=0.5)
    elif name == "TFE-GNN":
        cfg = TrainConfig(1000, 200, 1e-2, 5e-4, hidden=64, layers=2, dropout=0.5)
    elif name == "CGNN":
        if data_id == 0:
            cfg = TrainConfig(1000, 200, 1e-2, 5e-4, hidden=64, layers=2, dropout=0.5)
        elif data_id == 3:
            cfg = TrainConfig(1000, 200, 1e-2, 0.0, hidden=128, layers=4, dropout=0.5)
        elif data_id == 4:
            cfg = TrainConfig(1000, 200, 5e-3, 0.0, hidden=128, layers=5, dropout=0.5)
        else:
            cfg = TrainConfig(1000, 200, 1e-2, 5e-4, hidden=64, layers=2, dropout=0.5)
        cfg.extras["rank"] = 5
    elif name == "L2DGCN":
        cfg = TrainConfig(100, 20, 1e-2, 5e-5, hidden=64, layers=10, dropout=0.0,
                          extras={"alpha": 0.1, "beta": 0.1, "beta_w": 0.2, "knn_p": 10,
                                  "mu": 0.9, "pseudo_weight": 1.0, "contrast_weight": 0.1,
                                  "temperature": 0.5, "refresh_interval": 1})
    elif name == "GESC":
        cfg = TrainConfig(1000, 200, 1e-3, 5e-4, optimizer="adamw", scheduler="cosine",
                          hidden=64, layers=2, dropout=0.5,
                          extras={"heads": 4, "gamma": 0.1, "attn_dropout": 0.2,
                                  "sic_first": 1.5, "alpha_skip": 0.1, "consistency_weight": 0.1,
                                  "consistency_temp": 2.0, "warmup": 50, "dropedge_rate": 0.0})
    else:
        raise ValueError(name)

    if quick:
        cfg.epochs = min(cfg.epochs, 25)
        cfg.patience = min(cfg.patience, 8)
        # Keep architecture definitions but make extreme tuned widths manageable for smoke runs.
        cfg.hidden = min(cfg.hidden, 64)
        if name in ("GCN", "GAT", "GCNII"):
            cfg.layers = min(cfg.layers, 4)
        if name == "CGNN":
            cfg.layers = min(cfg.layers, 2)
    if epochs_override is not None and epochs_override > 0:
        cfg.epochs = int(epochs_override)
    if patience_override is not None and patience_override > 0:
        cfg.patience = int(patience_override)
    return cfg


def default_pc_params(data_id: int) -> Dict[str, float]:
    if data_id in PCNET_PARAMS:
        return dict(PCNET_PARAMS[data_id])
    return dict(conv_layer=6, n_poly=6, alpha=1.0, a=1.0, b=1.5, c=0.5,
                dpb1=0.5, dpt1=0.5, dpb2=0.5, lr1=0.01, lr2=0.01, lr3=0.01,
                wd1=5e-4, wd2=0.0, wd3=5e-4, early_stop=200)


def build_model(name: str, graph: GraphData, config: TrainConfig, seed: int,
                args: argparse.Namespace, genotype: Optional[str] = None) -> nn.Module:
    e = config.extras
    if name == "MLP":
        return MLPNet(graph.num_features, config.hidden, graph.num_classes, config.dropout, config.layers)
    if name in ("GCN", "GAT"):
        return TunedMPNN(
            graph, config.hidden, graph.num_classes, config.layers, config.dropout,
            kind=name.lower(), pre_linear=bool(e.get("pre_linear", False)),
            residual=bool(e.get("residual", False)), norm=str(e.get("norm", "none")),
            heads=int(e.get("heads", 1)), jk=bool(e.get("jk", False)),
        )
    if name == "GCNII":
        return GCNIIModel(graph, config.hidden, graph.num_classes, config.layers, config.dropout,
                          alpha=float(e.get("alpha", 0.1)), lam=float(e.get("lam", 0.5)))
    if name == "H2GCN":
        return H2GCNModel(graph, config.hidden, config.layers, config.dropout)
    if name == "Geom-GCN":
        return GeomGCNModel(graph, config.hidden, config.dropout, int(e.get("bins", 8)), seed)
    if name == "GPRGNN":
        return GPRGNNModel(graph, config.hidden, config.dropout, float(e.get("dprate", 0.5)),
                           config.layers, float(e.get("alpha", 0.1)))
    if name == "FAGCN":
        return FAGCNModel(graph, config.hidden, config.dropout, float(e.get("eps", 0.1)), config.layers)
    if name == "ACM-GCN":
        return ACMGCNModel(graph, config.hidden, config.dropout)
    if name == "GloGNN":
        model = GloGNNModel(graph, config.hidden, config.dropout, float(e["alpha"]), float(e["beta"]),
                            float(e["gamma"]), float(e["delta"]), config.layers, int(e["orders"]))
        return model.double()
    if name == "GBK-GNN":
        return GBKGNNModel(graph, config.hidden, config.dropout, float(e.get("lamda", 1.84)))
    if name == "Auto-HeG":
        if genotype is None:
            genotype = AUTOHEG_GENOTYPES[0]
        return AutoHeGModel(graph, genotype, config.hidden, config.layers, config.dropout, config.dropout)
    if name == "PCNet":
        return PCNetModel(graph, default_pc_params(graph.data_id))
    if name == "TFE-GNN":
        return TFEGNNModel(graph, config.hidden, config.dropout)
    if name == "CGNN":
        return CGNNModel(graph, config.hidden, config.layers, config.dropout, int(e.get("rank", 5)), seed)
    if name == "L2DGCN":
        return L2DGCNModel(
            graph, config.hidden, config.layers, float(e["alpha"]), float(e["beta"]), float(e["beta_w"]),
            int(e["knn_p"]), float(e["mu"]), float(e["pseudo_weight"]), float(e["contrast_weight"]),
            float(e["temperature"]), int(e["refresh_interval"]),
        )
    if name == "GESC":
        return GESCModel(
            graph, config.hidden, int(e["heads"]), float(e["gamma"]), float(e["attn_dropout"]),
            config.dropout, config.layers, float(e["sic_first"]), float(e["alpha_skip"]),
            consistency_weight=float(e["consistency_weight"]), consistency_temp=float(e["consistency_temp"]),
            warmup=int(e["warmup"]), dropedge_rate=float(e["dropedge_rate"]), use_edge_transport=True,
            use_postprocess=not bool(args.gesc_no_postprocess),
        )
    raise ValueError(name)


# -----------------------------------------------------------------------------
# Training, validation-only checkpoint selection, and reporting
# -----------------------------------------------------------------------------

@dataclass
class TrainOutcome:
    model: str
    run: int
    seed: int
    split: int
    metric: str
    train: float
    val: float
    test: float
    best_epoch: int
    elapsed_sec: float
    status: str
    source_status: str
    genotype: str = ""
    error: str = ""
    config: Dict[str, Any] = field(default_factory=dict)


def clone_state_cpu(module: nn.Module) -> Dict[str, Tensor]:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def make_optimizer(model: nn.Module, config: TrainConfig) -> torch.optim.Optimizer:
    if hasattr(model, "optimizer_groups"):
        groups = model.optimizer_groups(config)  # type: ignore[attr-defined]
    else:
        groups = [{"params": model.parameters(), "lr": config.lr, "weight_decay": config.weight_decay}]
    if config.optimizer.lower() == "adamw":
        return torch.optim.AdamW(groups)
    return torch.optim.Adam(groups)


@torch.no_grad()
def evaluate_instance(model: nn.Module, graph: GraphData) -> Tuple[float, float, float, float, Tensor]:
    model.eval()
    logits = model(graph)
    scores = model.postprocess(logits, graph) if hasattr(model, "postprocess") else logits  # type: ignore[attr-defined]
    train_score = score_metric(scores, graph.y, graph.train_mask, graph.data_id)
    val_score = score_metric(scores, graph.y, graph.val_mask, graph.data_id)
    test_score = score_metric(scores, graph.y, graph.test_mask, graph.data_id)
    val_loss = float(F.cross_entropy(logits[graph.val_mask], graph.y[graph.val_mask]).item())
    return train_score, val_score, test_score, val_loss, scores


def train_model_instance(name: str, graph_cpu: GraphData, model: nn.Module, config: TrainConfig,
                         device: torch.device, seed: int, run: int, split: int,
                         verbose: bool = True, log_prefix: str = "",
                         genotype: str = "") -> TrainOutcome:
    set_seed(seed)
    graph = graph_cpu.to(device)
    model = model.to(device)
    optimizer = make_optimizer(model, config)
    scheduler = None
    if config.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, config.epochs), eta_min=config.lr * 0.1)
    best_key = -float("inf")
    best_state: Optional[Dict[str, Tensor]] = None
    best_stats = (float("nan"), float("nan"), float("nan"))
    best_epoch = 0
    bad = 0
    start = time.time()

    for epoch in range(1, config.epochs + 1):
        if hasattr(model, "on_epoch_start"):
            model.on_epoch_start(graph, epoch)  # type: ignore[attr-defined]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        if hasattr(model, "training_loss"):
            loss, logits = model.training_loss(graph, epoch)  # type: ignore[attr-defined]
        else:
            logits = model(graph)
            loss = F.cross_entropy(logits[graph.train_mask], graph.y[graph.train_mask])
        if hasattr(model, "extra_loss"):
            loss = loss + model.extra_loss(graph, logits, epoch)  # type: ignore[attr-defined]
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{name}: non-finite loss at epoch {epoch}: {loss.item()}")
        loss.backward()
        if config.grad_clip > 0:
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip, error_if_nonfinite=False)
            if not torch.isfinite(norm):
                raise FloatingPointError(f"{name}: non-finite gradient at epoch {epoch}")
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        if epoch % config.eval_every != 0 and epoch != config.epochs:
            continue
        train_score, val_score, test_score, _, _ = evaluate_instance(model, graph)
        key = val_score if math.isfinite(val_score) else -float("inf")
        improved = key > best_key
        if improved:
            best_key = key
            best_state = clone_state_cpu(model)
            best_stats = (train_score, val_score, test_score)
            best_epoch = epoch
            bad = 0
        else:
            bad += config.eval_every
        if verbose and (improved or epoch == 1 or epoch == config.epochs or epoch % max(1, config.epochs // 10) == 0):
            print(f"{log_prefix}[{name} e{epoch:04d}] loss={float(loss.item()):.4f} "
                  f"train={train_score:.4f} val={val_score:.4f} test={test_score:.4f} "
                  f"best={best_key:.4f}@{best_epoch}")
        if bad >= config.patience:
            break

    if best_state is None:
        best_state = clone_state_cpu(model)
    model.load_state_dict(best_state)
    final_train, final_val, final_test, _, _ = evaluate_instance(model, graph)
    elapsed = time.time() - start
    del optimizer, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return TrainOutcome(
        model=name, run=run, seed=seed, split=split, metric=metric_name(graph.data_id),
        train=final_train, val=final_val, test=final_test, best_epoch=best_epoch,
        elapsed_sec=elapsed, status="ok", source_status=SOURCE_AUDIT[name]["status"],
        genotype=genotype, config=asdict(config),
    )


def train_one(name: str, graph: GraphData, config: TrainConfig, device: torch.device,
              seed: int, run: int, split: int, args: argparse.Namespace) -> TrainOutcome:
    if name != "Auto-HeG":
        set_seed(seed)
        model = build_model(name, graph, config, seed, args)
        return train_model_instance(name, graph, model, config, device, seed, run, split, True)

    budget = max(1, min(int(args.autoheg_search_budget), len(AUTOHEG_GENOTYPES)))
    search_epochs = max(1, min(int(args.autoheg_search_epochs), config.epochs))
    search_cfg = copy.deepcopy(config)
    search_cfg.epochs = search_epochs
    search_cfg.patience = min(search_cfg.patience, max(2, search_epochs // 3))
    best_genotype = AUTOHEG_GENOTYPES[0]
    best_val = -float("inf")
    print(f"[Auto-HeG search] candidates={budget}, epochs/candidate={search_epochs}")
    for idx, genotype in enumerate(AUTOHEG_GENOTYPES[:budget]):
        candidate_seed = seed + 1009 * (idx + 1)
        set_seed(candidate_seed)
        model = build_model(name, graph, search_cfg, candidate_seed, args, genotype=genotype)
        outcome = train_model_instance(name, graph, model, search_cfg, device, candidate_seed,
                                       run, split, verbose=False, genotype=genotype)
        print(f"  candidate {idx + 1}/{budget}: val={outcome.val:.4f} genotype={genotype}")
        if outcome.val > best_val:
            best_val = outcome.val
            best_genotype = genotype
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print(f"[Auto-HeG search] selected val={best_val:.4f}: {best_genotype}")
    set_seed(seed)
    final_model = build_model(name, graph, config, seed, args, genotype=best_genotype)
    return train_model_instance(name, graph, final_model, config, device, seed, run, split,
                                verbose=True, genotype=best_genotype)


def write_results(outcomes: Sequence[TrainOutcome], output_dir: Path, dataset_name: str) -> Tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{dataset_name}_all_baselines.csv"
    json_path = output_dir / f"{dataset_name}_all_baselines.json"
    rows = [asdict(o) for o in outcomes]
    fieldnames = [
        "model", "run", "seed", "split", "metric", "train", "val", "test",
        "best_epoch", "elapsed_sec", "status", "source_status", "genotype", "error", "config",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            row = dict(row)
            row["config"] = json.dumps(row["config"], ensure_ascii=False, sort_keys=True)
            writer.writerow(row)
    payload = {
        "dataset": dataset_name,
        "generated_at_unix": time.time(),
        "source_audit": SOURCE_AUDIT,
        "runs": rows,
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return csv_path, json_path


def print_summary(outcomes: Sequence[TrainOutcome], models: Sequence[str]) -> None:
    print("\n" + "=" * 100)
    print("Final summary (test score at validation-selected checkpoint)")
    print("=" * 100)
    print(f"{'Model':12s} {'Source':22s} {'Runs':>5s} {'Val mean±std':>22s} {'Test mean±std':>22s}")
    for name in models:
        good = [o for o in outcomes if o.model == name and o.status == "ok" and math.isfinite(o.test)]
        if not good:
            errors = [o.error for o in outcomes if o.model == name and o.error]
            print(f"{name:12s} {SOURCE_AUDIT[name]['status']:22s} {'0':>5s} {'ERROR':>22s} {(' | '.join(errors[:1]) or 'ERROR'):>22s}")
            continue
        vals = np.asarray([o.val for o in good], dtype=float)
        tests = np.asarray([o.test for o in good], dtype=float)
        print(f"{name:12s} {SOURCE_AUDIT[name]['status']:22s} {len(good):5d} "
              f"{vals.mean():9.4f}±{vals.std(ddof=0):.4f} "
              f"{tests.mean():9.4f}±{tests.std(ddof=0):.4f}")
    print("=" * 100)

# -----------------------------------------------------------------------------
# CLI and self-test
# -----------------------------------------------------------------------------


def parse_models(spec: str) -> List[str]:
    if spec.strip().lower() in ("all", "*"):
        return list(ALL_MODELS)
    models: List[str] = []
    for part in spec.split(","):
        if part.strip():
            name = canonical_model_name(part)
            if name not in models:
                models.append(name)
    if not models:
        raise ValueError("--models selected no models")
    return models


def parse_seed_list(spec: str) -> Optional[List[int]]:
    if not spec.strip():
        return None
    seeds = [int(x.strip()) for x in spec.split(",") if x.strip()]
    return seeds or None


def run_self_test() -> int:
    torch.set_num_threads(1)
    graph = synthetic_graph(7)
    device = torch.device("cpu")
    test_args = argparse.Namespace(gesc_no_postprocess=True)
    failures = []
    print_source_audit(ALL_MODELS)
    for idx, name in enumerate(ALL_MODELS):
        print(f"[self-test] {name}")
        try:
            seed = 100 + idx
            set_seed(seed)
            cfg = model_config(name, graph.data_id, quick=True, epochs_override=1, patience_override=1)
            if name == "Auto-HeG":
                model = build_model(name, graph, cfg, seed, test_args, genotype=AUTOHEG_GENOTYPES[0])
                genotype = AUTOHEG_GENOTYPES[0]
            else:
                model = build_model(name, graph, cfg, seed, test_args)
                genotype = ""
            outcome = train_model_instance(name, graph, model, cfg, device, seed, 0, 0,
                                           verbose=False, genotype=genotype)
            if not math.isfinite(outcome.test):
                raise RuntimeError(f"non-finite test score: {outcome.test}")
            print(f"  ok: val={outcome.val:.4f}, test={outcome.test:.4f}")
        except Exception as exc:
            failures.append((name, repr(exc)))
            print(f"  FAILED: {exc}")
            traceback.print_exc()
        finally:
            gc.collect()
    if failures:
        print("\nSelf-test failures:")
        for name, error in failures:
            print(f"  {name}: {error}")
        return 1
    print("\nAll baseline self-tests passed.")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run all non-GARC baselines from the supplied GARC manuscript in one process.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("data", nargs="?", type=int,
                        help="0=RomanEmpire,1=Minesweeper,2=AmazonRatings,3=Chameleon,4=Squirrel,5=Actor,6=Cornell,7=Texas,else=Wisconsin")
    parser.add_argument("--models", type=str, default="all", help="all or comma-separated model names")
    parser.add_argument("--runs", type=int, default=10, help="number of repeated runs")
    parser.add_argument("--seed", type=int, default=42, help="base seed")
    parser.add_argument("--seeds", type=str, default="", help="explicit comma-separated seeds; overrides --runs/--seed length")
    parser.add_argument("--split", type=int, default=-1,
                        help="official split column; -1 cycles through available official split columns")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--data-root", type=str, default="/tmp/garc_baselines")
    parser.add_argument("--output-dir", type=str, default="./baseline_results")
    parser.add_argument("--epochs", type=int, default=-1, help="positive value overrides every method's epoch budget")
    parser.add_argument("--patience", type=int, default=-1, help="positive value overrides every method's patience")
    parser.add_argument("--quick", action="store_true", help="small smoke-run profile; not a paper result")
    parser.add_argument("--strict-sources", action="store_true",
                        help="refuse methods not marked OFFICIAL_PORT or PAPER_EXACT_PORT")
    parser.add_argument("--skip-reconstructed", action="store_true",
                        help="omit only the unresolved TFE-GNN reconstruction")
    parser.add_argument("--fail-fast", action="store_true", help="stop at the first method failure")
    parser.add_argument("--tracebacks", action="store_true", help="print full tracebacks for failed runs")
    parser.add_argument("--autoheg-search-budget", type=int, default=5,
                        help="number of official-space genotype candidates evaluated in the bundled Auto-HeG search")
    parser.add_argument("--autoheg-search-epochs", type=int, default=100,
                        help="epochs per Auto-HeG candidate before full retraining")
    parser.add_argument("--gesc-no-postprocess", action="store_true",
                        help="disable official-style C&S + label-propagation evaluation for GESC")
    parser.add_argument("--source-audit-only", action="store_true")
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--self-test", action="store_true", help="run a two-epoch synthetic test of every implementation")
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.self_test:
        return run_self_test()
    if args.list_models:
        for name in ALL_MODELS:
            print(name)
        return 0
    models = parse_models(args.models)
    if args.skip_reconstructed:
        models = [m for m in models if SOURCE_AUDIT[m]["status"] != "RECONSTRUCTED"]
    if args.strict_sources:
        allowed = {"OFFICIAL_PORT", "PAPER_EXACT_PORT"}
        non_strict = [m for m in models if SOURCE_AUDIT[m]["status"] not in allowed]
        if non_strict:
            parser.error("--strict-sources rejected: " + ", ".join(
                f"{m}({SOURCE_AUDIT[m]['status']})" for m in non_strict
            ))
    print_source_audit(models)
    if args.source_audit_only:
        return 0
    if args.data is None:
        parser.error("dataset index is required unless --self-test/--list-models/--source-audit-only is used")
    if not models:
        parser.error("no models remain after filtering")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but torch.cuda.is_available() is False")
    if device.type == "cpu" and args.cpu_threads > 0:
        torch.set_num_threads(max(1, int(args.cpu_threads)))

    # One load determines the official number of split columns and dataset metadata.
    probe_split = 0 if args.split < 0 else args.split
    probe = load_graph(args.data, probe_split, args.data_root)
    dataset_name = probe.name
    num_splits = probe.num_splits
    print(f"Dataset={dataset_name} id={probe.data_id} nodes={probe.num_nodes} "
          f"edges={probe.edge_index.size(1)} features={probe.num_features} classes={probe.num_classes} "
          f"splits={probe.num_splits} metric={metric_name(probe.data_id)} device={device}")
    del probe

    explicit_seeds = parse_seed_list(args.seeds)
    if explicit_seeds is not None:
        seeds = explicit_seeds
    else:
        seeds = [int(args.seed) + i for i in range(max(1, int(args.runs)))]
    if args.quick:
        args.autoheg_search_epochs = min(args.autoheg_search_epochs, 5)
        args.autoheg_search_budget = min(args.autoheg_search_budget, 2)

    outcomes: List[TrainOutcome] = []
    for model_idx, name in enumerate(models):
        cfg = model_config(
            name, 8 if int(args.data) not in range(0, 8) else int(args.data), quick=bool(args.quick),
            epochs_override=(args.epochs if args.epochs > 0 else None),
            patience_override=(args.patience if args.patience > 0 else None),
        )
        print("\n" + "#" * 110)
        print(f"# {name} | source={SOURCE_AUDIT[name]['status']} | config={json.dumps(asdict(cfg), sort_keys=True)}")
        print("#" * 110)
        for run, seed in enumerate(seeds):
            # Cycle official columns.  With --split, repeated seeds share the requested split.
            split = int(args.split) if args.split >= 0 else run % max(1, num_splits)
            print(f"\n[{name}] run={run + 1}/{len(seeds)} seed={seed} split={split}")
            try:
                graph = load_graph(args.data, split, args.data_root)
                set_seed(seed)
                outcome = train_one(name, graph, cfg, device, seed, run, split, args)
                outcomes.append(outcome)
                print(f"[{name}] completed: val={outcome.val:.4f} test={outcome.test:.4f} "
                      f"epoch={outcome.best_epoch} time={outcome.elapsed_sec:.1f}s")
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                outcomes.append(TrainOutcome(
                    model=name, run=run, seed=seed, split=split, metric=metric_name(int(args.data)),
                    train=float("nan"), val=float("nan"), test=float("nan"), best_epoch=0,
                    elapsed_sec=0.0, status="error", source_status=SOURCE_AUDIT[name]["status"],
                    error=error, config=asdict(cfg),
                ))
                print(f"[{name}] ERROR: {error}", file=sys.stderr)
                if args.tracebacks:
                    traceback.print_exc()
                if args.fail_fast:
                    raise
            finally:
                if "graph" in locals():
                    del graph
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            csv_path, json_path = write_results(outcomes, Path(args.output_dir), dataset_name)
            print(f"[checkpoint-results] {csv_path} | {json_path}")

    print_summary(outcomes, models)
    csv_path, json_path = write_results(outcomes, Path(args.output_dir), dataset_name)
    print(f"CSV:  {csv_path.resolve()}")
    print(f"JSON: {json_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

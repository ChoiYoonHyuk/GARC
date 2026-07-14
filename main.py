"""
Run examples
------------
    python main.py 0                              # RomanEmpire
    python main.py 3 --epochs 500 --eval_every 5 # Chameleon: boosted filtered DAG
    python main.py 4 --epochs 500 --eval_every 5 # Squirrel: boosted filtered DAG

For data ids 3 and 4, the code downloads the official Yandex
*_filtered_directed.npz file and, by default, removes directed cycles to build a
custom acyclic (DAG) variant.  This is stricter than the official "filtered"
benchmark, whose filtering removes duplicate-node leakage but does not require a
DAG.  The default target-only boost keeps that DAG while learning separate
incoming/outgoing and mixed two-hop views.  Use --wikipedia_boost off for the
legacy single-GARC path, or --wikipedia_graph_mode directed/undirected for graph
structure ablations.

Dataset ids are as follows:
0=RomanEmpire, 1=Minesweeper, 2=AmazonRatings, 3=Chameleon, 4=Squirrel,
5=Actor, 6=Cornell, 7=Texas, else=Wisconsin.

Requires: torch, torch_geometric, tqdm(optional)
"""

import argparse
import copy
import heapq
import math
import random
from pathlib import Path
from typing import Optional, Tuple
from sklearn.metrics import roc_auc_score

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from torch_geometric.data import Data, download_url
from torch_geometric.datasets import HeterophilousGraphDataset, Actor, WebKB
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


def canonicalize_directed_edges(
    edge_index: Tensor,
    num_nodes: int,
    remove_self_loops: bool = True,
) -> Tuple[Tensor, dict]:
    """Validate, deterministically sort, and deduplicate a directed edge list.

    The operation is label-agnostic and therefore cannot introduce label leakage.
    For DAG construction, self-loops are removed because every self-loop is a
    directed cycle of length one.
    """
    if edge_index.dim() != 2 or edge_index.size(0) != 2:
        raise ValueError(f"edge_index must have shape [2, E], got {tuple(edge_index.shape)}")
    num_nodes = int(num_nodes)
    if num_nodes < 0:
        raise ValueError("num_nodes must be non-negative")

    original_device = edge_index.device
    pairs = edge_index.detach().to(device='cpu', dtype=torch.long).t().tolist()
    unique_pairs = set()
    self_loops_removed = 0
    duplicate_edges_removed = 0

    for src, dst in pairs:
        src = int(src)
        dst = int(dst)
        if not (0 <= src < num_nodes and 0 <= dst < num_nodes):
            raise ValueError(
                f"edge ({src}, {dst}) is outside the valid node range [0, {num_nodes})"
            )
        if remove_self_loops and src == dst:
            self_loops_removed += 1
            continue
        pair = (src, dst)
        if pair in unique_pairs:
            duplicate_edges_removed += 1
            continue
        unique_pairs.add(pair)

    sorted_pairs = sorted(unique_pairs)
    if sorted_pairs:
        clean = torch.tensor(sorted_pairs, dtype=torch.long).t().contiguous()
    else:
        clean = torch.empty((2, 0), dtype=torch.long)
    clean = clean.to(original_device)

    stats = {
        'input_edges': int(edge_index.size(1)),
        'self_loops_removed': int(self_loops_removed),
        'duplicate_edges_removed': int(duplicate_edges_removed),
        'canonical_edges': int(clean.size(1)),
    }
    return clean, stats


def directed_topological_order(edge_index: Tensor, num_nodes: int) -> list:
    """Return a deterministic Kahn topological order or raise on a cycle."""
    num_nodes = int(num_nodes)
    pairs = edge_index.detach().to(device='cpu', dtype=torch.long).t().tolist()
    adjacency = [[] for _ in range(num_nodes)]
    indegree = [0] * num_nodes

    for src, dst in pairs:
        src = int(src)
        dst = int(dst)
        if src == dst:
            raise ValueError(f"self-loop ({src}, {dst}) violates DAG invariants")
        adjacency[src].append(dst)
        indegree[dst] += 1

    for neighbors in adjacency:
        neighbors.sort()

    ready = [node for node, degree in enumerate(indegree) if degree == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        node = heapq.heappop(ready)
        order.append(node)
        for neighbor in adjacency[node]:
            indegree[neighbor] -= 1
            if indegree[neighbor] == 0:
                heapq.heappush(ready, neighbor)

    if len(order) != num_nodes:
        cyclic_nodes = sum(degree > 0 for degree in indegree)
        raise ValueError(
            f"graph is not acyclic: topological sort visited {len(order)}/{num_nodes} nodes; "
            f"at least {cyclic_nodes} nodes remain in directed cycles"
        )
    return order


def remove_directed_cycles_dfs(edge_index: Tensor, num_nodes: int) -> Tuple[Tensor, dict]:
    """Build a deterministic DAG by deleting DFS back-edges.

    Finding a minimum feedback arc set is NP-hard.  This routine instead uses a
    deterministic DFS forest and removes every edge to an active (gray) ancestor.
    Every directed cycle contains a DFS back-edge, so the retained graph is
    guaranteed to be acyclic.  No node features, labels, or split masks are read.
    """
    clean, stats = canonicalize_directed_edges(
        edge_index=edge_index,
        num_nodes=num_nodes,
        remove_self_loops=True,
    )
    original_device = clean.device
    pairs = clean.detach().to(device='cpu', dtype=torch.long).t().tolist()
    adjacency = [[] for _ in range(int(num_nodes))]
    for edge_id, (src, dst) in enumerate(pairs):
        adjacency[int(src)].append((int(dst), edge_id))
    for neighbors in adjacency:
        neighbors.sort(key=lambda item: (item[0], item[1]))

    # 0=unvisited, 1=active in current DFS stack, 2=finished.
    color = bytearray(int(num_nodes))
    keep = [True] * len(pairs)
    removed_back_edges = []

    for root in range(int(num_nodes)):
        if color[root] != 0:
            continue
        color[root] = 1
        stack = [(root, 0)]
        while stack:
            node, next_pos = stack[-1]
            neighbors = adjacency[node]
            if next_pos >= len(neighbors):
                color[node] = 2
                stack.pop()
                continue

            neighbor, edge_id = neighbors[next_pos]
            stack[-1] = (node, next_pos + 1)
            neighbor_state = color[neighbor]
            if neighbor_state == 0:
                color[neighbor] = 1
                stack.append((neighbor, 0))
            elif neighbor_state == 1:
                keep[edge_id] = False
                removed_back_edges.append((node, neighbor))

    retained_pairs = [pair for edge_id, pair in enumerate(pairs) if keep[edge_id]]
    if retained_pairs:
        dag_edge_index = torch.tensor(retained_pairs, dtype=torch.long).t().contiguous()
    else:
        dag_edge_index = torch.empty((2, 0), dtype=torch.long)
    dag_edge_index = dag_edge_index.to(original_device)

    # Independent verification: this raises immediately if preprocessing failed.
    topological_order = directed_topological_order(dag_edge_index, num_nodes)
    stats.update({
        'cycle_edges_removed': int(len(removed_back_edges)),
        'output_edges': int(dag_edge_index.size(1)),
        'topological_nodes': int(len(topological_order)),
    })
    return dag_edge_index, stats



def remove_directed_cycles_greedy(edge_index: Tensor, num_nodes: int) -> Tuple[Tensor, dict]:
    """Build a deterministic high-retention DAG with an Eades-style ordering.

    The minimum feedback-arc-set problem is NP-hard.  This label-free heuristic
    repeatedly peels sinks/sources and otherwise removes the active node with the
    largest (out-degree - in-degree).  Edges that point forward in the resulting
    order are retained.  The result is independently verified to be acyclic.
    """
    clean, stats = canonicalize_directed_edges(
        edge_index=edge_index,
        num_nodes=num_nodes,
        remove_self_loops=True,
    )
    original_device = clean.device
    num_nodes = int(num_nodes)
    pairs = clean.detach().to(device='cpu', dtype=torch.long).t().tolist()

    out_neighbors = [set() for _ in range(num_nodes)]
    in_neighbors = [set() for _ in range(num_nodes)]
    for src, dst in pairs:
        src = int(src)
        dst = int(dst)
        out_neighbors[src].add(dst)
        in_neighbors[dst].add(src)

    indegree = [len(in_neighbors[node]) for node in range(num_nodes)]
    outdegree = [len(out_neighbors[node]) for node in range(num_nodes)]
    active = bytearray([1]) * num_nodes
    remaining = num_nodes

    source_heap = [node for node in range(num_nodes) if indegree[node] == 0]
    sink_heap = [node for node in range(num_nodes) if outdegree[node] == 0]
    heapq.heapify(source_heap)
    heapq.heapify(sink_heap)
    # Lazy max-heap: (-score, node, indegree_snapshot, outdegree_snapshot).
    score_heap = [
        (-(outdegree[node] - indegree[node]), node, indegree[node], outdegree[node])
        for node in range(num_nodes)
    ]
    heapq.heapify(score_heap)

    left = []
    right = []

    def push_state(node: int) -> None:
        if not active[node]:
            return
        if indegree[node] == 0:
            heapq.heappush(source_heap, node)
        if outdegree[node] == 0:
            heapq.heappush(sink_heap, node)
        heapq.heappush(
            score_heap,
            (-(outdegree[node] - indegree[node]), node, indegree[node], outdegree[node]),
        )

    def pop_valid_zero(heap, degree) -> Optional[int]:
        while heap:
            node = heapq.heappop(heap)
            if active[node] and degree[node] == 0:
                return int(node)
        return None

    def pop_valid_score() -> int:
        while score_heap:
            neg_score, node, indeg_snapshot, outdeg_snapshot = heapq.heappop(score_heap)
            del neg_score
            if (
                active[node]
                and indegree[node] == indeg_snapshot
                and outdegree[node] == outdeg_snapshot
            ):
                return int(node)
        # This fallback is reachable only for a graph with stale heap entries.
        return min(node for node in range(num_nodes) if active[node])

    def remove_node(node: int) -> None:
        nonlocal remaining
        active[node] = 0
        remaining -= 1
        for dst in sorted(out_neighbors[node]):
            if active[dst]:
                indegree[dst] -= 1
                push_state(dst)
        for src in sorted(in_neighbors[node]):
            if active[src]:
                outdegree[src] -= 1
                push_state(src)

    while remaining > 0:
        node = pop_valid_zero(sink_heap, outdegree)
        if node is not None:
            right.append(node)
            remove_node(node)
            continue

        node = pop_valid_zero(source_heap, indegree)
        if node is not None:
            left.append(node)
            remove_node(node)
            continue

        node = pop_valid_score()
        left.append(node)
        remove_node(node)

    order = left + list(reversed(right))
    if len(order) != num_nodes or len(set(order)) != num_nodes:
        raise RuntimeError("greedy DAG ordering did not contain every node exactly once")
    position = [0] * num_nodes
    for rank, node in enumerate(order):
        position[node] = rank

    retained_pairs = [
        (int(src), int(dst)) for src, dst in pairs if position[int(src)] < position[int(dst)]
    ]
    if retained_pairs:
        dag_edge_index = torch.tensor(retained_pairs, dtype=torch.long).t().contiguous()
    else:
        dag_edge_index = torch.empty((2, 0), dtype=torch.long)
    dag_edge_index = dag_edge_index.to(original_device)

    verified_order = directed_topological_order(dag_edge_index, num_nodes)
    stats.update({
        'cycle_edges_removed': int(len(pairs) - len(retained_pairs)),
        'output_edges': int(dag_edge_index.size(1)),
        'topological_nodes': int(len(verified_order)),
        'dag_strategy': 'greedy',
    })
    return dag_edge_index, stats


def remove_directed_cycles_auto(edge_index: Tensor, num_nodes: int) -> Tuple[Tensor, dict]:
    """Choose the higher-retention result of DFS and greedy DAG construction.

    Selection is based only on the number of retained edges.  Labels, node
    features, and split masks are never inspected.
    """
    dfs_edge_index, dfs_stats = remove_directed_cycles_dfs(edge_index, num_nodes)
    greedy_edge_index, greedy_stats = remove_directed_cycles_greedy(edge_index, num_nodes)
    if greedy_edge_index.size(1) > dfs_edge_index.size(1):
        selected_edge_index = greedy_edge_index
        selected_stats = dict(greedy_stats)
        selected = 'greedy'
    else:
        selected_edge_index = dfs_edge_index
        selected_stats = dict(dfs_stats)
        selected = 'dfs'
    selected_stats.update({
        'dag_strategy': f'auto:{selected}',
        'dfs_output_edges': int(dfs_edge_index.size(1)),
        'greedy_output_edges': int(greedy_edge_index.size(1)),
    })
    return selected_edge_index, selected_stats


def prepare_graph_structure(data, args: argparse.Namespace) -> dict:
    """Apply graph-structure policy and return preprocessing diagnostics.

    Chameleon/Squirrel use the official duplicate-filtered *directed* files.
    Their default mode is a custom DAG variant.  Other datasets retain the
    original command-line behavior.
    """
    is_filtered_wikipedia = int(args.data) in (3, 4)
    if not is_filtered_wikipedia:
        if not args.no_undirected:
            data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
        if not args.no_self_loops:
            data.edge_index, _ = add_remaining_self_loops(
                data.edge_index, num_nodes=data.num_nodes
            )
        return {
            'mode': 'legacy',
            'output_edges': int(data.edge_index.size(1)),
        }

    mode = str(args.wikipedia_graph_mode).lower()
    if mode == 'dag':
        strategy = str(getattr(args, 'wikipedia_dag_strategy', 'auto')).lower()
        if strategy == 'dfs':
            data.edge_index, stats = remove_directed_cycles_dfs(
                data.edge_index, num_nodes=data.num_nodes
            )
            stats['dag_strategy'] = 'dfs'
        elif strategy == 'greedy':
            data.edge_index, stats = remove_directed_cycles_greedy(
                data.edge_index, num_nodes=data.num_nodes
            )
        elif strategy == 'auto':
            data.edge_index, stats = remove_directed_cycles_auto(
                data.edge_index, num_nodes=data.num_nodes
            )
        else:
            raise ValueError(f"unknown wikipedia_dag_strategy: {strategy!r}")
        stats['mode'] = 'dag'
        return stats

    if mode == 'directed':
        data.edge_index, stats = canonicalize_directed_edges(
            data.edge_index,
            num_nodes=data.num_nodes,
            remove_self_loops=False,
        )
        stats.update({
            'mode': 'directed',
            'output_edges': int(data.edge_index.size(1)),
        })
        return stats

    if mode == 'undirected':
        data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
        if not args.no_self_loops:
            data.edge_index, _ = add_remaining_self_loops(
                data.edge_index, num_nodes=data.num_nodes
            )
        return {
            'mode': 'undirected',
            'output_edges': int(data.edge_index.size(1)),
        }

    raise ValueError(f"unknown wikipedia_graph_mode: {mode!r}")

# -----------------------------------------------------------------------------
# Dataset loading
# -----------------------------------------------------------------------------

class FilteredWikipediaDataset:
    def __init__(self, root: str, name: str):
        name = name.lower()
        if name not in ('chameleon', 'squirrel'):
            raise ValueError(f'unsupported dataset: {name}')

        root_path = Path(root)
        root_path.mkdir(parents=True, exist_ok=True)
        # Use the official directed duplicate-filtered variant.  The optional
        # DAG conversion is performed later, after the split has been selected.
        filename = f'{name}_filtered_directed.npz'
        path = root_path / filename

        if not path.exists():
            url = (
                'https://raw.githubusercontent.com/'
                'yandex-research/heterophilous-graphs/main/data/'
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


def load_dataset(
    data_id: int,
    device: Optional[torch.device] = None,
    split_idx: int = 0,
):
    if data_id == 0:
        dataset = HeterophilousGraphDataset(root='/tmp/RomanEmpire', name='Roman-empire')
    elif data_id == 1:
        dataset = HeterophilousGraphDataset(root='/tmp/Minesweeper', name='Minesweeper')
    elif data_id == 2:
        dataset = HeterophilousGraphDataset(root='/tmp/AmazonRatings', name='Amazon-ratings')
    elif data_id == 3:
        dataset = FilteredWikipediaDataset(root='/tmp/ChameleonFilteredDirected', name='chameleon')
    elif data_id == 4:
        dataset = FilteredWikipediaDataset(root='/tmp/SquirrelFilteredDirected', name='squirrel')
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

    if data.train_mask.dim() == 2:
        split_idx = int(split_idx)
        num_splits = int(data.train_mask.size(1))
        if not 0 <= split_idx < num_splits:
            raise ValueError(
                f"split_idx={split_idx} is outside [0, {num_splits}) for data_id={data_id}"
            )
        data.train_mask = data.train_mask[:, split_idx]
        data.val_mask = data.val_mask[:, split_idx]
        data.test_mask = data.test_mask[:, split_idx]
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

    def forward(self, d: Tensor) -> Tensor:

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

        alpha_sq = bar_r.pow(2) + chi.pow(2)
        sqrt_eps = math.sqrt(self.eps)
        alpha_c = torch.sqrt(alpha_sq + self.eps) - sqrt_eps
        alpha_c = torch.clamp(alpha_c, min=0.0, max=math.sqrt(2.0))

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
# Homophilic Planetoid-only helpers
# -----------------------------------------------------------------------------

def is_planetoid_homophilic(data_id: int) -> bool:
    """Legacy helper: no current dataset id uses the Planetoid-only homophily path."""
    del data_id
    return False

def parse_float_grid(spec: str, default: Tuple[float, ...]) -> Tuple[float, ...]:
    if spec is None or str(spec).strip() == "":
        return tuple(default)
    vals = []
    for part in str(spec).split(','):
        part = part.strip()
        if part:
            vals.append(float(part))
    return tuple(vals) if vals else tuple(default)

def parse_int_grid(spec: str, default: Tuple[int, ...]) -> Tuple[int, ...]:
    if spec is None or str(spec).strip() == "":
        return tuple(default)
    vals = []
    for part in str(spec).split(','):
        part = part.strip()
        if part:
            vals.append(int(part))
    return tuple(vals) if vals else tuple(default)

def parse_name_list(spec: str, default: Tuple[str, ...]) -> Tuple[str, ...]:
    if spec is None or str(spec).strip() == "":
        return tuple(default)
    names = []
    for part in str(spec).split(','):
        name = part.strip().lower()
        if name:
            names.append(name)
    return tuple(names) if names else tuple(default)

def row_normalize_features(x: Tensor, eps: float = 1e-12) -> Tensor:
    """Planetoid bag-of-words features work better after row normalization."""
    denom = x.abs().sum(dim=1, keepdim=True).clamp_min(eps)
    return x / denom - 0.01

def gcn_norm_weights(edge_index: Tensor, num_nodes: int, dtype: torch.dtype) -> Tensor:
    """Symmetric GCN normalization weights for an already self-looped edge_index."""
    src, dst = edge_index
    weight = torch.ones(edge_index.size(1), dtype=dtype, device=edge_index.device)
    deg = torch.zeros(num_nodes, dtype=dtype, device=edge_index.device)
    deg.index_add_(0, dst, weight)
    deg_inv_sqrt = deg.clamp_min(1.0).pow(-0.5)
    return deg_inv_sqrt[src] * weight * deg_inv_sqrt[dst]

def row_norm_weights(edge_index: Tensor, num_nodes: int, dtype: torch.dtype) -> Tensor:
    """Incoming row-stochastic normalization for label/prediction diffusion.

    propagate_weighted aggregates messages as out_i += weight_{j->i} x_j.
    For a row-stochastic diffusion operator, all incoming neighbors of target i
    should sum to one, hence the destination-degree normalization below.
    """
    _, dst = edge_index
    weight = torch.ones(edge_index.size(1), dtype=dtype, device=edge_index.device)
    deg = torch.zeros(num_nodes, dtype=dtype, device=edge_index.device)
    deg.index_add_(0, dst, weight)
    return weight / deg[dst].clamp_min(1.0)

def homophily_post_norm_items(data, default_edge_weight: Tensor, args: argparse.Namespace) -> list:
    """Return validation-selected diffusion normalizations for Planetoid post steps."""
    spec = getattr(args, 'homo_post_norms', 'auto')
    if spec is None or str(spec).strip().lower() in ('', 'auto'):
        names = ('sym', 'row') if is_planetoid_homophilic(getattr(args, 'data', -1)) else ('sym',)
    else:
        names = parse_name_list(spec, ('sym',))
    items = []
    seen = set()
    for name in names:
        name = str(name).lower()
        if name in seen:
            continue
        if name in ('sym', 'gcn'):
            items.append(('sym', default_edge_weight))
            seen.add(name)
        elif name in ('row', 'rw') and hasattr(data, 'homo_row_edge_weight'):
            items.append(('row', data.homo_row_edge_weight))
            seen.add(name)
    if not items:
        items.append(('sym', default_edge_weight))
    return items

def propagate_weighted(x: Tensor, edge_index: Tensor, edge_weight: Tensor) -> Tensor:
    src, dst = edge_index
    out = x.new_zeros(x.size())
    out.index_add_(0, dst, x[src] * edge_weight.unsqueeze(-1))
    return out

def appnp_propagate(x: Tensor, edge_index: Tensor, edge_weight: Tensor, alpha: float, steps: int) -> Tensor:
    """APPNP-style propagation for logits or probabilities."""
    if steps <= 0:
        return x
    h0 = x
    h = x
    alpha = float(alpha)
    for _ in range(int(steps)):
        h = (1.0 - alpha) * propagate_weighted(h, edge_index, edge_weight) + alpha * h0
    return h

def grand_random_propagate_features(
    x: Tensor,
    edge_index: Tensor,
    edge_weight: Tensor,
    steps: int,
    alpha: float = 0.0,
    dropnode: float = 0.0,
    training: bool = False,
    order_avg: bool = True,
) -> Tensor:
    """GRAND-style random propagation over node features.

    During training, a node-wise feature mask creates stochastic graph views.
    Propagating the perturbed features gives the auxiliary head a genuine graph
    data augmentation rather than just another deterministic postprocessor.
    """
    steps = max(0, int(steps))
    dropnode = min(max(float(dropnode), 0.0), 0.95)
    if training and dropnode > 0.0:
        keep_prob = 1.0 - dropnode
        keep = (torch.rand(x.size(0), 1, device=x.device, dtype=x.dtype) < keep_prob).to(x.dtype)
        x = x * keep / max(keep_prob, 1e-6)

    alpha = min(max(float(alpha), 0.0), 1.0)
    h0 = x
    h = x
    if order_avg:
        acc = h
    for _ in range(steps):
        ph = propagate_weighted(h, edge_index, edge_weight)
        h = (1.0 - alpha) * ph + alpha * h0 if alpha > 0.0 else ph
        if order_avg:
            acc = acc + h
    return acc / float(steps + 1) if order_avg else h

@torch.no_grad()
def precompute_feature_propagation(
    x: Tensor,
    edge_index: Tensor,
    edge_weight: Tensor,
    steps: int,
    include_input: bool = False,
    concat: bool = False,
) -> Tensor:
    """Precompute low-pass feature powers for cached homophily heads.

    SGC/SIGN-style cached features are used only for data ids 0,1,2.  They
    remove per-epoch graph propagation from one auxiliary head, which makes the
    homophily path faster while giving Citeseer/Cora another low-pass view.
    """
    steps = max(0, int(steps))
    h = x
    outs = [x] if include_input else []
    for _ in range(steps):
        h = propagate_weighted(h, edge_index, edge_weight)
        if concat:
            outs.append(h)
    if concat:
        if not outs:
            outs = [h]
        return torch.cat(outs, dim=-1).contiguous()
    return h.contiguous()

@torch.no_grad()
def precompute_multihop_feature_tensor(
    x: Tensor,
    edge_index: Tensor,
    edge_weight: Tensor,
    hops: int,
) -> Tensor:
    """Return [N, hops+1, F] cached feature powers for GAMLP-style heads."""
    hops = max(0, int(hops))
    h = x
    outs = [x]
    for _ in range(hops):
        h = propagate_weighted(h, edge_index, edge_weight)
        outs.append(h)
    return torch.stack(outs, dim=1).contiguous()

@torch.no_grad()
def precompute_train_label_hop_tensor(
    data,
    num_classes: int,
    edge_index: Tensor,
    edge_weight: Tensor,
    hops: int,
    include_zero_hop: bool = False,
    seed_base: str = 'zero',
) -> Tensor:
    """Return [N, hops+1, C] train-label diffusion features.

    The default zero-hop label feature is zero, not Y_train.  This avoids the
    trivial leakage where a supervised training node directly receives its own
    one-hot label as an input feature.  Higher hops still expose neighborhood
    train-label evidence, which is the useful homophilic signal.
    """
    hops = max(0, int(hops))
    labels = one_hot_labels(data.y, num_classes, dtype=data.x.dtype)
    train_mask = data.train_mask.bool()
    seed_base = str(seed_base).lower()
    if seed_base in ('class', 'classprior', 'prior') and train_mask.any():
        counts = labels[train_mask].sum(dim=0)
        class_prior = counts / counts.sum().clamp_min(1.0)
        seed = class_prior.unsqueeze(0).expand_as(labels).clone()
    else:
        seed = torch.zeros_like(labels)
    seed[train_mask] = labels[train_mask]

    h = seed
    zero_hop = seed if include_zero_hop else torch.zeros_like(labels)
    outs = [zero_hop]
    for _ in range(hops):
        h = propagate_weighted(h, edge_index, edge_weight)
        outs.append(h)
    return torch.stack(outs, dim=1).contiguous()

def _edge_index_without_self_loops(edge_index: Tensor) -> Tensor:
    src, dst = edge_index
    mask = src != dst
    return edge_index[:, mask]

def homophily_aux_names(args: argparse.Namespace) -> Tuple[str, ...]:
    """Resolve the comma-separated auxiliary-head list after the auto profile."""
    if args.homo_aux == 'off':
        return tuple()
    return parse_name_list(args.homo_aux_models, ('appnp', 'gcn', 'sgc'))

def _homo_aux_input(name: str, data) -> Tensor:
    if name == 'sgc' and hasattr(data, 'homo_sgc_x'):
        return data.homo_sgc_x
    if name == 'sign' and hasattr(data, 'homo_sign_x'):
        return data.homo_sign_x
    if name == 'gamlp' and hasattr(data, 'homo_gamlp_x'):
        return data.homo_gamlp_x
    return data.x

def forward_homophily_aux(name: str, aux_model: nn.Module, data, edge_weight: Tensor) -> Tensor:
    return aux_model(_homo_aux_input(name, data), data.edge_index, edge_weight)

def soft_prior_loss(
    logits: Tensor,
    target_probs: Tensor,
    mask: Tensor,
    temperature: float = 1.0,
) -> Tensor:
    """KL(target || prediction) over confident unlabeled nodes."""
    mask = mask.bool()
    if mask.sum().item() == 0:
        return logits.new_tensor(0.0)
    temperature = max(float(temperature), 1e-6)
    log_probs = F.log_softmax(logits[mask] / temperature, dim=-1)
    target = normalize_probability_rows(target_probs[mask]).detach()
    return F.kl_div(log_probs, target, reduction='batchmean') * (temperature ** 2)

def normalize_probability_rows(p: Tensor, eps: float = 1e-12) -> Tensor:
    p = torch.nan_to_num(p, nan=0.0, posinf=1.0, neginf=0.0)
    p = p.clamp_min(eps)
    return p / p.sum(dim=-1, keepdim=True).clamp_min(eps)

def scores_to_probs(scores: Tensor) -> Tensor:
    """Convert either logits or already-normalized probabilities to probabilities."""
    row_sum = scores.sum(dim=-1)
    looks_like_probs = (
        scores.min().item() >= -1e-7
        and torch.allclose(row_sum, torch.ones_like(row_sum), rtol=1e-3, atol=1e-3)
    )
    if looks_like_probs:
        return normalize_probability_rows(scores)
    return torch.softmax(scores, dim=-1)

def one_hot_labels(y: Tensor, num_classes: int, dtype: torch.dtype) -> Tensor:
    return F.one_hot(y.long().clamp(min=0), num_classes=num_classes).to(dtype=dtype, device=y.device)

@torch.no_grad()
def _raw_text_features(data) -> Tensor:
    """Return nonnegative unnormalized Planetoid bag-of-words features when available."""
    x = getattr(data, 'homo_raw_x', data.x)
    return torch.nan_to_num(x.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp_min(0.0)

@torch.no_grad()
def train_class_prior(data, num_classes: int, dtype: torch.dtype, eps: float = 1e-12) -> Tensor:
    labels = one_hot_labels(data.y, num_classes, dtype=dtype)
    train_mask = data.train_mask.bool()
    counts = labels[train_mask].sum(dim=0).clamp_min(eps)
    return counts / counts.sum().clamp_min(eps)

@torch.no_grad()
def distribution_align_probs(
    base_probs: Tensor,
    data,
    num_classes: int,
    strength: float = 1.0,
    scope: str = 'unlabeled',
    eps: float = 1e-12,
) -> Tensor:
    """Train-label-only class-distribution alignment candidate.

    It multiplicatively nudges the predicted class mass toward the labeled class
    prior.  Validation decides whether this helps, and test labels are never
    consulted.  This is useful when a strong LP/text prior overpredicts a subset
    of classes on Cora/Citeseer.
    """
    p = normalize_probability_rows(base_probs)
    target = train_class_prior(data, num_classes, dtype=p.dtype, eps=eps).to(device=p.device)
    scope = str(scope).lower()
    if scope in ('all', 'global'):
        mask = torch.ones(p.size(0), dtype=torch.bool, device=p.device)
    elif scope in ('evalfree', 'unlabeled_no_eval', 'noeval'):
        mask = (~data.train_mask.bool()) & (~data.val_mask.bool()) & (~data.test_mask.bool())
    else:
        mask = ~data.train_mask.bool()
    if mask.sum().item() == 0:
        mask = torch.ones(p.size(0), dtype=torch.bool, device=p.device)
    pred_mass = p[mask].mean(dim=0).clamp_min(eps)
    ratio = (target.clamp_min(eps) / pred_mass).pow(float(strength))
    return normalize_probability_rows(p * ratio.unsqueeze(0))

@torch.no_grad()
def build_feature_prototype_prior(
    data,
    num_classes: int,
    temperature: float = 0.10,
    tfidf: bool = False,
    eps: float = 1e-12,
) -> Tensor:
    """Non-parametric class-centroid teacher over Planetoid text features."""
    x = _raw_text_features(data)
    if tfidf:
        df = (x > 0).to(x.dtype).sum(dim=0, keepdim=True)
        idf = torch.log((float(x.size(0)) + 1.0) / (df + 1.0)) + 1.0
        x = x * idf
    x = F.normalize(x, p=2, dim=-1, eps=eps)
    train_mask = data.train_mask.bool()
    prototypes = x.new_zeros((int(num_classes), x.size(1)))
    for cls in range(int(num_classes)):
        cls_mask = train_mask & (data.y == cls)
        if cls_mask.any():
            prototypes[cls] = x[cls_mask].mean(dim=0)
    prototypes = F.normalize(prototypes, p=2, dim=-1, eps=eps)
    logits = x @ prototypes.t()
    temperature = max(float(temperature), 1e-4)
    return normalize_probability_rows(torch.softmax(logits / temperature, dim=-1))

@torch.no_grad()
def build_multinomial_nb_prior(
    data,
    num_classes: int,
    alpha: float = 1.0,
    temperature: float = 2.0,
    binary: bool = False,
    eps: float = 1e-12,
) -> Tensor:
    """Train-label Multinomial/Bernoulli NB-style text prior.

    Planetoid citation features are sparse bag-of-words vectors.  A simple
    generative text-view teacher is complementary to graph propagation and costs
    almost nothing.  It is only a validation-selected prior/mixing candidate.
    """
    x = _raw_text_features(data)
    if binary:
        x = (x > 0).to(x.dtype)
    train_mask = data.train_mask.bool()
    x_train = x[train_mask]
    y_train = data.y[train_mask]
    labels = one_hot_labels(y_train, num_classes, dtype=x.dtype)
    alpha = max(float(alpha), eps)
    class_feature = labels.t() @ x_train
    feature_prob = class_feature + alpha
    feature_prob = feature_prob / feature_prob.sum(dim=1, keepdim=True).clamp_min(eps)
    class_count = labels.sum(dim=0) + alpha
    class_prior = class_count / class_count.sum().clamp_min(eps)
    logits = x @ feature_prob.clamp_min(eps).log().t() + class_prior.clamp_min(eps).log().unsqueeze(0)
    temperature = max(float(temperature), 1e-4)
    return normalize_probability_rows(torch.softmax(logits / temperature, dim=-1))

def is_static_text_prior_name(name: str) -> bool:
    head = str(name).split(':', 1)[0]
    return head in ('featproto', 'tfidfproto', 'mnb', 'bmnb')

def sigmoid_rampup(epoch: int, rampup_length: int) -> float:
    rampup_length = int(rampup_length)
    if rampup_length <= 0:
        return 1.0
    current = min(max(float(epoch), 0.0), float(rampup_length))
    phase = 1.0 - current / float(rampup_length)
    return float(math.exp(-5.0 * phase * phase))

def grand_consistency_loss(logits_list: list, temperature: float, mask: Tensor) -> Tensor:
    """GRAND consistency regularizer over stochastic graph augmentations."""
    if len(logits_list) <= 1:
        return logits_list[0].new_tensor(0.0) if logits_list else mask.new_tensor(0.0, dtype=torch.float32)
    mask = mask.bool()
    if mask.sum().item() == 0:
        return logits_list[0].new_tensor(0.0)
    temperature = max(float(temperature), 1e-6)
    probs = [torch.softmax(logits, dim=-1) for logits in logits_list]
    with torch.no_grad():
        avg = torch.stack(probs, dim=0).mean(dim=0)
        sharp = avg.clamp_min(1e-12).pow(1.0 / temperature)
        sharp = normalize_probability_rows(sharp).detach()
    loss = logits_list[0].new_tensor(0.0)
    for p in probs:
        loss = loss + (p[mask] - sharp[mask]).pow(2).sum(dim=-1).mean()
    return loss / float(len(probs))

class HomoAPPNPNet(nn.Module):
    """Planetoid-only low-pass auxiliary head.

    It is intentionally separate from GARC.  Heterophilic datasets never
    instantiate this module, and validation can still select raw GARC logits.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_classes: int,
        dropout: float = 0.6,
        appnp_steps: int = 10,
        appnp_alpha: float = 0.1,
    ):
        super().__init__()
        self.dropout = float(dropout)
        self.appnp_steps = int(appnp_steps)
        self.appnp_alpha = float(appnp_alpha)
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, num_classes)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.lin1.weight)
        nn.init.zeros_(self.lin1.bias)
        nn.init.xavier_uniform_(self.lin2.weight)
        nn.init.zeros_(self.lin2.bias)

    def forward(self, x: Tensor, edge_index: Tensor, edge_weight: Tensor) -> Tensor:
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = F.relu(self.lin1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        logits = self.lin2(h)
        return appnp_propagate(logits, edge_index, edge_weight, alpha=self.appnp_alpha, steps=self.appnp_steps)

class HomoGCNNet(nn.Module):
    """A small Kipf-Welling style GCN auxiliary head for Planetoid graphs."""

    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.6):
        super().__init__()
        self.dropout = float(dropout)
        self.lin1 = nn.Linear(in_dim, hidden_dim, bias=False)
        self.lin2 = nn.Linear(hidden_dim, num_classes, bias=False)
        self.bias1 = nn.Parameter(torch.zeros(hidden_dim))
        self.bias2 = nn.Parameter(torch.zeros(num_classes))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.lin1.weight)
        nn.init.xavier_uniform_(self.lin2.weight)
        nn.init.zeros_(self.bias1)
        nn.init.zeros_(self.bias2)

    def forward(self, x: Tensor, edge_index: Tensor, edge_weight: Tensor) -> Tensor:
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = self.lin1(h)
        h = propagate_weighted(h, edge_index, edge_weight) + self.bias1
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.lin2(h)
        h = propagate_weighted(h, edge_index, edge_weight) + self.bias2
        return h

class HomoGCNIINet(nn.Module):
    """Compact GCNII-style expert: deep low-pass propagation without oversmoothing."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_classes: int,
        dropout: float = 0.6,
        layers: int = 16,
        alpha: float = 0.10,
        theta: float = 0.50,
    ):
        super().__init__()
        self.dropout = float(dropout)
        self.layers_count = max(1, int(layers))
        self.alpha = min(max(float(alpha), 0.0), 1.0)
        self.theta = max(float(theta), 1e-6)
        self.lin_in = nn.Linear(in_dim, hidden_dim)
        self.convs = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(self.layers_count)])
        self.norm = nn.LayerNorm(hidden_dim)
        self.lin_out = nn.Linear(hidden_dim, num_classes)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.lin_in.weight)
        nn.init.zeros_(self.lin_in.bias)
        for conv in self.convs:
            nn.init.xavier_uniform_(conv.weight)
        nn.init.xavier_uniform_(self.lin_out.weight)
        nn.init.zeros_(self.lin_out.bias)

    def forward(self, x: Tensor, edge_index: Tensor, edge_weight: Tensor) -> Tensor:
        h0 = F.relu(self.lin_in(F.dropout(x, p=self.dropout, training=self.training)))
        h = h0
        for layer_idx, conv in enumerate(self.convs, start=1):
            beta = math.log(self.theta / float(layer_idx) + 1.0)
            h_mix = (1.0 - self.alpha) * propagate_weighted(h, edge_index, edge_weight) + self.alpha * h0
            h = (1.0 - beta) * h_mix + beta * conv(h_mix)
            h = F.relu(self.norm(h))
            h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin_out(h)

class HomoGPRNet(nn.Module):
    """Planetoid-only learnable low-pass GPR auxiliary head.

    APPNP fixes the propagation weights.  This head learns a convex combination
    of K-hop logit propagations, initialized to a personalized-PageRank shape,
    so Cora/Citeseer/Pubmed can choose their own amount of smoothing.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_classes: int,
        dropout: float = 0.6,
        gpr_steps: int = 8,
        gpr_alpha: float = 0.10,
    ):
        super().__init__()
        self.dropout = float(dropout)
        self.gpr_steps = max(0, int(gpr_steps))
        self.gpr_alpha = min(max(float(gpr_alpha), 1e-4), 1.0)
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, num_classes)
        self.raw_theta = nn.Parameter(torch.empty(self.gpr_steps + 1))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.lin1.weight)
        nn.init.zeros_(self.lin1.bias)
        nn.init.xavier_uniform_(self.lin2.weight)
        nn.init.zeros_(self.lin2.bias)
        if self.gpr_steps <= 0:
            coeff = torch.ones(1)
        else:
            coeff = [self.gpr_alpha * ((1.0 - self.gpr_alpha) ** k) for k in range(self.gpr_steps)]
            coeff.append((1.0 - self.gpr_alpha) ** self.gpr_steps)
            coeff = torch.tensor(coeff, dtype=torch.float32)
            coeff = coeff / coeff.sum().clamp_min(1e-12)
        with torch.no_grad():
            self.raw_theta.copy_(torch.log(coeff.to(self.raw_theta.device).clamp_min(1e-12)))

    def forward(self, x: Tensor, edge_index: Tensor, edge_weight: Tensor) -> Tensor:
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = F.relu(self.lin1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        logits0 = self.lin2(h)

        theta = torch.softmax(self.raw_theta, dim=0)
        out = theta[0] * logits0
        h_prop = logits0
        for k in range(1, self.gpr_steps + 1):
            h_prop = propagate_weighted(h_prop, edge_index, edge_weight)
            out = out + theta[k] * h_prop
        return out

class HomoGRANDNet(nn.Module):
    """Planetoid-only GRAND auxiliary head.

    It trains on random feature-propagation views and is paired with an
    unlabeled consistency loss in the training loop.  Evaluation uses the
    deterministic propagated feature view, so validation can still reject it.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_classes: int,
        dropout: float = 0.6,
        input_dropout: float = 0.0,
        grand_steps: int = 4,
        grand_alpha: float = 0.0,
        dropnode: float = 0.5,
        order_avg: bool = True,
    ):
        super().__init__()
        self.dropout = float(dropout)
        self.input_dropout = float(input_dropout)
        self.grand_steps = max(0, int(grand_steps))
        self.grand_alpha = min(max(float(grand_alpha), 0.0), 1.0)
        self.dropnode = min(max(float(dropnode), 0.0), 0.95)
        self.order_avg = bool(order_avg)
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, num_classes)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.lin1.weight)
        nn.init.zeros_(self.lin1.bias)
        nn.init.xavier_uniform_(self.lin2.weight)
        nn.init.zeros_(self.lin2.bias)

    def forward(self, x: Tensor, edge_index: Tensor, edge_weight: Tensor) -> Tensor:
        x_aug = grand_random_propagate_features(
            x=x,
            edge_index=edge_index,
            edge_weight=edge_weight,
            steps=self.grand_steps,
            alpha=self.grand_alpha,
            dropnode=self.dropnode if self.training else 0.0,
            training=self.training,
            order_avg=self.order_avg,
        )
        h = F.dropout(x_aug, p=self.input_dropout, training=self.training)
        h = F.relu(self.norm(self.lin1(h)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin2(h)

class HomoGAMLPNet(nn.Module):
    """Cached multi-hop attention MLP with optional train-label diffusion features.

    This is a compact Planetoid-only GAMLP-style expert: graph propagation is
    precomputed once, while the network learns a node-wise attention over hop
    features.  It complements fixed SGC/SIGN and learned logit GPR because it can
    choose different receptive-field depths for different nodes.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_hops: int,
        dropout: float = 0.6,
        input_dropout: float = 0.0,
        att_dropout: float = 0.0,
        residual_hop0: bool = True,
    ):
        super().__init__()
        self.dropout = float(dropout)
        self.input_dropout = float(input_dropout)
        self.att_dropout = float(att_dropout)
        self.num_hops = max(1, int(num_hops))
        self.residual_hop0 = bool(residual_hop0)
        self.proj = nn.Linear(in_dim, hidden_dim)
        att_hidden = max(8, hidden_dim // 2)
        self.att1 = nn.Linear(hidden_dim, att_hidden)
        self.att2 = nn.Linear(att_hidden, 1)
        self.hop_bias = nn.Parameter(torch.zeros(self.num_hops))
        self.norm = nn.LayerNorm(hidden_dim)
        self.out = nn.Linear(hidden_dim, num_classes)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        nn.init.xavier_uniform_(self.att1.weight)
        nn.init.zeros_(self.att1.bias)
        nn.init.xavier_uniform_(self.att2.weight)
        nn.init.zeros_(self.att2.bias)
        nn.init.xavier_uniform_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        with torch.no_grad():

            decay = torch.linspace(0.0, -1.0, steps=self.num_hops, dtype=self.hop_bias.dtype, device=self.hop_bias.device)
            self.hop_bias.copy_(decay)

    def forward(self, x: Tensor, edge_index: Tensor, edge_weight: Tensor) -> Tensor:
        del edge_index, edge_weight
        if x.dim() == 2:
            x = x.unsqueeze(1)
        if x.size(1) != self.num_hops:

            raise ValueError(f"GAMLP expected {self.num_hops} hop features, got {x.size(1)}")
        h_in = F.dropout(x, p=self.input_dropout, training=self.training)
        z = F.relu(self.proj(h_in))
        att_logits = self.att2(torch.tanh(self.att1(z))).squeeze(-1) + self.hop_bias.view(1, -1)
        att_logits = F.dropout(att_logits, p=self.att_dropout, training=self.training)
        att = torch.softmax(att_logits, dim=1)
        h = (att.unsqueeze(-1) * z).sum(dim=1)
        if self.residual_hop0:
            h = h + z[:, 0, :]
        h = self.norm(h)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.out(h)

class HomoCachedMLPNet(nn.Module):
    """Cached SGC/SIGN feature classifier for Planetoid graphs.

    The graph propagation is precomputed once, so this head is much cheaper per
    epoch than another message-passing auxiliary model.  A one-layer setting is
    the classic SGC-style linear classifier; two layers gives a lightweight SIGN
    MLP when concatenated powers are used.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_classes: int,
        dropout: float = 0.5,
        layers: int = 1,
    ):
        super().__init__()
        self.dropout = float(dropout)
        self.layers_count = max(1, int(layers))
        if self.layers_count == 1:
            self.lin = nn.Linear(in_dim, num_classes)
            self.norm = None
            self.out = None
        else:
            self.lin = nn.Linear(in_dim, hidden_dim)
            self.norm = nn.LayerNorm(hidden_dim)
            self.out = nn.Linear(hidden_dim, num_classes)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)
        if self.out is not None:
            nn.init.xavier_uniform_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, x: Tensor, edge_index: Tensor, edge_weight: Tensor) -> Tensor:
        del edge_index, edge_weight
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = self.lin(h)
        if self.out is None:
            return h
        h = self.norm(h)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.out(h)

def build_homophily_aux_models(args: argparse.Namespace, in_dim: int, hidden_dim: int, num_classes: int) -> nn.ModuleDict:
    models = nn.ModuleDict()
    if args.homo_aux == 'off':
        return models
    names = homophily_aux_names(args)
    for name in names:
        if name == 'appnp':
            models[name] = HomoAPPNPNet(
                in_dim=in_dim,
                hidden_dim=args.homo_hidden,
                num_classes=num_classes,
                dropout=args.homo_dropout,
                appnp_steps=args.homo_appnp_steps,
                appnp_alpha=args.homo_appnp_alpha,
            )
        elif name == 'gcn':
            models[name] = HomoGCNNet(
                in_dim=in_dim,
                hidden_dim=args.homo_hidden,
                num_classes=num_classes,
                dropout=args.homo_dropout,
            )
        elif name == 'gcnii':
            models[name] = HomoGCNIINet(
                in_dim=in_dim,
                hidden_dim=args.homo_hidden,
                num_classes=num_classes,
                dropout=args.homo_gcnii_dropout,
                layers=args.homo_gcnii_layers,
                alpha=args.homo_gcnii_alpha,
                theta=args.homo_gcnii_theta,
            )
        elif name == 'sgc':
            models[name] = HomoCachedMLPNet(
                in_dim=in_dim,
                hidden_dim=args.homo_hidden,
                num_classes=num_classes,
                dropout=args.homo_sgc_dropout,
                layers=args.homo_sgc_layers,
            )
        elif name == 'gpr':
            models[name] = HomoGPRNet(
                in_dim=in_dim,
                hidden_dim=args.homo_hidden,
                num_classes=num_classes,
                dropout=args.homo_gpr_dropout,
                gpr_steps=args.homo_gpr_steps,
                gpr_alpha=args.homo_gpr_alpha,
            )
        elif name == 'gamlp':
            gamlp_in_dim = in_dim + (num_classes if args.homo_gamlp_label != 'off' else 0)
            models[name] = HomoGAMLPNet(
                in_dim=gamlp_in_dim,
                hidden_dim=args.homo_hidden,
                num_classes=num_classes,
                num_hops=max(0, int(args.homo_gamlp_hops)) + 1,
                dropout=args.homo_gamlp_dropout,
                input_dropout=args.homo_gamlp_input_dropout,
                att_dropout=args.homo_gamlp_att_dropout,
                residual_hop0=not args.homo_gamlp_no_residual,
            )
        elif name == 'grand':
            models[name] = HomoGRANDNet(
                in_dim=in_dim,
                hidden_dim=args.homo_hidden,
                num_classes=num_classes,
                dropout=args.homo_grand_dropout,
                input_dropout=args.homo_grand_input_dropout,
                grand_steps=args.homo_grand_steps,
                grand_alpha=args.homo_grand_alpha,
                dropnode=args.homo_grand_dropnode,
                order_avg=not args.homo_grand_no_order_avg,
            )
        elif name == 'sign':
            sign_in_dim = in_dim * (max(0, int(args.homo_sign_hops)) + 1)
            models[name] = HomoCachedMLPNet(
                in_dim=sign_in_dim,
                hidden_dim=args.homo_hidden,
                num_classes=num_classes,
                dropout=args.homo_sign_dropout,
                layers=args.homo_sign_layers,
            )
        elif name == 'mlp':

            models[name] = HomoCachedMLPNet(
                in_dim=in_dim,
                hidden_dim=args.homo_hidden,
                num_classes=num_classes,
                dropout=args.homo_mlp_dropout,
                layers=args.homo_mlp_layers,
            )
        elif name in ('none', 'off'):
            continue
        else:
            raise ValueError(f"unknown --homo_aux_models entry: {name!r}; use appnp,gcn,gcnii,sgc,gpr,gamlp,grand,sign,mlp")
    return models

@torch.no_grad()
def build_train_label_prior(
    data,
    num_classes: int,
    edge_weight: Tensor,
    steps: int,
    alpha: float,
    train_strength: float = 1.0,
    clamp_train: bool = True,
    seed_base: str = 'uniform',
) -> Tensor:
    """Diffuse train labels into an unlabeled prior.

    The previous code used a uniform distribution on every unlabeled node before
    diffusion.  C&S/LP-style Planetoid methods often prefer zero-seeded labels,
    while Citeseer can benefit from a train-class-prior seed when isolated nodes
    would otherwise become nearly uniform.  We keep all seed variants as
    validation candidates rather than hard-coding one assumption.
    """
    labels = one_hot_labels(data.y, num_classes, dtype=data.x.dtype)
    train_mask = data.train_mask.bool()
    uniform = torch.full_like(labels, 1.0 / float(num_classes))
    seed_base = str(seed_base).lower()
    if seed_base in ('zero', 'zeros', 'none'):
        seed = torch.zeros_like(labels)
    elif seed_base in ('class', 'classprior', 'prior'):
        counts = labels[train_mask].sum(dim=0)
        class_prior = counts / counts.sum().clamp_min(1.0)
        seed = class_prior.unsqueeze(0).expand_as(labels).clone()
    else:
        seed = uniform.clone()
    train_strength = float(train_strength)
    seed[train_mask] = (1.0 - train_strength) * uniform[train_mask] + train_strength * labels[train_mask]
    h0 = seed
    h = seed
    for _ in range(int(steps)):
        h = (1.0 - float(alpha)) * propagate_weighted(h, data.edge_index, edge_weight) + float(alpha) * h0
        if clamp_train:
            h[train_mask] = labels[train_mask]
    return normalize_probability_rows(h)

@torch.no_grad()
def prepare_homophily_priors(args: argparse.Namespace, data, num_classes: int, edge_weight: Tensor) -> list:
    priors = []

    if args.homo_lp != 'off':
        norm_items = homophily_post_norm_items(data, edge_weight, args)
        seed_spec = str(getattr(args, 'homo_lp_seed', 'uniform')).strip().lower()
        if seed_spec in ('', 'auto'):
            seed_bases = ('uniform', 'zero', 'class') if is_planetoid_homophilic(getattr(args, 'data', -1)) else ('uniform',)
        else:
            seed_bases = parse_name_list(seed_spec, ('uniform',))
        for norm_name, norm_weight in norm_items:
            for seed_base in seed_bases:
                for steps in parse_int_grid(args.homo_lp_steps, (20, 50, 100)):
                    for alpha in parse_float_grid(args.homo_lp_alpha, (0.05, 0.10, 0.20)):
                        for strength in parse_float_grid(args.homo_lp_train_strength, (1.0,)):
                            prior = build_train_label_prior(
                                data=data,
                                num_classes=num_classes,
                                edge_weight=norm_weight,
                                steps=steps,
                                alpha=alpha,
                                train_strength=strength,
                                clamp_train=not args.homo_lp_no_clamp,
                                seed_base=seed_base,
                            )
                            priors.append((f"lp:{norm_name}:{seed_base}:s{steps}:a{alpha:g}:t{strength:g}", prior))

    if getattr(args, 'homo_feature_prior', 'auto') != 'off':
        for temp in parse_float_grid(getattr(args, 'homo_feature_prior_temps', '0.05,0.10,0.20'), (0.05, 0.10, 0.20)):
            priors.append((f"featproto:T{temp:g}", build_feature_prototype_prior(data, num_classes, temperature=temp, tfidf=False)))
            if getattr(args, 'homo_feature_prior_tfidf', 'auto') != 'off':
                priors.append((f"tfidfproto:T{temp:g}", build_feature_prototype_prior(data, num_classes, temperature=temp, tfidf=True)))

    if getattr(args, 'homo_text_prior', 'auto') != 'off':
        alphas = parse_float_grid(getattr(args, 'homo_text_prior_alpha', '0.1,1.0'), (0.1, 1.0))
        temps = parse_float_grid(getattr(args, 'homo_text_prior_temps', '1.0,2.0,4.0'), (1.0, 2.0, 4.0))
        use_binary = getattr(args, 'homo_text_prior_binary', 'auto') != 'off'
        for nb_alpha in alphas:
            for temp in temps:
                priors.append((
                    f"mnb:a{nb_alpha:g}:T{temp:g}",
                    build_multinomial_nb_prior(data, num_classes, alpha=nb_alpha, temperature=temp, binary=False),
                ))
                if use_binary:
                    priors.append((
                        f"bmnb:a{nb_alpha:g}:T{temp:g}",
                        build_multinomial_nb_prior(data, num_classes, alpha=nb_alpha, temperature=temp, binary=True),
                    ))
    return priors

@torch.no_grad()
def correct_and_smooth_probs(
    base_probs: Tensor,
    data,
    num_classes: int,
    edge_weight: Tensor,
    correct_steps: int,
    correct_alpha: float,
    correct_scale: float,
    smooth_steps: int,
    smooth_alpha: float,
    train_strength: float,
    autoscale: bool = False,
    autoscale_max: float = 10.0,
) -> Tensor:
    """Correct-and-Smooth style postprocessing.

    autoscale=True implements the common C&S trick of matching the propagated
    residual magnitude back to the observed training residual magnitude.  It is
    validation-selected and only used in Planetoid postprocessing.
    """
    labels = one_hot_labels(data.y, num_classes, dtype=base_probs.dtype)
    train_mask = data.train_mask.bool()

    residual0 = torch.zeros_like(base_probs)
    residual0[train_mask] = labels[train_mask] - base_probs[train_mask]
    residual = residual0
    for _ in range(int(correct_steps)):
        residual = (1.0 - float(correct_alpha)) * propagate_weighted(residual, data.edge_index, edge_weight) + float(correct_alpha) * residual0

    scale = float(correct_scale)
    if autoscale and train_mask.any():
        src_mag = residual0[train_mask].abs().sum(dim=-1).mean()
        dst_mag = residual[train_mask].abs().sum(dim=-1).mean().clamp_min(1e-12)
        auto = (src_mag / dst_mag).clamp(min=0.0, max=float(autoscale_max))
        scale = scale * float(auto.item())

    corrected = normalize_probability_rows(base_probs + scale * residual)
    h0 = corrected
    smooth = corrected
    for _ in range(int(smooth_steps)):
        smooth = (1.0 - float(smooth_alpha)) * propagate_weighted(smooth, data.edge_index, edge_weight) + float(smooth_alpha) * h0
        if train_strength > 0:
            smooth[train_mask] = (1.0 - float(train_strength)) * smooth[train_mask] + float(train_strength) * labels[train_mask]
    return normalize_probability_rows(smooth)

@torch.no_grad()
def adaptive_label_prior_mix(
    base_probs: Tensor,
    prior: Tensor,
    max_blend: float,
    tau: float,
    agreement_floor: float = 0.25,
) -> Tensor:
    """Node-wise LP blend that trusts the stronger local expert per node."""
    base_probs = normalize_probability_rows(base_probs)
    prior = normalize_probability_rows(prior)
    max_blend = min(max(float(max_blend), 0.0), 1.0)
    tau = max(float(tau), 1e-6)
    base_conf, base_pred = base_probs.max(dim=-1)
    prior_conf, prior_pred = prior.max(dim=-1)
    prior_advantage = torch.sigmoid((prior_conf - base_conf) / tau)
    node_blend = max_blend * prior_advantage
    agree = base_pred == prior_pred
    if agreement_floor > 0.0:
        node_blend = torch.where(
            agree,
            torch.maximum(node_blend, node_blend.new_full(node_blend.shape, max_blend * float(agreement_floor))),
            node_blend,
        )
    mixed = (1.0 - node_blend.unsqueeze(-1)) * base_probs + node_blend.unsqueeze(-1) * prior
    return normalize_probability_rows(mixed)

@torch.no_grad()
def pseudo_label_smooth_probs(
    base_probs: Tensor,
    data,
    num_classes: int,
    edge_weight: Tensor,
    confidence: float,
    steps: int,
    alpha: float,
) -> Tensor:
    labels = one_hot_labels(data.y, num_classes, dtype=base_probs.dtype)
    train_mask = data.train_mask.bool()
    conf, pred = base_probs.max(dim=-1)
    pseudo = one_hot_labels(pred, num_classes, dtype=base_probs.dtype)
    seed = base_probs.clone()
    pseudo_mask = (~train_mask) & (conf >= float(confidence))
    seed[pseudo_mask] = pseudo[pseudo_mask]
    seed[train_mask] = labels[train_mask]
    h0 = seed
    h = seed
    for _ in range(int(steps)):
        h = (1.0 - float(alpha)) * propagate_weighted(h, data.edge_index, edge_weight) + float(alpha) * h0
        h[train_mask] = labels[train_mask]
    return normalize_probability_rows(h)

@torch.no_grad()
def _acc_from_scores(scores: Tensor, y: Tensor, mask: Tensor) -> float:
    return accuracy(scores, y, mask)

@torch.no_grad()
def _candidate_stats(name: str, scores: Tensor, data) -> tuple:
    return (
        name,
        scores,
        _acc_from_scores(scores, data.y, data.train_mask),
        _acc_from_scores(scores, data.y, data.val_mask),
        _acc_from_scores(scores, data.y, data.test_mask),
    )

@torch.no_grad()
def binary_roc_auc(logits: Tensor, y: Tensor, mask: Tensor) -> float:
    mask = mask.bool()

    if mask.sum().item() == 0:
        raise ValueError("ROC AUC mask selected zero nodes")

    y_true = y[mask].detach().cpu().numpy()
    if np.unique(y_true).size < 2:
        raise ValueError(
            "ROC AUC requires both positive and negative labels in the split"
        )

    masked_logits = logits[mask]

    if masked_logits.dim() == 2 and masked_logits.size(-1) == 2:
        y_score = masked_logits[:, 1] - masked_logits[:, 0]
    elif masked_logits.dim() == 2 and masked_logits.size(-1) == 1:
        y_score = masked_logits[:, 0]
    elif masked_logits.dim() == 1:
        y_score = masked_logits
    else:
        raise ValueError(
            f"Unsupported logits shape for binary ROC AUC: "
            f"{tuple(masked_logits.shape)}"
        )

    return float(
        roc_auc_score(
            y_true=y_true,
            y_score=y_score.detach().cpu().numpy(),
        )
    )

def _simplex_weight_grid(n: int, step: float, max_candidates: int) -> list:
    """Small deterministic simplex grid for validation-selected logit stacking."""
    n = max(1, int(n))
    if n == 1:
        return [[1.0]]
    step = min(max(float(step), 1e-3), 1.0)
    levels = max(1, int(round(1.0 / step)))
    max_candidates = max(1, int(max_candidates))
    weights = []

    def rec(prefix, remaining, slots):
        if len(weights) >= max_candidates:
            return
        if slots == 1:
            counts = prefix + [remaining]

            if sum(1 for c in counts if c > 0) >= 2:
                weights.append([float(c) / float(levels) for c in counts])
            return
        for c in range(remaining + 1):
            rec(prefix + [c], remaining - c, slots - 1)
            if len(weights) >= max_candidates:
                return

    rec([], levels, n)

    weights.sort(key=lambda ws: (-sum(1 for w in ws if w > 0), max(ws)))
    return weights[:max_candidates]

@torch.no_grad()
def _add_stacked_ensemble_candidates(
    base_candidates: list,
    logits_by_name: dict,
    data,
    args: argparse.Namespace,
) -> None:
    """Append Planetoid-only validation-stacked head ensembles.

    The existing code already tries raw heads and pairwise raw+aux ensembles.  This
    helper adds small multi-head logit/probability/PoE ensembles, selected only by
    validation accuracy.  It is called only from the homophily evaluation path.
    """
    if getattr(args, 'homo_stack', 'auto') == 'off' or len(logits_by_name) < 2:
        return

    max_heads = max(2, int(getattr(args, 'homo_stack_max_heads', 4)))
    step = float(getattr(args, 'homo_stack_step', 0.25))
    max_candidates = max(1, int(getattr(args, 'homo_stack_max_candidates', 512)))
    modes = parse_name_list(getattr(args, 'homo_stack_modes', 'logit,prob,poe'), ('logit', 'prob', 'poe'))

    head_items = []
    for name, logits in logits_by_name.items():
        train_acc = _acc_from_scores(logits, data.y, data.train_mask)
        val_acc = _acc_from_scores(logits, data.y, data.val_mask)
        head_items.append((val_acc, train_acc, name, logits))
    head_items.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    head_items = head_items[:max_heads]
    if len(head_items) < 2:
        return

    names = [item[2] for item in head_items]
    logits_list = [item[3] for item in head_items]
    probs_list = [torch.softmax(logits, dim=-1) for logits in logits_list]
    log_probs_list = [torch.log_softmax(logits, dim=-1) for logits in logits_list]

    for weights in _simplex_weight_grid(len(head_items), step=step, max_candidates=max_candidates):
        active = [(name, w) for name, w in zip(names, weights) if w > 1e-12]
        if len(active) < 2:
            continue
        weight_tag = '+'.join([f"{name}{w:.2g}" for name, w in active])
        if 'logit' in modes:
            stacked = None
            for w, logits in zip(weights, logits_list):
                if w <= 0:
                    continue
                term = logits * float(w)
                stacked = term if stacked is None else stacked + term
            if stacked is not None:
                base_candidates.append(_candidate_stats(f"stack:logit:{weight_tag}", stacked, data))
        if 'prob' in modes:
            stacked_prob = None
            for w, probs in zip(weights, probs_list):
                if w <= 0:
                    continue
                term = probs * float(w)
                stacked_prob = term if stacked_prob is None else stacked_prob + term
            if stacked_prob is not None:
                base_candidates.append(_candidate_stats(f"stack:prob:{weight_tag}", normalize_probability_rows(stacked_prob), data))
        if 'poe' in modes:
            stacked_log_prob = None
            for w, log_probs in zip(weights, log_probs_list):
                if w <= 0:
                    continue
                term = log_probs * float(w)
                stacked_log_prob = term if stacked_log_prob is None else stacked_log_prob + term
            if stacked_log_prob is not None:
                base_candidates.append(_candidate_stats(f"stack:poe:{weight_tag}", torch.softmax(stacked_log_prob, dim=-1), data))

    conf_temps = parse_float_grid(getattr(args, 'homo_stack_conf_temps', '0.05,0.10,0.20'), (0.05, 0.10, 0.20))
    if conf_temps and len(probs_list) >= 2:
        probs = torch.stack(probs_list, dim=0)
        eps = 1e-12
        entropy = -(probs.clamp_min(eps) * probs.clamp_min(eps).log()).sum(dim=-1)
        max_entropy = math.log(max(2, probs.size(-1)))
        confidence = 1.0 - entropy / max_entropy
        for tau in conf_temps:
            tau = max(float(tau), 1e-6)
            node_w = torch.softmax(confidence / tau, dim=0)
            mixed = (node_w.unsqueeze(-1) * probs).sum(dim=0)
            base_candidates.append(_candidate_stats(f"stack:confprob:t{tau:g}", normalize_probability_rows(mixed), data))

@torch.no_grad()
def select_homophily_candidate(
    logits_by_name: dict,
    data,
    num_classes: int,
    edge_weight: Tensor,
    args: argparse.Namespace,
    hom_priors: Optional[list],
    full_post: bool = True,
) -> tuple:
    """Validation-select among raw GARC, auxiliary heads, ensembles, LP, and C&S.

    The test mask is never used for selection.  Raw GARC is always a candidate,
    so a bad homophily candidate can only be selected if it improves validation.
    """
    temps = parse_float_grid(args.homo_eval_temps, (0.5, 0.7, 1.0, 1.5))
    ens_weights = parse_float_grid(args.homo_ens_weights, (0.25, 0.50, 0.75))
    base_candidates = []

    for name, logits in logits_by_name.items():
        base_candidates.append(_candidate_stats(name, logits, data))
        for temp in temps:
            if abs(temp - 1.0) < 1e-12:
                continue
            probs = torch.softmax(logits / float(temp), dim=-1)
            base_candidates.append(_candidate_stats(f"{name}:T{temp:g}", probs, data))

    if hom_priors is None:
        hom_priors = []
    for prior_name, prior in hom_priors:

        if (not is_static_text_prior_name(prior_name)) or getattr(args, '_homo_stack_now', False):
            base_candidates.append(_candidate_stats(prior_name, prior, data))

    raw_logits = logits_by_name.get('garc')
    aux_names = [name for name in logits_by_name.keys() if name != 'garc']
    if raw_logits is not None:
        for aux_name in aux_names:
            aux_logits = logits_by_name[aux_name]
            for w in ens_weights:
                if not 0.0 <= float(w) <= 1.0:
                    raise ValueError("homo_ens_weights must be in [0,1]")
                ens_logits = (1.0 - float(w)) * raw_logits + float(w) * aux_logits
                base_candidates.append(_candidate_stats(f"ens:{aux_name}:w{w:g}", ens_logits, data))
                for temp in temps:
                    if abs(temp - 1.0) < 1e-12:
                        continue
                    probs = torch.softmax(ens_logits / float(temp), dim=-1)
                    base_candidates.append(_candidate_stats(f"ens:{aux_name}:w{w:g}:T{temp:g}", probs, data))

        if len(aux_names) >= 2:
            aux_mean = torch.stack([logits_by_name[name] for name in aux_names], dim=0).mean(dim=0)
            for w in ens_weights:
                ens_logits = (1.0 - float(w)) * raw_logits + float(w) * aux_mean
                base_candidates.append(_candidate_stats(f"ens:auxmean:w{w:g}", ens_logits, data))
                for temp in temps:
                    if abs(temp - 1.0) < 1e-12:
                        continue
                    probs = torch.softmax(ens_logits / float(temp), dim=-1)
                    base_candidates.append(_candidate_stats(f"ens:auxmean:w{w:g}:T{temp:g}", probs, data))

    if full_post and getattr(args, '_homo_stack_now', False):
        _add_stacked_ensemble_candidates(base_candidates, logits_by_name, data, args)

    best = max(base_candidates, key=lambda item: (item[3], item[2]))

    top_k = max(1, int(args.homo_post_topk))
    top_base = sorted(base_candidates, key=lambda item: (item[3], item[2]), reverse=True)[:top_k]

    if not full_post:
        best_name, best_scores, train_acc, val_acc, test_acc = best
        diag = {
            'raw_val': _acc_from_scores(logits_by_name['garc'], data.y, data.val_mask),
            'raw_test': _acc_from_scores(logits_by_name['garc'], data.y, data.test_mask),
        }
        for name, logits in logits_by_name.items():
            if name != 'garc':
                diag[f'{name}_val'] = _acc_from_scores(logits, data.y, data.val_mask)
                diag[f'{name}_test'] = _acc_from_scores(logits, data.y, data.test_mask)
        return train_acc, val_acc, test_acc, diag, best_name

    post_norm_items = homophily_post_norm_items(data, edge_weight, args)

    if getattr(args, 'homo_dist_align', 'auto') != 'off':

        da_topk = max(1, int(getattr(args, 'homo_dist_align_topk', 24)))
        da_bases = sorted(base_candidates, key=lambda item: (item[3], item[2]), reverse=True)[:da_topk]
        for base_name, base_scores, _, _, _ in da_bases:
            base_probs = scores_to_probs(base_scores)
            for strength in parse_float_grid(getattr(args, 'homo_dist_align_strength', '0.25,0.50,0.75,1.0'), (0.25, 0.50, 0.75, 1.0)):
                probs = distribution_align_probs(
                    base_probs=base_probs,
                    data=data,
                    num_classes=num_classes,
                    strength=float(strength),
                    scope=getattr(args, 'homo_dist_align_scope', 'unlabeled'),
                )
                cand = _candidate_stats(f"{base_name}+da:s{strength:g}", probs, data)
                if (cand[3], cand[2]) > (best[3], best[2]):
                    best = cand

    lp_blends = parse_float_grid(args.homo_lp_blend, (0.10, 0.20, 0.35, 0.50, 0.65))
    if args.homo_lp != 'off' and hom_priors:
        for base_name, base_scores, _, _, _ in top_base:
            base_probs = scores_to_probs(base_scores)
            log_base = torch.log(base_probs.clamp_min(1e-12))
            for prior_name, prior in hom_priors:
                log_prior = torch.log(prior.clamp_min(1e-12))
                for blend in lp_blends:
                    blend = float(blend)
                    if not 0.0 <= blend <= 1.0:
                        raise ValueError("homo_lp_blend values must be in [0,1]")
                    mix = normalize_probability_rows((1.0 - blend) * base_probs + blend * prior)
                    cand = _candidate_stats(f"{base_name}+mix:{prior_name}:b{blend:g}", mix, data)
                    if (cand[3], cand[2]) > (best[3], best[2]):
                        best = cand
                    poe = normalize_probability_rows(torch.exp((1.0 - blend) * log_base + blend * log_prior))
                    cand = _candidate_stats(f"{base_name}+poe:{prior_name}:b{blend:g}", poe, data)
                    if (cand[3], cand[2]) > (best[3], best[2]):
                        best = cand
                    if getattr(args, 'homo_adaptive_lp', 'auto') != 'off':
                        for tau in parse_float_grid(getattr(args, 'homo_adaptive_lp_taus', '0.03,0.05,0.10'), (0.03, 0.05, 0.10)):
                            amix = adaptive_label_prior_mix(base_probs, prior, max_blend=blend, tau=tau)
                            cand = _candidate_stats(f"{base_name}+amix:{prior_name}:b{blend:g}:tau{tau:g}", amix, data)
                            if (cand[3], cand[2]) > (best[3], best[2]):
                                best = cand

    if args.homo_pred_smooth != 'off':
        p_steps = parse_int_grid(args.homo_pred_smooth_steps, (4, 8, 16))
        p_alphas = parse_float_grid(args.homo_pred_smooth_alpha, (0.10, 0.20))
        p_blends = parse_float_grid(args.homo_pred_smooth_blend, (0.50, 1.0))
        p_strengths = parse_float_grid(args.homo_pred_smooth_train_strength, (0.0, 1.0))
        labels = one_hot_labels(data.y, num_classes, dtype=data.x.dtype)
        train_mask = data.train_mask.bool()
        for base_name, base_scores, _, _, _ in top_base:
            base_probs = scores_to_probs(base_scores)
            for norm_name, norm_weight in post_norm_items:
                norm_tag = f":n{norm_name}" if norm_name != 'sym' else ""
                for steps in p_steps:
                    for alpha in p_alphas:
                        smooth = appnp_propagate(base_probs, data.edge_index, norm_weight, alpha=alpha, steps=steps)
                        for strength in p_strengths:
                            smooth_cur = smooth
                            if strength > 0:
                                smooth_cur = smooth.clone()
                                smooth_cur[train_mask] = (1.0 - float(strength)) * smooth_cur[train_mask] + float(strength) * labels[train_mask]
                            smooth_cur = normalize_probability_rows(smooth_cur)
                            for blend in p_blends:
                                blend = float(blend)
                                if not 0.0 <= blend <= 1.0:
                                    raise ValueError("homo_pred_smooth_blend values must be in [0,1]")
                                probs = normalize_probability_rows((1.0 - blend) * base_probs + blend * smooth_cur)
                                cand = _candidate_stats(
                                    f"{base_name}+ps{norm_tag}:s{steps}:a{alpha:g}:b{blend:g}:t{strength:g}",
                                    probs,
                                    data,
                                )
                                if (cand[3], cand[2]) > (best[3], best[2]):
                                    best = cand

    if args.homo_cs != 'off':
        c_steps = parse_int_grid(args.homo_cs_correct_steps, (10, 20, 50))
        c_alphas = parse_float_grid(args.homo_cs_correct_alpha, (0.10, 0.20, 0.50))
        c_scales = parse_float_grid(args.homo_cs_correct_scale, (0.5, 1.0, 2.0))
        s_steps = parse_int_grid(args.homo_cs_smooth_steps, (5, 10, 20))
        s_alphas = parse_float_grid(args.homo_cs_smooth_alpha, (0.10, 0.20, 0.50))
        strengths = parse_float_grid(args.homo_cs_train_strength, (0.5, 1.0))
        autoscale_flags = (False, True) if getattr(args, 'homo_cs_autoscale', 'auto') != 'off' else (False,)
        autoscale_max = float(getattr(args, 'homo_cs_autoscale_max', 10.0))
        for base_name, base_scores, _, _, _ in top_base:
            base_probs = scores_to_probs(base_scores)
            for norm_name, norm_weight in post_norm_items:
                norm_tag = f":n{norm_name}" if norm_name != 'sym' else ""
                for autoscale in autoscale_flags:
                    auto_tag = ":auto" if autoscale else ""
                    for cs in c_steps:
                        for ca in c_alphas:
                            for scale in c_scales:
                                for ss in s_steps:
                                    for sa in s_alphas:
                                        for strength in strengths:
                                            probs = correct_and_smooth_probs(
                                                base_probs=base_probs,
                                                data=data,
                                                num_classes=num_classes,
                                                edge_weight=norm_weight,
                                                correct_steps=cs,
                                                correct_alpha=ca,
                                                correct_scale=scale,
                                                smooth_steps=ss,
                                                smooth_alpha=sa,
                                                train_strength=strength,
                                                autoscale=autoscale,
                                                autoscale_max=autoscale_max,
                                            )
                                            cand = _candidate_stats(
                                                f"{base_name}+cs{norm_tag}{auto_tag}:c{cs}:ca{ca:g}:sc{scale:g}:s{ss}:sa{sa:g}:t{strength:g}",
                                                probs,
                                                data,
                                            )
                                            if (cand[3], cand[2]) > (best[3], best[2]):
                                                best = cand

    if args.homo_pseudo != 'off':
        thresholds = parse_float_grid(args.homo_pseudo_conf, (0.90, 0.95, 0.98))
        p_steps = parse_int_grid(args.homo_pseudo_steps, (10, 20, 50))
        p_alphas = parse_float_grid(args.homo_pseudo_alpha, (0.05, 0.10, 0.20))
        for base_name, base_scores, _, _, _ in top_base:
            base_probs = scores_to_probs(base_scores)
            for norm_name, norm_weight in post_norm_items:
                norm_tag = f":n{norm_name}" if norm_name != 'sym' else ""
                for conf in thresholds:
                    for steps in p_steps:
                        for alpha in p_alphas:
                            probs = pseudo_label_smooth_probs(
                                base_probs=base_probs,
                                data=data,
                                num_classes=num_classes,
                                edge_weight=norm_weight,
                                confidence=conf,
                                steps=steps,
                                alpha=alpha,
                            )
                            cand = _candidate_stats(f"{base_name}+pseudo{norm_tag}:cf{conf:g}:s{steps}:a{alpha:g}", probs, data)
                            if (cand[3], cand[2]) > (best[3], best[2]):
                                best = cand

    best_name, best_scores, train_acc, val_acc, test_acc = best
    diag = {
        'raw_val': _acc_from_scores(logits_by_name['garc'], data.y, data.val_mask),
        'raw_test': _acc_from_scores(logits_by_name['garc'], data.y, data.test_mask),
    }
    for name, logits in logits_by_name.items():
        if name != 'garc':
            diag[f'{name}_val'] = _acc_from_scores(logits, data.y, data.val_mask)
            diag[f'{name}_test'] = _acc_from_scores(logits, data.y, data.test_mask)
    return train_acc, val_acc, test_acc, diag, best_name

# -----------------------------------------------------------------------------
# Training / evaluation
# -----------------------------------------------------------------------------

@torch.no_grad()
def evaluate(
    model: nn.Module,
    data,
    homo_models: Optional[nn.ModuleDict] = None,
    norm_edge_weight: Optional[Tensor] = None,
    args: Optional[argparse.Namespace] = None,
    num_classes: Optional[int] = None,
    hom_priors: Optional[list] = None,
    full_post: bool = True,
) -> Tuple[float, float, float, dict, str]:
    model.eval()
    logits = model(data.x, data.edge_index)
    logits_by_name = {'garc': logits}

    use_homo_eval = (
        args is not None
        and is_planetoid_homophilic(args.data)
        and args.homo_aux != 'off'
        and homo_models is not None
        and len(homo_models) > 0
        and norm_edge_weight is not None
        and num_classes is not None
    )

    if use_homo_eval:
        for name, aux_model in homo_models.items():
            aux_model.eval()
            logits_by_name[name] = forward_homophily_aux(name, aux_model, data, norm_edge_weight)
        return select_homophily_candidate(
            logits_by_name=logits_by_name,
            data=data,
            num_classes=int(num_classes),
            edge_weight=norm_edge_weight,
            args=args,
            hom_priors=hom_priors,
            full_post=full_post,
        )

    metric_fn = (
        binary_roc_auc
        if args is not None and args.data == 1
        else accuracy
    )

    train_acc = metric_fn(logits, data.y, data.train_mask)
    val_acc = metric_fn(logits, data.y, data.val_mask)
    test_acc = metric_fn(logits, data.y, data.test_mask)
    diag = {'raw_val': val_acc, 'raw_test': test_acc}
    return train_acc, val_acc, test_acc, diag, 'garc'

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GARC: Graph Anti-Reflection Coating")
    parser.add_argument('data', type=int, help='0=RomanEmpire,1=Minesweeper,2=AmazonRatings,3=Chameleon,4=Squirrel,5=Actor,6=Cornell,7=Texas,else=Wisconsin')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--cpu_threads', type=int, default=4, help='CPU threads for the Wikipedia boost; <=0 keeps PyTorch default')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--split', type=int, default=0, help='official split column when masks contain multiple splits')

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
    parser.add_argument('--no_self_loops', action='store_true', help='do not add remaining self loops (non-Wikipedia or Wikipedia undirected mode)')
    parser.add_argument('--no_undirected', action='store_true', help='do not convert edge_index to undirected (non-Wikipedia datasets)')
    parser.add_argument(
        '--wikipedia_graph_mode',
        type=str,
        default='dag',
        choices=['dag', 'directed', 'undirected'],
        help=(
            'graph structure for Chameleon/Squirrel: dag removes self-loops/cycle edges; '
            'directed keeps the official filtered directed graph; undirected symmetrizes it'
        ),
    )
    parser.add_argument(
        '--wikipedia_dag_strategy',
        type=str,
        default='auto',
        choices=['auto', 'dfs', 'greedy'],
        help='DAG construction for ids 3/4; auto keeps the higher-retention label-free candidate',
    )
    parser.add_argument(
        '--wikipedia_boost',
        type=str,
        default='auto',
        choices=['auto', 'off'],
        help='enable the Chameleon/Squirrel-only directed DAG expert and validation-selected ensemble',
    )
    parser.add_argument('--wikipedia_hidden', type=int, default=-1, help='directed DAG expert width; auto if negative')
    parser.add_argument('--wikipedia_adj_rank', type=int, default=-1, help='low-rank adjacency-view width; auto if negative')
    parser.add_argument('--wikipedia_dropout', type=float, default=-1.0)
    parser.add_argument('--wikipedia_input_dropout', type=float, default=-1.0)
    parser.add_argument('--wikipedia_channel_dropout', type=float, default=-1.0)
    parser.add_argument('--wikipedia_lr', type=float, default=-1.0)
    parser.add_argument('--wikipedia_weight_decay', type=float, default=-1.0)
    parser.add_argument('--wikipedia_ens_loss_weight', type=float, default=-1.0)
    parser.add_argument('--wikipedia_tfidf', type=str, default='auto', choices=['auto', 'on', 'off'])
    parser.add_argument('--wikipedia_stack_step', type=float, default=0.25)
    parser.add_argument('--wikipedia_stack_max_candidates', type=int, default=128)
    parser.add_argument('--wikipedia_prior', type=str, default='auto', choices=['auto', 'off'])
    parser.add_argument('--wikipedia_prior_steps', type=str, default='1,2,4')
    parser.add_argument('--wikipedia_prior_alpha', type=str, default='0.05,0.10,0.20')
    parser.add_argument('--wikipedia_prior_blend', type=str, default='0.10,0.20,0.35,0.50')
    parser.add_argument('--wikipedia_prior_topk', type=int, default=6)
    parser.add_argument('--wikipedia_ema', type=str, default='auto', choices=['auto', 'off'])
    parser.add_argument('--wikipedia_ema_decay', type=float, default=-1.0)
    parser.add_argument('--wikipedia_ema_start', type=int, default=-1)
    parser.add_argument('--save_path', type=str, default='', help='optional path to save best model state_dict')

    parser.add_argument('--homo_aux', type=str, default='auto', choices=['auto', 'off'], help='enable Planetoid-only auxiliary heads')
    parser.add_argument('--homo_profile', type=str, default='auto', choices=['auto', 'none', 'fast', 'strong'], help='Planetoid-only speed/accuracy profile')
    parser.add_argument('--homo_aux_models', type=str, default='auto', help='auto or comma-separated heads: appnp,gcn,gcnii,sgc,gpr,gamlp,grand,sign,mlp')
    parser.add_argument('--homo_hidden', type=int, default=-1)
    parser.add_argument('--homo_dropout', type=float, default=-1.0)
    parser.add_argument('--homo_gcnii_layers', type=int, default=-1, help='Planetoid-only GCNII auxiliary depth; auto if negative')
    parser.add_argument('--homo_gcnii_dropout', type=float, default=-1.0)
    parser.add_argument('--homo_gcnii_alpha', type=float, default=0.10, help='GCNII initial residual strength')
    parser.add_argument('--homo_gcnii_theta', type=float, default=0.50, help='GCNII identity-mapping schedule scale')
    parser.add_argument('--homo_lr', type=float, default=-1.0)
    parser.add_argument('--homo_weight_decay', type=float, default=-1.0)
    parser.add_argument('--homo_aux_loss_weight', type=float, default=1.0)
    parser.add_argument('--homo_ens_loss_weight', type=float, default=0.25)
    parser.add_argument('--homo_ens_train_weight', type=float, default=0.50)
    parser.add_argument('--homo_label_smooth', type=float, default=0.0)
    parser.add_argument('--homo_appnp_steps', type=int, default=10)
    parser.add_argument('--homo_appnp_alpha', type=float, default=0.10)
    parser.add_argument('--no_homo_row_norm', action='store_true', help='disable row feature normalization for data ids 0,1')

    parser.add_argument('--homo_sgc_steps', type=int, default=-1, help='cached SGC feature propagation depth')
    parser.add_argument('--homo_sgc_layers', type=int, default=1, help='1=linear SGC, 2=small cached MLP')
    parser.add_argument('--homo_sgc_dropout', type=float, default=0.0)
    parser.add_argument('--homo_sign_hops', type=int, default=2, help='SIGN concat powers when sign head is enabled')
    parser.add_argument('--homo_sign_layers', type=int, default=2)
    parser.add_argument('--homo_sign_dropout', type=float, default=0.5)
    parser.add_argument('--homo_mlp_layers', type=int, default=2, help='feature-only Planetoid MLP auxiliary layers')
    parser.add_argument('--homo_mlp_dropout', type=float, default=-1.0)
    parser.add_argument('--homo_gpr_steps', type=int, default=-1, help='learned GPR auxiliary propagation depth; auto if negative')
    parser.add_argument('--homo_gpr_alpha', type=float, default=-1.0, help='PPR-shaped initialization for learned GPR weights; auto if negative')
    parser.add_argument('--homo_gpr_dropout', type=float, default=-1.0)
    parser.add_argument('--homo_gamlp_hops', type=int, default=-1, help='cached multi-hop GAMLP feature depth; auto if negative')
    parser.add_argument('--homo_gamlp_dropout', type=float, default=-1.0)
    parser.add_argument('--homo_gamlp_input_dropout', type=float, default=-1.0)
    parser.add_argument('--homo_gamlp_att_dropout', type=float, default=0.0)
    parser.add_argument('--homo_gamlp_label', type=str, default='auto', choices=['auto', 'off'], help='append train-label diffusion features to GAMLP hops')
    parser.add_argument('--homo_gamlp_label_norm', type=str, default='row', choices=['row', 'sym'], help='normalization for GAMLP train-label diffusion')
    parser.add_argument('--homo_gamlp_label_seed', type=str, default='zero', choices=['zero', 'class'], help='unlabeled seed baseline for GAMLP label features')
    parser.add_argument('--homo_gamlp_label_scale', type=float, default=-1.0, help='scale appended label features; auto if negative')
    parser.add_argument('--homo_gamlp_label_self', action='store_true', help='allow self-loops in GAMLP label diffusion; default removes them')
    parser.add_argument('--homo_gamlp_no_residual', action='store_true', help='disable hop-0 residual in GAMLP expert')
    parser.add_argument('--homo_grand_steps', type=int, default=-1, help='GRAND random propagation depth; auto if negative')
    parser.add_argument('--homo_grand_alpha', type=float, default=-1.0, help='restart weight during GRAND feature propagation; auto if negative')
    parser.add_argument('--homo_grand_dropnode', type=float, default=-1.0, help='node-wise feature dropout for GRAND graph augmentations; auto if negative')
    parser.add_argument('--homo_grand_dropout', type=float, default=-1.0)
    parser.add_argument('--homo_grand_input_dropout', type=float, default=0.0)
    parser.add_argument('--homo_grand_samples', type=int, default=-1, help='number of GRAND stochastic views per training step; auto if negative')
    parser.add_argument('--homo_grand_cons_weight', type=float, default=-1.0, help='unlabeled consistency weight for GRAND; auto if negative')
    parser.add_argument('--homo_grand_cons_temp', type=float, default=0.5)
    parser.add_argument('--homo_grand_cons_rampup', type=int, default=-1)
    parser.add_argument('--homo_grand_no_order_avg', action='store_true', help='use the final random-propagated feature only instead of averaging orders')

    parser.add_argument('--homo_eval_temps', type=str, default='0.5,0.7,1.0,1.5')
    parser.add_argument('--homo_ens_weights', type=str, default='0.25,0.50,0.75')
    parser.add_argument('--homo_stack', type=str, default='auto', choices=['auto', 'off'], help='validation-selected multi-head logit/probability stacking')
    parser.add_argument('--homo_stack_max_heads', type=int, default=4)
    parser.add_argument('--homo_stack_step', type=float, default=0.25)
    parser.add_argument('--homo_stack_max_candidates', type=int, default=512)
    parser.add_argument('--homo_stack_modes', type=str, default='logit,prob,poe')
    parser.add_argument('--homo_stack_conf_temps', type=str, default='0.05,0.10,0.20')
    parser.add_argument('--homo_post_topk', type=int, default=1)
    parser.add_argument('--homo_full_eval_every', type=int, default=5, help='run expensive LP/C&S grids every k evals; base candidates are evaluated every eval')
    parser.add_argument('--homo_post_norms', type=str, default='auto', help='postprocess diffusion normalizations: auto,sym,row')

    parser.add_argument('--homo_lp', type=str, default='auto', choices=['auto', 'off'], help='validation-selected train-label prior mixing for data ids 0,1,2')
    parser.add_argument('--homo_lp_steps', type=str, default='20,50,100')
    parser.add_argument('--homo_lp_alpha', type=str, default='0.05,0.10,0.20')
    parser.add_argument('--homo_lp_train_strength', type=str, default='1.0')
    parser.add_argument('--homo_lp_seed', type=str, default='auto', help='LP seed base: auto,uniform,zero,class or comma-separated')
    parser.add_argument('--homo_lp_blend', type=str, default='0.10,0.20,0.35,0.50,0.65')
    parser.add_argument('--homo_adaptive_lp', type=str, default='auto', choices=['auto', 'off'], help='node-wise confidence-adaptive LP/prior mixing')
    parser.add_argument('--homo_adaptive_lp_taus', type=str, default='0.03,0.05,0.10')
    parser.add_argument('--homo_lp_no_clamp', action='store_true')
    parser.add_argument('--homo_feature_prior', type=str, default='auto', choices=['auto', 'off'], help='add train-label feature-centroid prior candidates')
    parser.add_argument('--homo_feature_prior_temps', type=str, default='0.05,0.10,0.20')
    parser.add_argument('--homo_feature_prior_tfidf', type=str, default='auto', choices=['auto', 'off'], help='also evaluate TF-IDF centroid prior candidates')
    parser.add_argument('--homo_text_prior', type=str, default='auto', choices=['auto', 'off'], help='add train-label Naive-Bayes text prior candidates')
    parser.add_argument('--homo_text_prior_alpha', type=str, default='0.1,1.0')
    parser.add_argument('--homo_text_prior_temps', type=str, default='1.0,2.0,4.0')
    parser.add_argument('--homo_text_prior_binary', type=str, default='auto', choices=['auto', 'off'], help='also evaluate binarized Multinomial-NB text priors')
    parser.add_argument('--homo_dist_align', type=str, default='auto', choices=['auto', 'off'], help='validation-selected class distribution alignment candidates')
    parser.add_argument('--homo_dist_align_strength', type=str, default='0.25,0.50,0.75,1.0')
    parser.add_argument('--homo_dist_align_scope', type=str, default='unlabeled')
    parser.add_argument('--homo_dist_align_topk', type=int, default=24)

    parser.add_argument('--homo_pred_smooth', type=str, default='auto', choices=['auto', 'off'], help='validation-selected prediction smoothing candidates')
    parser.add_argument('--homo_pred_smooth_steps', type=str, default='4,8,16')
    parser.add_argument('--homo_pred_smooth_alpha', type=str, default='0.10,0.20')
    parser.add_argument('--homo_pred_smooth_blend', type=str, default='0.50,1.0')
    parser.add_argument('--homo_pred_smooth_train_strength', type=str, default='0.0,1.0')

    parser.add_argument('--homo_cs', type=str, default='auto', choices=['auto', 'off'], help='validation-selected Correct&Smooth-style postprocessing')
    parser.add_argument('--homo_cs_correct_steps', type=str, default='10,20')
    parser.add_argument('--homo_cs_correct_alpha', type=str, default='0.10,0.20')
    parser.add_argument('--homo_cs_correct_scale', type=str, default='0.5,1.0')
    parser.add_argument('--homo_cs_smooth_steps', type=str, default='8,16')
    parser.add_argument('--homo_cs_smooth_alpha', type=str, default='0.10,0.20')
    parser.add_argument('--homo_cs_train_strength', type=str, default='1.0')
    parser.add_argument('--homo_cs_autoscale', type=str, default='auto', choices=['auto', 'off'], help='also evaluate autoscaled C&S correction candidates')
    parser.add_argument('--homo_cs_autoscale_max', type=float, default=10.0)

    parser.add_argument('--homo_prior_loss_weight', type=float, default=-1.0, help='auto if negative; KL to confident train-label diffusion prior')
    parser.add_argument('--homo_prior_loss_conf', type=float, default=-1.0)
    parser.add_argument('--homo_prior_loss_steps', type=int, default=-1)
    parser.add_argument('--homo_prior_loss_alpha', type=float, default=-1.0)
    parser.add_argument('--homo_prior_loss_temp', type=float, default=1.0)
    parser.add_argument('--homo_prior_aux_weight', type=float, default=0.75, help='blend aux mean into logits used for prior loss')

    parser.add_argument('--homo_refine', type=str, default='auto', choices=['auto', 'off'], help='post-training Planetoid-only pseudo-label fine-tuning')
    parser.add_argument('--homo_refine_epochs', type=int, default=-1, help='auto if negative')
    parser.add_argument('--homo_refine_lr_scale', type=float, default=-1.0, help='scale main/homo learning rates during refinement')
    parser.add_argument('--homo_refine_weight', type=float, default=-1.0, help='pseudo-label CE weight during refinement; auto if negative')
    parser.add_argument('--homo_refine_conf', type=str, default='auto', help='comma-separated pseudo-label confidence thresholds or auto')
    parser.add_argument('--homo_refine_max_per_class', type=int, default=-1, help='max pseudo nodes per class; auto if negative')
    parser.add_argument('--homo_refine_min_nodes', type=int, default=-1, help='skip a threshold if fewer pseudo nodes are selected; auto if negative')
    parser.add_argument('--homo_refine_scope', type=str, default='head', choices=['head', 'full'], help='head=freeze GARC body and tune classifier/aux heads; full=tune all')
    parser.add_argument('--homo_refine_include_eval', action='store_true', help='allow val/test nodes to receive pseudo-label loss; off keeps validation clean')

    parser.add_argument('--homo_pseudo', type=str, default='auto', choices=['auto', 'off'], help='validation-selected pseudo-label propagation candidates')
    parser.add_argument('--homo_pseudo_conf', type=str, default='0.90,0.95,0.98')
    parser.add_argument('--homo_pseudo_steps', type=str, default='10,20,50')
    parser.add_argument('--homo_pseudo_alpha', type=str, default='0.05,0.10,0.20')

    parser.add_argument('--homo_ema', type=str, default='auto', choices=['auto', 'off'], help='validation-select a Planetoid-only shadow EMA checkpoint')
    parser.add_argument('--homo_ema_decay', type=float, default=-1.0, help='auto if negative')
    parser.add_argument('--homo_ema_start', type=int, default=-1, help='epoch to start averaging; auto if negative')
    parser.add_argument('--homo_ema_eval_every', type=int, default=1, help='evaluate EMA every k evals after it is ready')

    parser.add_argument('--homo_snapshot_soup', type=str, default='auto', choices=['auto', 'off'], help='final Planetoid-only top-k checkpoint soup selection')
    parser.add_argument('--homo_snapshot_topk', type=int, default=5, help='number of high-validation checkpoints kept on CPU')
    parser.add_argument('--homo_soup_max_k', type=int, default=5, help='maximum number of checkpoints averaged for final soup candidates')
    parser.add_argument('--homo_soup_val_temp', type=float, default=0.01, help='validation-accuracy temperature for weighted soup')

    parser.add_argument('--homo_mc_dropout', type=str, default='auto', choices=['auto', 'off'], help='final Planetoid-only MC-dropout candidate evaluation')
    parser.add_argument('--homo_mc_samples', type=int, default=-1, help='auto if negative')
    parser.add_argument('--homo_mc_topk', type=int, default=3, help='number of final deterministic states to MC-evaluate')
    return parser.parse_args()

def apply_homophily_profile(args: argparse.Namespace) -> None:
    """Fill Planetoid-only auto defaults without touching heterophilic ids."""
    if not is_planetoid_homophilic(args.data) or args.homo_aux == 'off':

        if args.homo_hidden < 0:
            args.homo_hidden = 64
        if args.homo_dropout < 0:
            args.homo_dropout = 0.6
        if args.homo_gcnii_layers < 0:
            args.homo_gcnii_layers = 8
        if args.homo_gcnii_dropout < 0:
            args.homo_gcnii_dropout = args.homo_dropout
        if args.homo_lr < 0:
            args.homo_lr = 1e-2
        if args.homo_weight_decay < 0:
            args.homo_weight_decay = 5e-4
        if args.homo_sgc_steps < 0:
            args.homo_sgc_steps = 2
        if args.homo_mlp_dropout < 0:
            args.homo_mlp_dropout = 0.6
        if args.homo_gpr_steps < 0:
            args.homo_gpr_steps = 8
        if args.homo_gpr_alpha < 0:
            args.homo_gpr_alpha = 0.10
        if args.homo_gpr_dropout < 0:
            args.homo_gpr_dropout = args.homo_dropout
        if args.homo_gamlp_hops < 0:
            args.homo_gamlp_hops = 3
        if args.homo_gamlp_dropout < 0:
            args.homo_gamlp_dropout = args.homo_dropout
        if args.homo_gamlp_input_dropout < 0:
            args.homo_gamlp_input_dropout = 0.10
        if args.homo_gamlp_label_scale < 0:
            args.homo_gamlp_label_scale = 1.0
        if args.homo_grand_steps < 0:
            args.homo_grand_steps = 4
        if args.homo_grand_alpha < 0:
            args.homo_grand_alpha = 0.0
        if args.homo_grand_dropnode < 0:
            args.homo_grand_dropnode = 0.5
        if args.homo_grand_dropout < 0:
            args.homo_grand_dropout = args.homo_dropout
        if args.homo_grand_samples < 0:
            args.homo_grand_samples = 1
        if args.homo_grand_cons_weight < 0:
            args.homo_grand_cons_weight = 0.0
        if args.homo_grand_cons_rampup < 0:
            args.homo_grand_cons_rampup = 50
        if getattr(args, 'homo_feature_prior', 'auto') == 'auto':
            args.homo_feature_prior = 'off'
        if getattr(args, 'homo_feature_prior_tfidf', 'auto') == 'auto':
            args.homo_feature_prior_tfidf = 'off'
        if getattr(args, 'homo_text_prior', 'auto') == 'auto':
            args.homo_text_prior = 'off'
        if getattr(args, 'homo_text_prior_binary', 'auto') == 'auto':
            args.homo_text_prior_binary = 'off'
        if getattr(args, 'homo_dist_align', 'auto') == 'auto':
            args.homo_dist_align = 'off'
        args.homo_dist_align_topk = max(1, int(getattr(args, 'homo_dist_align_topk', 24)))
        if args.homo_prior_loss_weight < 0:
            args.homo_prior_loss_weight = 0.0
        if args.homo_prior_loss_conf < 0:
            args.homo_prior_loss_conf = 0.65
        if args.homo_prior_loss_steps < 0:
            args.homo_prior_loss_steps = 20
        if args.homo_prior_loss_alpha < 0:
            args.homo_prior_loss_alpha = 0.10
        if args.homo_ema_decay < 0:
            args.homo_ema_decay = 0.995
        if args.homo_ema_start < 0:
            args.homo_ema_start = 50
        args.homo_ema_eval_every = max(1, int(args.homo_ema_eval_every))
        args.homo_snapshot_topk = max(0, int(args.homo_snapshot_topk))
        args.homo_soup_max_k = max(0, int(args.homo_soup_max_k))
        args.homo_soup_val_temp = max(float(args.homo_soup_val_temp), 1e-6)
        args.homo_stack_max_heads = max(2, int(args.homo_stack_max_heads))
        args.homo_stack_step = min(max(float(args.homo_stack_step), 1e-3), 1.0)
        args.homo_stack_max_candidates = max(1, int(args.homo_stack_max_candidates))
        if args.homo_mc_samples < 0:
            args.homo_mc_samples = 16
        args.homo_mc_samples = max(1, int(args.homo_mc_samples))
        args.homo_mc_topk = max(0, int(args.homo_mc_topk))
        if args.homo_refine == 'auto':
            args.homo_refine = 'off'
        if args.homo_refine_epochs < 0:
            args.homo_refine_epochs = 0
        if args.homo_refine_lr_scale < 0:
            args.homo_refine_lr_scale = 0.3
        if args.homo_refine_weight < 0:
            args.homo_refine_weight = 0.0
        if args.homo_refine_conf == 'auto':
            args.homo_refine_conf = '0.95'
        if args.homo_refine_max_per_class < 0:
            args.homo_refine_max_per_class = 0
        if args.homo_refine_min_nodes < 0:
            args.homo_refine_min_nodes = 0
        args.homo_gcnii_layers = max(1, int(args.homo_gcnii_layers))
        args.homo_gcnii_dropout = min(max(float(args.homo_gcnii_dropout), 0.0), 0.95)
        args.homo_gcnii_alpha = min(max(float(args.homo_gcnii_alpha), 0.0), 1.0)
        args.homo_gcnii_theta = max(float(args.homo_gcnii_theta), 1e-6)
        args.homo_gpr_steps = max(0, int(args.homo_gpr_steps))
        args.homo_gpr_alpha = min(max(float(args.homo_gpr_alpha), 1e-4), 1.0)
        args.homo_gpr_dropout = min(max(float(args.homo_gpr_dropout), 0.0), 0.95)
        args.homo_gamlp_hops = max(0, int(args.homo_gamlp_hops))
        args.homo_gamlp_dropout = min(max(float(args.homo_gamlp_dropout), 0.0), 0.95)
        args.homo_gamlp_input_dropout = min(max(float(args.homo_gamlp_input_dropout), 0.0), 0.95)
        args.homo_gamlp_att_dropout = min(max(float(args.homo_gamlp_att_dropout), 0.0), 0.95)
        args.homo_gamlp_label_scale = max(float(args.homo_gamlp_label_scale), 0.0)
        args.homo_grand_steps = max(0, int(args.homo_grand_steps))
        args.homo_grand_alpha = min(max(float(args.homo_grand_alpha), 0.0), 1.0)
        args.homo_grand_dropnode = min(max(float(args.homo_grand_dropnode), 0.0), 0.95)
        args.homo_grand_dropout = min(max(float(args.homo_grand_dropout), 0.0), 0.95)
        args.homo_grand_input_dropout = min(max(float(args.homo_grand_input_dropout), 0.0), 0.95)
        args.homo_grand_samples = max(1, int(args.homo_grand_samples))
        args.homo_grand_cons_weight = max(float(args.homo_grand_cons_weight), 0.0)
        args.homo_grand_cons_temp = max(float(args.homo_grand_cons_temp), 1e-4)
        args.homo_grand_cons_rampup = max(0, int(args.homo_grand_cons_rampup))
        return

    profile = args.homo_profile
    if profile == 'none':
        if args.homo_aux_models == 'auto':
            args.homo_aux_models = 'appnp,gcn'
        if args.homo_hidden < 0:
            args.homo_hidden = 64
        if args.homo_dropout < 0:
            args.homo_dropout = 0.6
        if args.homo_gcnii_layers < 0:
            args.homo_gcnii_layers = 8
        if args.homo_gcnii_dropout < 0:
            args.homo_gcnii_dropout = args.homo_dropout
        if args.homo_lr < 0:
            args.homo_lr = 1e-2
        if args.homo_weight_decay < 0:
            args.homo_weight_decay = 5e-4
        if args.homo_sgc_steps < 0:
            args.homo_sgc_steps = 2
        if args.homo_mlp_dropout < 0:
            args.homo_mlp_dropout = 0.6
        if args.homo_gpr_steps < 0:
            args.homo_gpr_steps = 8
        if args.homo_gpr_alpha < 0:
            args.homo_gpr_alpha = 0.10
        if args.homo_gpr_dropout < 0:
            args.homo_gpr_dropout = args.homo_dropout
        if args.homo_gamlp_hops < 0:
            args.homo_gamlp_hops = 3
        if args.homo_gamlp_dropout < 0:
            args.homo_gamlp_dropout = args.homo_dropout
        if args.homo_gamlp_input_dropout < 0:
            args.homo_gamlp_input_dropout = 0.10
        if args.homo_gamlp_label_scale < 0:
            args.homo_gamlp_label_scale = 1.0
        if args.homo_grand_steps < 0:
            args.homo_grand_steps = 4
        if args.homo_grand_alpha < 0:
            args.homo_grand_alpha = 0.0
        if args.homo_grand_dropnode < 0:
            args.homo_grand_dropnode = 0.5
        if args.homo_grand_dropout < 0:
            args.homo_grand_dropout = args.homo_dropout
        if args.homo_grand_samples < 0:
            args.homo_grand_samples = 1
        if args.homo_grand_cons_weight < 0:
            args.homo_grand_cons_weight = 0.0
        if args.homo_grand_cons_rampup < 0:
            args.homo_grand_cons_rampup = 50
        if getattr(args, 'homo_feature_prior', 'auto') == 'auto':
            args.homo_feature_prior = 'off'
        if getattr(args, 'homo_feature_prior_tfidf', 'auto') == 'auto':
            args.homo_feature_prior_tfidf = 'off'
        if getattr(args, 'homo_text_prior', 'auto') == 'auto':
            args.homo_text_prior = 'off'
        if getattr(args, 'homo_text_prior_binary', 'auto') == 'auto':
            args.homo_text_prior_binary = 'off'
        if getattr(args, 'homo_dist_align', 'auto') == 'auto':
            args.homo_dist_align = 'off'
        args.homo_dist_align_topk = max(1, int(getattr(args, 'homo_dist_align_topk', 24)))
        if args.homo_prior_loss_weight < 0:
            args.homo_prior_loss_weight = 0.0
        if args.homo_prior_loss_conf < 0:
            args.homo_prior_loss_conf = 0.65
        if args.homo_prior_loss_steps < 0:
            args.homo_prior_loss_steps = 20
        if args.homo_prior_loss_alpha < 0:
            args.homo_prior_loss_alpha = 0.10
        if args.homo_ema_decay < 0:
            args.homo_ema_decay = 0.995 if args.data != 1 else 0.990
        if args.homo_ema_start < 0:
            args.homo_ema_start = 50 if args.data == 0 else 80
        args.homo_ema_eval_every = max(1, int(args.homo_ema_eval_every))
        args.homo_snapshot_topk = max(0, int(args.homo_snapshot_topk))
        args.homo_soup_max_k = max(0, int(args.homo_soup_max_k))
        args.homo_soup_val_temp = max(float(args.homo_soup_val_temp), 1e-6)
        args.homo_stack_max_heads = max(2, int(args.homo_stack_max_heads))
        args.homo_stack_step = min(max(float(args.homo_stack_step), 1e-3), 1.0)
        args.homo_stack_max_candidates = max(1, int(args.homo_stack_max_candidates))
        if args.homo_mc_samples < 0:
            args.homo_mc_samples = 16
        args.homo_mc_samples = max(1, int(args.homo_mc_samples))
        args.homo_mc_topk = max(0, int(args.homo_mc_topk))
        if args.homo_refine == 'auto':
            args.homo_refine = 'off'
        if args.homo_refine_epochs < 0:
            args.homo_refine_epochs = 0
        if args.homo_refine_lr_scale < 0:
            args.homo_refine_lr_scale = 0.3
        if args.homo_refine_weight < 0:
            args.homo_refine_weight = 0.0
        if args.homo_refine_conf == 'auto':
            args.homo_refine_conf = '0.95'
        if args.homo_refine_max_per_class < 0:
            args.homo_refine_max_per_class = 0
        if args.homo_refine_min_nodes < 0:
            args.homo_refine_min_nodes = 0
        args.homo_gcnii_layers = max(1, int(args.homo_gcnii_layers))
        args.homo_gcnii_dropout = min(max(float(args.homo_gcnii_dropout), 0.0), 0.95)
        args.homo_gcnii_alpha = min(max(float(args.homo_gcnii_alpha), 0.0), 1.0)
        args.homo_gcnii_theta = max(float(args.homo_gcnii_theta), 1e-6)
        args.homo_gpr_steps = max(0, int(args.homo_gpr_steps))
        args.homo_gpr_alpha = min(max(float(args.homo_gpr_alpha), 1e-4), 1.0)
        args.homo_gpr_dropout = min(max(float(args.homo_gpr_dropout), 0.0), 0.95)
        args.homo_gamlp_hops = max(0, int(args.homo_gamlp_hops))
        args.homo_gamlp_dropout = min(max(float(args.homo_gamlp_dropout), 0.0), 0.95)
        args.homo_gamlp_input_dropout = min(max(float(args.homo_gamlp_input_dropout), 0.0), 0.95)
        args.homo_gamlp_att_dropout = min(max(float(args.homo_gamlp_att_dropout), 0.0), 0.95)
        args.homo_gamlp_label_scale = max(float(args.homo_gamlp_label_scale), 0.0)
        args.homo_grand_steps = max(0, int(args.homo_grand_steps))
        args.homo_grand_alpha = min(max(float(args.homo_grand_alpha), 0.0), 1.0)
        args.homo_grand_dropnode = min(max(float(args.homo_grand_dropnode), 0.0), 0.95)
        args.homo_grand_dropout = min(max(float(args.homo_grand_dropout), 0.0), 0.95)
        args.homo_grand_input_dropout = min(max(float(args.homo_grand_input_dropout), 0.0), 0.95)
        args.homo_grand_samples = max(1, int(args.homo_grand_samples))
        args.homo_grand_cons_weight = max(float(args.homo_grand_cons_weight), 0.0)
        args.homo_grand_cons_temp = max(float(args.homo_grand_cons_temp), 1e-4)
        args.homo_grand_cons_rampup = max(0, int(args.homo_grand_cons_rampup))
        return

    if args.homo_aux_models == 'auto':
        if args.data == 0:
            args.homo_aux_models = 'appnp,gcn,gcnii,sgc,gpr,gamlp,grand,mlp'
        elif args.data == 1:
            args.homo_aux_models = 'appnp,gcn,gcnii,sgc,gpr,gamlp,grand,mlp'
        else:
            args.homo_aux_models = 'appnp,gcn,gcnii,sgc,gpr,gamlp'

    if args.data == 0:
        hidden, dropout, wd = 64, 0.60, 5e-4
        gcnii_layers, gcnii_dropout = 16, 0.60
        sgc_steps = 2
        mlp_dropout = 0.65
        gpr_steps, gpr_alpha, gpr_dropout = 8, 0.10, 0.60
        gamlp_hops, gamlp_dropout, gamlp_input_dropout, gamlp_label_scale = 3, 0.55, 0.10, 1.00
        grand_steps, grand_alpha, grand_dropnode = 4, 0.00, 0.40
        grand_dropout, grand_samples, grand_cons_w, grand_ramp = 0.60, 2, 0.40, 60
        prior_w, prior_conf, prior_steps, prior_alpha = 0.035, 0.70, 20, 0.10
        ema_decay, ema_start = 0.995, 50
        mc_samples = 16
        refine_epochs, refine_lr_scale, refine_w = 45, 0.35, 0.35
        refine_conf, refine_max_pc, refine_min_nodes = '0.90,0.95', 120, 40
    elif args.data == 1:
        hidden, dropout, wd = 96, 0.65, 1e-3
        gcnii_layers, gcnii_dropout = 24, 0.65
        sgc_steps = 3
        mlp_dropout = 0.70
        gpr_steps, gpr_alpha, gpr_dropout = 10, 0.10, 0.65
        gamlp_hops, gamlp_dropout, gamlp_input_dropout, gamlp_label_scale = 4, 0.65, 0.15, 1.25
        grand_steps, grand_alpha, grand_dropnode = 5, 0.00, 0.50
        grand_dropout, grand_samples, grand_cons_w, grand_ramp = 0.65, 3, 0.60, 80
        prior_w, prior_conf, prior_steps, prior_alpha = 0.080, 0.55, 50, 0.10

        ema_decay, ema_start = 0.990, 80
        mc_samples = 24
        refine_epochs, refine_lr_scale, refine_w = 70, 0.40, 0.45
        refine_conf, refine_max_pc, refine_min_nodes = '0.80,0.85,0.90', 100, 50
    else:
        hidden, dropout, wd = 64, 0.50, 5e-4
        gcnii_layers, gcnii_dropout = 12, 0.50
        sgc_steps = 2
        mlp_dropout = 0.55
        gpr_steps, gpr_alpha, gpr_dropout = 6, 0.10, 0.50
        gamlp_hops, gamlp_dropout, gamlp_input_dropout, gamlp_label_scale = 2, 0.50, 0.05, 0.75
        grand_steps, grand_alpha, grand_dropnode = 3, 0.00, 0.30
        grand_dropout, grand_samples, grand_cons_w, grand_ramp = 0.50, 1, 0.00, 60
        prior_w, prior_conf, prior_steps, prior_alpha = 0.040, 0.65, 20, 0.10
        ema_decay, ema_start = 0.995, 100
        mc_samples = 16
        refine_epochs, refine_lr_scale, refine_w = 35, 0.30, 0.25
        refine_conf, refine_max_pc, refine_min_nodes = '0.90,0.95', 200, 80

    if profile == 'fast':

        names = list(parse_name_list(args.homo_aux_models, tuple()))
        names = [name for name in names if name not in ('gcn', 'gcnii')]
        if args.data == 2:
            names = [name for name in names if name != 'grand']
        args.homo_aux_models = ','.join(names) if names else 'appnp,sgc,gpr'
        args.homo_cs = 'off'
        args.homo_pred_smooth_steps = '4,8'
        args.homo_lp_steps = '20,50'
        args.homo_full_eval_every = max(args.homo_full_eval_every, 10)
        prior_w *= 0.75
        ema_decay = min(ema_decay, 0.992)
        grand_samples = min(grand_samples, 2)
        grand_cons_w *= 0.65
        refine_epochs = max(10, int(round(refine_epochs * 0.6)))
        refine_w *= 0.75
    elif profile == 'strong':

        names = list(parse_name_list(args.homo_aux_models, tuple()))
        if 'sign' not in names:
            names.append('sign')
        if 'grand' not in names and args.data in (0, 1):
            names.append('grand')
        if 'gpr' not in names:
            names.append('gpr')
        if 'gcnii' not in names:
            names.append('gcnii')
        if 'gamlp' not in names:
            names.append('gamlp')
        args.homo_aux_models = ','.join(names)
        args.homo_post_topk = max(args.homo_post_topk, 2)
        prior_w *= 1.25
        ema_decay = max(ema_decay, 0.996)
        mc_samples = max(mc_samples, 24)
        grand_samples = max(grand_samples, 3 if args.data == 1 else 2)
        grand_cons_w *= 1.20
        gcnii_layers = max(gcnii_layers, 32 if args.data == 1 else 16)
        gamlp_hops = max(gamlp_hops, 4 if args.data == 1 else 3)
        gamlp_label_scale *= 1.10
        refine_epochs = max(refine_epochs, int(round(refine_epochs * 1.25)))
        refine_w *= 1.15
        if args.data == 1 and refine_conf == '0.80,0.85,0.90':
            refine_conf = '0.75,0.80,0.85,0.90'

    if profile == 'auto' and args.data in (0, 1):
        args.homo_post_topk = max(args.homo_post_topk, 2)

    if args.homo_hidden < 0:
        args.homo_hidden = hidden
    if args.homo_dropout < 0:
        args.homo_dropout = dropout
    if args.homo_gcnii_layers < 0:
        args.homo_gcnii_layers = gcnii_layers
    if args.homo_gcnii_dropout < 0:
        args.homo_gcnii_dropout = gcnii_dropout
    if args.homo_lr < 0:
        args.homo_lr = 1e-2
    if args.homo_weight_decay < 0:
        args.homo_weight_decay = wd
    if args.homo_sgc_steps < 0:
        args.homo_sgc_steps = sgc_steps
    if args.homo_mlp_dropout < 0:
        args.homo_mlp_dropout = mlp_dropout
    if args.homo_gpr_steps < 0:
        args.homo_gpr_steps = gpr_steps
    if args.homo_gpr_alpha < 0:
        args.homo_gpr_alpha = gpr_alpha
    if args.homo_gpr_dropout < 0:
        args.homo_gpr_dropout = gpr_dropout
    if args.homo_gamlp_hops < 0:
        args.homo_gamlp_hops = gamlp_hops
    if args.homo_gamlp_dropout < 0:
        args.homo_gamlp_dropout = gamlp_dropout
    if args.homo_gamlp_input_dropout < 0:
        args.homo_gamlp_input_dropout = gamlp_input_dropout
    if args.homo_gamlp_label_scale < 0:
        args.homo_gamlp_label_scale = gamlp_label_scale
    if args.homo_grand_steps < 0:
        args.homo_grand_steps = grand_steps
    if args.homo_grand_alpha < 0:
        args.homo_grand_alpha = grand_alpha
    if args.homo_grand_dropnode < 0:
        args.homo_grand_dropnode = grand_dropnode
    if args.homo_grand_dropout < 0:
        args.homo_grand_dropout = grand_dropout
    if args.homo_grand_samples < 0:
        args.homo_grand_samples = grand_samples
    if args.homo_grand_cons_weight < 0:
        args.homo_grand_cons_weight = grand_cons_w
    if args.homo_grand_cons_rampup < 0:
        args.homo_grand_cons_rampup = grand_ramp
    if args.homo_prior_loss_weight < 0:
        args.homo_prior_loss_weight = prior_w
    if args.homo_prior_loss_conf < 0:
        args.homo_prior_loss_conf = prior_conf
    if args.homo_prior_loss_steps < 0:
        args.homo_prior_loss_steps = prior_steps
    if args.homo_prior_loss_alpha < 0:
        args.homo_prior_loss_alpha = prior_alpha
    if args.homo_ema_decay < 0:
        args.homo_ema_decay = ema_decay
    if args.homo_ema_start < 0:
        args.homo_ema_start = ema_start
    if args.homo_refine_epochs < 0:
        args.homo_refine_epochs = refine_epochs
    if args.homo_refine_lr_scale < 0:
        args.homo_refine_lr_scale = refine_lr_scale
    if args.homo_refine_weight < 0:
        args.homo_refine_weight = refine_w
    if args.homo_refine_conf == 'auto':
        args.homo_refine_conf = refine_conf
    if args.homo_refine_max_per_class < 0:
        args.homo_refine_max_per_class = refine_max_pc
    if args.homo_refine_min_nodes < 0:
        args.homo_refine_min_nodes = refine_min_nodes

    if getattr(args, 'homo_feature_prior', 'auto') == 'auto':
        args.homo_feature_prior = 'auto'
    if getattr(args, 'homo_feature_prior_tfidf', 'auto') == 'auto' and args.data == 2:

        args.homo_feature_prior_tfidf = 'off'
    if getattr(args, 'homo_text_prior', 'auto') == 'auto':
        args.homo_text_prior = 'auto'
    if getattr(args, 'homo_text_prior_binary', 'auto') == 'auto' and args.data == 2:
        args.homo_text_prior_binary = 'off'
    if getattr(args, 'homo_feature_prior_temps', '') == '0.05,0.10,0.20' and args.data == 1:
        args.homo_feature_prior_temps = '0.03,0.05,0.10,0.20'
    if getattr(args, 'homo_text_prior_temps', '') == '1.0,2.0,4.0' and args.data == 1:
        args.homo_text_prior_temps = '1.0,2.0,4.0,6.0'
    if getattr(args, 'homo_dist_align', 'auto') == 'auto':
        args.homo_dist_align = 'auto'
    args.homo_dist_align_topk = max(1, int(getattr(args, 'homo_dist_align_topk', 24)))

    args.homo_full_eval_every = max(1, int(args.homo_full_eval_every))
    args.homo_post_topk = max(1, int(args.homo_post_topk))
    args.homo_ema_decay = min(max(float(args.homo_ema_decay), 0.0), 0.9999)
    args.homo_ema_start = max(1, int(args.homo_ema_start))
    args.homo_ema_eval_every = max(1, int(args.homo_ema_eval_every))
    args.homo_snapshot_topk = max(0, int(args.homo_snapshot_topk))
    args.homo_soup_max_k = max(0, int(args.homo_soup_max_k))
    args.homo_soup_val_temp = max(float(args.homo_soup_val_temp), 1e-6)
    args.homo_stack_max_heads = max(2, int(args.homo_stack_max_heads))
    args.homo_stack_step = min(max(float(args.homo_stack_step), 1e-3), 1.0)
    args.homo_stack_max_candidates = max(1, int(args.homo_stack_max_candidates))
    if args.homo_mc_samples < 0:
        args.homo_mc_samples = mc_samples
    args.homo_mc_samples = max(1, int(args.homo_mc_samples))
    args.homo_mc_topk = max(0, int(args.homo_mc_topk))
    args.homo_gpr_steps = max(0, int(args.homo_gpr_steps))
    args.homo_gpr_alpha = min(max(float(args.homo_gpr_alpha), 1e-4), 1.0)
    args.homo_gpr_dropout = min(max(float(args.homo_gpr_dropout), 0.0), 0.95)
    args.homo_gamlp_hops = max(0, int(args.homo_gamlp_hops))
    args.homo_gamlp_dropout = min(max(float(args.homo_gamlp_dropout), 0.0), 0.95)
    args.homo_gamlp_input_dropout = min(max(float(args.homo_gamlp_input_dropout), 0.0), 0.95)
    args.homo_gamlp_att_dropout = min(max(float(args.homo_gamlp_att_dropout), 0.0), 0.95)
    args.homo_gamlp_label_scale = max(float(args.homo_gamlp_label_scale), 0.0)
    args.homo_grand_steps = max(0, int(args.homo_grand_steps))
    args.homo_grand_alpha = min(max(float(args.homo_grand_alpha), 0.0), 1.0)
    args.homo_grand_dropnode = min(max(float(args.homo_grand_dropnode), 0.0), 0.95)
    args.homo_grand_dropout = min(max(float(args.homo_grand_dropout), 0.0), 0.95)
    args.homo_grand_input_dropout = min(max(float(args.homo_grand_input_dropout), 0.0), 0.95)
    args.homo_grand_samples = max(1, int(args.homo_grand_samples))
    args.homo_grand_cons_weight = max(float(args.homo_grand_cons_weight), 0.0)
    args.homo_grand_cons_temp = max(float(args.homo_grand_cons_temp), 1e-4)
    args.homo_grand_cons_rampup = max(0, int(args.homo_grand_cons_rampup))
    args.homo_refine_epochs = max(0, int(args.homo_refine_epochs))
    args.homo_refine_lr_scale = max(float(args.homo_refine_lr_scale), 1e-4)
    args.homo_refine_weight = max(float(args.homo_refine_weight), 0.0)
    args.homo_refine_max_per_class = max(0, int(args.homo_refine_max_per_class))
    args.homo_refine_min_nodes = max(0, int(args.homo_refine_min_nodes))
    args.homo_cs_autoscale_max = max(float(args.homo_cs_autoscale_max), 1e-6)

def _finite_check_parameters(module: nn.Module, prefix: str) -> None:
    for name, param in module.named_parameters():
        if not torch.isfinite(param).all():
            raise FloatingPointError(f"parameter {prefix}.{name} became non-finite")

@torch.no_grad()
def _clone_state_dict_from_module(module: nn.Module) -> dict:
    return {k: v.detach().clone() for k, v in module.state_dict().items()}

@torch.no_grad()
def _clone_state_dict(state: Optional[dict]) -> Optional[dict]:
    if state is None:
        return None
    return {k: v.detach().clone() for k, v in state.items()}

@torch.no_grad()
def _update_ema_state(ema_state: dict, module: nn.Module, decay: float) -> None:
    """In-place EMA update for floating tensors, exact copy for integer buffers."""
    decay = float(decay)
    src_state = module.state_dict()
    for key, value in src_state.items():
        value = value.detach()
        if key not in ema_state:
            ema_state[key] = value.clone()
        elif torch.is_floating_point(value):
            ema_state[key].mul_(decay).add_(value, alpha=1.0 - decay)
        else:
            ema_state[key].copy_(value)

@torch.no_grad()
def evaluate_shadow_state(
    model: nn.Module,
    data,
    garc_state: dict,
    homo_state: Optional[dict],
    homo_models: Optional[nn.ModuleDict],
    norm_edge_weight: Optional[Tensor],
    args: argparse.Namespace,
    num_classes: int,
    hom_priors: Optional[list],
    full_post: bool,
) -> Tuple[float, float, float, dict, str]:
    """Evaluate a temporary shadow checkpoint, then restore the live weights."""
    live_garc = _clone_state_dict_from_module(model)
    live_homo = _clone_state_dict_from_module(homo_models) if homo_models is not None and len(homo_models) > 0 else None
    try:
        model.load_state_dict(garc_state)
        if homo_state is not None and homo_models is not None and len(homo_models) > 0:
            homo_models.load_state_dict(homo_state)
        return evaluate(
            model=model,
            data=data,
            homo_models=homo_models,
            norm_edge_weight=norm_edge_weight,
            args=args,
            num_classes=num_classes,
            hom_priors=hom_priors,
            full_post=full_post,
        )
    finally:
        model.load_state_dict(live_garc)
        if live_homo is not None and homo_models is not None and len(homo_models) > 0:
            homo_models.load_state_dict(live_homo)

@torch.no_grad()
def _clone_state_dict_cpu(state: Optional[dict]) -> Optional[dict]:
    """Clone a state_dict to CPU so the snapshot bank does not occupy GPU memory."""
    if state is None:
        return None
    return {k: v.detach().cpu().clone() for k, v in state.items()}

@torch.no_grad()
def _average_state_dicts(states: list, weights: Optional[list] = None) -> Optional[dict]:
    """Average floating tensors across compatible state_dicts; copy buffers from the first."""
    states = [s for s in states if s is not None]
    if not states:
        return None
    if weights is None:
        weights = [1.0 / len(states)] * len(states)
    else:
        weights = [float(w) for w in weights]
        total = sum(weights)
        if total <= 0.0:
            weights = [1.0 / len(states)] * len(states)
        else:
            weights = [w / total for w in weights]

    ref = states[0]
    out = {}
    for key, ref_value in ref.items():
        if torch.is_floating_point(ref_value):
            acc = torch.zeros_like(ref_value)
            for state, weight in zip(states, weights):
                acc.add_(state[key].to(device=acc.device, dtype=acc.dtype), alpha=float(weight))
            out[key] = acc
        else:
            out[key] = ref_value.clone()
    return out

def _softmax_weights_from_values(values: list, temperature: float) -> list:
    if not values:
        return []
    temperature = max(float(temperature), 1e-6)
    max_value = max(values)
    exps = [math.exp((float(v) - max_value) / temperature) for v in values]
    total = sum(exps)
    if total <= 0.0 or not math.isfinite(total):
        return [1.0 / len(values)] * len(values)
    return [v / total for v in exps]

def _make_snapshot_entry(
    epoch: int,
    train_acc: float,
    val_acc: float,
    test_acc: float,
    choice: str,
    variant: str,
    garc_state: dict,
    homo_state: Optional[dict],
) -> dict:
    return {
        'epoch': int(epoch),
        'train': float(train_acc),
        'val': float(val_acc),
        'test': float(test_acc),
        'choice': str(choice),
        'variant': str(variant),
        'garc': _clone_state_dict_cpu(garc_state),
        'homo': _clone_state_dict_cpu(homo_state),
    }

def _maybe_add_snapshot(snapshot_bank: list, entry: dict, top_k: int) -> None:
    """Keep the top-k validation snapshots.  Test accuracy is never used for ranking."""
    top_k = max(0, int(top_k))
    if top_k <= 0:
        return

    snapshot_bank[:] = [
        snap for snap in snapshot_bank
        if not (snap['epoch'] == entry['epoch'] and snap['variant'] == entry['variant'])
    ]
    snapshot_bank.append(entry)
    snapshot_bank.sort(key=lambda snap: (snap['val'], snap['train'], snap['epoch']), reverse=True)
    del snapshot_bank[top_k:]

@torch.no_grad()
def _evaluate_state_as_candidate(
    name: str,
    epochs: str,
    garc_state: dict,
    homo_state: Optional[dict],
    model: nn.Module,
    data,
    homo_models: Optional[nn.ModuleDict],
    norm_edge_weight: Optional[Tensor],
    args: argparse.Namespace,
    num_classes: int,
    hom_priors: Optional[list],
) -> dict:
    old_stack_flag = getattr(args, '_homo_stack_now', False)
    args._homo_stack_now = (getattr(args, 'homo_stack', 'auto') != 'off')
    try:
        train_acc, val_acc, test_acc, diag, choice = evaluate_shadow_state(
            model=model,
            data=data,
            garc_state=garc_state,
            homo_state=homo_state,
            homo_models=homo_models,
            norm_edge_weight=norm_edge_weight,
            args=args,
            num_classes=num_classes,
            hom_priors=hom_priors,
            full_post=True,
        )
    finally:
        args._homo_stack_now = old_stack_flag
    return {
        'name': str(name),
        'epochs': str(epochs),
        'train': float(train_acc),
        'val': float(val_acc),
        'test': float(test_acc),
        'diag': diag,
        'choice': choice,
        'garc': _clone_state_dict_cpu(garc_state),
        'homo': _clone_state_dict_cpu(homo_state),
    }

@torch.no_grad()
def evaluate_mc_dropout(
    model: nn.Module,
    data,
    homo_models: Optional[nn.ModuleDict],
    norm_edge_weight: Optional[Tensor],
    args: argparse.Namespace,
    num_classes: int,
    hom_priors: Optional[list],
    samples: int,
) -> Tuple[float, float, float, dict, str]:
    """Average stochastic dropout predictions and select the best homophily candidate.

    This is used only as a final Planetoid candidate.  LayerNorm has no running
    statistics, so temporarily enabling train mode only activates dropout.
    """
    samples = max(1, int(samples))
    model_was_training = model.training
    homo_modes = {}
    if homo_models is not None:
        homo_modes = {name: module.training for name, module in homo_models.items()}

    try:
        model.train()
        if homo_models is not None:
            homo_models.train()
        accum = {}
        for _ in range(samples):
            garc_logits = model(data.x, data.edge_index)
            accum['garc'] = garc_logits.detach() if 'garc' not in accum else accum['garc'] + garc_logits.detach()
            use_homo_eval = (
                is_planetoid_homophilic(args.data)
                and args.homo_aux != 'off'
                and homo_models is not None
                and len(homo_models) > 0
                and norm_edge_weight is not None
            )
            if use_homo_eval:
                for name, aux_model in homo_models.items():
                    aux_logits = forward_homophily_aux(name, aux_model, data, norm_edge_weight)
                    accum[name] = aux_logits.detach() if name not in accum else accum[name] + aux_logits.detach()
        logits_by_name = {name: logits / float(samples) for name, logits in accum.items()}
    finally:
        model.train(model_was_training)
        if homo_models is not None:
            for name, module in homo_models.items():
                module.train(homo_modes.get(name, False))

    if len(logits_by_name) > 1:
        return select_homophily_candidate(
            logits_by_name=logits_by_name,
            data=data,
            num_classes=int(num_classes),
            edge_weight=norm_edge_weight,
            args=args,
            hom_priors=hom_priors,
            full_post=True,
        )

    logits = logits_by_name['garc']
    train_acc = accuracy(logits, data.y, data.train_mask)
    val_acc = accuracy(logits, data.y, data.val_mask)
    test_acc = accuracy(logits, data.y, data.test_mask)
    return train_acc, val_acc, test_acc, {'raw_val': val_acc, 'raw_test': test_acc}, f'garc+mc{samples}'

@torch.no_grad()
def evaluate_mc_shadow_state(
    model: nn.Module,
    data,
    garc_state: dict,
    homo_state: Optional[dict],
    homo_models: Optional[nn.ModuleDict],
    norm_edge_weight: Optional[Tensor],
    args: argparse.Namespace,
    num_classes: int,
    hom_priors: Optional[list],
    samples: int,
) -> Tuple[float, float, float, dict, str]:
    """Evaluate MC-dropout for a temporary checkpoint, then restore live weights."""
    live_garc = _clone_state_dict_from_module(model)
    live_homo = _clone_state_dict_from_module(homo_models) if homo_models is not None and len(homo_models) > 0 else None
    try:
        model.load_state_dict(garc_state)
        if homo_state is not None and homo_models is not None and len(homo_models) > 0:
            homo_models.load_state_dict(homo_state)
        return evaluate_mc_dropout(
            model=model,
            data=data,
            homo_models=homo_models,
            norm_edge_weight=norm_edge_weight,
            args=args,
            num_classes=num_classes,
            hom_priors=hom_priors,
            samples=samples,
        )
    finally:
        model.load_state_dict(live_garc)
        if live_homo is not None and homo_models is not None and len(homo_models) > 0:
            homo_models.load_state_dict(live_homo)

@torch.no_grad()
def _evaluate_state_as_mc_candidate(
    name: str,
    epochs: str,
    garc_state: dict,
    homo_state: Optional[dict],
    model: nn.Module,
    data,
    homo_models: Optional[nn.ModuleDict],
    norm_edge_weight: Optional[Tensor],
    args: argparse.Namespace,
    num_classes: int,
    hom_priors: Optional[list],
) -> dict:
    samples = max(1, int(args.homo_mc_samples))
    old_stack_flag = getattr(args, '_homo_stack_now', False)
    args._homo_stack_now = (getattr(args, 'homo_stack', 'auto') != 'off')
    try:
        train_acc, val_acc, test_acc, diag, choice = evaluate_mc_shadow_state(
            model=model,
            data=data,
            garc_state=garc_state,
            homo_state=homo_state,
            homo_models=homo_models,
            norm_edge_weight=norm_edge_weight,
            args=args,
            num_classes=num_classes,
            hom_priors=hom_priors,
            samples=samples,
        )
    finally:
        args._homo_stack_now = old_stack_flag
    return {
        'name': f"{name}+mc{samples}",
        'epochs': str(epochs),
        'train': float(train_acc),
        'val': float(val_acc),
        'test': float(test_acc),
        'diag': diag,
        'choice': f"mc:{choice}",
        'garc': _clone_state_dict_cpu(garc_state),
        'homo': _clone_state_dict_cpu(homo_state),
    }

@torch.no_grad()
def evaluate_snapshot_soup_candidates(
    model: nn.Module,
    data,
    homo_models: Optional[nn.ModuleDict],
    norm_edge_weight: Optional[Tensor],
    args: argparse.Namespace,
    num_classes: int,
    hom_priors: Optional[list],
    snapshot_bank: list,
    ema_garc_state: Optional[dict],
    ema_homo_state: Optional[dict],
) -> list:
    """Build final Planetoid-only checkpoint/soup candidates and score by validation.

    The candidate bank is evaluated only after training, so it cannot change the
    optimizer trajectory.  It is active only when the caller has use_homo=True.
    """
    if args.homo_snapshot_soup == 'off':
        return []

    sources = []
    seen = set()
    for snap in sorted(snapshot_bank, key=lambda s: (s['val'], s['train'], s['epoch']), reverse=True):
        key = (snap['epoch'], snap['variant'])
        if key in seen:
            continue
        seen.add(key)
        sources.append({
            'name': f"snap:{snap['variant']}",
            'epochs': str(snap['epoch']),
            'garc': snap['garc'],
            'homo': snap.get('homo'),
        })

    if ema_garc_state is not None:
        sources.append({
            'name': 'ema-final',
            'epochs': 'last',
            'garc': _clone_state_dict_cpu(ema_garc_state),
            'homo': _clone_state_dict_cpu(ema_homo_state),
        })

    if not sources:
        return []

    individual_candidates = []
    for src in sources[:max(1, int(args.homo_snapshot_topk)) + 1]:
        individual_candidates.append(_evaluate_state_as_candidate(
            name=src['name'],
            epochs=src['epochs'],
            garc_state=src['garc'],
            homo_state=src.get('homo'),
            model=model,
            data=data,
            homo_models=homo_models,
            norm_edge_weight=norm_edge_weight,
            args=args,
            num_classes=num_classes,
            hom_priors=hom_priors,
        ))

    ordered = sorted(individual_candidates, key=lambda c: (c['val'], c['train']), reverse=True)
    max_k = min(max(0, int(args.homo_soup_max_k)), len(ordered))
    if max_k < 2:
        return individual_candidates

    candidates = list(individual_candidates)
    for k in range(2, max_k + 1):
        subset = ordered[:k]
        epoch_desc = '+'.join([item['epochs'] for item in subset])
        for mode in ('uniform', 'valw'):
            if mode == 'uniform':
                weights = [1.0 / k] * k
            else:
                weights = _softmax_weights_from_values(
                    [item['val'] for item in subset],
                    temperature=args.homo_soup_val_temp,
                )
            garc_soup = _average_state_dicts([item['garc'] for item in subset], weights)
            homo_soup = _average_state_dicts([item.get('homo') for item in subset], weights)
            if garc_soup is None:
                continue
            candidates.append(_evaluate_state_as_candidate(
                name=f"soup:{mode}:k{k}",
                epochs=epoch_desc,
                garc_state=garc_soup,
                homo_state=homo_soup,
                model=model,
                data=data,
                homo_models=homo_models,
                norm_edge_weight=norm_edge_weight,
                args=args,
                num_classes=num_classes,
                hom_priors=hom_priors,
            ))

    if args.homo_mc_dropout != 'off' and int(args.homo_mc_samples) > 1 and int(args.homo_mc_topk) > 0:
        mc_sources = sorted(candidates, key=lambda item: (item['val'], item['train']), reverse=True)[:int(args.homo_mc_topk)]
        for item in mc_sources:
            candidates.append(_evaluate_state_as_mc_candidate(
                name=item['name'],
                epochs=item['epochs'],
                garc_state=item['garc'],
                homo_state=item.get('homo'),
                model=model,
                data=data,
                homo_models=homo_models,
                norm_edge_weight=norm_edge_weight,
                args=args,
                num_classes=num_classes,
                hom_priors=hom_priors,
            ))
    return candidates

# -----------------------------------------------------------------------------
# Planetoid-only post-training refinement
# -----------------------------------------------------------------------------

@torch.no_grad()
def _homophily_logits_by_name(
    model: nn.Module,
    data,
    homo_models: Optional[nn.ModuleDict],
    norm_edge_weight: Optional[Tensor],
    args: argparse.Namespace,
) -> dict:
    """Collect deterministic logits for GARC and Planetoid auxiliary heads."""
    model.eval()
    logits_by_name = {'garc': model(data.x, data.edge_index)}
    if (
        is_planetoid_homophilic(args.data)
        and args.homo_aux != 'off'
        and homo_models is not None
        and len(homo_models) > 0
        and norm_edge_weight is not None
    ):
        for name, aux_model in homo_models.items():
            aux_model.eval()
            logits_by_name[name] = forward_homophily_aux(name, aux_model, data, norm_edge_weight)
    return logits_by_name

@torch.no_grad()
def _make_refine_teacher_probs(
    logits_by_name: dict,
    data,
    hom_priors: Optional[list],
    args: argparse.Namespace,
) -> Tuple[Tensor, str, float]:
    """Validation-select a probability teacher for pseudo-label refinement.

    This intentionally uses only train/validation labels for selecting the teacher;
    test labels are not part of the ranking key.  The teacher candidates are kept
    much smaller than the full postprocess grid because they are used to create a
    fixed pseudo-label set, not to report final accuracy directly.
    """
    candidates = []
    for name, logits in logits_by_name.items():
        candidates.append(_candidate_stats(f"teacher:{name}", torch.softmax(logits, dim=-1), data))

    raw_logits = logits_by_name.get('garc')
    aux_names = [name for name in logits_by_name.keys() if name != 'garc']
    if raw_logits is not None and aux_names:
        aux_mean = torch.stack([logits_by_name[name] for name in aux_names], dim=0).mean(dim=0)
        for w in parse_float_grid(args.homo_ens_weights, (0.25, 0.50, 0.75)):
            w = float(w)
            if 0.0 <= w <= 1.0:
                ens = (1.0 - w) * raw_logits + w * aux_mean
                candidates.append(_candidate_stats(f"teacher:ens_auxmean:w{w:g}", torch.softmax(ens, dim=-1), data))

    if hom_priors:

        model_best = max(candidates, key=lambda item: (item[3], item[2])) if candidates else None
        base_probs = scores_to_probs(model_best[1]) if model_best is not None else None
        for prior_name, prior in hom_priors:
            candidates.append(_candidate_stats(f"teacher:{prior_name}", prior, data))
            if base_probs is not None:
                for blend in (0.20, 0.35, 0.50):
                    mix = normalize_probability_rows((1.0 - blend) * base_probs + blend * prior)
                    candidates.append(_candidate_stats(f"teacher:mix:{prior_name}:b{blend:g}", mix, data))

    if not candidates:
        raise ValueError("no teacher candidates were available for Planetoid refinement")
    best = max(candidates, key=lambda item: (item[3], item[2]))
    name, scores, _, val_acc, _ = best
    return normalize_probability_rows(scores_to_probs(scores)), name, float(val_acc)

@torch.no_grad()
def _select_refine_pseudo_labels(
    teacher_probs: Tensor,
    data,
    num_classes: int,
    threshold: float,
    max_per_class: int,
    include_eval_nodes: bool,
) -> Tuple[Tensor, Tensor, float]:
    """Class-balanced confident pseudo-label selection.

    By default validation/test nodes are excluded from the refinement loss.  They
    can still be used as unlabeled nodes in the graph, but not as pseudo-label
    supervision, keeping the validation mask available for candidate selection.
    """
    conf, pred = teacher_probs.max(dim=-1)
    train_mask = data.train_mask.bool()
    eligible = ~train_mask
    if not include_eval_nodes:
        eligible = eligible & (~data.val_mask.bool()) & (~data.test_mask.bool())

    threshold = float(threshold)
    max_per_class = max(0, int(max_per_class))
    selected_chunks = []
    for cls in range(int(num_classes)):
        cls_mask = eligible & (pred == cls) & (conf >= threshold)
        idx = torch.nonzero(cls_mask, as_tuple=False).view(-1)
        if idx.numel() == 0:
            continue
        if max_per_class > 0 and idx.numel() > max_per_class:
            order = torch.argsort(conf[idx], descending=True)[:max_per_class]
            idx = idx[order]
        selected_chunks.append(idx)

    pseudo_mask = torch.zeros_like(train_mask, dtype=torch.bool)
    if selected_chunks:
        selected = torch.cat(selected_chunks, dim=0).unique()
        pseudo_mask[selected] = True
    pseudo_y = pred.detach()
    avg_conf = conf[pseudo_mask].mean().item() if pseudo_mask.any() else 0.0
    return pseudo_mask, pseudo_y, float(avg_conf)

def _set_refine_trainable(model: nn.Module, homo_models: Optional[nn.ModuleDict], scope: str) -> list:
    """Set requires_grad for refinement and return the original flags."""
    saved = []
    modules = [('garc', model)]
    if homo_models is not None:
        modules.append(('homo', homo_models))
    for _, module in modules:
        for param in module.parameters():
            saved.append((param, param.requires_grad))
            param.requires_grad_(False)

    scope = str(scope).lower()
    if scope == 'full':
        for param, _ in saved:
            param.requires_grad_(True)
    else:

        for param in model.classifier.parameters():
            param.requires_grad_(True)
        if homo_models is not None:
            for param in homo_models.parameters():
                param.requires_grad_(True)
    return saved

def _restore_requires_grad(saved_flags: list) -> None:
    for param, flag in saved_flags:
        param.requires_grad_(flag)

def _refine_param_groups(
    model: nn.Module,
    homo_models: Optional[nn.ModuleDict],
    args: argparse.Namespace,
) -> list:
    main_params = [p for p in model.parameters() if p.requires_grad]
    groups = []
    if main_params:
        groups.append({
            'params': main_params,
            'lr': args.lr * float(args.homo_refine_lr_scale),
            'weight_decay': args.weight_decay,
        })
    if homo_models is not None and len(homo_models) > 0:
        homo_params = [p for p in homo_models.parameters() if p.requires_grad]
        if homo_params:
            groups.append({
                'params': homo_params,
                'lr': args.homo_lr * float(args.homo_refine_lr_scale),
                'weight_decay': args.homo_weight_decay,
            })
    return groups

def run_homophily_post_refinement(
    model: nn.Module,
    data,
    homo_models: Optional[nn.ModuleDict],
    norm_edge_weight: Optional[Tensor],
    args: argparse.Namespace,
    num_classes: int,
    hom_priors: Optional[list],
) -> list:
    """Try post-training pseudo-label refinement candidates for Planetoid only.

    The routine starts from the currently loaded selected checkpoint, runs one or
    more short fine-tunes on confident unlabeled nodes, and returns candidates
    scored by validation accuracy.  The caller keeps the unrefined checkpoint if
    every refined candidate is worse.
    """
    if (
        args.homo_refine == 'off'
        or not is_planetoid_homophilic(args.data)
        or args.homo_aux == 'off'
        or int(args.homo_refine_epochs) <= 0
        or float(args.homo_refine_weight) <= 0.0
        or norm_edge_weight is None
    ):
        return []

    base_garc_state = _clone_state_dict_from_module(model)
    base_homo_state = _clone_state_dict_from_module(homo_models) if homo_models is not None and len(homo_models) > 0 else None

    logits_by_name = _homophily_logits_by_name(model, data, homo_models, norm_edge_weight, args)
    teacher_probs, teacher_name, teacher_val = _make_refine_teacher_probs(logits_by_name, data, hom_priors, args)
    thresholds = parse_float_grid(args.homo_refine_conf, (0.90,))
    candidates = []

    for threshold in thresholds:
        pseudo_mask, pseudo_y, avg_conf = _select_refine_pseudo_labels(
            teacher_probs=teacher_probs,
            data=data,
            num_classes=num_classes,
            threshold=float(threshold),
            max_per_class=args.homo_refine_max_per_class,
            include_eval_nodes=args.homo_refine_include_eval,
        )
        pseudo_nodes = int(pseudo_mask.sum().item())
        if pseudo_nodes < int(args.homo_refine_min_nodes):
            print(
                f"[homophily-refine] skip cf={float(threshold):g}: "
                f"pseudo_nodes={pseudo_nodes} < min_nodes={args.homo_refine_min_nodes} "
                f"teacher={teacher_name} teacher_val={teacher_val:.4f}"
            )
            continue

        model.load_state_dict(base_garc_state)
        if base_homo_state is not None and homo_models is not None and len(homo_models) > 0:
            homo_models.load_state_dict(base_homo_state)

        saved_flags = _set_refine_trainable(model, homo_models, args.homo_refine_scope)
        try:
            param_groups = _refine_param_groups(model, homo_models, args)
            if not param_groups:
                continue
            refine_optimizer = torch.optim.AdamW(param_groups)

            for _ in range(int(args.homo_refine_epochs)):
                model.train()
                if homo_models is not None:
                    homo_models.train()
                refine_optimizer.zero_grad(set_to_none=True)

                logits = model(data.x, data.edge_index)
                loss = cross_entropy_with_label_smoothing(
                    logits[data.train_mask],
                    data.y[data.train_mask],
                    smoothing=args.label_smooth,
                )
                if pseudo_nodes > 0:
                    loss = loss + float(args.homo_refine_weight) * F.cross_entropy(logits[pseudo_mask], pseudo_y[pseudo_mask])

                aux_logits_list = []
                if homo_models is not None and len(homo_models) > 0:
                    aux_losses = []
                    for aux_name, aux_model in homo_models.items():
                        aux_logits = forward_homophily_aux(aux_name, aux_model, data, norm_edge_weight)
                        aux_logits_list.append(aux_logits)
                        aux_loss = cross_entropy_with_label_smoothing(
                            aux_logits[data.train_mask],
                            data.y[data.train_mask],
                            smoothing=args.homo_label_smooth,
                        )
                        if pseudo_nodes > 0:
                            aux_loss = aux_loss + float(args.homo_refine_weight) * F.cross_entropy(aux_logits[pseudo_mask], pseudo_y[pseudo_mask])
                        aux_losses.append(aux_loss)
                    if aux_losses and args.homo_aux_loss_weight > 0:
                        loss = loss + 0.5 * float(args.homo_aux_loss_weight) * torch.stack(aux_losses).mean()
                    if aux_logits_list and args.homo_ens_loss_weight > 0:
                        aux_mean_logits = torch.stack(aux_logits_list, dim=0).mean(dim=0)
                        w = float(args.homo_ens_train_weight)
                        ens_logits = (1.0 - w) * logits + w * aux_mean_logits
                        ens_loss = cross_entropy_with_label_smoothing(
                            ens_logits[data.train_mask],
                            data.y[data.train_mask],
                            smoothing=max(args.label_smooth, args.homo_label_smooth),
                        )
                        if pseudo_nodes > 0:
                            ens_loss = ens_loss + float(args.homo_refine_weight) * F.cross_entropy(ens_logits[pseudo_mask], pseudo_y[pseudo_mask])
                        loss = loss + 0.5 * float(args.homo_ens_loss_weight) * ens_loss

                if args.homo_refine_scope == 'full':
                    l_imp, l_ac = model.regularization_terms(
                        edge_index=data.edge_index,
                        eta_range=args.eta_range,
                        tau_cap=args.tau_cap,
                        tau_kappa=args.tau_kappa,
                    )
                    loss = loss + args.lambda_imp * l_imp + args.lambda_ac * l_ac

                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite Planetoid refinement loss at threshold={threshold}")
                loss.backward()
                if args.grad_clip > 0:
                    all_params = []
                    for group in refine_optimizer.param_groups:
                        all_params.extend(group['params'])
                    torch.nn.utils.clip_grad_norm_(all_params, max_norm=args.grad_clip, error_if_nonfinite=True)
                refine_optimizer.step()
                _finite_check_parameters(model, 'garc_refine')
                if homo_models is not None and len(homo_models) > 0:
                    _finite_check_parameters(homo_models, 'homo_refine')

        finally:
            _restore_requires_grad(saved_flags)

        refined_garc_state = _clone_state_dict_from_module(model)
        refined_homo_state = _clone_state_dict_from_module(homo_models) if homo_models is not None and len(homo_models) > 0 else None
        cand = _evaluate_state_as_candidate(
            name=f"refine:cf{float(threshold):g}:n{pseudo_nodes}",
            epochs=f"+{int(args.homo_refine_epochs)}",
            garc_state=refined_garc_state,
            homo_state=refined_homo_state,
            model=model,
            data=data,
            homo_models=homo_models,
            norm_edge_weight=norm_edge_weight,
            args=args,
            num_classes=num_classes,
            hom_priors=hom_priors,
        )
        cand['choice'] = f"{cand['choice']}|teacher={teacher_name}|pconf={avg_conf:.3f}"
        candidates.append(cand)
        print(
            f"[homophily-refine] cf={float(threshold):g} nodes={pseudo_nodes} "
            f"avg_conf={avg_conf:.3f} teacher={teacher_name} teacher_val={teacher_val:.4f} "
            f"-> val={cand['val']:.4f} test={cand['test']:.4f} choice={cand['choice']}"
        )

    model.load_state_dict(base_garc_state)
    if base_homo_state is not None and homo_models is not None and len(homo_models) > 0:
        homo_models.load_state_dict(base_homo_state)
    return candidates


# -----------------------------------------------------------------------------
# Chameleon/Squirrel filtered-DAG boost (data ids 3 and 4 only)
# -----------------------------------------------------------------------------

def _set_if_default(args: argparse.Namespace, name: str, old_default, new_value) -> None:
    """Apply a target profile without overriding an explicit non-default value."""
    if getattr(args, name) == old_default:
        setattr(args, name, new_value)


def apply_wikipedia_profile(args: argparse.Namespace) -> None:
    """Fill high-accuracy defaults only for filtered Chameleon/Squirrel."""
    if int(args.data) not in (3, 4) or args.wikipedia_boost == 'off':
        return

    if int(args.data) == 3:  # Chameleon
        main_hidden, wiki_hidden, adj_rank = 112, 144, 96
        dropout, input_dropout, channel_dropout = 0.40, 0.12, 0.10
        lr, wiki_lr, wd = 2.5e-3, 3.0e-3, 8e-4
        dropedge, label_smooth = 0.00, 0.05
        ema_decay, ema_start = 0.995, 40
    else:  # Squirrel
        main_hidden, wiki_hidden, adj_rank = 128, 176, 128
        dropout, input_dropout, channel_dropout = 0.48, 0.18, 0.14
        lr, wiki_lr, wd = 2.0e-3, 2.5e-3, 1.2e-3
        dropedge, label_smooth = 0.00, 0.07
        ema_decay, ema_start = 0.996, 60

    _set_if_default(args, 'hidden', 64, main_hidden)
    _set_if_default(args, 'layers', 2, 3)
    _set_if_default(args, 'ports', 4, 6)
    _set_if_default(args, 'dropout', 0.5, dropout)
    _set_if_default(args, 'dropedge', 0.0, dropedge)
    _set_if_default(args, 'label_smooth', 0.0, label_smooth)
    _set_if_default(args, 'lr', 1e-3, lr)
    _set_if_default(args, 'weight_decay', 5e-4, wd)
    _set_if_default(args, 'gamma_init', 0.2, 0.30)
    _set_if_default(args, 'beta_init', 0.5, 0.60)
    _set_if_default(args, 'lambda0', 1.0, 0.80)

    if args.wikipedia_hidden < 0:
        args.wikipedia_hidden = wiki_hidden
    if args.wikipedia_adj_rank < 0:
        args.wikipedia_adj_rank = adj_rank
    if args.wikipedia_dropout < 0:
        args.wikipedia_dropout = dropout
    if args.wikipedia_input_dropout < 0:
        args.wikipedia_input_dropout = input_dropout
    if args.wikipedia_channel_dropout < 0:
        args.wikipedia_channel_dropout = channel_dropout
    if args.wikipedia_lr < 0:
        args.wikipedia_lr = wiki_lr
    if args.wikipedia_weight_decay < 0:
        args.wikipedia_weight_decay = wd
    if args.wikipedia_ens_loss_weight < 0:
        args.wikipedia_ens_loss_weight = 0.50
    if args.wikipedia_ema_decay < 0:
        args.wikipedia_ema_decay = ema_decay
    if args.wikipedia_ema_start < 0:
        args.wikipedia_ema_start = ema_start

    args.wikipedia_hidden = max(16, int(args.wikipedia_hidden))
    args.wikipedia_adj_rank = max(0, int(args.wikipedia_adj_rank))
    args.wikipedia_dropout = min(max(float(args.wikipedia_dropout), 0.0), 0.95)
    args.wikipedia_input_dropout = min(max(float(args.wikipedia_input_dropout), 0.0), 0.95)
    args.wikipedia_channel_dropout = min(max(float(args.wikipedia_channel_dropout), 0.0), 0.95)
    args.wikipedia_lr = max(float(args.wikipedia_lr), 1e-6)
    args.wikipedia_weight_decay = max(float(args.wikipedia_weight_decay), 0.0)
    args.wikipedia_ens_loss_weight = max(float(args.wikipedia_ens_loss_weight), 0.0)
    args.wikipedia_stack_step = min(max(float(args.wikipedia_stack_step), 1e-3), 1.0)
    args.wikipedia_stack_max_candidates = max(1, int(args.wikipedia_stack_max_candidates))
    args.wikipedia_prior_topk = max(1, int(args.wikipedia_prior_topk))
    args.wikipedia_ema_decay = min(max(float(args.wikipedia_ema_decay), 0.0), 0.9999)
    args.wikipedia_ema_start = max(1, int(args.wikipedia_ema_start))


@torch.no_grad()
def prepare_wikipedia_feature_view(x: Tensor, args: argparse.Namespace) -> Tuple[Tensor, dict]:
    """Create a stable raw/TF-IDF feature view without reading any labels."""
    x = sanitize_features(x)
    n, f = x.shape
    nonnegative = bool((x >= -1e-8).all().item())
    density = float((x.abs() > 1e-12).float().mean().item()) if x.numel() else 0.0
    raw_l2 = F.normalize(x, p=2, dim=-1, eps=1e-12)

    tfidf_mode = str(args.wikipedia_tfidf).lower()
    use_tfidf = tfidf_mode == 'on' or (
        tfidf_mode == 'auto' and nonnegative and f >= 64 and density <= 0.80
    )
    if use_tfidf:
        x_nonneg = x.clamp_min(0.0)
        document_frequency = (x_nonneg > 0).to(x.dtype).sum(dim=0, keepdim=True)
        idf = torch.log((float(n) + 1.0) / (document_frequency + 1.0)) + 1.0
        tfidf = F.normalize(x_nonneg * idf, p=2, dim=-1, eps=1e-12)
        view = torch.cat([raw_l2, tfidf], dim=-1).contiguous()
        mode = 'raw_l2+tfidf_l2'
    else:
        mean = x.mean(dim=0, keepdim=True)
        std = x.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
        standardized = torch.clamp((x - mean) / std, min=-8.0, max=8.0)
        standardized = F.normalize(standardized, p=2, dim=-1, eps=1e-12)
        view = torch.cat([raw_l2, standardized], dim=-1).contiguous()
        mode = 'raw_l2+standardized_l2'

    return view, {
        'mode': mode,
        'raw_dim': int(f),
        'output_dim': int(view.size(1)),
        'density': float(density),
        'nonnegative': bool(nonnegative),
    }


@torch.no_grad()
def build_wikipedia_structure_features(
    edge_index: Tensor,
    num_nodes: int,
    dtype: torch.dtype,
) -> Tensor:
    """Degree and topological-position features derived only from the retained DAG."""
    num_nodes = int(num_nodes)
    device = edge_index.device
    src, dst = edge_index
    one = torch.ones(edge_index.size(1), device=device, dtype=dtype)
    indegree = torch.zeros(num_nodes, device=device, dtype=dtype)
    outdegree = torch.zeros(num_nodes, device=device, dtype=dtype)
    if edge_index.numel() > 0:
        indegree.index_add_(0, dst, one)
        outdegree.index_add_(0, src, one)

    try:
        order = directed_topological_order(edge_index, num_nodes)
    except ValueError:
        # The boost is designed for DAG mode, but directed/undirected ablations
        # remain executable with neutral order/depth features.
        order = list(range(num_nodes))

    pairs = edge_index.detach().to(device='cpu', dtype=torch.long).t().tolist()
    adjacency = [[] for _ in range(num_nodes)]
    for u, v in pairs:
        adjacency[int(u)].append(int(v))
    for neighbors in adjacency:
        neighbors.sort()

    rank = [0] * num_nodes
    for pos, node in enumerate(order):
        rank[int(node)] = pos
    forward_depth = [0] * num_nodes
    for node in order:
        for neighbor in adjacency[int(node)]:
            forward_depth[neighbor] = max(forward_depth[neighbor], forward_depth[int(node)] + 1)
    backward_depth = [0] * num_nodes
    for node in reversed(order):
        if adjacency[int(node)]:
            backward_depth[int(node)] = max(
                backward_depth[int(node)],
                1 + max(backward_depth[neighbor] for neighbor in adjacency[int(node)]),
            )

    denom_rank = float(max(1, num_nodes - 1))
    max_forward = float(max(1, max(forward_depth, default=0)))
    max_backward = float(max(1, max(backward_depth, default=0)))
    rank_t = torch.tensor(rank, device=device, dtype=dtype) / denom_rank
    fdepth_t = torch.tensor(forward_depth, device=device, dtype=dtype) / max_forward
    bdepth_t = torch.tensor(backward_depth, device=device, dtype=dtype) / max_backward
    total_degree = indegree + outdegree
    balance = (outdegree - indegree) / (total_degree + 1.0)

    features = torch.stack([
        torch.log1p(indegree),
        torch.log1p(outdegree),
        torch.log1p(total_degree),
        balance,
        (indegree == 0).to(dtype),
        (outdegree == 0).to(dtype),
        rank_t * 2.0 - 1.0,
        fdepth_t,
        bdepth_t,
    ], dim=-1)
    mean = features.mean(dim=0, keepdim=True)
    std = features.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    return torch.nan_to_num((features - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)


class WikipediaDAGExpert(nn.Module):
    """Direction-separated multi-hop expert for the filtered Wikipedia DAGs.

    It never adds an edge.  Incoming and outgoing operators are evaluated from
    the same retained directed links, and mixed two-hop channels are represented
    as feature transforms rather than materialized shortcut edges.
    """

    CHANNELS = (
        'ego', 'in1', 'out1', 'in2', 'out2', 'in_out', 'out_in',
        'ego_minus_in', 'ego_minus_out', 'in_minus_out',
    )

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_nodes: int,
        struct_dim: int,
        adj_rank: int,
        dropout: float,
        input_dropout: float,
        channel_dropout: float,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.input_dropout = float(input_dropout)
        self.channel_dropout = float(channel_dropout)
        self.num_channels = len(self.CHANNELS)
        self.adj_rank = max(0, int(adj_rank))

        self.encoder = nn.Linear(in_dim, hidden_dim)
        self.encoder_norm = nn.LayerNorm(hidden_dim)
        self.channel_weight = nn.Parameter(torch.empty(self.num_channels, hidden_dim, hidden_dim))
        self.channel_bias = nn.Parameter(torch.zeros(self.num_channels, hidden_dim))
        att_hidden = max(16, hidden_dim // 2)
        self.att1 = nn.Linear(hidden_dim, att_hidden)
        self.att2 = nn.Linear(att_hidden, 1)
        self.hop_bias = nn.Parameter(torch.zeros(self.num_channels))

        if self.adj_rank > 0:
            self.node_basis = nn.Parameter(torch.empty(num_nodes, self.adj_rank))
            self.adj_proj = nn.Linear(4 * self.adj_rank, hidden_dim)
        else:
            self.register_parameter('node_basis', None)
            self.adj_proj = None
        self.struct_proj = nn.Linear(struct_dim, hidden_dim)

        self.fuse = nn.Sequential(
            nn.Linear(6 * hidden_dim, 2 * hidden_dim),
            nn.LayerNorm(2 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.dir_head = nn.Linear(hidden_dim, num_classes)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self.last_attention: Optional[Tensor] = None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.encoder.weight)
        nn.init.zeros_(self.encoder.bias)
        for channel in range(self.num_channels):
            nn.init.xavier_uniform_(self.channel_weight[channel])
        nn.init.zeros_(self.channel_bias)
        nn.init.xavier_uniform_(self.att1.weight)
        nn.init.zeros_(self.att1.bias)
        nn.init.xavier_uniform_(self.att2.weight)
        nn.init.zeros_(self.att2.bias)
        with torch.no_grad():
            # Prefer ego/one-hop channels at initialization while still allowing
            # validation/training to discover deeper mixed operators.
            init_bias = torch.tensor(
                [0.80, 0.35, 0.35, 0.05, 0.05, 0.15, 0.15, 0.0, 0.0, 0.0],
                dtype=self.hop_bias.dtype,
                device=self.hop_bias.device,
            )
            self.hop_bias.copy_(init_bias)
        if self.node_basis is not None:
            nn.init.normal_(self.node_basis, mean=0.0, std=1.0 / math.sqrt(max(1, self.adj_rank)))
            nn.init.xavier_uniform_(self.adj_proj.weight)
            nn.init.zeros_(self.adj_proj.bias)
        nn.init.xavier_uniform_(self.struct_proj.weight)
        nn.init.zeros_(self.struct_proj.bias)
        for module in self.fuse:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.xavier_uniform_(self.dir_head.weight)
        nn.init.zeros_(self.dir_head.bias)

    def _propagate_channels(
        self,
        z0: Tensor,
        edge_index: Tensor,
        in_weight: Tensor,
        reverse_edge_index: Tensor,
        out_weight: Tensor,
    ) -> Tensor:
        in1 = propagate_weighted(z0, edge_index, in_weight)
        out1 = propagate_weighted(z0, reverse_edge_index, out_weight)
        in2 = propagate_weighted(in1, edge_index, in_weight)
        out2 = propagate_weighted(out1, reverse_edge_index, out_weight)
        in_out = propagate_weighted(out1, edge_index, in_weight)
        out_in = propagate_weighted(in1, reverse_edge_index, out_weight)
        return torch.stack([
            z0,
            in1,
            out1,
            in2,
            out2,
            in_out,
            out_in,
            z0 - in1,
            z0 - out1,
            in1 - out1,
        ], dim=1)

    def _adjacency_view(
        self,
        edge_index: Tensor,
        in_weight: Tensor,
        reverse_edge_index: Tensor,
        out_weight: Tensor,
    ) -> Tensor:
        if self.node_basis is None or self.adj_proj is None:
            raise RuntimeError('adjacency view requested while adj_rank=0')
        basis = self.node_basis
        in1 = propagate_weighted(basis, edge_index, in_weight)
        out1 = propagate_weighted(basis, reverse_edge_index, out_weight)
        mixed = 0.5 * (
            propagate_weighted(out1, edge_index, in_weight)
            + propagate_weighted(in1, reverse_edge_index, out_weight)
        )
        return F.gelu(self.adj_proj(torch.cat([basis, in1, out1, mixed], dim=-1)))

    def forward_heads(
        self,
        x: Tensor,
        edge_index: Tensor,
        in_weight: Tensor,
        reverse_edge_index: Tensor,
        out_weight: Tensor,
        structure_features: Tensor,
    ) -> dict:
        x_drop = F.dropout(x, p=self.input_dropout, training=self.training)
        z0 = F.gelu(self.encoder_norm(self.encoder(x_drop)))
        channels = self._propagate_channels(
            z0, edge_index, in_weight, reverse_edge_index, out_weight
        )
        transformed = torch.einsum('nki,koi->nko', channels, self.channel_weight)
        transformed = F.gelu(transformed + self.channel_bias.unsqueeze(0))

        att_logits = self.att2(torch.tanh(self.att1(transformed))).squeeze(-1)
        att_logits = att_logits + self.hop_bias.unsqueeze(0)
        if self.training and self.channel_dropout > 0.0:
            keep = torch.rand_like(att_logits) >= self.channel_dropout
            keep[:, 0] = True  # always preserve the ego channel
            att_logits = att_logits.masked_fill(~keep, -1e4)
        attention = torch.softmax(att_logits, dim=1)
        self.last_attention = attention.detach()

        att_pool = (attention.unsqueeze(-1) * transformed).sum(dim=1)
        max_pool = transformed.max(dim=1).values
        mean_pool = transformed.mean(dim=1)

        if self.node_basis is not None and self.adj_proj is not None:
            adj_view = self._adjacency_view(
                edge_index, in_weight, reverse_edge_index, out_weight
            )
        else:
            adj_view = z0.new_zeros(z0.shape)
        struct_view = F.gelu(self.struct_proj(structure_features))

        fused = self.fuse(torch.cat([
            z0, att_pool, max_pool, mean_pool, adj_view, struct_view
        ], dim=-1))
        fused = F.dropout(fused, p=self.dropout, training=self.training)
        return {
            'wiki_dir': self.dir_head(fused),
            'wiki_mlp': self.mlp(x_drop),
        }

    @torch.no_grad()
    def diagnostics(self) -> dict:
        if self.last_attention is None:
            return {}
        mean_attention = self.last_attention.mean(dim=0).detach().cpu()
        return {
            f'att_{name}': float(mean_attention[idx].item())
            for idx, name in enumerate(self.CHANNELS)
        }


class WikipediaBoostModel(nn.Module):
    """Two directional GARC views plus a higher-order DAG expert."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        wiki_hidden: int,
        num_classes: int,
        num_nodes: int,
        struct_dim: int,
        args: argparse.Namespace,
    ):
        super().__init__()

        def make_garc() -> GARCNet:
            return GARCNet(
                in_dim=in_dim,
                hidden_dim=hidden_dim,
                num_classes=num_classes,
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
            )

        self.garc_in = make_garc()
        self.garc_out = make_garc()
        self.expert = WikipediaDAGExpert(
            in_dim=in_dim,
            hidden_dim=wiki_hidden,
            num_classes=num_classes,
            num_nodes=num_nodes,
            struct_dim=struct_dim,
            adj_rank=args.wikipedia_adj_rank,
            dropout=args.wikipedia_dropout,
            input_dropout=args.wikipedia_input_dropout,
            channel_dropout=args.wikipedia_channel_dropout,
        )

    def forward_heads(
        self,
        x: Tensor,
        garc_edge_index: Tensor,
        expert_edge_index: Tensor,
        in_weight: Tensor,
        reverse_garc_edge_index: Tensor,
        reverse_expert_edge_index: Tensor,
        out_weight: Tensor,
        structure_features: Tensor,
    ) -> dict:
        heads = {
            'garc_in': self.garc_in(x, garc_edge_index),
            'garc_out': self.garc_out(x, reverse_garc_edge_index),
        }
        heads.update(self.expert.forward_heads(
            x=x,
            edge_index=expert_edge_index,
            in_weight=in_weight,
            reverse_edge_index=reverse_expert_edge_index,
            out_weight=out_weight,
            structure_features=structure_features,
        ))
        return heads

    def regularization_terms(
        self,
        edge_index: Tensor,
        reverse_edge_index: Tensor,
        eta_range: float,
        tau_cap: float,
        tau_kappa: float,
    ) -> Tuple[Tensor, Tensor]:
        in_imp, in_ac = self.garc_in.regularization_terms(
            edge_index=edge_index,
            eta_range=eta_range,
            tau_cap=tau_cap,
            tau_kappa=tau_kappa,
        )
        out_imp, out_ac = self.garc_out.regularization_terms(
            edge_index=reverse_edge_index,
            eta_range=eta_range,
            tau_cap=tau_cap,
            tau_kappa=tau_kappa,
        )
        return 0.5 * (in_imp + out_imp), 0.5 * (in_ac + out_ac)

    @torch.no_grad()
    def diagnostics(self) -> dict:
        out = {}
        for prefix, module in (('in', self.garc_in), ('out', self.garc_out)):
            for key, value in module.diagnostics().items():
                out[f'{prefix}_{key}'] = value
        out.update(self.expert.diagnostics())
        return out


@torch.no_grad()
def _propagate_wikipedia_mixed(
    x: Tensor,
    edge_index: Tensor,
    in_weight: Tensor,
    reverse_edge_index: Tensor,
    out_weight: Tensor,
    mode: str,
) -> Tensor:
    mode = str(mode).lower()
    in_then_out = propagate_weighted(
        propagate_weighted(x, edge_index, in_weight),
        reverse_edge_index,
        out_weight,
    )
    out_then_in = propagate_weighted(
        propagate_weighted(x, reverse_edge_index, out_weight),
        edge_index,
        in_weight,
    )
    if mode == 'inout':
        return in_then_out
    if mode == 'outin':
        return out_then_in
    if mode == 'mixed':
        return 0.5 * (in_then_out + out_then_in)
    raise ValueError(f'unknown mixed propagation mode: {mode!r}')


@torch.no_grad()
def prepare_wikipedia_priors(
    args: argparse.Namespace,
    data,
    raw_x: Tensor,
    num_classes: int,
    in_weight: Tensor,
    reverse_edge_index: Tensor,
    out_weight: Tensor,
) -> list:
    """Train-label-only priors for validation-selected target postprocessing."""
    if args.wikipedia_prior == 'off':
        return []

    priors = []
    labels = one_hot_labels(data.y, num_classes, dtype=data.x.dtype)
    train_mask = data.train_mask.bool()
    zero_seed = torch.zeros_like(labels)
    zero_seed[train_mask] = labels[train_mask]

    for mode in ('mixed', 'inout', 'outin'):
        for steps in parse_int_grid(args.wikipedia_prior_steps, (1, 2, 4)):
            for alpha in parse_float_grid(args.wikipedia_prior_alpha, (0.05, 0.10, 0.20)):
                h0 = zero_seed
                h = zero_seed.clone()
                for _ in range(max(0, int(steps))):
                    propagated = _propagate_wikipedia_mixed(
                        h,
                        data.edge_index,
                        in_weight,
                        reverse_edge_index,
                        out_weight,
                        mode=mode,
                    )
                    h = (1.0 - float(alpha)) * propagated + float(alpha) * h0
                    h[train_mask] = labels[train_mask]
                priors.append((
                    f'daglp:{mode}:s{int(steps)}:a{float(alpha):g}',
                    normalize_probability_rows(h),
                ))

    # Feature-only teachers are useful when cycle removal makes the graph sparse.
    data.homo_raw_x = raw_x
    for temperature in (0.05, 0.10, 0.20, 0.50):
        priors.append((
            f'featproto:T{temperature:g}',
            build_feature_prototype_prior(
                data, num_classes, temperature=temperature, tfidf=False
            ),
        ))
        if bool((raw_x >= -1e-8).all().item()):
            priors.append((
                f'tfidfproto:T{temperature:g}',
                build_feature_prototype_prior(
                    data, num_classes, temperature=temperature, tfidf=True
                ),
            ))

    if bool((raw_x >= -1e-8).all().item()):
        for nb_alpha in (0.1, 1.0):
            for temperature in (1.0, 2.0, 4.0):
                priors.append((
                    f'mnb:a{nb_alpha:g}:T{temperature:g}',
                    build_multinomial_nb_prior(
                        data,
                        num_classes,
                        alpha=nb_alpha,
                        temperature=temperature,
                        binary=False,
                    ),
                ))
                priors.append((
                    f'bmnb:a{nb_alpha:g}:T{temperature:g}',
                    build_multinomial_nb_prior(
                        data,
                        num_classes,
                        alpha=nb_alpha,
                        temperature=temperature,
                        binary=True,
                    ),
                ))
    return priors


@torch.no_grad()
def select_wikipedia_candidate(
    logits_by_name: dict,
    data,
    args: argparse.Namespace,
    priors: Optional[list],
) -> Tuple[float, float, float, dict, str]:
    """Validation-select heads, direction-aware stacks, and train-label priors."""
    candidates = []
    names = list(logits_by_name.keys())
    logits_list = [logits_by_name[name] for name in names]
    probs_list = [torch.softmax(logits, dim=-1) for logits in logits_list]

    for name, logits in logits_by_name.items():
        candidates.append(_candidate_stats(name, logits, data))

    weights_grid = _simplex_weight_grid(
        len(names),
        step=args.wikipedia_stack_step,
        max_candidates=args.wikipedia_stack_max_candidates,
    )
    for weights in weights_grid:
        active = [(name, weight) for name, weight in zip(names, weights) if weight > 1e-12]
        if len(active) < 2:
            continue
        tag = '+'.join(f'{name}{weight:.2g}' for name, weight in active)
        logit_mix = sum(
            float(weight) * logits
            for weight, logits in zip(weights, logits_list)
            if weight > 0.0
        )
        prob_mix = sum(
            float(weight) * probs
            for weight, probs in zip(weights, probs_list)
            if weight > 0.0
        )
        candidates.append(_candidate_stats(f'stack:logit:{tag}', logit_mix, data))
        candidates.append(_candidate_stats(
            f'stack:prob:{tag}', normalize_probability_rows(prob_mix), data
        ))

    if len(probs_list) >= 2:
        probs = torch.stack(probs_list, dim=0)
        entropy = -(probs.clamp_min(1e-12) * probs.clamp_min(1e-12).log()).sum(dim=-1)
        confidence = 1.0 - entropy / math.log(max(2, probs.size(-1)))
        for temperature in (0.05, 0.10, 0.20):
            node_weight = torch.softmax(confidence / temperature, dim=0)
            mixed = (node_weight.unsqueeze(-1) * probs).sum(dim=0)
            candidates.append(_candidate_stats(
                f'stack:confidence:T{temperature:g}',
                normalize_probability_rows(mixed),
                data,
            ))

    best = max(candidates, key=lambda item: (item[3], item[2]))
    if priors:
        top_bases = sorted(
            candidates, key=lambda item: (item[3], item[2]), reverse=True
        )[:args.wikipedia_prior_topk]
        blends = parse_float_grid(args.wikipedia_prior_blend, (0.10, 0.20, 0.35, 0.50))
        for base_name, base_scores, _, _, _ in top_bases:
            base_probs = scores_to_probs(base_scores)
            log_base = torch.log(base_probs.clamp_min(1e-12))
            for prior_name, prior in priors:
                prior = normalize_probability_rows(prior)
                log_prior = torch.log(prior.clamp_min(1e-12))
                for blend in blends:
                    blend = float(blend)
                    if not 0.0 <= blend <= 1.0:
                        raise ValueError('wikipedia_prior_blend values must be in [0,1]')
                    arithmetic = normalize_probability_rows(
                        (1.0 - blend) * base_probs + blend * prior
                    )
                    cand = _candidate_stats(
                        f'{base_name}+mix:{prior_name}:b{blend:g}', arithmetic, data
                    )
                    if (cand[3], cand[2]) > (best[3], best[2]):
                        best = cand
                    geometric = normalize_probability_rows(torch.exp(
                        (1.0 - blend) * log_base + blend * log_prior
                    ))
                    cand = _candidate_stats(
                        f'{base_name}+poe:{prior_name}:b{blend:g}', geometric, data
                    )
                    if (cand[3], cand[2]) > (best[3], best[2]):
                        best = cand

    best_name, _, train_acc, val_acc, test_acc = best
    diag = {}
    for name, logits in logits_by_name.items():
        diag[f'{name}_val'] = accuracy(logits, data.y, data.val_mask)
        diag[f'{name}_test'] = accuracy(logits, data.y, data.test_mask)
    diag['raw_val'] = diag.get('garc_in_val', val_acc)
    diag['raw_test'] = diag.get('garc_in_test', test_acc)
    return train_acc, val_acc, test_acc, diag, best_name


@torch.no_grad()
def evaluate_wikipedia_boost(
    model: WikipediaBoostModel,
    data,
    reverse_edge_index: Tensor,
    in_weight: Tensor,
    out_weight: Tensor,
    structure_features: Tensor,
    args: argparse.Namespace,
    priors: Optional[list],
) -> Tuple[float, float, float, dict, str]:
    model.eval()
    logits_by_name = model.forward_heads(
        x=data.x,
        garc_edge_index=data.edge_index,
        expert_edge_index=data.edge_index,
        in_weight=in_weight,
        reverse_garc_edge_index=reverse_edge_index,
        reverse_expert_edge_index=reverse_edge_index,
        out_weight=out_weight,
        structure_features=structure_features,
    )
    return select_wikipedia_candidate(logits_by_name, data, args, priors)


@torch.no_grad()
def evaluate_wikipedia_shadow(
    model: WikipediaBoostModel,
    state: dict,
    data,
    reverse_edge_index: Tensor,
    in_weight: Tensor,
    out_weight: Tensor,
    structure_features: Tensor,
    args: argparse.Namespace,
    priors: Optional[list],
) -> Tuple[float, float, float, dict, str]:
    live_state = _clone_state_dict_from_module(model)
    try:
        model.load_state_dict(state)
        return evaluate_wikipedia_boost(
            model,
            data,
            reverse_edge_index,
            in_weight,
            out_weight,
            structure_features,
            args,
            priors,
        )
    finally:
        model.load_state_dict(live_state)


def run_filtered_wikipedia_boost(args: argparse.Namespace) -> None:
    """Train the target-only high-accuracy path while preserving the DAG edge set."""
    set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == 'cpu' and int(args.cpu_threads) > 0:
        torch.set_num_threads(max(1, int(args.cpu_threads)))
    dataset, data = load_dataset(
        args.data, device=device, split_idx=args.split
    )
    graph_stats = prepare_graph_structure(data, args)
    data.edge_index = data.edge_index.long().to(device)
    source_name = getattr(dataset, 'source_filename', 'unknown')
    stat_text = ' '.join(f'{key}={value}' for key, value in graph_stats.items())
    print(f'[wikipedia-graph] source={source_name} split={args.split} {stat_text}')
    if args.wikipedia_graph_mode == 'dag':
        directed_topological_order(data.edge_index, data.num_nodes)

    raw_x = sanitize_features(data.x).to(device)
    data.y = data.y.long().to(device)
    data.train_mask = data.train_mask.bool().to(device)
    data.val_mask = data.val_mask.bool().to(device)
    data.test_mask = data.test_mask.bool().to(device)
    if data.train_mask.sum().item() == 0:
        raise ValueError('train_mask is empty after split selection')

    data.homo_raw_x = raw_x.detach().clone()
    data.x, feature_stats = prepare_wikipedia_feature_view(raw_x, args)
    data.x = data.x.to(device)
    reverse_edge_index = data.edge_index.flip(0).contiguous()
    in_weight = row_norm_weights(
        data.edge_index, num_nodes=data.num_nodes, dtype=data.x.dtype
    )
    out_weight = row_norm_weights(
        reverse_edge_index, num_nodes=data.num_nodes, dtype=data.x.dtype
    )
    structure_features = build_wikipedia_structure_features(
        data.edge_index, num_nodes=data.num_nodes, dtype=data.x.dtype
    ).to(device)
    priors = prepare_wikipedia_priors(
        args=args,
        data=data,
        raw_x=raw_x,
        num_classes=dataset.num_classes,
        in_weight=in_weight,
        reverse_edge_index=reverse_edge_index,
        out_weight=out_weight,
    )

    model = WikipediaBoostModel(
        in_dim=data.x.size(1),
        hidden_dim=args.hidden,
        wiki_hidden=args.wikipedia_hidden,
        num_classes=dataset.num_classes,
        num_nodes=data.num_nodes,
        struct_dim=structure_features.size(1),
        args=args,
    ).to(device)

    garc_params = list(model.garc_in.parameters()) + list(model.garc_out.parameters())
    expert_params = list(model.expert.parameters())
    optimizer = torch.optim.AdamW([
        {'params': garc_params, 'lr': args.lr, 'weight_decay': args.weight_decay},
        {
            'params': expert_params,
            'lr': args.wikipedia_lr,
            'weight_decay': args.wikipedia_weight_decay,
        },
    ])
    scheduler = None
    if not args.no_cosine:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, args.epochs),
            eta_min=min(args.lr, args.wikipedia_lr) * 0.08,
        )

    print(
        '[wikipedia-boost] '
        f'data_id={args.data} split={args.split} features={feature_stats} '
        f'heads=garc_in,garc_out,wiki_dir,wiki_mlp hidden={args.hidden}/{args.wikipedia_hidden} '
        f'adj_rank={args.wikipedia_adj_rank} priors={len(priors)} '
        f'lr={args.lr:g}/{args.wikipedia_lr:g} dropout={args.dropout:g}/{args.wikipedia_dropout:g} '
        f'ema={args.wikipedia_ema}:{args.wikipedia_ema_decay:g}@{args.wikipedia_ema_start}'
    )

    best_val = -1.0
    best_train = -1.0
    best_test = 0.0
    best_epoch = 0
    best_choice = 'garc_in'
    best_variant = 'live'
    best_state = None
    bad_count = 0

    use_ema = args.wikipedia_ema != 'off'
    ema_state = None
    ema_updates = 0

    iterator = range(1, args.epochs + 1)
    if tqdm is not None:
        iterator = tqdm(iterator, desc='train-wikipedia-dag', dynamic_ncols=True)

    for epoch in iterator:
        model.train()
        optimizer.zero_grad(set_to_none=True)

        garc_edge_index = dropedge(data.edge_index, args.dropedge, training=True)
        reverse_garc_edge_index = garc_edge_index.flip(0).contiguous()
        logits_by_name = model.forward_heads(
            x=data.x,
            garc_edge_index=garc_edge_index,
            expert_edge_index=data.edge_index,
            in_weight=in_weight,
            reverse_garc_edge_index=reverse_garc_edge_index,
            reverse_expert_edge_index=reverse_edge_index,
            out_weight=out_weight,
            structure_features=structure_features,
        )
        for name, logits in logits_by_name.items():
            assert_finite(f'{name} logits', logits)

        head_losses = [
            cross_entropy_with_label_smoothing(
                logits[data.train_mask],
                data.y[data.train_mask],
                smoothing=args.label_smooth,
            )
            for logits in logits_by_name.values()
        ]
        supervised_loss = torch.stack(head_losses).mean()
        ensemble_logits = torch.stack(list(logits_by_name.values()), dim=0).mean(dim=0)
        ensemble_loss = cross_entropy_with_label_smoothing(
            ensemble_logits[data.train_mask],
            data.y[data.train_mask],
            smoothing=args.label_smooth,
        )
        l_imp, l_ac = model.regularization_terms(
            edge_index=data.edge_index,
            reverse_edge_index=reverse_edge_index,
            eta_range=args.eta_range,
            tau_cap=args.tau_cap,
            tau_kappa=args.tau_kappa,
        )
        loss = (
            supervised_loss
            + args.wikipedia_ens_loss_weight * ensemble_loss
            + args.lambda_imp * l_imp
            + args.lambda_ac * l_ac
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f'non-finite Wikipedia boost loss at epoch={epoch}: '
                f'supervised={supervised_loss.item()} ensemble={ensemble_loss.item()} '
                f'imp={l_imp.item()} ac={l_ac.item()}'
            )
        loss.backward()
        all_params = [param for group in optimizer.param_groups for param in group['params']]
        if args.grad_clip > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                all_params, max_norm=args.grad_clip, error_if_nonfinite=True
            )
        else:
            grad_norm = loss.new_tensor(0.0)
        optimizer.step()
        _finite_check_parameters(model, 'wikipedia_boost')
        if scheduler is not None:
            scheduler.step()

        if use_ema and epoch >= args.wikipedia_ema_start:
            if ema_state is None:
                ema_state = _clone_state_dict_from_module(model)
                ema_updates = 1
            else:
                _update_ema_state(ema_state, model, args.wikipedia_ema_decay)
                ema_updates += 1

        do_eval = (epoch % args.eval_every == 0) or (epoch == args.epochs)
        if not do_eval:
            continue

        live_train, live_val, live_test, live_diag, live_choice = evaluate_wikipedia_boost(
            model,
            data,
            reverse_edge_index,
            in_weight,
            out_weight,
            structure_features,
            args,
            priors,
        )
        train_acc, val_acc, test_acc = live_train, live_val, live_test
        choice = f'live:{live_choice}'
        variant = 'live'
        eval_diag = dict(live_diag)
        eval_diag['live_val'] = live_val
        eval_diag['live_test'] = live_test

        if ema_state is not None:
            ema_train, ema_val, ema_test, ema_diag, ema_choice = evaluate_wikipedia_shadow(
                model,
                ema_state,
                data,
                reverse_edge_index,
                in_weight,
                out_weight,
                structure_features,
                args,
                priors,
            )
            eval_diag['ema_val'] = ema_val
            eval_diag['ema_test'] = ema_test
            if (ema_val, ema_train) > (val_acc, train_acc):
                train_acc, val_acc, test_acc = ema_train, ema_val, ema_test
                choice = f'ema:{ema_choice}'
                variant = 'ema'

        if (val_acc, train_acc) > (best_val, best_train):
            best_val = val_acc
            best_train = train_acc
            best_test = test_acc
            best_epoch = epoch
            best_choice = choice
            best_variant = variant
            best_state = _clone_state_dict(
                ema_state if variant == 'ema' else model.state_dict()
            )
            bad_count = 0
        else:
            bad_count += args.eval_every

        if tqdm is not None and hasattr(iterator, 'set_postfix'):
            iterator.set_postfix(
                loss=f'{loss.item():.3f}',
                val=f'{val_acc:.4f}',
                best=f'{best_val:.4f}',
            )
        else:
            diag_text = ' '.join(
                f'{key}={value:.4f}' for key, value in eval_diag.items()
            )
            print(
                f'[{epoch:04d}] loss={loss.item():.4f} sup={supervised_loss.item():.4f} '
                f'ens={ensemble_loss.item():.4f} grad={float(grad_norm):.3f} '
                f'train={train_acc:.4f} val={val_acc:.4f} test={test_acc:.4f} '
                f'best_val={best_val:.4f} test@best={best_test:.4f} '
                f'choice={choice} best_choice={best_choice} ema_updates={ema_updates} {diag_text}'
            )

        if bad_count >= args.patience:
            print(f'Early stopping at epoch {epoch}; best epoch={best_epoch}')
            break

    if best_state is None:
        best_state = _clone_state_dict_from_module(model)
    model.load_state_dict(best_state)
    train_acc, val_acc, test_acc, eval_diag, final_choice = evaluate_wikipedia_boost(
        model,
        data,
        reverse_edge_index,
        in_weight,
        out_weight,
        structure_features,
        args,
        priors,
    )

    print('=' * 80)
    print(
        f'Dataset: {dataset.__class__.__name__} | split={args.split} '
        f'num_nodes={data.num_nodes} | num_edges={data.edge_index.size(1)}'
    )
    print(
        f'Selected Final [{best_variant} @ {best_epoch}] '
        f'Train={train_acc:.4f}, Val={val_acc:.4f}, Test={test_acc:.4f}, '
        f'Choice={final_choice}, TrainingChoice={best_choice}'
    )
    print(
        'Head diagnostics: ' + ' '.join(
            f'{key}={value:.4f}' for key, value in eval_diag.items()
        )
    )

    if args.save_path:
        torch.save({
            'model_state_dict': model.state_dict(),
            'args': vars(args),
            'graph_preprocessing': graph_stats,
            'feature_preprocessing': feature_stats,
            'split': int(args.split),
            'best_epoch': int(best_epoch),
            'best_val': float(best_val),
            'test_at_best_val': float(best_test),
            'best_choice': str(best_choice),
            'best_variant': str(best_variant),
            'selected_val': float(val_acc),
            'selected_test': float(test_acc),
            'selected_choice': str(final_choice),
            'ema_state_dict': ema_state if ema_state is not None else None,
        }, args.save_path)
        print(f'Saved selected checkpoint to {args.save_path}')


def main() -> None:
    args = parse_args()
    apply_homophily_profile(args)
    apply_wikipedia_profile(args)
    set_seed(args.seed)

    if int(args.data) in (3, 4) and args.wikipedia_boost != 'off':
        run_filtered_wikipedia_boost(args)
        return

    device = torch.device(args.device)
    dataset, data = load_dataset(args.data, device=device, split_idx=args.split)

    graph_stats = prepare_graph_structure(data, args)
    data.edge_index = data.edge_index.to(device)
    if args.data in (3, 4):
        source_name = getattr(dataset, 'source_filename', 'unknown')
        stat_text = ' '.join(f"{key}={value}" for key, value in graph_stats.items())
        print(f"[wikipedia-graph] source={source_name} {stat_text}")
        if args.wikipedia_graph_mode == 'dag':
            # Verify again after the final device transfer.
            directed_topological_order(data.edge_index, data.num_nodes)
    data.x = sanitize_features(data.x).to(device)
    data.y = data.y.long().to(device)
    data.train_mask = data.train_mask.bool().to(device)
    data.val_mask = data.val_mask.bool().to(device)
    data.test_mask = data.test_mask.bool().to(device)
    if data.train_mask.sum().item() == 0:
        raise ValueError("train_mask is empty after split selection")
    if data.y[data.train_mask].min().item() < 0 or data.y[data.train_mask].max().item() >= dataset.num_classes:
        raise ValueError("training labels are outside [0, num_classes)")

    use_homo = is_planetoid_homophilic(args.data) and args.homo_aux != 'off'
    if use_homo:

        data.homo_raw_x = data.x.detach().clone()
    if use_homo and not args.no_homo_row_norm:
        data.x = row_normalize_features(data.x)

    norm_edge_weight = None
    hom_priors = None
    if use_homo:
        norm_edge_weight = gcn_norm_weights(data.edge_index, num_nodes=data.num_nodes, dtype=data.x.dtype)
        data.homo_row_edge_weight = row_norm_weights(data.edge_index, num_nodes=data.num_nodes, dtype=data.x.dtype)
        aux_names = homophily_aux_names(args)
        if 'sgc' in aux_names:
            data.homo_sgc_x = precompute_feature_propagation(
                data.x, data.edge_index, norm_edge_weight, steps=args.homo_sgc_steps, include_input=False, concat=False
            )
        if 'sign' in aux_names:
            data.homo_sign_x = precompute_feature_propagation(
                data.x, data.edge_index, norm_edge_weight, steps=args.homo_sign_hops, include_input=True, concat=True
            )
        if 'gamlp' in aux_names:
            gamlp_hops = max(0, int(args.homo_gamlp_hops))
            gamlp_feat = precompute_multihop_feature_tensor(
                data.x, data.edge_index, norm_edge_weight, hops=gamlp_hops
            )
            if args.homo_gamlp_label != 'off':
                label_edge_index = data.edge_index if args.homo_gamlp_label_self else _edge_index_without_self_loops(data.edge_index)
                if str(args.homo_gamlp_label_norm).lower() == 'sym':
                    label_edge_weight = gcn_norm_weights(label_edge_index, num_nodes=data.num_nodes, dtype=data.x.dtype)
                else:
                    label_edge_weight = row_norm_weights(label_edge_index, num_nodes=data.num_nodes, dtype=data.x.dtype)
                gamlp_label = precompute_train_label_hop_tensor(
                    data=data,
                    num_classes=dataset.num_classes,
                    edge_index=label_edge_index,
                    edge_weight=label_edge_weight,
                    hops=gamlp_hops,
                    include_zero_hop=False,
                    seed_base=args.homo_gamlp_label_seed,
                )
                data.homo_gamlp_x = torch.cat(
                    [gamlp_feat, gamlp_label * float(args.homo_gamlp_label_scale)],
                    dim=-1,
                ).contiguous()
            else:
                data.homo_gamlp_x = gamlp_feat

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

    homo_models = nn.ModuleDict()
    if use_homo:
        homo_models = build_homophily_aux_models(
            args=args,
            in_dim=dataset.num_node_features,
            hidden_dim=args.homo_hidden,
            num_classes=dataset.num_classes,
        ).to(device)
        hom_priors = prepare_homophily_priors(args, data, dataset.num_classes, norm_edge_weight)
        cached = []
        if hasattr(data, 'homo_sgc_x'):
            cached.append(f"sgc:{tuple(data.homo_sgc_x.shape)}")
        if hasattr(data, 'homo_sign_x'):
            cached.append(f"sign:{tuple(data.homo_sign_x.shape)}")
        if hasattr(data, 'homo_gamlp_x'):
            cached.append(f"gamlp:{tuple(data.homo_gamlp_x.shape)}")
        print(
            f"[homophily] enabled for data_id={args.data}: profile={args.homo_profile}, "
            f"aux={list(homo_models.keys())}, cached={cached}, row_norm={not args.no_homo_row_norm}, "
            f"label_priors={len(hom_priors)}, feature_prior={args.homo_feature_prior}/{args.homo_feature_prior_tfidf}, "
            f"text_prior={args.homo_text_prior}/{args.homo_text_prior_binary}, dist_align={args.homo_dist_align}, "
            f"pred_smooth={args.homo_pred_smooth}, cs={args.homo_cs}, post_norms={args.homo_post_norms}, lp_seed={args.homo_lp_seed}, "
            f"adaptive_lp={args.homo_adaptive_lp}, cs_auto={args.homo_cs_autoscale}, "
            f"pseudo={args.homo_pseudo}, full_eval_every={args.homo_full_eval_every}, "
            f"prior_loss_w={args.homo_prior_loss_weight:g}, "
            f"ema={args.homo_ema}, ema_decay={args.homo_ema_decay:g}, "
            f"ema_start={args.homo_ema_start}, ema_eval_every={args.homo_ema_eval_every}, "
            f"stack={args.homo_stack}, mc={args.homo_mc_dropout}:{args.homo_mc_samples}, "
            f"gcnii=L{args.homo_gcnii_layers}:a{args.homo_gcnii_alpha:g}:t{args.homo_gcnii_theta:g}, "
            f"gpr=K{args.homo_gpr_steps}:a{args.homo_gpr_alpha:g}, "
            f"gamlp=K{args.homo_gamlp_hops}:label{args.homo_gamlp_label}:norm{args.homo_gamlp_label_norm}:scale{args.homo_gamlp_label_scale:g}, "
            f"grand=s{args.homo_grand_samples}:K{args.homo_grand_steps}:drop{args.homo_grand_dropnode:g}:cw{args.homo_grand_cons_weight:g}, "
            f"refine={args.homo_refine}:ep{args.homo_refine_epochs}:w{args.homo_refine_weight:g}:cf{args.homo_refine_conf}:scope{args.homo_refine_scope}"
        )

    hom_train_prior = None
    if use_homo and args.homo_prior_loss_weight > 0:
        hom_train_prior = build_train_label_prior(
            data=data,
            num_classes=dataset.num_classes,
            edge_weight=norm_edge_weight,
            steps=args.homo_prior_loss_steps,
            alpha=args.homo_prior_loss_alpha,
            train_strength=1.0,
            clamp_train=True,
        )

    param_groups = [{'params': model.parameters(), 'lr': args.lr, 'weight_decay': args.weight_decay}]
    if use_homo and len(homo_models) > 0:
        param_groups.append({'params': homo_models.parameters(), 'lr': args.homo_lr, 'weight_decay': args.homo_weight_decay})
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = None
    if not args.no_cosine:
        min_lr = min(args.lr, args.homo_lr if use_homo else args.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=min_lr * 0.1)

    best_val = -1.0
    best_test_at_best_val = 0.0
    best_epoch = 0
    best_state = None
    best_choice = 'garc'
    best_variant = 'live'
    bad_count = 0

    use_homo_ema = is_planetoid_homophilic(args.data) and args.homo_ema != 'off'
    ema_garc_state = None
    ema_homo_state = None
    ema_updates = 0
    use_homo_soup = use_homo and args.homo_snapshot_soup != 'off' and args.homo_snapshot_topk > 0
    snapshot_bank = []

    iterator = range(1, args.epochs + 1)
    if tqdm is not None:
        iterator = tqdm(iterator, desc='train', dynamic_ncols=True)

    for epoch in iterator:
        model.train()
        if use_homo:
            homo_models.train()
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

        aux_loss_value = logits.new_tensor(0.0)
        ens_loss_value = logits.new_tensor(0.0)
        prior_loss_value = logits.new_tensor(0.0)
        grand_cons_value = logits.new_tensor(0.0)
        aux_logits_list = []
        mix_aux_logits_list = []
        if use_homo and len(homo_models) > 0:
            aux_losses = []
            for aux_name, aux_model in homo_models.items():
                if aux_name == 'grand' and int(args.homo_grand_samples) > 1:
                    grand_views = []
                    for view_idx in range(int(args.homo_grand_samples)):
                        view_logits = forward_homophily_aux(aux_name, aux_model, data, norm_edge_weight)
                        assert_finite(f"{aux_name} logits view{view_idx}", view_logits)
                        grand_views.append(view_logits)
                    aux_logits = torch.stack(grand_views, dim=0).mean(dim=0)
                    grand_ce = torch.stack([
                        cross_entropy_with_label_smoothing(
                            view_logits[data.train_mask],
                            data.y[data.train_mask],
                            smoothing=args.homo_label_smooth,
                        )
                        for view_logits in grand_views
                    ]).mean()
                    aux_losses.append(grand_ce)
                    if float(args.homo_grand_cons_weight) > 0.0:
                        cons_mask = ~data.train_mask.bool()
                        ramp = sigmoid_rampup(epoch, args.homo_grand_cons_rampup)
                        grand_cons_value = grand_cons_value + float(ramp) * grand_consistency_loss(
                            grand_views,
                            temperature=args.homo_grand_cons_temp,
                            mask=cons_mask,
                        )
                else:
                    aux_logits = forward_homophily_aux(aux_name, aux_model, data, norm_edge_weight)
                    assert_finite(f"{aux_name} logits", aux_logits)
                    aux_losses.append(cross_entropy_with_label_smoothing(
                        aux_logits[data.train_mask],
                        data.y[data.train_mask],
                        smoothing=args.homo_label_smooth,
                    ))
                aux_logits_list.append(aux_logits)

                if aux_name not in ('mlp', 'grand', 'gamlp'):
                    mix_aux_logits_list.append(aux_logits)
            train_aux_logits = mix_aux_logits_list if mix_aux_logits_list else aux_logits_list
            aux_mean_logits = torch.stack(train_aux_logits, dim=0).mean(dim=0) if train_aux_logits else None
            if aux_losses and args.homo_aux_loss_weight > 0:
                aux_loss_value = torch.stack(aux_losses).mean()
                loss = loss + float(args.homo_aux_loss_weight) * aux_loss_value
            if float(args.homo_grand_cons_weight) > 0.0 and grand_cons_value.numel() > 0:
                loss = loss + float(args.homo_grand_cons_weight) * grand_cons_value
            if aux_mean_logits is not None and args.homo_ens_loss_weight > 0:
                w = float(args.homo_ens_train_weight)
                ens_logits = (1.0 - w) * logits + w * aux_mean_logits
                ens_loss_value = cross_entropy_with_label_smoothing(
                    ens_logits[data.train_mask],
                    data.y[data.train_mask],
                    smoothing=max(args.label_smooth, args.homo_label_smooth),
                )
                loss = loss + float(args.homo_ens_loss_weight) * ens_loss_value

            if hom_train_prior is not None and args.homo_prior_loss_weight > 0:
                with torch.no_grad():
                    prior_conf = hom_train_prior.max(dim=-1).values
                    prior_mask = (~data.train_mask.bool()) & (prior_conf >= float(args.homo_prior_loss_conf))
                if prior_mask.any():
                    pw = min(max(float(args.homo_prior_aux_weight), 0.0), 1.0)
                    prior_logits = (1.0 - pw) * logits + pw * aux_mean_logits if aux_mean_logits is not None else logits
                    prior_loss_value = soft_prior_loss(
                        prior_logits, hom_train_prior, prior_mask, temperature=args.homo_prior_loss_temp
                    )
                    loss = loss + float(args.homo_prior_loss_weight) * prior_loss_value

        if not torch.isfinite(loss):
            diag = model.diagnostics()
            raise FloatingPointError(
                f"non-finite loss at epoch {epoch}: "
                f"ce={ce.item()} aux={aux_loss_value.item()} ens={ens_loss_value.item()} "
                f"prior={prior_loss_value.item()} grand={grand_cons_value.item()} "
                f"imp={l_imp.item()} ac={l_ac.item()} diag={diag}"
            )

        loss.backward()
        if args.grad_clip > 0:
            all_params = []
            for group in optimizer.param_groups:
                all_params.extend(group['params'])
            grad_norm = torch.nn.utils.clip_grad_norm_(
                all_params, max_norm=args.grad_clip, error_if_nonfinite=False
            )
            if not torch.isfinite(grad_norm):
                optimizer.zero_grad(set_to_none=True)
                diag = model.diagnostics()
                raise FloatingPointError(
                    f"non-finite gradient at epoch {epoch}; grad_norm={grad_norm.item()} diag={diag}"
                )
        else:
            grad_norm_sq = None
            for group in optimizer.param_groups:
                for param in group['params']:
                    if param.grad is not None:
                        g = param.grad.detach()
                        if not torch.isfinite(g).all():
                            raise FloatingPointError(f"non-finite gradient at epoch {epoch}")
                        term = g.norm(2).pow(2)
                        grad_norm_sq = term if grad_norm_sq is None else grad_norm_sq + term
            grad_norm = torch.sqrt(grad_norm_sq) if grad_norm_sq is not None else loss.new_tensor(0.0)
        optimizer.step()
        _finite_check_parameters(model, 'garc')
        if use_homo:
            _finite_check_parameters(homo_models, 'homo')
        if scheduler is not None:
            scheduler.step()

        if use_homo_ema and epoch >= args.homo_ema_start:
            if ema_garc_state is None:

                ema_garc_state = _clone_state_dict_from_module(model)
                ema_homo_state = _clone_state_dict_from_module(homo_models) if use_homo else None
                ema_updates = 1
            else:
                _update_ema_state(ema_garc_state, model, args.homo_ema_decay)
                if use_homo and ema_homo_state is not None:
                    _update_ema_state(ema_homo_state, homo_models, args.homo_ema_decay)
                ema_updates += 1

        do_eval = (epoch % args.eval_every == 0) or (epoch == args.epochs)
        if do_eval:
            full_post = (
                not use_homo
                or args.homo_full_eval_every <= 1
                or epoch == 1
                or epoch == args.epochs
                or (epoch % int(args.homo_full_eval_every) == 0)
            )
            live_train_acc, live_val_acc, live_test_acc, live_diag, live_choice = evaluate(
                model=model,
                data=data,
                homo_models=homo_models if use_homo else None,
                norm_edge_weight=norm_edge_weight,
                args=args,
                num_classes=dataset.num_classes,
                hom_priors=hom_priors,
                full_post=full_post,
            )

            train_acc, val_acc, test_acc = live_train_acc, live_val_acc, live_test_acc
            hom_choice = f"live:{live_choice}"
            selected_variant = 'live'
            eval_diag = dict(live_diag)
            eval_diag['live_val'] = live_val_acc
            eval_diag['live_test'] = live_test_acc

            eval_ema_now = (
                use_homo_ema
                and ema_garc_state is not None
                and (
                    epoch == args.epochs
                    or full_post
                    or ((epoch // max(1, args.eval_every)) % int(args.homo_ema_eval_every) == 0)
                )
            )
            if eval_ema_now:
                ema_train_acc, ema_val_acc, ema_test_acc, ema_diag, ema_choice = evaluate_shadow_state(
                    model=model,
                    data=data,
                    garc_state=ema_garc_state,
                    homo_state=ema_homo_state if use_homo else None,
                    homo_models=homo_models if use_homo else None,
                    norm_edge_weight=norm_edge_weight,
                    args=args,
                    num_classes=dataset.num_classes,
                    hom_priors=hom_priors,
                    full_post=full_post,
                )
                eval_diag['ema_val'] = ema_val_acc
                eval_diag['ema_test'] = ema_test_acc
                if 'raw_val' in ema_diag:
                    eval_diag['ema_raw_val'] = ema_diag['raw_val']
                if 'raw_test' in ema_diag:
                    eval_diag['ema_raw_test'] = ema_diag['raw_test']
                if (ema_val_acc, ema_train_acc) > (val_acc, train_acc):
                    train_acc, val_acc, test_acc = ema_train_acc, ema_val_acc, ema_test_acc
                    hom_choice = f"ema:{ema_choice}"
                    selected_variant = 'ema'

            if val_acc > best_val:
                best_val = val_acc
                best_test_at_best_val = test_acc
                best_epoch = epoch
                if selected_variant == 'ema':
                    best_state = {
                        'garc': _clone_state_dict(ema_garc_state),
                        'homo': _clone_state_dict(ema_homo_state) if use_homo else None,
                    }
                else:
                    best_state = {
                        'garc': copy.deepcopy(model.state_dict()),
                        'homo': copy.deepcopy(homo_models.state_dict()) if use_homo else None,
                    }
                best_choice = hom_choice
                best_variant = selected_variant
                bad_count = 0
            else:
                bad_count += args.eval_every

            if use_homo_soup:
                if selected_variant == 'ema' and ema_garc_state is not None:
                    snap_garc_state = ema_garc_state
                    snap_homo_state = ema_homo_state if use_homo else None
                else:
                    snap_garc_state = model.state_dict()
                    snap_homo_state = homo_models.state_dict() if use_homo else None
                _maybe_add_snapshot(
                    snapshot_bank,
                    _make_snapshot_entry(
                        epoch=epoch,
                        train_acc=train_acc,
                        val_acc=val_acc,
                        test_acc=test_acc,
                        choice=hom_choice,
                        variant=selected_variant,
                        garc_state=snap_garc_state,
                        homo_state=snap_homo_state,
                    ),
                    top_k=args.homo_snapshot_topk,
                )

            diag = model.diagnostics()
            diag_str = " ".join([f"{k}={v:.4f}" for k, v in diag.items()])
            eval_diag_str = " ".join([f"{k}={v:.4f}" for k, v in eval_diag.items()])
            lr_now = optimizer.param_groups[0]['lr']
            homo_lr_now = optimizer.param_groups[1]['lr'] if use_homo and len(optimizer.param_groups) > 1 else 0.0
            msg = (
                f"[{epoch:04d}] loss={loss.item():.4f} ce={ce.item():.4f} "
                f"imp={l_imp.item():.4f} ac={l_ac.item():.4f} lr={lr_now:.2e} | "
            )
            if use_homo and len(homo_models) > 0:
                msg += f"aux={aux_loss_value.item():.4f} ens={ens_loss_value.item():.4f} prior={prior_loss_value.item():.4f} grand={grand_cons_value.item():.4f} homo_lr={homo_lr_now:.2e} | "
            msg += (
                f"train={train_acc:.4f} val={val_acc:.4f} test={test_acc:.4f} | "
                f"best_val={best_val:.4f} test@best_val={best_test_at_best_val:.4f} "
                f"epoch={best_epoch} choice={hom_choice} best_choice={best_choice} "
                f"best_variant={best_variant} ema_updates={ema_updates} "
                f"snap={len(snapshot_bank) if use_homo_soup else 0} "
                f"post={'full' if full_post else 'base'} | "
                f"{eval_diag_str} {diag_str}"
            )
            print(msg)

            if bad_count >= args.patience:
                print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state['garc'])
        if use_homo and best_state['homo'] is not None:
            homo_models.load_state_dict(best_state['homo'])

    train_acc, val_acc, test_acc, eval_diag, hom_choice = evaluate(
        model=model,
        data=data,
        homo_models=homo_models if use_homo else None,
        norm_edge_weight=norm_edge_weight,
        args=args,
        num_classes=dataset.num_classes,
        hom_priors=hom_priors,
        full_post=True,
    )
    final_name = f"best:{best_variant}"
    final_epochs = str(best_epoch)
    final_candidates = []

    if use_homo_soup and (snapshot_bank or ema_garc_state is not None):
        final_candidates = evaluate_snapshot_soup_candidates(
            model=model,
            data=data,
            homo_models=homo_models if use_homo else None,
            norm_edge_weight=norm_edge_weight,
            args=args,
            num_classes=dataset.num_classes,
            hom_priors=hom_priors,
            snapshot_bank=snapshot_bank,
            ema_garc_state=ema_garc_state if use_homo_ema else None,
            ema_homo_state=ema_homo_state if use_homo_ema else None,
        )
        if final_candidates:
            best_final = max(
                [{'name': final_name, 'epochs': final_epochs, 'train': train_acc, 'val': val_acc,
                  'test': test_acc, 'diag': eval_diag, 'choice': hom_choice,
                  'garc': _clone_state_dict_cpu(model.state_dict()),
                  'homo': _clone_state_dict_cpu(homo_models.state_dict()) if use_homo else None}]
                + final_candidates,
                key=lambda item: (item['val'], item['train']),
            )
            if best_final['name'] != final_name:
                model.load_state_dict(best_final['garc'])
                if use_homo and best_final.get('homo') is not None:
                    homo_models.load_state_dict(best_final['homo'])
                train_acc = best_final['train']
                val_acc = best_final['val']
                test_acc = best_final['test']
                eval_diag = best_final['diag']
                hom_choice = best_final['choice']
                final_name = best_final['name']
                final_epochs = best_final['epochs']

    refine_candidates = []
    if use_homo and args.homo_refine != 'off':
        refine_candidates = run_homophily_post_refinement(
            model=model,
            data=data,
            homo_models=homo_models if use_homo else None,
            norm_edge_weight=norm_edge_weight,
            args=args,
            num_classes=dataset.num_classes,
            hom_priors=hom_priors,
        )
        if refine_candidates:
            base_item = {
                'name': final_name,
                'epochs': final_epochs,
                'train': train_acc,
                'val': val_acc,
                'test': test_acc,
                'diag': eval_diag,
                'choice': hom_choice,
                'garc': _clone_state_dict_cpu(model.state_dict()),
                'homo': _clone_state_dict_cpu(homo_models.state_dict()) if use_homo else None,
            }
            best_refine = max([base_item] + refine_candidates, key=lambda item: (item['val'], item['train']))
            if best_refine['name'] != final_name:
                model.load_state_dict(best_refine['garc'])
                if use_homo and best_refine.get('homo') is not None:
                    homo_models.load_state_dict(best_refine['homo'])
                train_acc = best_refine['train']
                val_acc = best_refine['val']
                test_acc = best_refine['test']
                eval_diag = best_refine['diag']
                hom_choice = best_refine['choice']
                final_name = best_refine['name']
                final_epochs = best_refine['epochs']

    print("=" * 80)
    print(f"Dataset: {dataset.__class__.__name__} | num_nodes={data.num_nodes} | num_edges={data.edge_index.size(1)}")
    print(f"Best epoch={best_epoch}")
    print(f"Training Best Val Acc={best_val:.4f}, Test Acc@BestVal={best_test_at_best_val:.4f}, BestChoice={best_choice}, BestVariant={best_variant}")
    print(
        f"Selected Final [{final_name} @ {final_epochs}] Train={train_acc:.4f}, Val={val_acc:.4f}, Test={test_acc:.4f}, "
        f"Choice={hom_choice}, Raw Val={eval_diag.get('raw_val', 0.0):.4f}, Raw Test={eval_diag.get('raw_test', 0.0):.4f}"
    )
    if use_homo_soup and snapshot_bank:
        bank_desc = ", ".join([
            f"e{snap['epoch']}:{snap['variant']}:v{snap['val']:.4f}" for snap in snapshot_bank
        ])
        print(f"Snapshot bank: {bank_desc}")
    if final_candidates:
        top_final = sorted(final_candidates, key=lambda item: (item['val'], item['train']), reverse=True)[:5]
        summary = "; ".join([
            f"{item['name']}@{item['epochs']}:val={item['val']:.4f},test={item['test']:.4f},choice={item['choice']}"
            for item in top_final
        ])
        print(f"Final soup candidates: {summary}")
    if refine_candidates:
        top_refine = sorted(refine_candidates, key=lambda item: (item['val'], item['train']), reverse=True)[:5]
        refine_summary = "; ".join([
            f"{item['name']}@{item['epochs']}:val={item['val']:.4f},test={item['test']:.4f},choice={item['choice']}"
            for item in top_refine
        ])
        print(f"Final refinement candidates: {refine_summary}")

    if args.save_path:
        torch.save({
            'model_state_dict': model.state_dict(),
            'homo_model_state_dict': homo_models.state_dict() if use_homo else None,
            'args': vars(args),
            'graph_preprocessing': graph_stats,
            'best_epoch': best_epoch,
            'best_val': best_val,
            'test_at_best_val': best_test_at_best_val,
            'best_choice': best_choice,
            'best_variant': best_variant,
            'selected_final': final_name,
            'selected_epochs': final_epochs,
            'selected_val': val_acc,
            'selected_test': test_acc,
            'selected_choice': hom_choice,
            'garc_ema_state_dict': ema_garc_state if use_homo_ema and ema_garc_state is not None else None,
            'homo_ema_state_dict': ema_homo_state if use_homo_ema and ema_homo_state is not None else None,
        }, args.save_path)
        print(f"Saved selected checkpoint to {args.save_path}")

if __name__ == "__main__":
    main()

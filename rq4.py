#!/usr/bin/env python3
"""Run the revised RQ4 clean-trained structural-corruption experiment.

The protocol evaluates exactly one user-selected dataset per execution and
trains one GARC checkpoint on the clean graph for each (split, seed) tuple. The checkpoint is frozen before any graph
corruption is applied. Every corrupted graph is evaluated with the same model
parameters under five inference-time gate controls:

* LearnedGate
* AllOn
* MeanMatched
* ShuffledGate
* OracleMask

The primary diagnostics use the sign of the projected ungated bracketed
message, not edge provenance, to define projected-positive and
projected-negative edge-port pairs. The script writes raw run-level results,
aggregate CSV files, and the paper-ready 2x2 RQ4 PNG in one execution.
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
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

try:
    from tqdm import tqdm
except Exception:
    tqdm = None


DATASET_ID_TO_NAME = {
    0: "Cora",
    1: "Citeseer",
    2: "Pubmed",
    3: "Chameleon",
    4: "Squirrel",
    5: "Actor",
    6: "Cornell",
    7: "Texas",
    8: "Wisconsin",
}
NAME_TO_DATASET_ID = {name.lower(): idx for idx, name in DATASET_ID_TO_NAME.items()}

PAPER_DATASET_ORDER = [
    "Cora",
    "Citeseer",
    "Pubmed",
    "Actor",
    "Chameleon",
    "Squirrel",
    "Cornell",
    "Texas",
    "Wisconsin",
]
RQ4_DATASET_IDS = [5, 3, 7]
HETERO_DATASET_IDS = [5, 3, 4, 6, 7, 8]
PLANETOID_DATASET_IDS = [0, 1, 2]
ALL_DATASET_IDS = [0, 1, 2, 5, 3, 4, 6, 7, 8]

GATE_MODES = [
    "LearnedGate",
    "AllOn",
    "MeanMatched",
    "ShuffledGate",
    "OracleMask",
]

CORRUPTION_TYPES = [
    "random_addition",
    "degree_swap",
    "oracle_negative",
]

SCRIPT_VERSION = "rq4-clean-frozen-v7-robust-nonedge-sampling"

FIGURE_GATE_LABELS = {
    "LearnedGate": "Learned",
    "AllOn": "All on",
    "MeanMatched": "Mean matched",
    "ShuffledGate": "Shuffled",
    "OracleMask": "Oracle mask",
}

FIGURE_CORRUPTION_LABELS = {
    "random_addition": "Random addition",
    "degree_swap": "Degree-preserving swap",
    "oracle_negative": "Oracle negative",
}


@dataclass(frozen=True)
class CoreConfig:
    epochs: int = 250
    patience: int = 200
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


@dataclass
class RQ4Context:
    mode: str = "LearnedGate"
    directions: Optional[Tensor] = None
    eligible_mask: Optional[Tensor] = None
    edge_is_noise: Optional[Tensor] = None
    reference_q: Optional[Tensor] = None
    reference_omega: Optional[Tensor] = None
    reference_alpha: Optional[Tensor] = None
    reference_negative: Optional[Tensor] = None
    shuffle_seed: int = 0
    collect_diagnostics: bool = False


@dataclass
class CorruptionPlan:
    kind: str
    original_unique_edges: int
    addition_codes: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    swap_operations: list[tuple[int, int, int, int]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


# -----------------------------------------------------------------------------
# General utilities
# -----------------------------------------------------------------------------


def set_seed(seed: int) -> None:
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


@torch.no_grad()
def correct_class_margin(
    logits: Tensor,
    y: Tensor,
    mask: Tensor,
    rivals: Optional[Tensor] = None,
) -> float:
    mask = mask.bool()
    if mask.sum().item() == 0:
        return float("nan")
    indices = torch.arange(y.numel(), device=y.device)
    true_score = logits[indices, y]
    if rivals is None:
        rival_logits = logits.clone()
        rival_logits.scatter_(1, y.unsqueeze(1), float("-inf"))
        rival_score = rival_logits.max(dim=1).values
    else:
        if rivals.shape != y.shape:
            raise ValueError("rivals must have shape [num_nodes]")
        rival_score = logits[indices, rivals]
    return float((true_score[mask] - rival_score[mask]).mean().item())


def assert_finite(name: str, x: Tensor) -> None:
    if torch.isfinite(x).all():
        return
    finite = torch.isfinite(x.detach())
    if finite.any():
        lo = float(x.detach()[finite].min().item())
        hi = float(x.detach()[finite].max().item())
        raise FloatingPointError(f"{name} contains NaN/Inf, finite range=[{lo:.4e}, {hi:.4e}]")
    raise FloatingPointError(f"{name} contains NaN/Inf and has no finite entries")


def sanitize_features(x: Tensor) -> Tensor:
    return torch.nan_to_num(x.float(), nan=0.0, posinf=1.0, neginf=-1.0)


def label_smoothed_cross_entropy(logits: Tensor, target: Tensor, smoothing: float) -> Tensor:
    if logits.numel() == 0 or target.numel() == 0:
        raise ValueError("training mask selected zero nodes")
    if not 0.0 <= smoothing < 1.0:
        raise ValueError("label smoothing must satisfy 0 <= smoothing < 1")
    assert_finite("masked logits before cross entropy", logits)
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
    return int(sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad))


def parse_csv_list(spec: str) -> list[str]:
    return [item.strip() for item in str(spec).split(",") if item.strip()]


def parse_float_list(spec: str) -> list[float]:
    values = [float(item) for item in parse_csv_list(spec)]
    if not values:
        raise ValueError("at least one numeric value is required")
    return values


def parse_int_list(spec: str) -> list[int]:
    values = [int(item) for item in parse_csv_list(spec)]
    if not values:
        raise ValueError("at least one integer value is required")
    return values


def resolve_run_pairs(args: argparse.Namespace) -> list[tuple[int, int]]:
    seeds = parse_int_list(args.seeds) if args.seeds is not None else [int(args.seed)]
    splits = parse_int_list(args.splits) if args.splits is not None else [int(args.split)]
    if len(seeds) == len(splits):
        pairs = list(zip(splits, seeds, strict=True))
    elif len(seeds) == 1:
        pairs = [(split, seeds[0]) for split in splits]
    elif len(splits) == 1:
        pairs = [(splits[0], seed) for seed in seeds]
    else:
        raise ValueError("seeds and splits must have equal lengths unless one side has length one")
    output: list[tuple[int, int]] = []
    for split, seed in pairs:
        pair = (int(split), int(seed))
        if pair not in output:
            output.append(pair)
    return output


def parse_datasets(spec: str) -> list[int]:
    value = str(spec).strip().lower()
    if value == "rq4":
        return list(RQ4_DATASET_IDS)
    if value == "all":
        return list(ALL_DATASET_IDS)
    if value in {"hetero", "heterophilic"}:
        return list(HETERO_DATASET_IDS)
    if value in {"planetoid", "homo", "homophilic"}:
        return list(PLANETOID_DATASET_IDS)

    output: list[int] = []
    for token in parse_csv_list(value):
        if token.lstrip("-").isdigit():
            data_id = int(token)
            if data_id not in DATASET_ID_TO_NAME:
                raise ValueError(f"unknown dataset id: {data_id}")
        else:
            key = token.lower()
            if key not in NAME_TO_DATASET_ID:
                raise ValueError(f"unknown dataset name: {token}")
            data_id = NAME_TO_DATASET_ID[key]
        if data_id not in output:
            output.append(data_id)
    if not output:
        raise ValueError("at least one dataset is required")
    return output


def parse_single_dataset(spec: str) -> int:
    """Resolve exactly one dataset name or numeric id.

    Multi-dataset aliases such as ``rq4``, ``all``, and ``hetero`` are
    intentionally rejected so every execution trains and evaluates one dataset
    only.
    """
    resolved = parse_datasets(spec)
    if len(resolved) != 1:
        names = [DATASET_ID_TO_NAME[data_id] for data_id in resolved]
        raise ValueError(
            "--dataset must identify exactly one dataset; "
            f"received {spec!r}, which resolves to {names}"
        )
    return int(resolved[0])


def stable_json_hash(payload: dict[str, Any], length: int = 16) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:length]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_python_source(path: Path) -> ModuleType:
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
    return module


def clone_state_dict_cpu(module: nn.Module) -> dict[str, Tensor]:
    return {name: value.detach().cpu().clone() for name, value in module.state_dict().items()}


def to_device_state(state: dict[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    return {name: value.to(device=device) for name, value in state.items()}


def atomic_write_dataframe(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def safe_std(values: Sequence[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return float(np.std(np.asarray(values, dtype=float), ddof=1))


def safe_sem(values: Sequence[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return safe_std(values) / math.sqrt(len(values))


def average_precision_binary(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=float)
    finite = np.isfinite(scores)
    labels = labels[finite]
    scores = scores[finite]
    positives = int(labels.sum())
    if labels.size == 0 or positives == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order]
    true_positive = np.cumsum(sorted_labels)
    precision = true_positive / np.arange(1, sorted_labels.size + 1)
    return float(precision[sorted_labels == 1].sum() / positives)


def make_protocol_seed(seed: int, data_id: int, name: str, extra: int = 0) -> int:
    digest = hashlib.sha256(f"{seed}|{data_id}|{name}|{extra}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**63 - 1)


# -----------------------------------------------------------------------------
# Dataset loading
# -----------------------------------------------------------------------------


def _call_dataset_factory(factory: Any, root: str, name: str) -> Any:
    attempts = [
        {"root": root, "name": name},
        {"name": name, "root": root},
        {"name": name},
    ]
    last_error: Optional[Exception] = None
    for keyword_args in attempts:
        try:
            return factory(**keyword_args)
        except TypeError as error:
            last_error = error
    if last_error is not None:
        raise last_error
    raise RuntimeError("dataset factory could not be called")



class _SingleGraphDataset:
    """Minimal one-graph dataset wrapper compatible with ``dataset[0]``."""

    def __init__(self, data: Any):
        self._data = data

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> Any:
        if int(index) not in {0, -1}:
            raise IndexError(index)
        return self._data


def _normalize_split_masks(array: np.ndarray, num_nodes: int, key: str) -> Tensor:
    """Return a boolean mask tensor with shape [num_nodes, num_splits]."""
    values = np.asarray(array)
    if values.ndim == 1:
        if values.shape[0] != num_nodes:
            raise ValueError(
                f"{key} has shape {values.shape}; expected ({num_nodes},)"
            )
        values = values[:, None]
    elif values.ndim == 2:
        if values.shape[0] == num_nodes:
            pass
        elif values.shape[1] == num_nodes:
            values = values.T
        else:
            raise ValueError(
                f"{key} has shape {values.shape}; one dimension must equal "
                f"num_nodes={num_nodes}"
            )
    else:
        raise ValueError(f"{key} must be one- or two-dimensional, got {values.shape}")
    return torch.from_numpy(np.ascontiguousarray(values)).bool()


def _download_official_filtered_wikipedia(target: Path, name: str) -> None:
    """Download the duplicate-filtered NPZ published by the ICLR 2023 authors."""
    import urllib.request

    url = (
        "https://raw.githubusercontent.com/yandex-research/"
        f"heterophilous-graphs/main/data/{name}_filtered.npz"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".download")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
        os.replace(temporary, target)
    except Exception as error:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"could not download the official filtered {name} dataset to {target}: {error}. "
            "Download the file manually or set GARC_FILTERED_WIKIPEDIA_DIR to a "
            "directory containing chameleon_filtered.npz/squirrel_filtered.npz."
        ) from error


def _load_official_filtered_wikipedia(root: str, name: str) -> Any:
    """Load the official duplicate-filtered Chameleon/Squirrel PyG graph."""
    normalized_name = str(name).lower()
    if normalized_name not in {"chameleon", "squirrel"}:
        raise ValueError(f"unsupported filtered Wikipedia dataset: {name}")

    filename = f"{normalized_name}_filtered.npz"
    candidates: list[Path] = []
    override = os.environ.get("GARC_FILTERED_WIKIPEDIA_DIR")
    if override:
        candidates.append(Path(override).expanduser() / filename)
    candidates.extend(
        [
            Path("data") / filename,
            Path(root) / filename,
            Path(root) / "filtered" / filename,
            Path.home() / ".cache" / "garc" / "filtered_wikipedia" / filename,
        ]
    )

    source = next((path for path in candidates if path.exists()), None)
    if source is None:
        source = candidates[-1]
        _download_official_filtered_wikipedia(source, normalized_name)

    try:
        archive = np.load(source, allow_pickle=False)
    except Exception as error:
        raise RuntimeError(f"failed to read filtered dataset archive {source}: {error}") from error

    required = {
        "node_features",
        "node_labels",
        "edges",
        "train_masks",
        "val_masks",
        "test_masks",
    }
    missing = sorted(required.difference(archive.files))
    if missing:
        raise ValueError(f"{source} is missing required arrays: {missing}")

    x = torch.from_numpy(np.asarray(archive["node_features"])).float()
    y = torch.from_numpy(np.asarray(archive["node_labels"])).long().reshape(-1)
    if x.ndim != 2:
        raise ValueError(f"node_features must be 2-D, got shape {tuple(x.shape)}")
    if y.numel() != x.size(0):
        raise ValueError(
            f"node_labels has {y.numel()} entries but node_features has {x.size(0)} rows"
        )

    edge_array = np.asarray(archive["edges"])
    if edge_array.ndim != 2:
        raise ValueError(f"edges must be 2-D, got shape {edge_array.shape}")
    if edge_array.shape[1] == 2:
        edge_array = edge_array.T
    elif edge_array.shape[0] != 2:
        raise ValueError(f"edges must have shape [E, 2] or [2, E], got {edge_array.shape}")
    edge_index = torch.from_numpy(np.ascontiguousarray(edge_array)).long()

    num_nodes = int(x.size(0))
    train_mask = _normalize_split_masks(archive["train_masks"], num_nodes, "train_masks")
    val_mask = _normalize_split_masks(archive["val_masks"], num_nodes, "val_masks")
    test_mask = _normalize_split_masks(archive["test_masks"], num_nodes, "test_masks")

    try:
        from torch_geometric.data import Data
    except ImportError as error:
        raise RuntimeError("torch_geometric is required to load filtered Wikipedia data") from error

    data = Data(
        x=x,
        y=y,
        edge_index=edge_index,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        num_nodes=num_nodes,
    )
    return _SingleGraphDataset(data)


def _load_wikipedia_dataset(
    base: ModuleType,
    name: str,
    strict_filtered: bool,
) -> tuple[Any, str]:
    root = f"/tmp/{name.capitalize()}"
    candidates = [
        "FilteredWikipediaNetwork",
        "WikipediaNetworkFiltered",
        "FilteredChameleonSquirrel",
    ]
    for attribute in candidates:
        factory = getattr(base, attribute, None)
        if factory is None:
            continue
        try:
            return _call_dataset_factory(factory, root=root, name=name), attribute
        except TypeError:
            continue

    hook = getattr(base, "load_filtered_wikipedia", None)
    if hook is not None:
        try:
            return _call_dataset_factory(hook, root=root, name=name), "load_filtered_wikipedia"
        except TypeError:
            pass

    official_error: Optional[Exception] = None
    try:
        dataset = _load_official_filtered_wikipedia(root=root, name=name)
        return dataset, "OfficialFilteredWikipediaNPZ"
    except Exception as error:
        official_error = error

    if strict_filtered:
        raise RuntimeError(
            "A duplicate-filtered Chameleon/Squirrel loader was not found in main.py, "
            "and the built-in official filtered-NPZ loader failed. Expose "
            "FilteredWikipediaNetwork, WikipediaNetworkFiltered, "
            "FilteredChameleonSquirrel, or load_filtered_wikipedia; place "
            f"{name}_filtered.npz under ./data; set GARC_FILTERED_WIKIPEDIA_DIR; "
            "or disable --strict-filtered-wikipedia only if the unfiltered benchmark "
            f"is intentional. Built-in loader error: {official_error}"
        ) from official_error

    factory = getattr(base, "WikipediaNetwork", None)
    if factory is None:
        raise AttributeError("main.py does not expose WikipediaNetwork")
    warnings.warn(
        f"Falling back to main.py WikipediaNetwork for {name}. Verify that this is the "
        "duplicate-filtered benchmark version used by the paper.",
        RuntimeWarning,
        stacklevel=2,
    )
    return _call_dataset_factory(factory, root=root, name=name), "WikipediaNetwork(fallback)"


def load_dataset_for_run(
    base: ModuleType,
    data_id: int,
    split_index: int,
    config: CoreConfig,
    device: torch.device,
    strict_filtered_wikipedia: bool,
) -> tuple[Any, Any, int, str]:
    loader_name = ""
    if data_id == 0:
        dataset = base.Planetoid(root="/tmp/Cora", name="Cora")
        loader_name = "Planetoid"
    elif data_id == 1:
        dataset = base.Planetoid(root="/tmp/Citeseer", name="Citeseer")
        loader_name = "Planetoid"
    elif data_id == 2:
        dataset = base.Planetoid(root="/tmp/Pubmed", name="Pubmed")
        loader_name = "Planetoid"
    elif data_id == 3:
        dataset, loader_name = _load_wikipedia_dataset(
            base=base,
            name="chameleon",
            strict_filtered=strict_filtered_wikipedia,
        )
    elif data_id == 4:
        dataset, loader_name = _load_wikipedia_dataset(
            base=base,
            name="squirrel",
            strict_filtered=strict_filtered_wikipedia,
        )
    elif data_id == 5:
        dataset = base.Actor(root="/tmp/Actor")
        loader_name = "Actor"
    elif data_id == 6:
        dataset = base.WebKB(root="/tmp/Cornell", name="Cornell")
        loader_name = "WebKB"
    elif data_id == 7:
        dataset = base.WebKB(root="/tmp/Texas", name="Texas")
        loader_name = "WebKB"
    elif data_id == 8:
        dataset = base.WebKB(root="/tmp/Wisconsin", name="Wisconsin")
        loader_name = "WebKB"
    else:
        raise ValueError(f"unsupported dataset id: {data_id}")

    raw = dataset[0]
    data = raw.clone() if hasattr(raw, "clone") else copy.deepcopy(raw)

    selected_split = 0
    if data.train_mask.dim() == 2:
        split_count = int(data.train_mask.size(1))
        if not 0 <= int(split_index) < split_count:
            raise ValueError(
                f"split_index must be in [0, {split_count - 1}], received {split_index}"
            )
        selected_split = int(split_index)
        data.train_mask = data.train_mask[:, selected_split]
        data.val_mask = data.val_mask[:, selected_split]
        data.test_mask = data.test_mask[:, selected_split]

    if config.undirected:
        data.edge_index = base.to_undirected(data.edge_index, num_nodes=data.num_nodes)
    if config.self_loops:
        data.edge_index, _ = base.add_remaining_self_loops(
            data.edge_index,
            num_nodes=data.num_nodes,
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

    data.edge_is_noise = torch.zeros(
        data.edge_index.size(1),
        dtype=torch.bool,
        device=device,
    )
    return dataset, data, selected_split, loader_name


# -----------------------------------------------------------------------------
# Graph corruption plans
# -----------------------------------------------------------------------------


def _unique_undirected_codes(edge_index: Tensor, num_nodes: int) -> np.ndarray:
    edge_cpu = edge_index.detach().cpu().numpy()
    src = edge_cpu[0].astype(np.int64, copy=False)
    dst = edge_cpu[1].astype(np.int64, copy=False)
    nonself = src != dst
    lo = np.minimum(src[nonself], dst[nonself])
    hi = np.maximum(src[nonself], dst[nonself])
    return np.unique(lo * np.int64(num_nodes) + hi)


def _decode_codes(codes: np.ndarray, num_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    codes = np.asarray(codes, dtype=np.int64)
    return codes // np.int64(num_nodes), codes % np.int64(num_nodes)


def _encode_pair(u: int, v: int, num_nodes: int) -> int:
    lo = min(int(u), int(v))
    hi = max(int(u), int(v))
    return int(lo * int(num_nodes) + hi)


def _normalize_eligible_nodes(
    eligible_nodes: Optional[np.ndarray],
    num_nodes: int,
) -> Optional[np.ndarray]:
    if eligible_nodes is None:
        return None
    eligible = np.asarray(eligible_nodes, dtype=np.int64).reshape(-1)
    if eligible.size == 0:
        raise ValueError("oracle candidate sampling requires at least one eligible test node")
    if np.any(eligible < 0) or np.any(eligible >= int(num_nodes)):
        raise ValueError("eligible_nodes contains an out-of-range node index")
    return np.unique(eligible)


def _candidate_pair_count(num_nodes: int, eligible_nodes: Optional[np.ndarray]) -> int:
    n = int(num_nodes)
    if n < 2:
        return 0
    total = n * (n - 1) // 2
    if eligible_nodes is None:
        return total
    eligible_count = int(eligible_nodes.size)
    ineligible_count = n - eligible_count
    return total - ineligible_count * (ineligible_count - 1) // 2


def _nonedge_capacity_from_codes(
    occupied_codes: np.ndarray,
    num_nodes: int,
    eligible_nodes: Optional[np.ndarray],
) -> int:
    universe = _candidate_pair_count(num_nodes, eligible_nodes)
    if eligible_nodes is None:
        occupied_in_universe = int(occupied_codes.size)
    else:
        eligible_mask = np.zeros(int(num_nodes), dtype=bool)
        eligible_mask[eligible_nodes] = True
        occupied_u, occupied_v = _decode_codes(occupied_codes, int(num_nodes))
        occupied_in_universe = int(
            np.count_nonzero(eligible_mask[occupied_u] | eligible_mask[occupied_v])
        )
    return int(universe - occupied_in_universe)


def nonedge_capacity(
    edge_index: Tensor,
    num_nodes: int,
    eligible_nodes: Optional[np.ndarray] = None,
) -> int:
    eligible = _normalize_eligible_nodes(eligible_nodes, num_nodes)
    occupied_codes = _unique_undirected_codes(edge_index, num_nodes)
    return _nonedge_capacity_from_codes(occupied_codes, num_nodes, eligible)


def _enumerate_candidate_pair_codes(
    num_nodes: int,
    eligible_nodes: Optional[np.ndarray],
) -> np.ndarray:
    """Enumerate each admissible undirected pair exactly once.

    When ``eligible_nodes`` is provided, an admissible pair has at least one
    eligible endpoint. This path is intentionally used only for modest candidate
    universes or near-saturated sampling requests.
    """
    n = int(num_nodes)
    if n < 2:
        return np.empty(0, dtype=np.int64)

    eligible_mask: Optional[np.ndarray] = None
    eligible_sorted: Optional[np.ndarray] = None
    if eligible_nodes is not None:
        eligible_sorted = np.asarray(eligible_nodes, dtype=np.int64)
        eligible_mask = np.zeros(n, dtype=bool)
        eligible_mask[eligible_sorted] = True

    pieces: list[np.ndarray] = []
    n64 = np.int64(n)
    for u in range(n - 1):
        if eligible_mask is None or bool(eligible_mask[u]):
            v = np.arange(u + 1, n, dtype=np.int64)
        else:
            assert eligible_sorted is not None
            start = int(np.searchsorted(eligible_sorted, u + 1, side="left"))
            v = eligible_sorted[start:]
        if v.size:
            pieces.append(np.int64(u) * n64 + v)

    if not pieces:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(pieces)


def _sample_nonedges_by_enumeration(
    occupied_codes: np.ndarray,
    num_nodes: int,
    target: int,
    rng: np.random.Generator,
    eligible_nodes: Optional[np.ndarray],
) -> np.ndarray:
    candidate_codes = _enumerate_candidate_pair_codes(num_nodes, eligible_nodes)
    if occupied_codes.size:
        candidate_codes = candidate_codes[
            ~np.isin(candidate_codes, occupied_codes, assume_unique=True)
        ]
    if target > int(candidate_codes.size):
        raise RuntimeError(
            f"internal nonedge-capacity mismatch: requested {target}, "
            f"enumerated {candidate_codes.size}"
        )
    if target == int(candidate_codes.size):
        result = candidate_codes.copy()
        rng.shuffle(result)
        return result
    selected_indices = rng.choice(candidate_codes.size, size=target, replace=False)
    result = candidate_codes[selected_indices].copy()
    rng.shuffle(result)
    return result


def sample_nonedges(
    edge_index: Tensor,
    num_nodes: int,
    count: int,
    seed: int,
    eligible_nodes: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Sample unique undirected nonedges, optionally touching eligible nodes.

    The previous rejection-only implementation checked the capacity of the full
    graph even when oracle candidates were restricted to eligible destinations.
    On Chameleon this could request more restricted candidates than actually
    exist and eventually raise ``nonedge sampling did not converge``. This
    implementation computes the restricted capacity first and switches to exact
    enumeration for small or near-saturated candidate spaces.
    """
    target = int(count)
    if target <= 0:
        return np.empty(0, dtype=np.int64)

    n = int(num_nodes)
    eligible = _normalize_eligible_nodes(eligible_nodes, n)
    occupied_codes = _unique_undirected_codes(edge_index, n)
    capacity = _nonedge_capacity_from_codes(occupied_codes, n, eligible)
    if target > capacity:
        scope = "eligible-endpoint " if eligible is not None else ""
        raise ValueError(
            f"requested {target} {scope}nonedges, only {capacity} are available"
        )

    rng = np.random.default_rng(seed)
    universe = _candidate_pair_count(n, eligible)
    saturation = target / max(1, capacity)

    # Exact enumeration is both faster and guaranteed to terminate on the
    # filtered Wikipedia graphs, whose candidate universes are modest. It also
    # handles requests that consume a large fraction of the restricted space.
    enumeration_limit = 5_000_000
    if universe <= enumeration_limit or (capacity <= enumeration_limit and saturation >= 0.20):
        return _sample_nonedges_by_enumeration(
            occupied_codes=occupied_codes,
            num_nodes=n,
            target=target,
            rng=rng,
            eligible_nodes=eligible,
        )

    occupied = set(int(code) for code in occupied_codes)
    accepted: set[int] = set()
    no_progress_rounds = 0
    max_rounds = 2_000
    acceptance_fraction = capacity / max(1, universe)

    for _ in range(max_rounds):
        if len(accepted) >= target:
            break
        before = len(accepted)
        remaining = target - before
        expected_draws = int(math.ceil(1.5 * remaining / max(acceptance_fraction, 1e-6)))
        batch = max(8192, min(2_000_000, expected_draws))

        if eligible is None:
            u = rng.integers(0, n, size=batch, dtype=np.int64)
            v = rng.integers(0, n, size=batch, dtype=np.int64)
        else:
            eligible_endpoint = rng.choice(eligible, size=batch, replace=True)
            other_endpoint = rng.integers(0, n, size=batch, dtype=np.int64)
            flip = rng.random(batch) < 0.5
            u = np.where(flip, eligible_endpoint, other_endpoint)
            v = np.where(flip, other_endpoint, eligible_endpoint)

        nonself = u != v
        if not np.any(nonself):
            no_progress_rounds += 1
            continue
        lo = np.minimum(u[nonself], v[nonself])
        hi = np.maximum(u[nonself], v[nonself])
        codes = np.unique(lo * np.int64(n) + hi)
        if occupied_codes.size:
            codes = codes[~np.isin(codes, occupied_codes, assume_unique=False)]
        if accepted and codes.size:
            accepted_array = np.fromiter(accepted, dtype=np.int64, count=len(accepted))
            codes = codes[~np.isin(codes, accepted_array, assume_unique=False)]
        if codes.size:
            rng.shuffle(codes)
            accepted.update(int(code) for code in codes[:remaining])

        if len(accepted) == before:
            no_progress_rounds += 1
        else:
            no_progress_rounds = 0

        if no_progress_rounds >= 25:
            break

    if len(accepted) < target:
        # A final exact fallback is safe only when the universe is bounded. The
        # error message otherwise reports capacity/progress instead of an opaque
        # convergence failure.
        fallback_limit = 20_000_000
        if universe <= fallback_limit:
            return _sample_nonedges_by_enumeration(
                occupied_codes=occupied_codes,
                num_nodes=n,
                target=target,
                rng=rng,
                eligible_nodes=eligible,
            )
        raise RuntimeError(
            "nonedge sampling stalled despite sufficient capacity: "
            f"sampled {len(accepted)}/{target}, capacity={capacity}, universe={universe}. "
            "Reduce --oracle-max-candidates or --oracle-candidate-multiplier."
        )

    result = np.fromiter(accepted, dtype=np.int64, count=len(accepted))
    rng.shuffle(result)
    return result[:target]


def build_random_addition_plan(
    clean_edge_index: Tensor,
    num_nodes: int,
    max_rate: float,
    seed: int,
) -> CorruptionPlan:
    original = int(_unique_undirected_codes(clean_edge_index, num_nodes).size)
    target = int(round(float(max_rate) * original))
    additions = sample_nonedges(
        edge_index=clean_edge_index,
        num_nodes=num_nodes,
        count=target,
        seed=seed,
    )
    return CorruptionPlan(
        kind="random_addition",
        original_unique_edges=original,
        addition_codes=additions,
    )


def _swap_pop(values: list[int], index: int) -> int:
    values[index], values[-1] = values[-1], values[index]
    return values.pop()


def _try_degree_swap_operations(
    original_codes: np.ndarray,
    num_nodes: int,
    max_operations: int,
    seed: int,
) -> list[tuple[int, int, int, int]]:
    """Build one deterministic greedy nested degree-swap attempt."""
    rng = np.random.default_rng(seed)
    remaining = [int(code) for code in original_codes]
    rng.shuffle(remaining)
    occupied = set(remaining)
    original_set = set(remaining)
    operations: list[tuple[int, int, int, int]] = []

    for _ in range(max_operations):
        if len(remaining) < 2:
            break
        found = False
        max_attempts = min(5000, max(500, len(remaining) * 4))
        for _ in range(max_attempts):
            first_index = int(rng.integers(0, len(remaining)))
            second_index = int(rng.integers(0, len(remaining) - 1))
            if second_index >= first_index:
                second_index += 1
            first_code = remaining[first_index]
            second_code = remaining[second_index]
            a, b = divmod(first_code, num_nodes)
            c, d = divmod(second_code, num_nodes)
            if len({a, b, c, d}) < 4:
                continue

            pairings = [((a, c), (b, d)), ((a, d), (b, c))]
            if rng.random() < 0.5:
                pairings.reverse()
            occupied_without = occupied - {first_code, second_code}
            for first_pair, second_pair in pairings:
                new_first = _encode_pair(*first_pair, num_nodes=num_nodes)
                new_second = _encode_pair(*second_pair, num_nodes=num_nodes)
                if new_first == new_second:
                    continue
                if new_first in occupied_without or new_second in occupied_without:
                    continue
                if new_first in original_set or new_second in original_set:
                    continue

                for index in sorted((first_index, second_index), reverse=True):
                    _swap_pop(remaining, index)
                occupied.remove(first_code)
                occupied.remove(second_code)
                occupied.add(new_first)
                occupied.add(new_second)
                operations.append((first_code, second_code, new_first, new_second))
                found = True
                break
            if found:
                break

        if not found:
            break

    return operations


def build_degree_swap_plan(
    clean_edge_index: Tensor,
    num_nodes: int,
    max_rate: float,
    seed: int,
) -> CorruptionPlan:
    original_codes = _unique_undirected_codes(clean_edge_index, num_nodes)
    original_count = int(original_codes.size)
    target_changed = int(round(float(max_rate) * original_count))
    max_operations = target_changed // 2
    if max_operations <= 0:
        return CorruptionPlan(
            kind="degree_swap",
            original_unique_edges=original_count,
            metadata={
                "requested_max_rate": float(max_rate),
                "max_achievable_rate": 0.0,
                "available_changed_unique_edges": 0,
            },
        )

    # A single greedy pass can get stuck near the end, especially on small WebKB
    # graphs. Retry deterministically and keep the longest valid nested plan.
    restart_count = 12 if original_count <= 5000 else 3
    best_operations: list[tuple[int, int, int, int]] = []
    for restart in range(restart_count):
        restart_seed = make_protocol_seed(seed, restart, "degree-swap-restart")
        operations = _try_degree_swap_operations(
            original_codes=original_codes,
            num_nodes=num_nodes,
            max_operations=max_operations,
            seed=restart_seed,
        )
        if len(operations) > len(best_operations):
            best_operations = operations
        if len(best_operations) >= max_operations:
            break

    available_changed = 2 * len(best_operations)
    achieved_rate = available_changed / max(1, original_count)
    if len(best_operations) < max_operations:
        warnings.warn(
            "degree-swap could not realize the full requested maximum ratio "
            f"{max_rate:.6f}; the largest nested plan changes "
            f"{available_changed}/{original_count} unique edges "
            f"(ratio={achieved_rate:.6f}). Higher requested rates will be "
            "recorded as errors and skipped without aborting other RQ4 runs.",
            RuntimeWarning,
            stacklevel=2,
        )

    return CorruptionPlan(
        kind="degree_swap",
        original_unique_edges=original_count,
        swap_operations=best_operations,
        metadata={
            "requested_max_rate": float(max_rate),
            "target_changed_unique_edges": int(target_changed),
            "available_changed_unique_edges": int(available_changed),
            "max_achievable_rate": float(achieved_rate),
            "restart_count": int(restart_count),
        },
    )

def apply_corruption_plan(
    clean_data: Any,
    plan: CorruptionPlan,
    rate: float,
) -> tuple[Any, dict[str, float]]:
    corruption_rate = float(rate)
    if corruption_rate < 0.0:
        raise ValueError("corruption rate must be nonnegative")

    data = clean_data.clone() if hasattr(clean_data, "clone") else copy.deepcopy(clean_data)
    clean_edge_index = clean_data.edge_index
    device = clean_edge_index.device
    num_nodes = int(clean_data.num_nodes)
    original_codes = _unique_undirected_codes(clean_edge_index, num_nodes)
    original_set = set(int(code) for code in original_codes)

    if plan.kind in {"random_addition", "oracle_negative"}:
        target = int(round(corruption_rate * plan.original_unique_edges))
        if target > int(plan.addition_codes.size):
            raise ValueError(
                f"corruption plan contains {plan.addition_codes.size} additions, requested {target}"
            )
        selected = plan.addition_codes[:target]
        if selected.size == 0:
            data.edge_index = clean_edge_index
            data.edge_is_noise = torch.zeros(
                clean_edge_index.size(1),
                dtype=torch.bool,
                device=device,
            )
        else:
            u, v = _decode_codes(selected, num_nodes)
            added = np.stack(
                [np.concatenate([u, v]), np.concatenate([v, u])],
                axis=0,
            )
            added_tensor = torch.from_numpy(added).long().to(device)
            data.edge_index = torch.cat([clean_edge_index, added_tensor], dim=1)
            data.edge_is_noise = torch.cat(
                [
                    torch.zeros(clean_edge_index.size(1), dtype=torch.bool, device=device),
                    torch.ones(added_tensor.size(1), dtype=torch.bool, device=device),
                ],
                dim=0,
            )
        changed = int(selected.size)
        actual_rate = changed / max(1, plan.original_unique_edges)
        return data, {
            "changed_unique_edges": float(changed),
            "removed_unique_edges": 0.0,
            "actual_corruption_rate": float(actual_rate),
        }

    if plan.kind != "degree_swap":
        raise ValueError(f"unknown corruption plan kind: {plan.kind}")

    target_changed = int(round(corruption_rate * plan.original_unique_edges))
    requested_operation_count = target_changed // 2
    available_operation_count = len(plan.swap_operations)
    operation_count = requested_operation_count
    if requested_operation_count > available_operation_count:
        available_changed = 2 * available_operation_count
        achievable_rate = available_changed / max(1, plan.original_unique_edges)
        shortfall_rate = corruption_rate - achievable_rate
        # Accept only a numerically negligible near-1.0 shortfall (for example,
        # one final swap on a large graph). Larger shortfalls are skipped by the
        # per-rate error isolation in run_one_dataset_pair.
        tolerance = min(5e-3, max(1e-3, 2.0 / max(1, plan.original_unique_edges)))
        if shortfall_rate <= tolerance:
            operation_count = available_operation_count
        else:
            raise ValueError(
                f"degree-swap requested ratio {corruption_rate:.6f}, but this graph's "
                f"nested plan supports at most {achievable_rate:.6f} "
                f"({available_changed}/{plan.original_unique_edges} unique edges)"
            )

    current = set(original_set)
    for old_first, old_second, new_first, new_second in plan.swap_operations[:operation_count]:
        if old_first not in current or old_second not in current:
            raise RuntimeError("invalid nested swap plan")
        current.remove(old_first)
        current.remove(old_second)
        current.add(new_first)
        current.add(new_second)

    current_codes = np.asarray(sorted(current), dtype=np.int64)
    u, v = _decode_codes(current_codes, num_nodes)
    directed_nonself = np.stack(
        [np.concatenate([u, v]), np.concatenate([v, u])],
        axis=0,
    )

    clean_cpu = clean_edge_index.detach().cpu().numpy()
    clean_self = clean_cpu[:, clean_cpu[0] == clean_cpu[1]]
    if clean_self.size:
        rebuilt = np.concatenate([directed_nonself, clean_self], axis=1)
    else:
        rebuilt = directed_nonself
    rebuilt_tensor = torch.from_numpy(rebuilt).long().to(device)
    data.edge_index = rebuilt_tensor

    edge_cpu = rebuilt_tensor.detach().cpu().numpy()
    src = edge_cpu[0].astype(np.int64, copy=False)
    dst = edge_cpu[1].astype(np.int64, copy=False)
    nonself = src != dst
    codes = np.minimum(src, dst) * np.int64(num_nodes) + np.maximum(src, dst)
    noise_np = nonself & np.asarray([int(code) not in original_set for code in codes], dtype=bool)
    data.edge_is_noise = torch.from_numpy(noise_np).bool().to(device)

    added_count = len(current - original_set)
    removed_count = len(original_set - current)
    actual_rate = added_count / max(1, plan.original_unique_edges)
    return data, {
        "changed_unique_edges": float(added_count),
        "removed_unique_edges": float(removed_count),
        "actual_corruption_rate": float(actual_rate),
    }


# -----------------------------------------------------------------------------
# GARC model with inference-time gate controls
# -----------------------------------------------------------------------------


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
        hidden = torch.tanh(d.unsqueeze(-1) * self.w1.unsqueeze(0) + self.b1.unsqueeze(0))
        return (hidden * self.w2.unsqueeze(0)).sum(dim=-1) + self.b2.unsqueeze(0)


class ResearchGARCLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        ports: int,
        config: CoreConfig,
        layer_index: int,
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
        if config.lambda0 <= 0:
            raise ValueError("lambda0 must be positive")
        if config.eps_g <= 0:
            raise ValueError("eps_g must be positive")

        self.dim = int(dim)
        self.ports = int(ports)
        self.config = config
        self.layer_index = int(layer_index)
        self.eps = 1e-12

        self.coeff_norm = nn.LayerNorm(dim)
        self.out_norm = nn.LayerNorm(dim)
        self.impedance = nn.Linear(dim, ports)
        self.u_q = nn.Parameter(torch.empty(ports, dim))
        self.v_q = nn.Parameter(torch.empty(ports, dim))
        self.a_q = nn.Parameter(torch.zeros(ports))
        self.b_q = nn.Parameter(torch.zeros(ports))
        self.detune = PortScalarMLP(ports, hidden=config.detune_hidden)
        self.W_T = nn.Parameter(torch.empty(ports, dim, dim))
        self.W_C = nn.Parameter(torch.empty(ports, dim, dim))

        gamma_ratio = min(max(config.gamma_init / config.gamma_max, 1e-4), 1.0 - 1e-4)
        self.raw_gamma = nn.Parameter(
            torch.full((ports,), math.log(gamma_ratio / (1.0 - gamma_ratio)))
        )
        beta_init = min(max(config.beta_init, 1e-4), 1.0 - 1e-4)
        self.raw_beta = nn.Parameter(torch.tensor(math.log(beta_init / (1.0 - beta_init))))

        self.last_zeta: Optional[Tensor] = None
        self.last_coefficients: dict[str, float] = {}
        self.rq4_context = RQ4Context()
        self.rq4_captured: dict[str, Any] = {}
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.impedance.weight)
        nn.init.zeros_(self.impedance.bias)
        nn.init.xavier_uniform_(self.u_q)
        nn.init.xavier_uniform_(self.v_q)
        nn.init.zeros_(self.a_q)
        nn.init.zeros_(self.b_q)
        for port in range(self.ports):
            nn.init.xavier_uniform_(self.W_T[port])
            nn.init.xavier_uniform_(self.W_C[port])

    @property
    def gamma(self) -> Tensor:
        return self.config.gamma_max * torch.sigmoid(self.raw_gamma)

    @property
    def beta(self) -> Tensor:
        return torch.sigmoid(self.raw_beta)

    def set_rq4_context(self, context: RQ4Context) -> None:
        if context.mode not in GATE_MODES:
            raise ValueError(f"unknown gate mode: {context.mode}")
        self.rq4_context = context
        self.rq4_captured = {}

    def _log_impedance(self, h_norm: Tensor) -> Tensor:
        raw = self.impedance(h_norm)
        return self.config.bz * torch.tanh(raw / self.config.bz)

    def compute_coefficients(
        self,
        h: Tensor,
        edge_index: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        src, dst = edge_index
        h_norm = self.coeff_norm(h)
        zeta = self._log_impedance(h_norm)
        kappa = zeta[dst] - zeta[src]
        d = torch.abs(kappa)

        h_src_norm = h_norm[src]
        h_dst_norm = h_norm[dst]
        abs_diff = torch.abs(h_dst_norm - h_src_norm)
        product = h_dst_norm * h_src_norm
        q_logits = (
            abs_diff @ self.u_q.t()
            + product @ self.v_q.t()
            + d * self.a_q.unsqueeze(0)
            + self.b_q.unsqueeze(0)
        )
        q = torch.sigmoid(q_logits)

        rho = -torch.tanh(0.25 * kappa)
        delta = math.pi / 2 + self.config.delta_max * torch.sigmoid(self.detune(d))
        rho2 = rho.pow(2)
        cos_delta = torch.cos(delta)
        sin_delta = torch.sin(delta)
        denominator = (1.0 - rho2).pow(2) + 4.0 * rho2 * cos_delta.pow(2)
        sqrt_denominator = torch.sqrt(torch.clamp(denominator, min=self.eps))
        external_r = (2.0 * rho * cos_delta / sqrt_denominator).clamp(-1.0, 1.0)
        omega = ((1.0 - rho2) / sqrt_denominator).clamp(0.0, 1.0)
        chi = (2.0 * rho * sin_delta / (1.0 + rho2 + self.eps)).clamp(-1.0, 1.0)
        alpha = torch.sqrt(external_r.pow(2) + chi.pow(2) + self.eps) - math.sqrt(self.eps)
        alpha = alpha.clamp(0.0, math.sqrt(2.0))
        return q, omega, alpha, d, delta, zeta

    def _mean_matched_gate(self, q: Tensor, dst: Tensor, num_nodes: int) -> Tensor:
        sums = q.new_zeros((num_nodes, self.ports))
        sums.index_add_(0, dst, q)
        counts = q.new_zeros((num_nodes, 1))
        counts.index_add_(0, dst, torch.ones((dst.numel(), 1), dtype=q.dtype, device=q.device))
        means = sums / counts.clamp_min(1.0)
        return means[dst]

    def _shuffled_gate(self, q: Tensor, dst: Tensor, num_nodes: int, seed: int) -> Tensor:
        if self.training:
            raise RuntimeError("ShuffledGate is an inference-only control")

        q_cpu = q.detach().cpu().numpy()
        dst_cpu = dst.detach().cpu().numpy().astype(np.int64, copy=False)
        output_cpu = np.empty_like(q_cpu)
        order = np.argsort(dst_cpu, kind="stable")
        sorted_dst = dst_cpu[order]
        boundaries = np.flatnonzero(
            np.r_[True, sorted_dst[1:] != sorted_dst[:-1], True]
        )
        rng = np.random.default_rng(
            make_protocol_seed(
                seed=int(seed),
                data_id=self.layer_index,
                name="target-port-shuffle",
            )
        )
        for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
            group = order[start:stop]
            if group.size <= 1:
                output_cpu[group] = q_cpu[group]
                continue
            for port in range(self.ports):
                permutation = rng.permutation(group.size)
                output_cpu[group, port] = q_cpu[group[permutation], port]
        return torch.from_numpy(output_cpu).to(device=q.device, dtype=q.dtype)

    def forward(self, h: Tensor, edge_index: Tensor) -> Tensor:
        src, dst = edge_index
        num_nodes = h.size(0)
        q, omega, alpha, d, delta, zeta = self.compute_coefficients(h, edge_index)
        self.last_zeta = zeta

        context = self.rq4_context
        if self.training and context.mode != "LearnedGate":
            raise RuntimeError("training must use LearnedGate")
        if self.training and any(
            reference is not None
            for reference in (
                context.reference_q,
                context.reference_omega,
                context.reference_alpha,
                context.reference_negative,
            )
        ):
            raise RuntimeError("training cannot use an RQ4 reference trace")

        q_base = context.reference_q if context.reference_q is not None else q
        omega_used = context.reference_omega if context.reference_omega is not None else omega
        alpha_used = context.reference_alpha if context.reference_alpha is not None else alpha
        for name, reference, current in (
            ("q", q_base, q),
            ("omega", omega_used, omega),
            ("alpha", alpha_used, alpha),
        ):
            if reference.shape != current.shape:
                raise ValueError(
                    f"reference {name} shape {tuple(reference.shape)} does not match "
                    f"current shape {tuple(current.shape)}"
                )

        if context.mode == "LearnedGate" or context.mode == "OracleMask":
            q_effective = q_base.clone()
        elif context.mode == "AllOn":
            q_effective = torch.ones_like(q_base)
        elif context.mode == "MeanMatched":
            q_effective = self._mean_matched_gate(q_base, dst, num_nodes)
        elif context.mode == "ShuffledGate":
            q_effective = self._shuffled_gate(q_base, dst, num_nodes, context.shuffle_seed)
        else:
            raise ValueError(f"unknown gate mode: {context.mode}")

        directions = context.directions
        eligible = context.eligible_mask
        if context.mode == "OracleMask" and (directions is None or eligible is None):
            raise ValueError("OracleMask requires projection directions and an eligible-node mask")
        if context.collect_diagnostics and (directions is None or eligible is None):
            raise ValueError("RQ4 diagnostics require projection directions and an eligible-node mask")

        T_all = torch.einsum("nd,pod->npo", h, self.W_T)
        C_all = torch.einsum("nd,pod->npo", h, self.W_C)
        gamma = self.gamma

        aggregate = h.new_zeros((num_nodes, self.dim))
        gate_mass = h.new_zeros((num_nodes,))

        collect = bool(context.collect_diagnostics and context.mode == "LearnedGate")
        if collect:
            useful_aggregate = h.new_zeros((num_nodes, self.dim))
            useful_mass = h.new_zeros((num_nodes,))
            nuisance_mass = h.new_zeros((num_nodes,))
            score_parts: list[Tensor] = []
            label_parts: list[Tensor] = []
            q_positive_parts: list[Tensor] = []
            q_negative_parts: list[Tensor] = []
            max_branch_norm = float(h.norm(dim=-1).max().item()) if h.numel() else 0.0
            projected_negative_matrix = torch.zeros_like(q_base, dtype=torch.bool)
        else:
            useful_aggregate = None
            useful_mass = None
            nuisance_mass = None
            score_parts = []
            label_parts = []
            q_positive_parts = []
            q_negative_parts = []
            max_branch_norm = 0.0
            projected_negative_matrix = None

        nonself = src != dst
        eligible_dst = eligible[dst] if eligible is not None else None
        direction_dst = directions[dst] if directions is not None else None

        for port in range(self.ports):
            source = omega_used[:, port].unsqueeze(-1) * T_all[src, port, :]
            contrast = gamma[port] * alpha_used[:, port].unsqueeze(-1) * (
                C_all[dst, port, :] - C_all[src, port, :]
            )
            branch = source + contrast

            utility: Optional[Tensor] = None
            if direction_dst is not None:
                utility = torch.sum(branch * direction_dst, dim=-1)

            if context.mode == "OracleMask":
                if context.reference_negative is not None:
                    if context.reference_negative.shape != q_base.shape:
                        raise ValueError("reference projected-negative mask has the wrong shape")
                    projected_negative = context.reference_negative[:, port].bool()
                else:
                    assert utility is not None and eligible_dst is not None
                    projected_negative = eligible_dst & nonself & (utility < 0.0)
                q_effective[:, port] = torch.where(
                    projected_negative,
                    torch.zeros_like(q_base[:, port]),
                    q_base[:, port],
                )

            q_port = q_effective[:, port]
            aggregate.index_add_(0, dst, q_port.unsqueeze(-1) * branch)
            gate_mass.index_add_(0, dst, q_port)

            if collect:
                assert utility is not None
                assert eligible_dst is not None
                assert useful_aggregate is not None
                assert useful_mass is not None
                assert nuisance_mass is not None

                valid = eligible_dst & nonself
                negative = valid & (utility < 0.0)
                positive = valid & ~negative
                keep_for_useful = ~negative
                learned_q_port = q_base[:, port]
                assert projected_negative_matrix is not None
                projected_negative_matrix[:, port] = negative

                useful_aggregate.index_add_(
                    0,
                    dst,
                    (learned_q_port * keep_for_useful.to(learned_q_port.dtype)).unsqueeze(-1)
                    * branch,
                )
                useful_mass.index_add_(
                    0,
                    dst,
                    learned_q_port * keep_for_useful.to(learned_q_port.dtype),
                )
                nuisance_mass.index_add_(
                    0,
                    dst,
                    learned_q_port * negative.to(learned_q_port.dtype),
                )

                if valid.any():
                    score_parts.append((1.0 - learned_q_port[valid]).detach().cpu())
                    label_parts.append(negative[valid].to(torch.int64).detach().cpu())
                if positive.any():
                    q_positive_parts.append(learned_q_port[positive].detach().cpu())
                if negative.any():
                    q_negative_parts.append(learned_q_port[negative].detach().cpu())
                if branch.numel():
                    max_branch_norm = max(max_branch_norm, float(branch.norm(dim=-1).max().item()))

        denominator = self.config.eps_g + self.config.lambda0 + gate_mass
        h_bar = (self.config.lambda0 * h + aggregate) / denominator.unsqueeze(-1)
        mixed = (1.0 - self.beta) * h + self.beta * h_bar
        output = self.out_norm(mixed)

        with torch.no_grad():
            self.last_coefficients = {
                "q_mean": float(q_base.mean().item()) if q_base.numel() else 0.0,
                "q_effective_mean": float(q_effective.mean().item()) if q_effective.numel() else 0.0,
                "omega_mean": float(omega_used.mean().item()) if omega_used.numel() else 0.0,
                "alpha_mean": float(alpha_used.mean().item()) if alpha_used.numel() else 0.0,
                "d_mean": float(d.mean().item()) if d.numel() else 0.0,
                "delta_mean": float(delta.mean().item()) if delta.numel() else 0.0,
                "denominator_mean": float(denominator.mean().item()),
                "gamma_mean": float(gamma.mean().item()),
                "beta": float(self.beta.item()),
            }

        if collect:
            assert eligible is not None
            assert useful_aggregate is not None
            assert useful_mass is not None
            assert nuisance_mass is not None
            useful_denominator = self.config.eps_g + self.config.lambda0 + useful_mass
            useful_h_bar = (
                self.config.lambda0 * h + useful_aggregate
            ) / useful_denominator.unsqueeze(-1)
            mass_ratio = nuisance_mass / useful_denominator
            deviation = torch.linalg.vector_norm(h_bar - useful_h_bar, dim=-1)
            bound = 2.0 * max_branch_norm * mass_ratio
            eligible_indices = torch.nonzero(eligible, as_tuple=False).flatten()

            noise_mask = context.edge_is_noise
            q_original_mean = float("nan")
            q_injected_mean = float("nan")
            if noise_mask is not None:
                provenance_nonself = nonself
                original_mask = (~noise_mask.bool()) & provenance_nonself
                injected_mask = noise_mask.bool() & provenance_nonself
                if original_mask.any():
                    q_original_mean = float(q_base[original_mask].mean().item())
                if injected_mask.any():
                    q_injected_mean = float(q_base[injected_mask].mean().item())

            assert projected_negative_matrix is not None
            self.rq4_captured = {
                "layer": self.layer_index,
                "eligible_node_index": eligible_indices.detach().cpu(),
                "scores": torch.cat(score_parts) if score_parts else torch.empty(0),
                "labels": torch.cat(label_parts) if label_parts else torch.empty(0, dtype=torch.int64),
                "mass_ratio": mass_ratio[eligible_indices].detach().cpu(),
                "q_useful_mass": useful_mass[eligible_indices].detach().cpu(),
                "q_nuisance_mass": nuisance_mass[eligible_indices].detach().cpu(),
                "deviation": deviation[eligible_indices].detach().cpu(),
                "bound": bound[eligible_indices].detach().cpu(),
                "q_projected_positive": (
                    torch.cat(q_positive_parts) if q_positive_parts else torch.empty(0)
                ),
                "q_projected_negative": (
                    torch.cat(q_negative_parts) if q_negative_parts else torch.empty(0)
                ),
                "q_original_mean": q_original_mean,
                "q_injected_mean": q_injected_mean,
                "max_branch_norm": float(max_branch_norm),
                "reference_q": q_base.detach().clone(),
                "reference_omega": omega_used.detach().clone(),
                "reference_alpha": alpha_used.detach().clone(),
                "reference_negative": projected_negative_matrix.detach().clone(),
            }
        else:
            self.rq4_captured = {}

        return output

    def regularization_terms(self, edge_index: Tensor) -> tuple[Tensor, Tensor]:
        if self.last_zeta is None:
            zero = next(self.parameters()).new_tensor(0.0)
            return zero, zero
        zeta = self.last_zeta
        center = zeta.mean(dim=0).pow(2).mean()
        range_penalty = F.relu(torch.abs(zeta) - self.config.b_soft).pow(2).mean()
        impedance_loss = center + self.config.eta_range * range_penalty

        src, dst = edge_index
        nonself = src != dst
        if nonself.any():
            d = torch.abs(zeta[dst[nonself]] - zeta[src[nonself]])
            mass = torch.clamp(d, max=self.config.tau_cap).mean(dim=0)
            anti_collapse_loss = F.relu(self.config.tau_kappa - mass).pow(2).mean()
        else:
            anti_collapse_loss = zeta.new_tensor(0.0)
        return impedance_loss, anti_collapse_loss


class ResearchGARCNet(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_classes: int,
        config: CoreConfig,
    ):
        super().__init__()
        self.dropout = float(config.dropout)
        self.config = config
        self.encoder = nn.Linear(in_dim, hidden_dim)
        self.encoder_norm = nn.LayerNorm(hidden_dim)
        self.layers = nn.ModuleList(
            [
                ResearchGARCLayer(
                    dim=hidden_dim,
                    ports=config.ports,
                    config=config,
                    layer_index=layer_index,
                )
                for layer_index in range(config.layers)
            ]
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.capture_layer_inputs = False
        self.last_layer_inputs: list[Tensor] = []
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.encoder.weight)
        nn.init.zeros_(self.encoder.bias)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def set_rq4_context(
        self,
        mode: str,
        directions: Optional[Tensor],
        eligible_mask: Optional[Tensor],
        edge_is_noise: Optional[Tensor],
        shuffle_seed: int,
        collect_diagnostics: bool,
        capture_layer_inputs: bool,
        control_trace: Optional[Sequence[dict[str, Tensor]]] = None,
    ) -> None:
        if control_trace is not None and len(control_trace) != len(self.layers):
            raise ValueError("control trace does not match the number of model layers")
        self.capture_layer_inputs = bool(capture_layer_inputs)
        self.last_layer_inputs = []
        for layer_index, layer in enumerate(self.layers):
            reference = control_trace[layer_index] if control_trace is not None else {}
            layer.set_rq4_context(
                RQ4Context(
                    mode=mode,
                    directions=directions,
                    eligible_mask=eligible_mask,
                    edge_is_noise=edge_is_noise,
                    reference_q=reference.get("q"),
                    reference_omega=reference.get("omega"),
                    reference_alpha=reference.get("alpha"),
                    reference_negative=reference.get("negative"),
                    shuffle_seed=int(shuffle_seed + 10007 * layer_index),
                    collect_diagnostics=collect_diagnostics,
                )
            )

    def clear_rq4_context(self) -> None:
        self.set_rq4_context(
            mode="LearnedGate",
            directions=None,
            eligible_mask=None,
            edge_is_noise=None,
            shuffle_seed=0,
            collect_diagnostics=False,
            capture_layer_inputs=False,
            control_trace=None,
        )

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        hidden = F.dropout(x, p=self.dropout, training=self.training)
        hidden = self.encoder(hidden)
        hidden = self.encoder_norm(hidden)
        hidden = F.relu(hidden)
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        for layer_index, layer in enumerate(self.layers):
            if self.capture_layer_inputs:
                self.last_layer_inputs.append(hidden.detach().clone())
            hidden = layer(hidden, edge_index)
            if layer_index + 1 < len(self.layers):
                hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return self.classifier(hidden)

    def regularization_terms(self, edge_index: Tensor) -> tuple[Tensor, Tensor]:
        impedance_terms: list[Tensor] = []
        anti_collapse_terms: list[Tensor] = []
        for layer in self.layers:
            impedance_loss, anti_collapse_loss = layer.regularization_terms(edge_index)
            impedance_terms.append(impedance_loss)
            anti_collapse_terms.append(anti_collapse_loss)
        if not impedance_terms:
            zero = next(self.parameters()).new_tensor(0.0)
            return zero, zero
        return torch.stack(impedance_terms).mean(), torch.stack(anti_collapse_terms).mean()


# -----------------------------------------------------------------------------
# Training and clean reference construction
# -----------------------------------------------------------------------------


def build_model(data: Any, config: CoreConfig, device: torch.device) -> ResearchGARCNet:
    num_classes = int(data.y.max().item()) + 1
    return ResearchGARCNet(
        in_dim=int(data.x.size(1)),
        hidden_dim=config.hidden,
        num_classes=num_classes,
        config=config,
    ).to(device)


@torch.no_grad()
def evaluate_model(model: ResearchGARCNet, data: Any) -> tuple[float, float, float]:
    model.eval()
    model.clear_rq4_context()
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


def train_model(
    model: ResearchGARCNet,
    data: Any,
    config: CoreConfig,
    device: torch.device,
) -> dict[str, Any]:
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    scheduler = None
    if config.cosine:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, config.epochs),
            eta_min=config.lr * 0.1,
        )

    best_val = -1.0
    best_train = -1.0
    best_test = 0.0
    best_epoch = 0
    best_state: Optional[dict[str, Tensor]] = None
    bad_count = 0
    last_loss = float("nan")

    iterator: Iterable[int] = range(1, config.epochs + 1)
    if tqdm is not None and sys.stderr.isatty():
        iterator = tqdm(iterator, desc="train", leave=False, dynamic_ncols=True)

    model.clear_rq4_context()
    for epoch in iterator:
        model.train()
        model.clear_rq4_context()
        optimizer.zero_grad(set_to_none=True)
        train_edge_index = dropedge(data.edge_index, config.dropedge, training=True)
        logits = model(data.x, train_edge_index)
        assert_finite("logits", logits)
        classification_loss = label_smoothed_cross_entropy(
            logits[data.train_mask],
            data.y[data.train_mask],
            config.label_smooth,
        )
        impedance_loss, anti_collapse_loss = model.regularization_terms(data.edge_index)
        loss = (
            classification_loss
            + config.lambda_imp * impedance_loss
            + config.lambda_ac * anti_collapse_loss
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"non-finite loss at epoch {epoch}: classification={classification_loss.item()} "
                f"impedance={impedance_loss.item()} anti_collapse={anti_collapse_loss.item()}"
            )
        loss.backward()
        if config.grad_clip > 0:
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=config.grad_clip,
                error_if_nonfinite=False,
            )
            if not torch.isfinite(gradient_norm):
                raise FloatingPointError(f"non-finite gradient at epoch {epoch}")
        optimizer.step()
        finite_check_parameters(model)
        if scheduler is not None:
            scheduler.step()
        last_loss = float(loss.detach().item())

        if epoch % config.eval_every != 0 and epoch != config.epochs:
            continue
        train_acc, val_acc, test_acc = evaluate_model(model, data)
        improved = (val_acc, train_acc) > (best_val, best_train)
        if improved:
            best_val = val_acc
            best_train = train_acc
            best_test = test_acc
            best_epoch = epoch
            best_state = clone_state_dict_cpu(model)
            bad_count = 0
        else:
            bad_count += config.eval_every
        if bad_count >= config.patience:
            break

    if best_state is None:
        raise RuntimeError("training completed without a valid checkpoint")
    model.load_state_dict(to_device_state(best_state, device))
    train_acc, val_acc, test_acc = evaluate_model(model, data)
    return {
        "train": train_acc,
        "val": val_acc,
        "test": test_acc,
        "best_epoch": int(best_epoch),
        "best_val_during_training": float(best_val),
        "test_at_best_val": float(best_test),
        "last_loss": last_loss,
        "state_dict": best_state,
    }


@torch.no_grad()
def initial_clean_logits(model: ResearchGARCNet, clean_data: Any) -> Tensor:
    model.eval()
    model.clear_rq4_context()
    return model(clean_data.x, clean_data.edge_index)


@torch.no_grad()
def build_projection_reference(
    model: ResearchGARCNet,
    clean_data: Any,
    eligible_only_correct: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    logits = initial_clean_logits(model, clean_data)
    y = clean_data.y
    true_score = logits.gather(1, y.unsqueeze(1)).squeeze(1)
    rival_logits = logits.clone()
    rival_logits.scatter_(1, y.unsqueeze(1), float("-inf"))
    rival = rival_logits.argmax(dim=1)
    rival_score = rival_logits.max(dim=1).values
    margin = true_score - rival_score

    eligible = clean_data.test_mask.bool().clone()
    if eligible_only_correct:
        eligible &= margin > 0.0
    if eligible.sum().item() == 0:
        raise RuntimeError("no eligible test nodes remain for projected-utility diagnostics")

    classifier_weight = model.classifier.weight
    directions = classifier_weight[y] - classifier_weight[rival]
    directions = directions / (directions.norm(dim=-1, keepdim=True) + 1e-12)
    directions = directions * eligible.unsqueeze(-1).to(directions.dtype)
    return logits, directions, eligible, margin, rival


@torch.no_grad()
def summarize_rq4_diagnostics(
    model: ResearchGARCNet,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    score_parts: list[np.ndarray] = []
    label_parts: list[np.ndarray] = []
    mass_ratios: list[np.ndarray] = []
    deviations: list[np.ndarray] = []
    bounds: list[np.ndarray] = []
    q_useful_mass: list[np.ndarray] = []
    q_nuisance_mass: list[np.ndarray] = []
    q_positive: list[np.ndarray] = []
    q_negative: list[np.ndarray] = []
    q_original_means: list[float] = []
    q_injected_means: list[float] = []
    node_rows: list[dict[str, float]] = []

    for layer in model.layers:
        captured = layer.rq4_captured
        if not captured:
            continue
        scores = captured["scores"].numpy()
        labels = captured["labels"].numpy()
        if scores.size:
            score_parts.append(scores)
            label_parts.append(labels)
        mass = captured["mass_ratio"].numpy()
        deviation = captured["deviation"].numpy()
        bound = captured["bound"].numpy()
        useful_mass = captured["q_useful_mass"].numpy()
        nuisance_mass = captured["q_nuisance_mass"].numpy()
        nodes = captured["eligible_node_index"].numpy()
        mass_ratios.append(mass)
        deviations.append(deviation)
        bounds.append(bound)
        q_useful_mass.append(useful_mass)
        q_nuisance_mass.append(nuisance_mass)

        positive_values = captured["q_projected_positive"].numpy()
        negative_values = captured["q_projected_negative"].numpy()
        if positive_values.size:
            q_positive.append(positive_values)
        if negative_values.size:
            q_negative.append(negative_values)

        original_mean = float(captured["q_original_mean"])
        injected_mean = float(captured["q_injected_mean"])
        if math.isfinite(original_mean):
            q_original_means.append(original_mean)
        if math.isfinite(injected_mean):
            q_injected_means.append(injected_mean)

        for index, node in enumerate(nodes):
            node_rows.append(
                {
                    "layer": float(captured["layer"]),
                    "node": float(node),
                    "q_useful_mass": float(useful_mass[index]),
                    "q_nuisance_mass": float(nuisance_mass[index]),
                    "participation_mass_ratio": float(mass[index]),
                    "observed_deviation": float(deviation[index]),
                    "deviation_bound": float(bound[index]),
                    "bound_satisfied": float(deviation[index] <= bound[index] + 1e-6),
                }
            )
        layer.rq4_captured = {}

    pooled_scores = np.concatenate(score_parts) if score_parts else np.empty(0, dtype=float)
    pooled_labels = np.concatenate(label_parts) if label_parts else np.empty(0, dtype=np.int64)
    pooled_mass = np.concatenate(mass_ratios) if mass_ratios else np.empty(0, dtype=float)
    pooled_deviation = np.concatenate(deviations) if deviations else np.empty(0, dtype=float)
    pooled_bound = np.concatenate(bounds) if bounds else np.empty(0, dtype=float)
    pooled_useful_mass = np.concatenate(q_useful_mass) if q_useful_mass else np.empty(0, dtype=float)
    pooled_nuisance_mass = (
        np.concatenate(q_nuisance_mass) if q_nuisance_mass else np.empty(0, dtype=float)
    )
    pooled_positive_q = np.concatenate(q_positive) if q_positive else np.empty(0, dtype=float)
    pooled_negative_q = np.concatenate(q_negative) if q_negative else np.empty(0, dtype=float)

    diagnostics = {
        "projected_negative_auprc": average_precision_binary(pooled_labels, pooled_scores),
        "projected_negative_prevalence": (
            float(pooled_labels.mean()) if pooled_labels.size else float("nan")
        ),
        "diagnostic_pair_count": float(pooled_labels.size),
        "eligible_node_layer_count": float(pooled_mass.size),
        "participation_mass_ratio_mean": (
            float(pooled_mass.mean()) if pooled_mass.size else float("nan")
        ),
        "participation_mass_ratio_median": (
            float(np.median(pooled_mass)) if pooled_mass.size else float("nan")
        ),
        "participation_mass_ratio_p90": (
            float(np.quantile(pooled_mass, 0.9)) if pooled_mass.size else float("nan")
        ),
        "q_useful_mass_mean": (
            float(pooled_useful_mass.mean()) if pooled_useful_mass.size else float("nan")
        ),
        "q_nuisance_mass_mean": (
            float(pooled_nuisance_mass.mean()) if pooled_nuisance_mass.size else float("nan")
        ),
        "observed_deviation_mean": (
            float(pooled_deviation.mean()) if pooled_deviation.size else float("nan")
        ),
        "deviation_bound_mean": (
            float(pooled_bound.mean()) if pooled_bound.size else float("nan")
        ),
        "bound_satisfaction_rate": (
            float(np.mean(pooled_deviation <= pooled_bound + 1e-6))
            if pooled_deviation.size
            else float("nan")
        ),
        "q_projected_positive_mean": (
            float(pooled_positive_q.mean()) if pooled_positive_q.size else float("nan")
        ),
        "q_projected_negative_mean": (
            float(pooled_negative_q.mean()) if pooled_negative_q.size else float("nan")
        ),
        "q_original_mean": (
            float(np.mean(q_original_means)) if q_original_means else float("nan")
        ),
        "q_injected_mean": (
            float(np.mean(q_injected_means)) if q_injected_means else float("nan")
        ),
    }
    return diagnostics, node_rows


@torch.no_grad()
def evaluate_gate_control(
    model: ResearchGARCNet,
    data: Any,
    gate_mode: str,
    directions: Tensor,
    eligible_mask: Tensor,
    rivals: Tensor,
    shuffle_seed: int,
    collect_diagnostics: bool,
    capture_layer_inputs: bool,
    control_trace: Optional[Sequence[dict[str, Tensor]]] = None,
) -> dict[str, Any]:
    if gate_mode not in GATE_MODES:
        raise ValueError(f"unknown gate mode: {gate_mode}")
    model.eval()
    model.set_rq4_context(
        mode=gate_mode,
        directions=directions,
        eligible_mask=eligible_mask,
        edge_is_noise=data.edge_is_noise,
        shuffle_seed=shuffle_seed,
        collect_diagnostics=collect_diagnostics,
        capture_layer_inputs=capture_layer_inputs,
        control_trace=control_trace,
    )
    start = time.perf_counter()
    logits = model(data.x, data.edge_index)
    elapsed = time.perf_counter() - start
    diagnostics: dict[str, float] = {}
    node_rows: list[dict[str, float]] = []
    learned_control_trace: list[dict[str, Tensor]] = []
    if collect_diagnostics:
        for layer in model.layers:
            captured = layer.rq4_captured
            if not captured:
                raise RuntimeError("missing RQ4 control trace for a model layer")
            learned_control_trace.append(
                {
                    "q": captured["reference_q"].detach().clone(),
                    "omega": captured["reference_omega"].detach().clone(),
                    "alpha": captured["reference_alpha"].detach().clone(),
                    "negative": captured["reference_negative"].detach().clone(),
                }
            )
        diagnostics, node_rows = summarize_rq4_diagnostics(model)

    result = {
        "train": accuracy(logits, data.y, data.train_mask),
        "val": accuracy(logits, data.y, data.val_mask),
        "test": accuracy(logits, data.y, data.test_mask),
        "test_margin": correct_class_margin(
            logits, data.y, data.test_mask, rivals=rivals
        ),
        "eligible_margin": correct_class_margin(
            logits, data.y, eligible_mask, rivals=rivals
        ),
        "seconds_eval": float(elapsed),
        "logits": logits.detach(),
        "diagnostics": diagnostics,
        "node_diagnostics": node_rows,
        "layer_inputs": [hidden.detach().clone() for hidden in model.last_layer_inputs],
        "control_trace": learned_control_trace,
    }
    model.clear_rq4_context()
    return result


# -----------------------------------------------------------------------------
# Oracle projected-negative candidate scoring
# -----------------------------------------------------------------------------


@torch.no_grad()
def score_oracle_candidate_codes(
    model: ResearchGARCNet,
    layer_inputs: Sequence[Tensor],
    candidate_codes: np.ndarray,
    num_nodes: int,
    directions: Tensor,
    eligible_mask: Tensor,
    chunk_size: int,
) -> np.ndarray:
    """Score candidate nonedges by mean clean-state projected utility.

    Each undirected candidate contributes up to two directed target entries. The
    score averages over every eligible direction, layer, and port, so candidates
    with the lowest values have the most negative clean-reference utility.
    """
    if len(layer_inputs) != len(model.layers):
        raise ValueError("layer-input trace does not match the number of model layers")
    candidate_codes = np.asarray(candidate_codes, dtype=np.int64)
    scores = np.empty(candidate_codes.size, dtype=float)
    device = directions.device

    for start in range(0, candidate_codes.size, max(1, int(chunk_size))):
        stop = min(candidate_codes.size, start + max(1, int(chunk_size)))
        chunk = candidate_codes[start:stop]
        u, v = _decode_codes(chunk, num_nodes)
        src_np = np.concatenate([u, v])
        dst_np = np.concatenate([v, u])
        edge_index = torch.from_numpy(np.stack([src_np, dst_np], axis=0)).long().to(device)
        src, dst = edge_index
        batch_size = int(chunk.size)
        valid_direction = eligible_mask[dst]
        pair_sum = torch.zeros(batch_size, dtype=directions.dtype, device=device)
        pair_count = torch.zeros(batch_size, dtype=directions.dtype, device=device)

        for layer, hidden in zip(model.layers, layer_inputs, strict=True):
            _, omega, alpha, _, _, _ = layer.compute_coefficients(hidden, edge_index)
            T_all = torch.einsum("nd,pod->npo", hidden, layer.W_T)
            C_all = torch.einsum("nd,pod->npo", hidden, layer.W_C)
            direction_dst = directions[dst]
            utilities: list[Tensor] = []
            for port in range(layer.ports):
                source = omega[:, port].unsqueeze(-1) * T_all[src, port, :]
                contrast = layer.gamma[port] * alpha[:, port].unsqueeze(-1) * (
                    C_all[dst, port, :] - C_all[src, port, :]
                )
                utilities.append(torch.sum((source + contrast) * direction_dst, dim=-1))
            utility = torch.stack(utilities, dim=1)

            first_valid = valid_direction[:batch_size]
            second_valid = valid_direction[batch_size:]
            pair_sum += utility[:batch_size].sum(dim=1) * first_valid.to(utility.dtype)
            pair_sum += utility[batch_size:].sum(dim=1) * second_valid.to(utility.dtype)
            pair_count += first_valid.to(pair_count.dtype) * float(layer.ports)
            pair_count += second_valid.to(pair_count.dtype) * float(layer.ports)

        if torch.any(pair_count <= 0):
            raise RuntimeError("oracle candidate pool contains a pair without an eligible destination")
        scores[start:stop] = (pair_sum / pair_count).detach().cpu().numpy()

    return scores


@torch.no_grad()
def build_oracle_negative_plan(
    model: ResearchGARCNet,
    clean_data: Any,
    layer_inputs: Sequence[Tensor],
    directions: Tensor,
    eligible_mask: Tensor,
    max_rate: float,
    seed: int,
    candidate_multiplier: float,
    max_candidates: int,
    chunk_size: int,
) -> CorruptionPlan:
    original_count = int(
        _unique_undirected_codes(clean_data.edge_index, int(clean_data.num_nodes)).size
    )
    target = int(round(float(max_rate) * original_count))
    if target <= 0:
        return CorruptionPlan(kind="oracle_negative", original_unique_edges=original_count)

    requested_candidate_count = max(
        target, int(math.ceil(target * float(candidate_multiplier)))
    )
    candidate_count = min(requested_candidate_count, int(max_candidates))
    if candidate_count < target:
        raise ValueError("oracle candidate cap is smaller than the required corruption set")

    eligible_nodes = torch.nonzero(eligible_mask, as_tuple=False).flatten().detach().cpu().numpy()
    candidate_capacity = nonedge_capacity(
        edge_index=clean_data.edge_index,
        num_nodes=int(clean_data.num_nodes),
        eligible_nodes=eligible_nodes,
    )
    if candidate_capacity < target:
        raise ValueError(
            "oracle corruption cannot realize the requested maximum ratio: "
            f"need {target} eligible-endpoint nonedges, only {candidate_capacity} exist"
        )
    if candidate_count > candidate_capacity:
        warnings.warn(
            "oracle candidate request exceeds the eligible-endpoint nonedge space; "
            f"capping {candidate_count} candidates to the exact capacity "
            f"{candidate_capacity}. The requested corruption set of {target} edges "
            "remains feasible.",
            RuntimeWarning,
            stacklevel=2,
        )
        candidate_count = candidate_capacity

    candidates = sample_nonedges(
        edge_index=clean_data.edge_index,
        num_nodes=int(clean_data.num_nodes),
        count=candidate_count,
        seed=seed,
        eligible_nodes=eligible_nodes,
    )
    scores = score_oracle_candidate_codes(
        model=model,
        layer_inputs=layer_inputs,
        candidate_codes=candidates,
        num_nodes=int(clean_data.num_nodes),
        directions=directions,
        eligible_mask=eligible_mask,
        chunk_size=chunk_size,
    )
    order = np.argsort(scores, kind="mergesort")
    selected = candidates[order[:target]]
    selected_scores = scores[order[:target]]
    return CorruptionPlan(
        kind="oracle_negative",
        original_unique_edges=original_count,
        addition_codes=selected,
        metadata={
            "candidate_count": int(candidate_count),
            "requested_candidate_count": int(requested_candidate_count),
            "candidate_capacity": int(candidate_capacity),
            "candidate_count_capped": bool(candidate_count < requested_candidate_count),
            "selected_negative_fraction": float(np.mean(selected_scores < 0.0)),
            "selected_score_mean": float(selected_scores.mean()),
            "selected_score_max": float(selected_scores.max()),
        },
    )


# -----------------------------------------------------------------------------
# Result storage and aggregation
# -----------------------------------------------------------------------------


RAW_COLUMNS = [
    "experiment_id",
    "status",
    "error",
    "dataset",
    "dataset_id",
    "dataset_loader",
    "split",
    "seed",
    "corruption_type",
    "corruption_rate",
    "actual_corruption_rate",
    "gate_mode",
    "original_unique_edges",
    "changed_unique_edges",
    "removed_unique_edges",
    "parameters",
    "eligible_test_nodes",
    "eligible_test_fraction",
    "clean_train",
    "clean_val",
    "clean_test",
    "clean_test_margin",
    "clean_eligible_margin",
    "train",
    "val",
    "test",
    "test_margin",
    "eligible_margin",
    "accuracy_change_pp",
    "margin_change",
    "eligible_margin_change",
    "best_epoch",
    "best_val_during_training",
    "test_at_best_val",
    "last_loss",
    "seconds_train",
    "seconds_eval",
    "projected_negative_auprc",
    "projected_negative_prevalence",
    "diagnostic_pair_count",
    "eligible_node_layer_count",
    "participation_mass_ratio_mean",
    "participation_mass_ratio_median",
    "participation_mass_ratio_p90",
    "q_useful_mass_mean",
    "q_nuisance_mass_mean",
    "observed_deviation_mean",
    "deviation_bound_mean",
    "bound_satisfaction_rate",
    "q_projected_positive_mean",
    "q_projected_negative_mean",
    "q_original_mean",
    "q_injected_mean",
    "oracle_candidate_count",
    "oracle_selected_negative_fraction",
    "oracle_selected_score_mean",
    "oracle_selected_score_max",
]

NODE_DIAGNOSTIC_COLUMNS = [
    "experiment_id",
    "dataset",
    "dataset_id",
    "split",
    "seed",
    "corruption_type",
    "corruption_rate",
    "actual_corruption_rate",
    "layer",
    "node",
    "q_useful_mass",
    "q_nuisance_mass",
    "participation_mass_ratio",
    "observed_deviation",
    "deviation_bound",
    "bound_satisfied",
]


def load_table(path: Path, columns: Sequence[str]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=list(columns))
    frame = pd.read_csv(path, keep_default_na=False)
    for column in columns:
        if column not in frame.columns:
            frame[column] = np.nan
    return frame[list(columns)]


def append_row(path: Path, frame: pd.DataFrame, row: dict[str, Any], columns: Sequence[str]) -> pd.DataFrame:
    clean = {column: row.get(column, np.nan) for column in columns}
    row_frame = pd.DataFrame([clean], columns=list(columns))
    updated = row_frame if frame.empty else pd.concat([frame, row_frame], ignore_index=True)
    atomic_write_dataframe(updated, path)
    return updated


def append_rows(
    path: Path,
    frame: pd.DataFrame,
    rows: Sequence[dict[str, Any]],
    columns: Sequence[str],
) -> pd.DataFrame:
    if not rows:
        return frame
    clean_rows = [{column: row.get(column, np.nan) for column in columns} for row in rows]
    row_frame = pd.DataFrame(clean_rows, columns=list(columns))
    updated = row_frame if frame.empty else pd.concat([frame, row_frame], ignore_index=True)
    atomic_write_dataframe(updated, path)
    return updated


def result_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row.get("experiment_id"),
        int(float(row.get("dataset_id"))),
        int(float(row.get("split", 0))),
        int(float(row.get("seed"))),
        str(row.get("corruption_type")),
        round(float(row.get("corruption_rate", 0.0)), 10),
        str(row.get("gate_mode")),
    )


def successful_keys(frame: pd.DataFrame, experiment_id: str) -> set[tuple[Any, ...]]:
    if frame.empty:
        return set()
    subset = frame[(frame["experiment_id"] == experiment_id) & (frame["status"] == "ok")]
    return {result_key(row) for row in subset.to_dict(orient="records")}


def aggregate_numeric_group(
    frame: pd.DataFrame,
    group_columns: Sequence[str],
    value_columns: Sequence[str],
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for keys, group in frame.groupby(list(group_columns), sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        record = {column: key for column, key in zip(group_columns, keys, strict=True)}
        record["runs"] = int(len(group))
        for value_column in value_columns:
            values = pd.to_numeric(group[value_column], errors="coerce").dropna().to_numpy(dtype=float)
            record[f"{value_column}_mean"] = float(values.mean()) if values.size else float("nan")
            record[f"{value_column}_std"] = safe_std(values)
            record[f"{value_column}_sem"] = safe_sem(values)
        records.append(record)
    return pd.DataFrame(records)


def write_aggregate_csvs(
    raw_frame: pd.DataFrame,
    experiment_id: str,
    results_dir: Path,
) -> dict[str, Path]:
    successful = raw_frame[
        (raw_frame["experiment_id"] == experiment_id) & (raw_frame["status"] == "ok")
    ].copy()
    if successful.empty:
        raise ValueError("no successful RQ4 runs are available for aggregation")

    numeric_columns = [
        "corruption_rate",
        "actual_corruption_rate",
        "test",
        "test_margin",
        "accuracy_change_pp",
        "margin_change",
        "eligible_margin_change",
        "projected_negative_auprc",
        "participation_mass_ratio_mean",
        "observed_deviation_mean",
        "deviation_bound_mean",
        "bound_satisfaction_rate",
    ]
    for column in numeric_columns:
        successful[column] = pd.to_numeric(successful[column], errors="coerce")

    accuracy_aggregate = aggregate_numeric_group(
        successful,
        group_columns=["dataset", "corruption_type", "corruption_rate", "gate_mode"],
        value_columns=[
            "test",
            "test_margin",
            "accuracy_change_pp",
            "margin_change",
            "eligible_margin_change",
        ],
    )

    learned = successful[successful["gate_mode"] == "LearnedGate"].copy()
    diagnostic_aggregate = aggregate_numeric_group(
        learned,
        group_columns=["dataset", "corruption_type", "corruption_rate"],
        value_columns=[
            "projected_negative_auprc",
            "projected_negative_prevalence",
            "participation_mass_ratio_mean",
            "participation_mass_ratio_median",
            "participation_mass_ratio_p90",
            "q_useful_mass_mean",
            "q_nuisance_mass_mean",
            "observed_deviation_mean",
            "deviation_bound_mean",
            "bound_satisfaction_rate",
            "q_projected_positive_mean",
            "q_projected_negative_mean",
            "q_original_mean",
            "q_injected_mean",
        ],
    )

    accuracy_path = results_dir / "rq4_accuracy_change.csv"
    diagnostics_path = results_dir / "rq4_diagnostics.csv"
    atomic_write_dataframe(accuracy_aggregate, accuracy_path)
    atomic_write_dataframe(diagnostic_aggregate, diagnostics_path)
    return {
        "accuracy": accuracy_path,
        "diagnostics": diagnostics_path,
    }


# -----------------------------------------------------------------------------
# Integrated RQ4 visualization
# -----------------------------------------------------------------------------


def _mean_and_sem(values: Sequence[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return float("nan"), float("nan")
    mean = float(finite.mean())
    sem = float(finite.std(ddof=1) / math.sqrt(finite.size)) if finite.size > 1 else 0.0
    return mean, sem


def _ordered_present(values: Sequence[str], preferred: Sequence[str]) -> list[str]:
    present = list(dict.fromkeys(str(value) for value in values if str(value)))
    ordered = [value for value in preferred if value in present]
    ordered.extend(sorted(value for value in present if value not in ordered))
    return ordered


def _frame_at_rate(frame: pd.DataFrame, rate: float) -> pd.DataFrame:
    values = pd.to_numeric(frame["corruption_rate"], errors="coerce").to_numpy(dtype=float)
    return frame[np.isclose(values, float(rate), rtol=0.0, atol=1e-12)].copy()


def _deduplicate_clean_rows(frame: pd.DataFrame, subset: Sequence[str]) -> pd.DataFrame:
    if frame.empty:
        return frame
    rank = {name: index for index, name in enumerate(CORRUPTION_TYPES)}
    ordered = frame.copy()
    ordered["_corruption_rank"] = (
        ordered["corruption_type"].astype(str).map(rank).fillna(len(rank)).astype(int)
    )
    ordered = ordered.sort_values([*subset, "_corruption_rank"], kind="stable")
    return ordered.drop_duplicates(list(subset), keep="first").drop(columns="_corruption_rank")


def _require_columns(frame: pd.DataFrame, columns: Sequence[str], source: Path) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}")


def _find_metric_column(frame: pd.DataFrame, candidates: Sequence[str], source: Path) -> str:
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
    raise ValueError(
        f"{source} does not contain any supported metric column from {list(candidates)}"
    )


def _prepare_accuracy_curves(
    frame: pd.DataFrame,
    rates: Sequence[float],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    gates = _ordered_present(frame["gate_mode"].astype(str).tolist(), GATE_MODES)
    means = np.full((len(gates), len(rates)), np.nan, dtype=float)
    sems = np.full_like(means, np.nan)
    for gate_index, gate_name in enumerate(gates):
        gate_frame = frame[frame["gate_mode"].astype(str) == gate_name]
        for rate_index, rate in enumerate(rates):
            subset = _frame_at_rate(gate_frame, rate)
            if math.isclose(float(rate), 0.0, abs_tol=1e-12):
                subset = _deduplicate_clean_rows(subset, subset=["dataset"])
            values = pd.to_numeric(
                subset["accuracy_change_pp_mean"], errors="coerce"
            ).to_numpy(dtype=float)
            means[gate_index, rate_index], sems[gate_index, rate_index] = _mean_and_sem(
                values
            )
    return gates, means, sems


def _prepare_diagnostic_curves(
    frame: pd.DataFrame,
    metric_column: str,
    rates: Sequence[float],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    corruptions = _ordered_present(
        frame["corruption_type"].astype(str).tolist(), CORRUPTION_TYPES
    )
    means = np.full((len(corruptions), len(rates)), np.nan, dtype=float)
    sems = np.full_like(means, np.nan)
    for corruption_index, corruption_name in enumerate(corruptions):
        corruption_frame = frame[
            frame["corruption_type"].astype(str) == corruption_name
        ]
        for rate_index, rate in enumerate(rates):
            subset = _frame_at_rate(corruption_frame, rate)
            values = pd.to_numeric(subset[metric_column], errors="coerce").to_numpy(
                dtype=float
            )
            means[corruption_index, rate_index], sems[
                corruption_index, rate_index
            ] = _mean_and_sem(values)
    return corruptions, means, sems


def _prepare_pooled_diagnostic_curve(
    frame: pd.DataFrame,
    metric_column: str,
    rates: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    means = np.full(len(rates), np.nan, dtype=float)
    sems = np.full_like(means, np.nan)
    for rate_index, rate in enumerate(rates):
        subset = _frame_at_rate(frame, rate)
        if math.isclose(float(rate), 0.0, abs_tol=1e-12):
            subset = _deduplicate_clean_rows(subset, subset=["dataset"])
        values = pd.to_numeric(subset[metric_column], errors="coerce").to_numpy(
            dtype=float
        )
        means[rate_index], sems[rate_index] = _mean_and_sem(values)
    return means, sems


def _configure_matplotlib(plt: Any) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.0,
            "axes.labelsize": 8.0,
            "axes.titlesize": 8.5,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.6,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.3,
            "lines.markersize": 4.0,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "figure.dpi": 160,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _style_figure_axis(axis: Any, rates: Sequence[float]) -> None:
    axis.set_xlabel("Corruption ratio")
    axis.set_xticks(np.asarray(rates, dtype=float))
    axis.grid(linewidth=0.4, alpha=0.35)


def _set_auto_ylim_from_all_series(
    axis: Any,
    mean_series: Sequence[np.ndarray],
    sem_series: Optional[Sequence[np.ndarray]] = None,
    *,
    include_zero: bool = False,
    padding_fraction: float = 0.08,
    minimum_padding: float = 1e-3,
) -> None:
    """Set y-limits from every finite series, including SEM envelopes.

    This prevents a high-valued series (for example, Oracle negative) from being
    clipped when the other curves occupy a much narrower range.
    """
    if padding_fraction < 0.0:
        raise ValueError("padding_fraction must be nonnegative")
    if minimum_padding < 0.0:
        raise ValueError("minimum_padding must be nonnegative")

    finite_values: list[np.ndarray] = []
    sem_series = sem_series or []

    for index, means in enumerate(mean_series):
        mean_array = np.asarray(means, dtype=float).reshape(-1)
        if index < len(sem_series):
            sem_array = np.asarray(sem_series[index], dtype=float).reshape(-1)
            if sem_array.shape != mean_array.shape:
                raise ValueError("mean and SEM arrays must have matching shapes")
            sem_array = np.nan_to_num(sem_array, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            sem_array = np.zeros_like(mean_array)

        valid = np.isfinite(mean_array)
        if np.any(valid):
            finite_values.append(mean_array[valid] - sem_array[valid])
            finite_values.append(mean_array[valid] + sem_array[valid])

    if include_zero:
        finite_values.append(np.asarray([0.0], dtype=float))

    if not finite_values:
        return

    values = np.concatenate(finite_values)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return

    lower = float(values.min())
    upper = float(values.max())
    span = upper - lower
    reference = max(abs(lower), abs(upper), 1.0)
    padding = max(minimum_padding, padding_fraction * (span if span > 0.0 else reference))
    axis.set_ylim(lower - padding, upper + padding)


def _plot_curve_with_sem(
    axis: Any,
    rates: Sequence[float],
    means: np.ndarray,
    sems: np.ndarray,
    label: str,
    marker: str,
    linestyle: str,
) -> None:
    x = np.asarray(rates, dtype=float)
    finite = np.isfinite(means)
    if not np.any(finite):
        return
    axis.plot(
        x[finite],
        means[finite],
        marker=marker,
        linestyle=linestyle,
        label=label,
    )
    error = np.nan_to_num(sems[finite], nan=0.0)
    axis.fill_between(x[finite], means[finite] - error, means[finite] + error, alpha=0.12)


def _plot_accuracy_axis(
    axis: Any,
    rates: Sequence[float],
    gate_names: Sequence[str],
    means: np.ndarray,
    sems: np.ndarray,
) -> None:
    markers = ["o", "s", "^", "D", "v", "P", "X"]
    line_styles = ["-", "--", "-.", ":", "-", "--", "-."]
    for gate_index, gate_name in enumerate(gate_names):
        _plot_curve_with_sem(
            axis,
            rates,
            means[gate_index],
            sems[gate_index],
            FIGURE_GATE_LABELS.get(gate_name, gate_name),
            markers[gate_index % len(markers)],
            line_styles[gate_index % len(line_styles)],
        )
    axis.axhline(0.0, linewidth=0.7, linestyle="--", alpha=0.45)
    _set_auto_ylim_from_all_series(
        axis,
        [means[index] for index in range(len(gate_names))],
        [sems[index] for index in range(len(gate_names))],
        include_zero=True,
    )
    axis.set_title("Paired test-accuracy change")
    axis.set_ylabel("Accuracy change (pp)")
    _style_figure_axis(axis, rates)
    if gate_names:
        axis.legend(
            loc="best",
            ncol=2,
            frameon=False,
            handlelength=1.7,
            columnspacing=0.8,
        )


def _plot_diagnostic_axis(
    axis: Any,
    rates: Sequence[float],
    corruption_names: Sequence[str],
    means: np.ndarray,
    sems: np.ndarray,
    title: str,
    ylabel: str,
) -> None:
    markers = ["o", "s", "^", "D", "v"]
    line_styles = ["-", "--", "-.", ":", "-"]
    for corruption_index, corruption_name in enumerate(corruption_names):
        _plot_curve_with_sem(
            axis,
            rates,
            means[corruption_index],
            sems[corruption_index],
            FIGURE_CORRUPTION_LABELS.get(corruption_name, corruption_name),
            markers[corruption_index % len(markers)],
            line_styles[corruption_index % len(line_styles)],
        )
    _set_auto_ylim_from_all_series(
        axis,
        [means[index] for index in range(len(corruption_names))],
        [sems[index] for index in range(len(corruption_names))],
    )
    axis.set_title(title)
    axis.set_ylabel(ylabel)
    _style_figure_axis(axis, rates)
    if corruption_names:
        axis.legend(loc="best", frameon=False, handlelength=1.7)


def _plot_deviation_axis(
    axis: Any,
    rates: Sequence[float],
    observed_mean: np.ndarray,
    observed_sem: np.ndarray,
    bound_mean: np.ndarray,
    bound_sem: np.ndarray,
) -> None:
    _plot_curve_with_sem(
        axis, rates, observed_mean, observed_sem, "Observed", "o", "-"
    )
    _plot_curve_with_sem(
        axis, rates, bound_mean, bound_sem, "Upper bound", "s", "--"
    )
    _set_auto_ylim_from_all_series(
        axis,
        [observed_mean, bound_mean],
        [observed_sem, bound_sem],
    )
    axis.set_title("Aggregate deviation and bound")
    axis.set_ylabel(r"$\ell_2$ deviation")
    _style_figure_axis(axis, rates)
    axis.legend(loc="best", frameon=False, handlelength=1.7)


def generate_rq4_png(
    accuracy_csv: Path,
    diagnostics_csv: Path,
    output_path: Path,
) -> Path:
    """Create the paper's 2x2 RQ4 figure from measured aggregate CSV files."""
    accuracy_csv = Path(accuracy_csv)
    diagnostics_csv = Path(diagnostics_csv)
    if not accuracy_csv.exists():
        raise FileNotFoundError(f"accuracy aggregate CSV not found: {accuracy_csv}")
    if not diagnostics_csv.exists():
        raise FileNotFoundError(f"diagnostic aggregate CSV not found: {diagnostics_csv}")

    accuracy_frame = pd.read_csv(accuracy_csv)
    diagnostics_frame = pd.read_csv(diagnostics_csv)
    _require_columns(
        accuracy_frame,
        [
            "dataset",
            "corruption_type",
            "corruption_rate",
            "gate_mode",
            "accuracy_change_pp_mean",
        ],
        accuracy_csv,
    )
    _require_columns(
        diagnostics_frame,
        ["dataset", "corruption_type", "corruption_rate"],
        diagnostics_csv,
    )
    if accuracy_frame.empty:
        raise ValueError(f"{accuracy_csv} contains no rows")
    if diagnostics_frame.empty:
        raise ValueError(f"{diagnostics_csv} contains no rows")

    auprc_column = _find_metric_column(
        diagnostics_frame,
        ["projected_negative_auprc_mean", "projected_negative_auprc"],
        diagnostics_csv,
    )
    mass_column = _find_metric_column(
        diagnostics_frame,
        ["participation_mass_ratio_mean_mean", "participation_mass_ratio_mean"],
        diagnostics_csv,
    )
    observed_column = _find_metric_column(
        diagnostics_frame,
        ["observed_deviation_mean_mean", "observed_deviation_mean"],
        diagnostics_csv,
    )
    bound_column = _find_metric_column(
        diagnostics_frame,
        ["deviation_bound_mean_mean", "deviation_bound_mean"],
        diagnostics_csv,
    )

    rate_values = pd.concat(
        [accuracy_frame["corruption_rate"], diagnostics_frame["corruption_rate"]],
        ignore_index=True,
    )
    rates = sorted(
        set(pd.to_numeric(rate_values, errors="coerce").dropna().astype(float).tolist())
    )
    if not rates:
        raise ValueError("no finite corruption rates are available for plotting")

    gate_names, accuracy_mean, accuracy_sem = _prepare_accuracy_curves(
        accuracy_frame, rates
    )
    corruption_names, auprc_mean, auprc_sem = _prepare_diagnostic_curves(
        diagnostics_frame, auprc_column, rates
    )
    mass_corruptions, mass_mean, mass_sem = _prepare_diagnostic_curves(
        diagnostics_frame, mass_column, rates
    )
    if mass_corruptions != corruption_names:
        raise RuntimeError("diagnostic corruption ordering is inconsistent")
    observed_mean, observed_sem = _prepare_pooled_diagnostic_curve(
        diagnostics_frame, observed_column, rates
    )
    bound_mean, bound_sem = _prepare_pooled_diagnostic_curve(
        diagnostics_frame, bound_column, rates
    )

    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError(
            "matplotlib is required to generate the RQ4 PNG; install it or use --no-figure"
        ) from error

    _configure_matplotlib(plt)
    figure, axes = plt.subplots(2, 2, figsize=(6.75, 5.15))
    _plot_accuracy_axis(axes[0, 0], rates, gate_names, accuracy_mean, accuracy_sem)
    _plot_diagnostic_axis(
        axes[0, 1],
        rates,
        corruption_names,
        auprc_mean,
        auprc_sem,
        "Projected-negative identification",
        r"AUPRC of $1-q$",
    )
    _plot_diagnostic_axis(
        axes[1, 0],
        rates,
        corruption_names,
        mass_mean,
        mass_sem,
        "Participation-mass ratio",
        r"$Q_v/(\lambda_0+\epsilon_g+Q_u)$",
    )
    _plot_deviation_axis(
        axes[1, 1],
        rates,
        observed_mean,
        observed_sem,
        bound_mean,
        bound_sem,
    )

    for axis, label in zip(axes.flat, ["(a)", "(b)", "(c)", "(d)"], strict=True):
        axis.text(
            -0.14,
            1.04,
            label,
            transform=axis.transAxes,
            fontweight="bold",
            va="bottom",
        )
    axes[0, 0].set_xlabel("")
    axes[0, 1].set_xlabel("")
    figure.tight_layout(w_pad=1.4, h_pad=1.4)

    output_path = Path(output_path).with_suffix(".png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, format="png")
    plt.close(figure)

    max_index = len(rates) - 1
    print(f"[rq4/figure] maximum corruption ratio={rates[max_index]:g}")
    for gate_index, gate_name in enumerate(gate_names):
        value = accuracy_mean[gate_index, max_index]
        if math.isfinite(float(value)):
            print(
                f"[rq4/figure] {gate_name} accuracy change={value:+.3f} pp"
            )
    print(
        "[rq4/figure] mean projected-negative AUPRC="
        f"{float(np.nanmean(auprc_mean[:, max_index])):.3f}"
    )
    print(
        "[rq4/figure] mean participation-mass ratio="
        f"{float(np.nanmean(mass_mean[:, max_index])):.3f}"
    )
    print(f"[rq4/figure] observed deviation={observed_mean[max_index]:.3f}")
    print(f"[rq4/figure] deviation bound={bound_mean[max_index]:.3f}")
    return output_path


# -----------------------------------------------------------------------------
# Main RQ4 execution
# -----------------------------------------------------------------------------


def make_experiment_id(
    main_path: Path,
    config: CoreConfig,
    args: argparse.Namespace,
    datasets: Sequence[int],
    run_pairs: Sequence[tuple[int, int]],
) -> str:
    payload = {
        "main_sha256": file_sha256(main_path),
        "pipeline_sha256": file_sha256(Path(__file__).resolve()),
        "core_config": asdict(config),
        "datasets": [int(value) for value in datasets],
        "run_pairs": [[int(split), int(seed)] for split, seed in run_pairs],
        "gate_modes": list(args.gate_modes),
        "corruption_types": list(args.corruption_types),
        "corruption_rates": [round(float(value), 10) for value in args.corruption_rates],
        "eligible_only_correct": bool(args.eligible_only_correct),
        "oracle_candidate_multiplier": float(args.oracle_candidate_multiplier),
        "oracle_max_candidates": int(args.oracle_max_candidates),
        "strict_filtered_wikipedia": bool(args.strict_filtered_wikipedia),
        "script_version": SCRIPT_VERSION,
    }
    return stable_json_hash(payload)


def _row_template(
    experiment_id: str,
    dataset_id: int,
    split: int,
    seed: int,
    corruption_type: str,
    corruption_rate: float,
    gate_mode: str,
) -> dict[str, Any]:
    return {
        "experiment_id": experiment_id,
        "dataset_id": int(dataset_id),
        "split": int(split),
        "seed": int(seed),
        "corruption_type": str(corruption_type),
        "corruption_rate": float(corruption_rate),
        "gate_mode": str(gate_mode),
    }


def _append_error_rows(
    raw_path: Path,
    raw_frame: pd.DataFrame,
    experiment_id: str,
    dataset_id: int,
    split: int,
    seed: int,
    corruption_types: Sequence[str],
    rates: Sequence[float],
    gate_modes: Sequence[str],
    error_text: str,
    completed: set[tuple[Any, ...]],
    force: bool,
) -> pd.DataFrame:
    """Record scoped failures without converting unrelated runs into errors."""
    for corruption_type in corruption_types:
        for rate in rates:
            for gate_mode in gate_modes:
                template = _row_template(
                    experiment_id=experiment_id,
                    dataset_id=dataset_id,
                    split=split,
                    seed=seed,
                    corruption_type=corruption_type,
                    corruption_rate=rate,
                    gate_mode=gate_mode,
                )
                if not force and result_key(template) in completed:
                    continue
                error_row = {
                    **template,
                    "status": "error",
                    "error": error_text,
                    "dataset": DATASET_ID_TO_NAME[dataset_id],
                }
                raw_frame = append_row(raw_path, raw_frame, error_row, RAW_COLUMNS)
    return raw_frame


def run_one_dataset_pair(
    base: ModuleType,
    dataset_id: int,
    split_index: int,
    seed: int,
    config: CoreConfig,
    args: argparse.Namespace,
    device: torch.device,
    experiment_id: str,
    raw_path: Path,
    raw_frame: pd.DataFrame,
    node_path: Path,
    node_frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    completed = successful_keys(raw_frame, experiment_id)
    requested_keys = [
        result_key(
            _row_template(
                experiment_id=experiment_id,
                dataset_id=dataset_id,
                split=split_index,
                seed=seed,
                corruption_type=corruption_type,
                corruption_rate=rate,
                gate_mode=gate_mode,
            )
        )
        for corruption_type in args.corruption_types
        for rate in args.corruption_rates
        for gate_mode in args.gate_modes
    ]
    """if not args.force and all(key in completed for key in requested_keys):
        print(
            f"[rq4] {DATASET_ID_TO_NAME[dataset_id]} split={split_index} seed={seed} "
            "[skip complete]"
        )
        return raw_frame, node_frame"""

    prefix = f"[rq4/train-clean] {DATASET_ID_TO_NAME[dataset_id]} split={split_index} seed={seed}"
    print(prefix)
    try:
        #set_seed(seed)
        _, clean_data, selected_split, loader_name = load_dataset_for_run(
            base=base,
            data_id=dataset_id,
            split_index=split_index,
            config=config,
            device=device,
            strict_filtered_wikipedia=args.strict_filtered_wikipedia,
        )
        original_unique_edges = int(
            _unique_undirected_codes(clean_data.edge_index, int(clean_data.num_nodes)).size
        )
        model = build_model(clean_data, config, device)
        parameters = parameter_count(model)
        training_start = time.perf_counter()
        training = train_model(model, clean_data, config, device)
        seconds_train = time.perf_counter() - training_start

        _, directions, eligible_mask, _, rivals = build_projection_reference(
            model=model,
            clean_data=clean_data,
            eligible_only_correct=args.eligible_only_correct,
        )
        eligible_nodes = int(eligible_mask.sum().item())
        eligible_fraction = eligible_nodes / max(1, int(clean_data.test_mask.sum().item()))
        shuffle_seed = make_protocol_seed(seed, dataset_id, "gate-shuffle")

        clean_results: dict[str, dict[str, Any]] = {}
        learned_clean = evaluate_gate_control(
            model=model,
            data=clean_data,
            gate_mode="LearnedGate",
            directions=directions,
            eligible_mask=eligible_mask,
            rivals=rivals,
            shuffle_seed=shuffle_seed,
            collect_diagnostics=True,
            capture_layer_inputs=True,
        )
        clean_results["LearnedGate"] = learned_clean
        clean_layer_inputs = learned_clean["layer_inputs"]

        for gate_mode in args.gate_modes:
            if gate_mode == "LearnedGate":
                continue
            clean_results[gate_mode] = evaluate_gate_control(
                model=model,
                data=clean_data,
                gate_mode=gate_mode,
                directions=directions,
                eligible_mask=eligible_mask,
                rivals=rivals,
                shuffle_seed=shuffle_seed,
                collect_diagnostics=False,
                capture_layer_inputs=False,
                control_trace=learned_clean["control_trace"],
            )

        max_rate = max(args.corruption_rates)
        plans: dict[str, CorruptionPlan] = {}
        plan_errors: dict[str, str] = {}
        for corruption_type in args.corruption_types:
            plan_seed = make_protocol_seed(seed, dataset_id, corruption_type)
            try:
                if corruption_type == "random_addition":
                    plans[corruption_type] = build_random_addition_plan(
                        clean_edge_index=clean_data.edge_index,
                        num_nodes=int(clean_data.num_nodes),
                        max_rate=max_rate,
                        seed=plan_seed,
                    )
                elif corruption_type == "degree_swap":
                    plans[corruption_type] = build_degree_swap_plan(
                        clean_edge_index=clean_data.edge_index,
                        num_nodes=int(clean_data.num_nodes),
                        max_rate=max_rate,
                        seed=plan_seed,
                    )
                elif corruption_type == "oracle_negative":
                    plans[corruption_type] = build_oracle_negative_plan(
                        model=model,
                        clean_data=clean_data,
                        layer_inputs=clean_layer_inputs,
                        directions=directions,
                        eligible_mask=eligible_mask,
                        max_rate=max_rate,
                        seed=plan_seed,
                        candidate_multiplier=args.oracle_candidate_multiplier,
                        max_candidates=args.oracle_max_candidates,
                        chunk_size=args.oracle_chunk_size,
                    )
                else:
                    raise ValueError(f"unknown corruption type: {corruption_type}")
            except Exception as exception:
                error_text = "".join(
                    traceback.format_exception_only(type(exception), exception)
                ).strip()
                plan_errors[corruption_type] = error_text
                # A zero-rate row needs no nonzero corruption plan, so preserve the
                # clean baseline even when construction for positive rates fails.
                plans[corruption_type] = CorruptionPlan(
                    kind=corruption_type,
                    original_unique_edges=original_unique_edges,
                )
                print(
                    f"[rq4/plan] {DATASET_ID_TO_NAME[dataset_id]} split={selected_split} "
                    f"seed={seed} {corruption_type} -> ERROR: {error_text}",
                    file=sys.stderr,
                )
                if args.fail_fast:
                    raise

        for corruption_type in args.corruption_types:
            plan = plans[corruption_type]
            for rate in args.corruption_rates:
                if corruption_type in plan_errors and not math.isclose(
                    float(rate), 0.0, abs_tol=1e-12
                ):
                    raw_frame = _append_error_rows(
                        raw_path=raw_path,
                        raw_frame=raw_frame,
                        experiment_id=experiment_id,
                        dataset_id=dataset_id,
                        split=selected_split,
                        seed=seed,
                        corruption_types=[corruption_type],
                        rates=[rate],
                        gate_modes=args.gate_modes,
                        error_text=plan_errors[corruption_type],
                        completed=completed,
                        force=args.force,
                    )
                    continue

                try:
                    corrupted_data, corruption_info = apply_corruption_plan(
                        clean_data=clean_data,
                        plan=plan,
                        rate=rate,
                    )
                except Exception as exception:
                    error_text = "".join(
                        traceback.format_exception_only(type(exception), exception)
                    ).strip()
                    print(
                        f"[rq4/corrupt] {DATASET_ID_TO_NAME[dataset_id]} "
                        f"split={selected_split} seed={seed} {corruption_type}:{rate:g} "
                        f"-> ERROR: {error_text}",
                        file=sys.stderr,
                    )
                    raw_frame = _append_error_rows(
                        raw_path=raw_path,
                        raw_frame=raw_frame,
                        experiment_id=experiment_id,
                        dataset_id=dataset_id,
                        split=selected_split,
                        seed=seed,
                        corruption_types=[corruption_type],
                        rates=[rate],
                        gate_modes=args.gate_modes,
                        error_text=error_text,
                        completed=completed,
                        force=args.force,
                    )
                    if args.fail_fast:
                        raise
                    continue
                if math.isclose(float(rate), 0.0, abs_tol=1e-12):
                    learned_measured = clean_results["LearnedGate"]
                else:
                    learned_measured = evaluate_gate_control(
                        model=model,
                        data=corrupted_data,
                        gate_mode="LearnedGate",
                        directions=directions,
                        eligible_mask=eligible_mask,
                        rivals=rivals,
                        shuffle_seed=shuffle_seed,
                        collect_diagnostics=True,
                        capture_layer_inputs=False,
                        control_trace=None,
                    )

                graph_results: dict[str, dict[str, Any]] = {
                    "LearnedGate": learned_measured
                }
                learned_trace = learned_measured["control_trace"]
                for gate_mode in args.gate_modes:
                    if gate_mode == "LearnedGate":
                        continue
                    if math.isclose(float(rate), 0.0, abs_tol=1e-12):
                        graph_results[gate_mode] = clean_results[gate_mode]
                    else:
                        graph_results[gate_mode] = evaluate_gate_control(
                            model=model,
                            data=corrupted_data,
                            gate_mode=gate_mode,
                            directions=directions,
                            eligible_mask=eligible_mask,
                            rivals=rivals,
                            shuffle_seed=shuffle_seed,
                            collect_diagnostics=False,
                            capture_layer_inputs=False,
                            control_trace=learned_trace,
                        )

                for gate_mode in args.gate_modes:
                    template = _row_template(
                        experiment_id=experiment_id,
                        dataset_id=dataset_id,
                        split=selected_split,
                        seed=seed,
                        corruption_type=corruption_type,
                        corruption_rate=rate,
                        gate_mode=gate_mode,
                    )
                    key = result_key(template)
                    if not args.force and key in completed:
                        continue

                    run_prefix = (
                        f"[rq4] {DATASET_ID_TO_NAME[dataset_id]} split={selected_split} "
                        f"seed={seed} {corruption_type}:{rate:g} {gate_mode}"
                    )
                    print(run_prefix)
                    measured = graph_results[gate_mode]
                    clean = clean_results[gate_mode]
                    diagnostics = measured["diagnostics"] if gate_mode == "LearnedGate" else {}
                    row = {
                        **template,
                        "status": "ok",
                        "error": "",
                        "dataset": DATASET_ID_TO_NAME[dataset_id],
                        "dataset_loader": loader_name,
                        "actual_corruption_rate": corruption_info["actual_corruption_rate"],
                        "original_unique_edges": original_unique_edges,
                        "changed_unique_edges": corruption_info["changed_unique_edges"],
                        "removed_unique_edges": corruption_info["removed_unique_edges"],
                        "parameters": parameters,
                        "eligible_test_nodes": eligible_nodes,
                        "eligible_test_fraction": eligible_fraction,
                        "clean_train": clean["train"],
                        "clean_val": clean["val"],
                        "clean_test": clean["test"],
                        "clean_test_margin": clean["test_margin"],
                        "clean_eligible_margin": clean["eligible_margin"],
                        "train": measured["train"],
                        "val": measured["val"],
                        "test": measured["test"],
                        "test_margin": measured["test_margin"],
                        "eligible_margin": measured["eligible_margin"],
                        "accuracy_change_pp": 100.0 * (measured["test"] - clean["test"]),
                        "margin_change": measured["test_margin"] - clean["test_margin"],
                        "eligible_margin_change": (
                            measured["eligible_margin"] - clean["eligible_margin"]
                        ),
                        "best_epoch": training["best_epoch"],
                        "best_val_during_training": training["best_val_during_training"],
                        "test_at_best_val": training["test_at_best_val"],
                        "last_loss": training["last_loss"],
                        "seconds_train": seconds_train,
                        "seconds_eval": measured["seconds_eval"],
                        **diagnostics,
                        "oracle_candidate_count": plan.metadata.get("candidate_count", np.nan),
                        "oracle_selected_negative_fraction": plan.metadata.get(
                            "selected_negative_fraction", np.nan
                        ),
                        "oracle_selected_score_mean": plan.metadata.get(
                            "selected_score_mean", np.nan
                        ),
                        "oracle_selected_score_max": plan.metadata.get(
                            "selected_score_max", np.nan
                        ),
                    }
                    raw_frame = append_row(raw_path, raw_frame, row, RAW_COLUMNS)
                    completed.add(result_key(row))
                    print(
                        f"{run_prefix} -> test={measured['test'] * 100:.2f}, "
                        f"delta={row['accuracy_change_pp']:+.2f} pp"
                    )

                    if gate_mode == "LearnedGate" and args.save_node_diagnostics:
                        node_rows: list[dict[str, Any]] = []
                        for diagnostic_row in measured["node_diagnostics"]:
                            node_rows.append(
                                {
                                    "experiment_id": experiment_id,
                                    "dataset": DATASET_ID_TO_NAME[dataset_id],
                                    "dataset_id": dataset_id,
                                    "split": selected_split,
                                    "seed": seed,
                                    "corruption_type": corruption_type,
                                    "corruption_rate": float(rate),
                                    "actual_corruption_rate": corruption_info[
                                        "actual_corruption_rate"
                                    ],
                                    **diagnostic_row,
                                }
                            )
                        node_frame = append_rows(
                            node_path,
                            node_frame,
                            node_rows,
                            NODE_DIAGNOSTIC_COLUMNS,
                        )

        return raw_frame, node_frame

    except Exception as exception:
        error_text = "".join(
            traceback.format_exception_only(type(exception), exception)
        ).strip()
        print(f"{prefix} -> ERROR: {error_text}", file=sys.stderr)
        completed = successful_keys(raw_frame, experiment_id)
        raw_frame = _append_error_rows(
            raw_path=raw_path,
            raw_frame=raw_frame,
            experiment_id=experiment_id,
            dataset_id=dataset_id,
            split=split_index,
            seed=seed,
            corruption_types=args.corruption_types,
            rates=args.corruption_rates,
            gate_modes=args.gate_modes,
            error_text=error_text,
            completed=completed,
            force=args.force,
        )
        if args.fail_fast:
            raise
        return raw_frame, node_frame


# -----------------------------------------------------------------------------
# Command line interface
# -----------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the clean-trained frozen-checkpoint GARC RQ4 protocol.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--main", type=Path, default=Path("main.py"), help="main.py source")
    parser.add_argument(
        "--mode",
        choices=["run", "aggregate"],
        default="run",
        help="run experiments or regenerate aggregate CSV files and the PNG",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="Texas",
        help=(
            "single dataset name or numeric id to evaluate; examples: Actor, "
            "Chameleon, Texas, 5, 3, or 7"
        ),
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split", type=int, default=0)
    parser.add_argument("--seeds", type=str, default=None)
    parser.add_argument("--splits", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--results-dir", type=Path, default=Path("results_rq4"))
    parser.add_argument(
        "--figure-output",
        type=Path,
        default=Path("Figures/rq4.png"),
        help="output path for the integrated 2x2 RQ4 PNG",
    )
    parser.add_argument(
        "--no-figure",
        action="store_true",
        help="write CSV files without generating the PNG",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--strict-filtered-wikipedia",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "require an explicit duplicate-filtered Chameleon/Squirrel loader hook. "
            "Use --no-strict-filtered-wikipedia only after verifying that main.py's "
            "WikipediaNetwork already points to the filtered benchmark"
        ),
    )
    parser.add_argument(
        "--save-node-diagnostics",
        action="store_true",
        help="write one row per eligible node and layer for LearnedGate",
    )
    parser.add_argument(
        "--eligible-only-correct",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="restrict projected-utility diagnostics to clean-correct test nodes",
    )

    parser.add_argument("--gate-modes", type=str, default="all")
    parser.add_argument(
        "--corruption-types",
        type=str,
        default="random_addition,degree_swap,oracle_negative",
    )
    parser.add_argument("--corruption-rates", type=str, default="0,0.1,0.25,0.5,1.0")
    parser.add_argument("--oracle-candidate-multiplier", type=float, default=50.0)
    parser.add_argument("--oracle-max-candidates", type=int, default=250000)
    parser.add_argument("--oracle-chunk-size", type=int, default=8192)

    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=200)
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
        epochs=args.epochs,
        patience=args.patience,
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


def normalize_protocol_args(args: argparse.Namespace) -> None:
    if args.datasets is not None:
        warnings.warn(
            "--datasets is deprecated; use --dataset with exactly one dataset.",
            FutureWarning,
            stacklevel=2,
        )
        args.dataset = args.datasets
    args.dataset_id = parse_single_dataset(args.dataset)

    args.gate_modes = GATE_MODES if str(args.gate_modes).lower() == "all" else parse_csv_list(args.gate_modes)
    unknown_gates = [mode for mode in args.gate_modes if mode not in GATE_MODES]
    if unknown_gates:
        raise ValueError(f"unknown gate modes: {unknown_gates}")

    aliases = {
        "random": "random_addition",
        "addition": "random_addition",
        "random_addition": "random_addition",
        "swap": "degree_swap",
        "degree_swap": "degree_swap",
        "degree-preserving": "degree_swap",
        "oracle": "oracle_negative",
        "oracle_negative": "oracle_negative",
    }
    parsed_corruptions: list[str] = []
    for token in parse_csv_list(args.corruption_types):
        key = token.lower()
        if key not in aliases:
            raise ValueError(f"unknown corruption type: {token}")
        normalized = aliases[key]
        if normalized not in parsed_corruptions:
            parsed_corruptions.append(normalized)
    args.corruption_types = parsed_corruptions
    args.corruption_rates = sorted(set(parse_float_list(args.corruption_rates)))
    args.run_pairs = resolve_run_pairs(args)


def validate_args(args: argparse.Namespace, config: CoreConfig) -> None:
    if not args.run_pairs:
        raise ValueError("at least one split-seed pair is required")
    if any(split < 0 for split, _ in args.run_pairs):
        raise ValueError("split indices must be nonnegative")
    if config.epochs <= 0 or config.patience <= 0 or config.eval_every <= 0:
        raise ValueError("epochs, patience, and eval-every must be positive")
    if config.hidden <= 0 or config.layers <= 0 or config.ports <= 0:
        raise ValueError("hidden, layers, and ports must be positive")
    if not 0.0 <= config.dropout < 1.0:
        raise ValueError("dropout must be in [0,1)")
    if not 0.0 <= config.dropedge < 1.0:
        raise ValueError("dropedge must be in [0,1)")
    if not 0.0 <= config.label_smooth < 1.0:
        raise ValueError("label-smooth must be in [0,1)")
    if config.lambda0 <= 0 or config.eps_g <= 0:
        raise ValueError("lambda0 and eps-g must be positive")
    if not args.gate_modes:
        raise ValueError("at least one gate mode is required")
    if "LearnedGate" not in args.gate_modes:
        raise ValueError("LearnedGate must be included because it defines the primary diagnostics")
    if not args.corruption_types:
        raise ValueError("at least one corruption type is required")
    if any(rate < 0.0 or rate > 1.0 for rate in args.corruption_rates):
        raise ValueError("corruption rates must be within [0,1]")
    if not any(math.isclose(rate, 0.0, abs_tol=1e-12) for rate in args.corruption_rates):
        raise ValueError("corruption rates must include 0")
    if args.oracle_candidate_multiplier < 1.0:
        raise ValueError("oracle-candidate-multiplier must be at least one")
    if args.oracle_max_candidates <= 0 or args.oracle_chunk_size <= 0:
        raise ValueError("oracle candidate limits must be positive")


def apply_smoke_overrides(args: argparse.Namespace) -> None:
    args.dataset = "Texas"
    args.datasets = None
    args.seed = 0
    args.split = 0
    args.seeds = None
    args.splits = None
    args.epochs = 3
    args.patience = 3
    args.eval_every = 1
    args.hidden = 8
    args.layers = 1
    args.ports = 2
    args.dropout = 0.0
    args.gate_modes = "LearnedGate,AllOn,MeanMatched"
    args.corruption_types = "random_addition"
    args.corruption_rates = "0,0.25"
    args.oracle_max_candidates = 1000
    args.save_node_diagnostics = True


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.smoke:
        apply_smoke_overrides(args)
    normalize_protocol_args(args)
    config = config_from_args(args)
    validate_args(args, config)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.results_dir / "rq4_raw_runs.csv"
    node_path = args.results_dir / "rq4_node_layer_diagnostics.csv"
    raw_frame = load_table(raw_path, RAW_COLUMNS)
    node_frame = load_table(node_path, NODE_DIAGNOSTIC_COLUMNS)

    if args.mode == "aggregate":
        experiment_ids = [
            value
            for value in raw_frame["experiment_id"].astype(str).unique().tolist()
            if value and value != "nan"
        ]
        if not experiment_ids:
            raise ValueError("no experiment id is available in rq4_raw_runs.csv")
        experiment_id = experiment_ids[-1]
        try:
            created = write_aggregate_csvs(raw_frame, experiment_id, args.results_dir)
        except ValueError as error:
            print(f"[rq4/aggregate] {error}", file=sys.stderr)
            return 1
        figure_path: Optional[Path] = None
        if not args.no_figure:
            figure_path = generate_rq4_png(
                accuracy_csv=created["accuracy"],
                diagnostics_csv=created["diagnostics"],
                output_path=args.figure_output,
            )
        print(f"Aggregated experiment_id={experiment_id}")
        for path in created.values():
            print(path)
        if figure_path is not None:
            print(figure_path)
        return 0

    datasets = [int(args.dataset_id)]
    device = torch.device(args.device)
    base = load_python_source(args.main)
    experiment_id = make_experiment_id(
        main_path=args.main,
        config=config,
        args=args,
        datasets=datasets,
        run_pairs=args.run_pairs,
    )

    config_payload = {
        "experiment_id": experiment_id,
        "script_version": SCRIPT_VERSION,
        "main": str(args.main.resolve()),
        "main_sha256": file_sha256(args.main),
        "core_config": asdict(config),
        "datasets": datasets,
        "run_pairs": [[split, seed] for split, seed in args.run_pairs],
        "gate_modes": args.gate_modes,
        "corruption_types": args.corruption_types,
        "corruption_rates": args.corruption_rates,
        "eligible_only_correct": args.eligible_only_correct,
        "oracle_candidate_multiplier": args.oracle_candidate_multiplier,
        "oracle_max_candidates": args.oracle_max_candidates,
        "oracle_chunk_size": args.oracle_chunk_size,
        "strict_filtered_wikipedia": args.strict_filtered_wikipedia,
        "save_node_diagnostics": args.save_node_diagnostics,
        "figure_output": str(args.figure_output),
        "generate_figure": not args.no_figure,
    }
    config_path = args.results_dir / f"config_{experiment_id}.json"
    config_path.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    print(f"experiment_id={experiment_id}")
    print(f"device={device}")
    print(f"dataset={DATASET_ID_TO_NAME[datasets[0]]} (id={datasets[0]})")
    print(f"run_pairs={args.run_pairs}")
    print(f"gate_modes={args.gate_modes}")
    print(f"corruption_types={args.corruption_types}")
    print("RQ4 trains one clean checkpoint per dataset/split/seed and freezes it for all controls.")

    for dataset_id in datasets:
        for split_index, seed in args.run_pairs:
            raw_frame, node_frame = run_one_dataset_pair(
                base=base,
                dataset_id=dataset_id,
                split_index=split_index,
                seed=seed,
                config=config,
                args=args,
                device=device,
                experiment_id=experiment_id,
                raw_path=raw_path,
                raw_frame=raw_frame,
                node_path=node_path,
                node_frame=node_frame,
            )

    try:
        created = write_aggregate_csvs(raw_frame, experiment_id, args.results_dir)
    except ValueError as error:
        print(f"[rq4/aggregate] {error}", file=sys.stderr)
        print(f"[rq4/aggregate] raw results remain available at {raw_path}", file=sys.stderr)
        return 1
    figure_path: Optional[Path] = None
    if not args.no_figure:
        figure_path = generate_rq4_png(
            accuracy_csv=created["accuracy"],
            diagnostics_csv=created["diagnostics"],
            output_path=args.figure_output,
        )

    print("Created:")
    print(f"  {raw_path}")
    if args.save_node_diagnostics:
        print(f"  {node_path}")
    for path in created.values():
        print(f"  {path}")
    if figure_path is not None:
        print(f"  {figure_path}")
    print(f"  {config_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

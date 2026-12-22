"""Data loading, client-local preprocessing, and evaluation."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csc_matrix, csr_matrix, issparse
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
DATASETS = ("Amazon", "Reddit", "YelpChi", "Cora", "ACM", "BlogCatalog")
SPARSE_DIMENSION = 1000  # Inputs with more attributes use sparse matrices in the first layer.


@dataclass(frozen=True)
class Client:
    nodes: np.ndarray       # Global node IDs in ascending order.
    adjacency: csr_matrix   # Induced subgraph; cross-client edges are dropped.
    degrees: np.ndarray
    weight: float           # Share of all nodes, used by FedAvg.


@dataclass(frozen=True)
class ContextInput:
    features: torch.Tensor
    adjacency: torch.Tensor
    active: torch.Tensor    # Local IDs of the nodes that have neighbors.


@dataclass(frozen=True)
class DistributionInput:
    features: torch.Tensor
    shift: torch.Tensor | None  # The dense input equals features - shift when features is sparse.
    target: torch.Tensor


def load_graph(dataset):
    """Return node attributes and the adjacency matrix. Labels are not read here."""
    with np.load(ROOT / "dataset" / f"{dataset}.npz", allow_pickle=False) as arrays:
        features = arrays["features"].astype(np.float32, copy=False)
        adjacency = csr_matrix(
            (arrays["adj_data"], arrays["adj_indices"], arrays["adj_indptr"]),
            shape=tuple(arrays["adj_shape"]),
        )
    return features, adjacency


def load_clients(dataset, num_clients, adjacency):
    path = ROOT / "partitions" / f"{dataset}_metis_K{num_clients}_seed0.npz"
    num_nodes = adjacency.shape[0]
    clients = []
    with np.load(path, allow_pickle=False) as arrays:
        for index in range(num_clients):
            nodes = arrays[f"client_{index}"]
            local = adjacency[nodes][:, nodes]
            degrees = np.asarray(local.sum(axis=1)).ravel()
            clients.append(Client(nodes, local, degrees, len(nodes) / num_nodes))
    return clients


def to_sparse_tensor(matrix):
    coo = (matrix if issparse(matrix) else csr_matrix(matrix)).tocoo()
    indices = torch.from_numpy(np.stack((coo.row, coo.col)).astype(np.int64, copy=False))
    values = torch.from_numpy(coo.data.astype(np.float32, copy=False))
    return torch.sparse_coo_tensor(indices, values, coo.shape).coalesce()


def prepare_context_input(features, client):
    """Divide each node's attributes by their sum."""
    local = features[client.nodes]
    sums = local.sum(1, dtype=np.float64)
    reciprocal = np.divide(1.0, sums, out=np.zeros_like(sums), where=sums > 0)
    normalized = (local * reciprocal[:, None]).astype(np.float32)
    sparse = features.shape[1] > SPARSE_DIMENSION
    return ContextInput(
        to_sparse_tensor(normalized) if sparse else torch.from_numpy(normalized),
        to_sparse_tensor(client.adjacency),
        torch.from_numpy(np.flatnonzero(client.degrees > 0)),
    )


def normal_quantiles(values):
    """Map every attribute to normal quantiles by its rank within the client, then center it."""
    ranks = rankdata(values.astype(np.float64, copy=False), method="average", axis=0)
    quantiles = ndtri((ranks - 0.375) / (len(values) + 0.25))
    return quantiles - quantiles.mean(axis=0)


def sparse_normal_quantiles(values):
    """Equivalent to normal_quantiles for non-negative attributes, returned as (sparse, shift)."""
    matrix = csc_matrix(values, dtype=np.float64)
    num_nodes, dimension = matrix.shape
    shift = np.zeros(dimension, dtype=np.float64)
    denominator = num_nodes + 0.25
    for column in range(dimension):
        start, end = matrix.indptr[column:column + 2]
        if start == end:
            continue
        nonzero = matrix.data[start:end]
        num_zeros = num_nodes - len(nonzero)
        zero_value = ndtri(((num_zeros + 1) / 2 - 0.375) / denominator) if num_zeros else 0.0
        ranks = rankdata(nonzero, method="average")
        quantiles = ndtri((ranks + num_zeros - 0.375) / denominator)
        mean = (num_zeros * zero_value + quantiles.sum()) / num_nodes
        nonzero[:] = quantiles - zero_value
        shift[column] = mean - zero_value
    matrix.eliminate_zeros()
    return matrix.tocsr(), shift


def prepare_distribution_input(features, client):
    local = features[client.nodes]
    if features.shape[1] > SPARSE_DIMENSION:
        matrix, shift = sparse_normal_quantiles(local)
        target = matrix.toarray()
        target -= shift
        return DistributionInput(
            to_sparse_tensor(matrix),
            torch.from_numpy(shift.astype(np.float32)),
            torch.from_numpy(target.astype(np.float32)),
        )
    target = torch.from_numpy(normal_quantiles(local).astype(np.float32))
    return DistributionInput(target, None, target)


def evaluate(dataset, clients, scores):
    """Compute W-AUROC and W-AP. This is the only function that reads the labels."""
    with np.load(ROOT / "dataset" / f"{dataset}.npz", allow_pickle=False) as arrays:
        labels = arrays["anomaly"]
    aurocs, aps, weights = [], [], []
    for client in clients:
        y = labels[client.nodes]
        if len(np.unique(y)) < 2:  # AUROC is undefined on a client with a single class.
            continue
        aurocs.append(roc_auc_score(y, scores[client.nodes]))
        aps.append(average_precision_score(y, scores[client.nodes]))
        weights.append(len(client.nodes))
    return {
        "W_AUROC": float(np.average(aurocs, weights=weights)),
        "W_AP": float(np.average(aps, weights=weights)),
    }

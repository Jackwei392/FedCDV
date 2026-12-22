"""Deviation views and anomaly scoring. All steps run within each client and use no labels."""
import numpy as np
from scipy.stats import rankdata


def unit(values):
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return np.divide(values, norms, out=np.zeros_like(values), where=norms != 0)


def round_scores(values):
    """Make scores that differ only by floating-point error exactly equal."""
    return np.round(values, 10)


def local_context_view(embeddings, clients, reading):
    """Local-Context Deviation View.

    reading="neighbors": one minus the mean cosine similarity to the individual neighbors.
    reading="mean":      one minus the cosine similarity to the mean direction of the neighbors.
    Nodes without neighbors receive the median score of the other nodes in the client.
    """
    scores = np.empty(len(embeddings), dtype=np.float64)
    for client in clients:
        z = unit(embeddings[client.nodes].astype(np.float64))
        neighbor_sum = client.adjacency @ z
        connected = client.degrees > 0
        local = np.zeros(len(z), dtype=np.float64)
        if connected.any():
            if reading == "neighbors":
                similarity = (z[connected] * neighbor_sum[connected]).sum(axis=1) / client.degrees[connected]
            else:
                similarity = (z[connected] * unit(neighbor_sum[connected])).sum(axis=1)
            local[connected] = 1 - similarity
            local[~connected] = np.median(local[connected])
        scores[client.nodes] = round_scores(local)
    return scores


def distributional_view(embeddings, clients):
    """Distributional Deviation View: distance to the client center in the standardized latent space."""
    scores = np.empty(len(embeddings), dtype=np.float64)
    for client in clients:
        latent = embeddings[client.nodes].astype(np.float64)
        centered = latent - latent.mean(axis=0)
        std = latent.std(axis=0)
        standardized = np.divide(centered, std, out=np.zeros_like(centered), where=std > 1e-12)
        scores[client.nodes] = round_scores(np.linalg.norm(standardized, axis=1))
    return scores


def robust_z(values):
    """Median and MAD standardization, falling back to the standard deviation when the MAD is zero."""
    median = np.median(values)
    scale = 1.4826 * np.median(np.abs(values - median))
    if scale <= 0:
        scale = values.std()
    if scale == 0:
        scale = 1
    return (values - median) / scale


def score_nodes(local_context, distributional, clients):
    """Return the final anomaly score (Max-Z) and the scores it is compared with in the paper."""
    views = np.stack((local_context, distributional), axis=1)
    z = np.empty_like(views)
    ranks = np.empty_like(views)
    for client in clients:
        for column in range(2):
            z[client.nodes, column] = robust_z(views[client.nodes, column])
        ranks[client.nodes] = rankdata(z[client.nodes], method="average", axis=0) / len(client.nodes)
    return {
        "FedCDV": round_scores(z.max(axis=1)),
        "local_context_view": z[:, 0],
        "distributional_view": z[:, 1],
        "mean_z": round_scores(z.mean(axis=1)),
        "mean_rank": round_scores(ranks.mean(axis=1)),
    }

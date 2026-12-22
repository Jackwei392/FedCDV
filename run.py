"""Train FedCDV on one dataset and report W-AUROC and W-AP."""
import argparse
import json
import os
from pathlib import Path

# The paper's results use three threads. Set before NumPy and PyTorch are imported.
os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

import numpy as np
import torch

from federated import train_context_encoder, train_distribution_autoencoder
from scoring import distributional_view, local_context_view, score_nodes
from utils import (
    DATASETS, ROOT, evaluate, load_clients, load_graph, prepare_context_input, prepare_distribution_input,
)

# How the Local-Context Deviation View compares a node with its neighbors (see README.md).
CONTEXT_READING = {
    "Amazon": "neighbors", "Reddit": "mean", "YelpChi": "mean",
    "Cora": "neighbors", "ACM": "neighbors", "BlogCatalog": "neighbors",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--clients", type=int, default=10, choices=(5, 10, 15, 20, 25))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=50, help="communication rounds")
    parser.add_argument("--epochs", type=int, default=10, help="local epochs per round")
    parser.add_argument("--lr-context", type=float, default=5e-5, help="learning rate of the Context-aware Encoder")
    parser.add_argument("--lr-distribution", type=float, default=5e-4,
                        help="learning rate of the Distribution-aware Autoencoder")
    parser.add_argument("--prototypes", type=int, default=32, help="number of global prototypes")
    parser.add_argument("--proto-weight", type=float, default=0.5,
                        help="weight of the Prototype-aware Regularization; 0 disables it")
    parser.add_argument("--reading", choices=("neighbors", "mean"),
                        help="local-context reading; the dataset default is used if omitted")
    parser.add_argument("--out", type=Path, help="output directory; results/{dataset}_K{clients}_seed{seed} if omitted")
    args = parser.parse_args()
    if min(args.rounds, args.epochs, args.prototypes) < 1 or args.proto_weight < 0:
        parser.error("--rounds, --epochs and --prototypes must be positive and --proto-weight non-negative")
    args.reading = args.reading or CONTEXT_READING[args.dataset]
    args.out = args.out or ROOT / "results" / f"{args.dataset}_K{args.clients}_seed{args.seed}"
    return args


def main():
    args = parse_args()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    torch.use_deterministic_algorithms(True)

    features, adjacency = load_graph(args.dataset)
    clients = load_clients(args.dataset, args.clients, adjacency)
    dimension = features.shape[1]

    # Phase 1: train the two models independently.
    inputs = [prepare_context_input(features, client) for client in clients]
    context_embeddings = train_context_encoder(inputs, clients, dimension, args)
    inputs = [prepare_distribution_input(features, client) for client in clients]
    latent_embeddings = train_distribution_autoencoder(inputs, clients, dimension, args)

    # Phases 2 and 3: compute the two views and the anomaly score on each client.
    scores = score_nodes(
        local_context_view(context_embeddings, clients, args.reading),
        distributional_view(latent_embeddings, clients),
        clients,
    )
    metrics = {name: evaluate(args.dataset, clients, values) for name, values in scores.items()}

    args.out.mkdir(parents=True, exist_ok=True)
    assignment = np.empty(len(features), dtype=np.int32)
    for index, client in enumerate(clients):
        assignment[client.nodes] = index
    np.savez_compressed(args.out / "scores.npz", client=assignment, **scores)
    config = {key: value for key, value in vars(args).items() if key != "out"}
    (args.out / "metrics.json").write_text(json.dumps({"config": config, "metrics": metrics}, indent=2) + "\n")
    for name, values in metrics.items():
        print(f"{name:20s} W-AUROC={values['W_AUROC']:.4f} W-AP={values['W_AP']:.4f}")


if __name__ == "__main__":
    main()

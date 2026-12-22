"""Federated training of the two models with FedAvg and federated prototypes."""
from copy import deepcopy

import numpy as np
import torch

from model import EMBEDDING_DIMENSION, ContextEncoder, DistributionAutoencoder
from scoring import unit

WEIGHT_DECAY = 1e-4
INITIAL_KMEANS_STEPS = 5


def average(states, clients):
    """FedAvg weighted by the number of nodes in each client."""
    return {
        key: sum(float(client.weight) * state[key] for client, state in zip(clients, states))
        for key in states[0]
    }


def train_locally(model, loss_function, epochs, learning_rate):
    """Full-batch local training. The optimizer state is not kept across rounds."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=WEIGHT_DECAY)
    for _ in range(epochs):
        loss = loss_function(model)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item()


@torch.no_grad()
def embed_nodes(model, inputs, clients):
    """Embed all clients' nodes and arrange the rows by global node ID."""
    embeddings = np.empty((sum(len(client.nodes) for client in clients), EMBEDDING_DIMENSION), dtype=np.float32)
    for client, local in zip(clients, inputs):
        embeddings[client.nodes] = model.embed(local).numpy()
    return embeddings


@torch.no_grad()
def group_directions(model, local):
    return model.group_directions(local).numpy().astype(np.float64)


def select_seeds(directions, count, rng):
    """k-means++ selection with cosine distance on one client."""
    num_nodes = len(directions)
    selected = [int(rng.integers(num_nodes))]
    distances = 1 - directions @ directions[selected[0]]
    for _ in range(1, min(count, num_nodes)):
        probabilities = np.clip(distances, 0, None)
        total = probabilities.sum()
        probabilities = probabilities / total if total > 0 else np.full(num_nodes, 1 / num_nodes)
        index = int(rng.choice(num_nodes, p=probabilities))
        selected.append(index)
        distances = np.minimum(distances, 1 - directions @ directions[index])
    return selected


def update_prototypes(model, inputs, prototypes):
    """One federated k-means step. Clients share only per-prototype vector sums and counts."""
    current = prototypes.astype(np.float64)
    sums = np.zeros_like(current)
    counts = np.zeros(len(current), dtype=np.int64)
    for local in inputs:
        directions = group_directions(model, local)
        assigned = (directions @ current.T).argmax(1)
        local_sums = np.zeros_like(sums)
        np.add.at(local_sums, assigned, directions)
        sums += local_sums
        counts += np.bincount(assigned, minlength=len(current))
    used = counts > 0  # A prototype without assigned nodes stays unchanged.
    current[used] = unit(sums[used])
    return current.astype(np.float32)


def initialize_prototypes(model, inputs, num_prototypes, seed):
    rng = np.random.default_rng(seed)
    per_client = (num_prototypes + len(inputs) - 1) // len(inputs)
    seeds = []
    for local in inputs:
        directions = group_directions(model, local)
        seeds.append(directions[select_seeds(directions, per_client, rng)])
    prototypes = unit(np.concatenate(seeds, axis=0)[:num_prototypes]).astype(np.float32)
    for _ in range(INITIAL_KMEANS_STEPS):
        prototypes = update_prototypes(model, inputs, prototypes)
    return prototypes


def train_context_encoder(inputs, clients, dimension, args):
    torch.manual_seed(args.seed)
    model = ContextEncoder(dimension)
    generator = torch.Generator().manual_seed(args.seed)
    prototypes = None
    if args.proto_weight > 0:
        prototypes = initialize_prototypes(model, inputs, args.prototypes, args.seed)

    for round_index in range(args.rounds):
        targets = None if prototypes is None else torch.from_numpy(prototypes)
        states, round_loss = [], 0.0
        for client, local in zip(clients, inputs):
            local_model = deepcopy(model)
            if len(local.active) >= 2:  # Contrastive training needs at least two connected nodes.
                loss = train_locally(
                    local_model, lambda m: m.loss(local, generator, targets, args.proto_weight),
                    args.epochs, args.lr_context,
                )
                round_loss += client.weight * loss
            states.append(local_model.state_dict())
        model.load_state_dict(average(states, clients))
        if prototypes is not None:
            prototypes = update_prototypes(model, inputs, prototypes)
        print(f"[Context-aware Encoder] round {round_index + 1}/{args.rounds} loss={round_loss:.6f}", flush=True)
    return embed_nodes(model, inputs, clients)


def train_distribution_autoencoder(inputs, clients, dimension, args):
    torch.manual_seed(args.seed)
    model = DistributionAutoencoder(dimension)
    for round_index in range(args.rounds):
        states, round_loss = [], 0.0
        for client, local in zip(clients, inputs):
            local_model = deepcopy(model)
            loss = train_locally(local_model, lambda m: m.loss(local), args.epochs, args.lr_distribution)
            round_loss += client.weight * loss
            states.append(local_model.state_dict())
        model.load_state_dict(average(states, clients))
        print(f"[Distribution-aware Autoencoder] round {round_index + 1}/{args.rounds} loss={round_loss:.6f}", flush=True)
    return embed_nodes(model, inputs, clients)

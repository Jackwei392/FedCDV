"""The two models of FedCDV and their local training objectives."""
import torch
from torch import nn
from torch.nn import functional as F

HIDDEN_DIMENSION = 256
EMBEDDING_DIMENSION = 128
NUM_NEGATIVES = 32
TEMPERATURE = 0.2


def initialize(layer):
    nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)


def normalize(values):
    return values / values.norm(dim=1, keepdim=True).clamp_min(1e-12)


class Encoder(nn.Module):
    """Two-layer MLP."""

    def __init__(self, dimension):
        super().__init__()
        self.l1 = nn.Linear(dimension, HIDDEN_DIMENSION)
        self.act = nn.PReLU()
        self.l2 = nn.Linear(HIDDEN_DIMENSION, EMBEDDING_DIMENSION)
        initialize(self.l1)
        initialize(self.l2)

    def forward(self, features, shift=None):
        if features.is_sparse:
            hidden = torch.sparse.mm(features, self.l1.weight.t())
            if shift is not None:
                hidden = hidden - shift @ self.l1.weight.t()
            hidden = hidden + self.l1.bias
        else:
            hidden = self.l1(features)
        return self.l2(self.act(hidden))


class ContextEncoder(nn.Module):
    """Context-aware Encoder: contrasts each node with its local context."""

    def __init__(self, dimension):
        super().__init__()
        self.encoder = Encoder(dimension)

    def embed(self, inputs):
        return self.encoder(inputs.features)

    def directions(self, inputs):
        """Return unit node embeddings and the sum of each node's neighbor embeddings."""
        z = normalize(self.embed(inputs))
        return z, torch.sparse.mm(inputs.adjacency, z)

    def group_directions(self, inputs):
        """Unit direction of a node together with its neighbors, matched against the prototypes."""
        z, neighbor_sum = self.directions(inputs)
        return normalize(z + neighbor_sum)

    def loss(self, inputs, generator, prototypes=None, prototype_weight=0.0):
        z, neighbor_sum = self.directions(inputs)
        nodes = z[inputs.active]
        contexts = normalize(neighbor_sum)[inputs.active]
        count = len(nodes)
        sampled = torch.randint(0, count, (count, NUM_NEGATIVES), generator=generator)
        positive = (nodes * contexts).sum(dim=1, keepdim=True)
        negative = torch.einsum("nd,nrd->nr", nodes, contexts[sampled])
        logits = torch.cat((positive, negative), dim=1) / TEMPERATURE
        loss = F.cross_entropy(logits, torch.zeros(count, dtype=torch.long))
        if prototypes is not None:  # Prototype-aware Regularization.
            similarity = normalize(z + neighbor_sum) @ prototypes.t()
            loss = loss + prototype_weight * (1 - similarity.max(dim=1).values).mean()
        return loss


class DistributionAutoencoder(nn.Module):
    """Distribution-aware Autoencoder: reconstructs the client-normalized attributes."""

    def __init__(self, dimension):
        super().__init__()
        self.encoder = Encoder(dimension)
        self.d1 = nn.Linear(EMBEDDING_DIMENSION, HIDDEN_DIMENSION)
        self.act = nn.PReLU()
        self.d2 = nn.Linear(HIDDEN_DIMENSION, dimension)
        initialize(self.d1)
        initialize(self.d2)

    def embed(self, inputs):
        return self.encoder(inputs.features, inputs.shift)

    def loss(self, inputs):
        reconstruction = self.d2(self.act(self.d1(self.embed(inputs))))
        return (reconstruction - inputs.target).square().mean()

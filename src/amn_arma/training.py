"""A compact full-graph contrastive training loop for aligned multiplex graphs."""

import random
from itertools import combinations

import torch
import torch.nn.functional as F
from torch_geometric.utils import negative_sampling

from .models import AMN_ARMA_Model


def statistical_frequency_features(embeddings):
    """Coordinate statistics used as proxies in the diversity term."""
    features = torch.stack(
        [
            embeddings.var(dim=1),
            embeddings.diff(dim=1).abs().mean(dim=1),
            embeddings.abs().mean(dim=1),
        ],
        dim=1,
    )
    return F.normalize(features, p=2, dim=0)


def parse_graph(raw):
    x = torch.as_tensor(raw["features"], dtype=torch.float32)
    if x.ndim != 2 or len(x) < 3 or not x.shape[1] or not torch.isfinite(x).all():
        raise ValueError("Expected a finite feature matrix with at least three rows")
    relations = raw["relations"]
    if not isinstance(relations, dict) or len(relations) < 2:
        raise ValueError("At least two relation layers are required")
    layers = []
    for name, pairs in relations.items():
        e = torch.as_tensor(pairs)
        if e.ndim != 2 or e.shape[1] != 2 or e.dtype != torch.int64 or not e.numel():
            raise ValueError(f"{name}: supply a non-empty list of integer pairs")
        if e.min() < 0 or e.max() >= len(x) or (e[:, 0] == e[:, 1]).any():
            raise ValueError(f"{name}: invalid node reference or self-loop")
        edge_index = torch.unique(torch.cat([e, e.flip(1)], 0), dim=0).T.contiguous()
        if edge_index.size(1) == len(x) * (len(x) - 1):
            raise ValueError(f"{name}: a complete layer has no negative pairs")
        layers.append(edge_index)
    return x, layers


def loss_terms(model, x, layers):
    """Neighbor contrast, cross-layer alignment, statistical diversity and entropy."""
    fused, hidden, attn = model(x, layers, return_all_layers=True, return_attn_weights=True)
    z = F.normalize(model.fc(fused), dim=1)
    intra = []
    for edges in layers:
        neg = negative_sampling(edges, num_nodes=len(x), num_neg_samples=edges.size(1))
        if not neg.numel():
            raise ValueError("Negative sampling failed for this relation")
        pos_scores = (z[edges[0]] * z[edges[1]]).sum(-1)
        neg_scores = (z[neg[0]] * z[neg[1]]).sum(-1)
        intra.append(F.softplus(-pos_scores / 0.2).mean() + F.softplus(neg_scores / 0.2).mean())
    stats = [statistical_frequency_features(h) for h in hidden]
    align, diversity = [], []
    for i, j in combinations(range(len(layers)), 2):
        weight = torch.sigmoid(model.alpha_matrix[i, j])
        agree = F.cosine_similarity(hidden[i], hidden[j], dim=-1)
        align.append(weight * (1 - agree).mean())
        # Only the diagonal of the cross-layer matrix is needed.
        diversity.append(weight * (stats[i] * stats[j]).sum(1).mean())
    avg = attn.mean(0)
    return (
        torch.stack(intra).mean(),
        torch.stack(align).mean(),
        torch.stack(diversity).mean(),
        (avg * avg.clamp_min(1e-9).log()).sum(),
    )


def fit(raw, epochs=10, seed=42):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    torch.manual_seed(seed)
    random.seed(seed)
    x, layers = parse_graph(raw)
    model = AMN_ARMA_Model(x.shape[1], 16, 8, len(layers))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    for epoch in range(epochs):
        optimizer.zero_grad()
        local, alignment, diversity, neg_entropy = loss_terms(model, x, layers)
        ramp = (epoch + 1) / epochs
        loss = local + ramp * (0.2 * alignment + 0.1 * diversity) + 0.05 * neg_entropy
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss")
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        fused, weights = model(x, layers, return_attn_weights=True)
        z = F.normalize(model.fc(fused), dim=1)
    return z, weights, loss.item()

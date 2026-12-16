"""Joint representation learning, frozen cross-layer probes and spectral clustering."""

import csv
import gzip
import hashlib
import json
import math
import random
from itertools import combinations, permutations

import numpy as np
import torch
from sklearn.cluster import SpectralClustering
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    normalized_mutual_info_score,
    roc_auc_score,
    silhouette_score,
)
from torch.nn import functional as F

from .models import AMN_ARMA_Model
from .training import parse_graph, statistical_frequency_features

DEFAULTS = {
    "format": "json",
    "max_id": 300,
    "clusters": 3,
    "negatives": 3,
    "hidden": 16,
    "temperature": 0.2,
}


def arguments(p):
    p.add_argument("--format", choices=["json", "bitcoin"])
    p.add_argument("--max-id", type=int)
    p.add_argument("--clusters", type=int)
    p.add_argument("--negatives", type=int)
    p.add_argument("--hidden", type=int)
    p.add_argument("--temperature", type=float)


def fixture():
    # Independent observations of a shared planted partition with noisy attributes.
    rng = random.Random(314)
    labels = [n // 10 for n in range(30)]
    features = [[rng.gauss(float(g == k), 0.9) for k in range(3)] for g in labels]
    relations = {}
    for i in range(4):
        relations[f"layer_{i}"] = [
            [u, v]
            for u, v in combinations(range(30), 2)
            if rng.random() < (0.33 + 0.04 * i if labels[u] == labels[v] else 0.045)
        ]
    return dict(features=features, labels=labels, relations=relations)


def bitcoin(path, max_id):
    """Build four disjoint rating bands using the latest unordered observation."""
    latest = {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for u, v, rating, t in csv.reader(stream):
            a, b = sorted([int(u), int(v)])
            if a == b or b > max_id:
                continue
            if (a, b) not in latest or float(t) >= latest[a, b][0]:
                latest[a, b] = (float(t), int(rating))
    ids = {n: i for i, n in enumerate(sorted({v for e in latest for v in e}))}
    layers = {k: [] for k in ("negative", "one", "two", "three_plus")}
    for (a, b), (_, score) in sorted(latest.items()):
        if score == 0:
            continue
        name = (
            "negative"
            if score < 0
            else "one"
            if score == 1
            else "two"
            if score == 2
            else "three_plus"
        )
        layers[name].append([ids[a], ids[b]])
    return dict(features=[[1.0] for _ in ids], relations=layers)


def complement(n, excluded, count, rng):
    capacity = n * (n - 1) // 2 - len(excluded)
    if capacity < count:
        raise ValueError("Graph too dense to partition disjoint negative pairs")
    if capacity <= 4 * count:
        return rng.sample([e for e in combinations(range(n), 2) if e not in excluded], count)
    result = set()
    while len(result) < count:
        edge = tuple(sorted(rng.sample(range(n), 2)))
        if edge not in excluded:
            result.add(edge)
    return rng.sample(sorted(result), count)


def pairs_tensor(edges):
    return torch.tensor(edges, dtype=torch.long).T.contiguous()


def prepare(path, cfg, seed):
    if cfg["format"] == "bitcoin" and not path:
        raise ValueError("Supply a Bitcoin-OTC CSV")
    raw = (
        fixture()
        if path is None
        else bitcoin(path, cfg["max_id"])
        if cfg["format"] == "bitcoin"
        else json.loads(path.read_text(encoding="utf-8-sig"))
    )
    x, graphs = parse_graph(raw)
    n = len(x)
    if (
        not 2 <= cfg["clusters"] < n
        or cfg["hidden"] < 2
        or cfg["negatives"] < 1
        or cfg["temperature"] <= 0
    ):
        raise ValueError("Invalid clustering or encoder controls")
    labels = raw.get("labels")
    if labels is not None and len(labels) != n:
        raise ValueError("One label per node is required")
    layers = [{(u, v) for u, v in g.T.tolist() if u < v} for g in graphs]
    observed = set.union(*layers)
    rng = random.Random(seed)
    # Split pairs globally. Require evaluable support in every relation.
    if min(map(len, layers)) < 3:
        raise ValueError("Need >=3 unordered pairs per layer")
    for _ in range(256):
        held = set(rng.sample(sorted(observed), max(1, len(observed) // 5)))
        if all(len(layer - held) >= 2 and len(layer & held) > 0 for layer in layers):
            break
    else:
        raise ValueError("Cannot reserve test pairs in each layer. Enlarge the graph.")
    allneg = complement(n, observed, len(held), rng)
    reserved = dict(zip(sorted(held), allneg))
    supports = []
    tests = []
    probes = []
    positives = []
    for layer in layers:
        a, b = sorted(layer - held), sorted(layer & held)
        tr = pairs_tensor(a)
        positives.append(tr)
        supports.append(torch.cat([tr, tr.flip(0)], dim=1))
        probes.append(pairs_tensor(a + complement(n, observed | set(allneg), len(a), rng)))
        tests.append(pairs_tensor(b + [reserved[e] for e in b]))
    if cfg["format"] == "bitcoin":
        # Compute attributes after splitting to avoid importing held-out topology.
        features = [torch.bincount(g[0], minlength=n).float().log1p() for g in supports]
        x = torch.stack(features + [torch.ones(n)], dim=1)
    return dict(
        x=x,
        supports=supports,
        tests=tests,
        probes=probes,
        positives=positives,
        excluded=observed | set(allneg),
        labels=labels,
        names=list(raw["relations"]),
    )


def schedule(epoch, total):
    progress = epoch / total
    return (
        (0.1, 0.05, 0.02)
        if progress < 0.3
        else (0.2, 0.1, 0.05)
        if progress < 0.7
        else (0.3, 0.2, 0.1)
    )


def build(data, cfg):
    return AMN_ARMA_Model(data["x"].size(1), cfg["hidden"], 8, len(data["supports"]))


def representations(model, data):
    fused, hidden, attn = model(
        data["x"], data["supports"], return_all_layers=True, return_attn_weights=True
    )
    return F.normalize(model.fc(fused), dim=1), [F.normalize(h, dim=1) for h in hidden], attn


def contrast(pos, neg, tau):
    # Harder negative pairs receive more mass.
    weights = F.softmax(neg.detach() / tau, dim=0)
    return F.softplus(-pos / tau).mean() + (weights * F.softplus(neg / tau)).sum()


def terms(model, data, cfg, rng):
    z, h, attention = representations(model, data)
    tau = cfg["temperature"]
    local = []
    for edges in data["positives"]:
        n = len(z)
        count = min(n * (n - 1) // 2 - len(data["excluded"]), edges.size(1) * cfg["negatives"])
        neg = pairs_tensor(complement(n, data["excluded"], count, rng))
        local.append(
            contrast((z[edges[0]] * z[edges[1]]).sum(1), (z[neg[0]] * z[neg[1]]).sum(1), tau)
        )
    alignment = []
    diversity = []
    stats = [statistical_frequency_features(layer) for layer in h]
    for i, j in combinations(range(len(h)), 2):
        alpha = model.alpha_matrix[i, j].sigmoid()
        alignment.append(
            alpha * contrast((h[i] * h[j]).sum(1), (h[i] * h[j].roll(1, 0)).sum(1), tau)
        )
        diversity.append(alpha * (stats[i] * stats[j]).sum(1).mean())
    p = attention.mean(0)
    entropy = -(p * p.clamp_min(1e-9).log()).sum() / math.log(len(h))
    return (
        torch.stack(local).mean(),
        torch.stack(alignment).mean(),
        torch.stack(diversity).mean(),
        entropy,
    )


def pair_features(z, edges):
    a, b = z[edges[0]], z[edges[1]]
    return torch.cat((a * b, (a - b).abs()), dim=1).double()


def labels(edges):
    return np.repeat([1, 0], edges.size(1) // 2)


def train(data, cfg, seed):
    model = build(data, cfg)
    opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
    rng = random.Random(seed + 100)
    history = []
    for epoch in range(cfg["epochs"]):
        model.train()
        opt.zero_grad()
        a, b, c = schedule(epoch, cfg["epochs"])
        local, align, div, entropy = terms(model, data, cfg, rng)
        loss = local + a * align + b * div - c * entropy
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        history.append(
            dict(
                epoch=epoch + 1,
                loss=loss.item(),
                intra=local.item(),
                alignment=align.item(),
                diversity=div.item(),
                entropy=entropy.item(),
                weights=[a, b, c],
            )
        )
    model.eval()
    with torch.no_grad():
        z, hidden, _ = representations(model, data)
    probes = {}
    for i, j in permutations(range(len(hidden)), 2):
        edges = data["probes"][j]
        features = pair_features(hidden[i], edges)
        clf = LogisticRegression(solver="liblinear", random_state=seed).fit(
            features.numpy(), labels(edges)
        )
        probes[f"{i}-{j}"] = torch.tensor(np.r_[clf.coef_[0], clf.intercept_])
    return {"encoder": model.state_dict(), "probes": probes, "embedding": z}, history


@torch.no_grad()
def evaluate(data, state, cfg, seed):
    model = build(data, cfg)
    model.load_state_dict(state["encoder"])
    model.eval()
    z, h, attention = representations(model, data)
    torch.testing.assert_close(z, state["embedding"])
    directions = []
    for i, j in permutations(range(len(h)), 2):
        edges = data["tests"][j]
        w = state["probes"][f"{i}-{j}"]
        score = pair_features(h[i], edges) @ w[:-1] + w[-1]
        y = labels(edges)
        deg = torch.bincount(data["supports"][j][0], minlength=len(z)).double()
        control = deg[edges[0]] * deg[edges[1]]
        directions.append(
            dict(
                source=data["names"][i],
                target=data["names"][j],
                pairs=len(y),
                roc_auc=float(roc_auc_score(y, score)),
                ap=float(average_precision_score(y, score)),
                degree_auc=float(roc_auc_score(y, control)),
            )
        )
    metrics = {
        key: float(np.mean([d[key] for d in directions])) for key in ("roc_auc", "ap", "degree_auc")
    }
    # A frozen encoder is evaluated without any supervised updates.
    affinity = np.exp(-np.square(torch.cdist(z.double(), z.double()).numpy()))
    groups = SpectralClustering(
        n_clusters=cfg["clusters"],
        affinity="precomputed",
        random_state=seed,
        assign_labels="cluster_qr",
    ).fit_predict(affinity)
    if len(set(groups)) < 2:
        raise ValueError("Collapsed partition")
    metrics["silhouette"] = float(silhouette_score(z.numpy(), groups))
    if data["labels"] is not None:
        metrics.update(
            nmi=float(normalized_mutual_info_score(data["labels"], groups)),
            ari=float(adjusted_rand_score(data["labels"], groups)),
        )
    return dict(
        metrics=metrics,
        nodes=len(z),
        directions=directions,
        cluster_sizes=np.bincount(groups).tolist(),
        mean_attention=attention.mean(0).tolist(),
        support_edges=[g.size(1) // 2 for g in data["supports"]],
        split_sha256=hashlib.sha256(
            b"".join(g.numpy().tobytes() for g in data["tests"])
        ).hexdigest(),
    )

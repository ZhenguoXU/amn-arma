"""Audit Bitcoin-OTC transfer with the historical relation builder and a plain ARMA control."""

import csv
import gzip
import hashlib
import random
import sys
from itertools import permutations

import networkx as nx
import numpy as np
import torch
from sklearn.cluster import SpectralClustering
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, silhouette_score
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import ARMAConv

from . import research, study
from .models import AMN_ARMA_Model

PROTOCOL = "otc-four-relations-v1"
DEFAULTS = {
    "hidden": 64,
    "epochs": 250,
    "negatives": 5,
    "temperature": 0.1,
    "patience": 10,
    "clusters": 3,
}


def arguments(p):
    for k in ("hidden", "negatives", "patience", "clusters"):
        p.add_argument("--" + k, type=int)
    p.add_argument("--temperature", type=float)


def relations(path):
    """Match the original DiGraph iteration and stable top-decile tie order."""
    g = nx.DiGraph()
    if path is None:
        rng = random.Random(37)
        for u in range(55):
            for v in rng.sample([i for i in range(55) if i != u], 6):
                g.add_edge(u, v, weight=rng.choice([-1, 1, 2]))
    else:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8-sig") as f:
            for s, t, w, _ in csv.reader(f):
                if int(s) != int(t):
                    g.add_edge(int(s), int(t), weight=int(w))
    ids = {u: i for i, u in enumerate(g)}
    weights = {(ids[u], ids[v]): d["weight"] for u, v, d in g.edges(data=True)}
    if len(weights) < 30:
        raise ValueError("Need more edges for four layers")
    # A DiGraph has one edge per ordered pair. The legacy 75th percentile is 1.
    return len(g), {
        "low_trust": [e for e in weights if weights[e] < 0],
        "high_trust": [e for e in weights if weights[e] > 0],
        "transaction": list(weights),
        "interaction": list(weights)[: len(weights) // 10],
    }


def key(e):
    return tuple(sorted(e))


def prepare(path, c, seed):
    n, layers = relations(path)
    if (
        c["hidden"] < 8
        or not 2 <= c["clusters"] < n
        or min(c["patience"], c["negatives"], c["temperature"]) <= 0
    ):
        raise ValueError("Invalid learning parameters")
    rng = random.Random(seed)
    allpairs = sorted({key(e) for row in layers.values() for e in row})
    for _ in range(100):
        rng.shuffle(allpairs)
        a, b = int(len(allpairs) * 0.35), int(len(allpairs) * 0.50)
        assignment = {e: (0 if i < a else 1 if i < b else 2) for i, e in enumerate(allpairs)}
        if all(len({assignment[key(e)] for e in row}) == 3 for row in layers.values()):
            break
    else:
        raise ValueError("Some layers lack support, validation or test edges")
    forbidden = set(allpairs)
    # Shared partition of unordered pairs across directions, layers and both models.
    rows = [[], [], []]
    for layer in layers.values():
        for group in range(3):
            edges = [e for e in layer if assignment[key(e)] == group]
            rows[group].append(study.pairs_tensor(edges))
    tests = []
    val = []
    probes = []
    for group, out in [(2, tests), (1, val), (0, probes)]:
        count = max(x.size(1) for x in rows[group])
        negatives = study.complement(n, forbidden, count, rng)
        forbidden.update(negatives)
        neg = study.pairs_tensor([e if rng.random() < 0.5 else e[::-1] for e in negatives])
        for pos in rows[group]:
            out.append(torch.cat([pos, neg[:, : pos.size(1)]], dim=1))
    supports = rows[0]
    x = torch.stack(
        [torch.bincount(g[j], minlength=n).float().log1p() for g in supports for j in (0, 1)]
        + [torch.ones(n)],
        1,
    )
    # Precompute a training-only negative pool without using any held-out negative.
    size = min(
        n * (n - 1) // 2 - len(forbidden), max(e.size(1) for e in supports) * c["negatives"] * 2
    )
    if size < 1:
        raise ValueError("Insufficient unobserved pairs")
    pool = study.pairs_tensor(study.complement(n, forbidden, size, rng))
    digest = hashlib.sha256()
    for group in (supports, val, tests, probes, [pool]):
        for g in group:
            digest.update(g.numpy().tobytes())
    return dict(
        x=x,
        supports=supports,
        names=list(layers),
        counts=list(map(len, layers.values())),
        val=val,
        probes=probes,
        tests=tests,
        pool=pool,
        split_sha256=digest.hexdigest(),
    )


class PlainARMA(nn.Module):
    """Independent S1B2 two-convolution encoders; uniform fusion."""

    def __init__(self, features, width):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        ARMAConv(
                            features,
                            width,
                            num_stacks=1,
                            num_layers=2,
                            shared_weights=True,
                            dropout=0.1,
                        ),
                        ARMAConv(
                            width,
                            width,
                            num_stacks=1,
                            num_layers=2,
                            shared_weights=True,
                            dropout=0.1,
                            act=None,
                        ),
                    ]
                )
                for _ in range(4)
            ]
        )

    def forward(self, x, supports):
        h = [
            b(F.dropout(a(x, e), 0.1, self.training), e) for (a, b), e in zip(self.blocks, supports)
        ]
        return F.normalize(torch.stack(h).mean(0), dim=1), [F.normalize(t, dim=1) for t in h]


def model(name, d, c):
    n = d["x"].size(1)
    h = c["hidden"]
    return AMN_ARMA_Model(n, h, h, 4) if name == "amn" else PlainARMA(n, h)


def embed(m, d):
    if isinstance(m, PlainARMA):
        return m(d["x"], d["supports"])
    return study.representations(m, d)[:2]


def dot(h, edges):
    return (h[edges[0]] * h[edges[1]]).sum(1)


def fit(name, d, c, seed):
    torch.manual_seed(seed)
    m = model(name, d, c)
    opt = torch.optim.Adam(m.parameters(), lr=0.01, weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, c["epochs"])
    rng = torch.Generator().manual_seed(seed + 1)
    best = -1
    stale = 0
    history = []
    for epoch in range(c["epochs"]):
        m.train()
        opt.zero_grad()
        if name == "amn":
            z, h, attn = study.representations(m, d)
        else:
            z, h = embed(m, d)
        losses = []
        for j, edges in enumerate(d["supports"]):
            index = torch.randperm(d["pool"].size(1), generator=rng)[
                : edges.size(1) * c["negatives"]
            ]
            neg = d["pool"][:, index]
            rep = z if name == "amn" else h[j]
            losses.append(study.contrast(dot(rep, edges), dot(rep, neg), c["temperature"]))
        loss = torch.stack(losses).mean()
        if name == "amn":
            alignment = []
            diversity = []
            stats = [study.statistical_frequency_features(t) for t in h]
            for j in range(4):
                for k in range(j):
                    alpha = m.alpha_matrix[k, j].sigmoid()
                    alignment.append(
                        alpha
                        * study.contrast(
                            (h[k] * h[j]).sum(1), (h[k] * h[j].roll(1, 0)).sum(1), c["temperature"]
                        )
                    )
                    diversity.append(alpha * (stats[k] * stats[j]).sum(1).mean())
            a, b, r = study.schedule(epoch, c["epochs"])
            p = attn.mean(0)
            loss = (
                loss
                + a * torch.stack(alignment).mean()
                + b * torch.stack(diversity).mean()
                + r * (p * p.clamp_min(1e-9).log()).sum() / np.log(4)
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        m.eval()
        with torch.no_grad():
            _, h = embed(m, d)
            score = float(
                np.mean(
                    [roc_auc_score(study.labels(e), dot(v, e).numpy()) for v, e in zip(h, d["val"])]
                )
            )
        history.append(dict(epoch=epoch + 1, loss=float(loss.detach()), validation_auc=score))
        if score > best:
            state = {
                "weights": {k: v.detach().clone() for k, v in m.state_dict().items()},
                "epoch": epoch + 1,
            }
            best = score
            stale = 0
        else:
            stale += 1
        if stale >= c["patience"]:
            break
    m.load_state_dict(state["weights"])
    with torch.no_grad():
        _, layers = embed(m, d)
    heads = {}
    for i, j in permutations(range(4), 2):
        pairs = d["probes"][j]
        x = study.pair_features(layers[i], pairs).numpy()
        clf = LogisticRegression(solver="liblinear", random_state=seed, max_iter=500).fit(
            x, study.labels(pairs)
        )
        heads[f"{i}-{j}"] = torch.tensor(np.r_[clf.coef_[0], clf.intercept_])
    state["heads"] = heads
    return state, history


def train(d, c, seed):
    states = {}
    logs = {}
    for name in ("amn", "arma"):
        states[name], logs[name] = fit(name, d, c, seed)
    return states, logs


@torch.no_grad()
def evaluate(d, state, c, seed):
    metrics = {}
    details = {}
    for name in ("amn", "arma"):
        m = model(name, d, c)
        m.load_state_dict(state[name]["weights"])
        m.eval()
        z, layers = embed(m, d)
        results = []
        for i, j in permutations(range(4), 2):
            q = d["tests"][j]
            w = state[name]["heads"][f"{i}-{j}"]
            prediction = (study.pair_features(layers[i], q) @ w[:-1] + w[-1]).numpy()
            y = study.labels(q)
            value = float(roc_auc_score(y, prediction))
            results.append(
                dict(
                    source=d["names"][i],
                    target=d["names"][j],
                    pairs=len(y),
                    auc=value,
                    ap=float(average_precision_score(y, prediction)),
                )
            )
            metrics[f"{name}_{i}_to_{j}_auc"] = value
        for k in ("auc", "ap"):
            metrics[name + "_" + k] = float(np.mean([r[k] for r in results]))
        # Bound memory for the full network. Identical uniformly sampled IDs for both.
        idx = np.random.default_rng(seed).permutation(len(z))[:1024]
        emb = z[idx].double().numpy()
        gram = np.exp(-np.square(torch.cdist(z[idx].double(), z[idx].double()).numpy()))
        clusters = SpectralClustering(
            n_clusters=c["clusters"],
            affinity="precomputed",
            assign_labels="cluster_qr",
            random_state=seed,
        ).fit_predict(gram)
        metrics[name + "_silhouette"] = float(silhouette_score(emb, clusters))
        details[name] = dict(
            directions=results,
            epoch=state[name]["epoch"],
            cluster_sizes=np.bincount(clusters).tolist(),
        )
    metrics["paired_auc_gap"] = metrics["amn_auc"] - metrics["arma_auc"]
    return dict(
        metrics=metrics,
        split_sha256=d["split_sha256"],
        nodes=len(d["x"]),
        relation_counts=d["counts"],
        train_edges=[x.size(1) for x in d["supports"]],
        results=details,
    )


if __name__ == "__main__":
    research.main(protocol=sys.modules[__name__])

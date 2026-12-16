import torch

from amn_arma import paper


def keys(tensors):
    return {paper.key(pair) for t in tensors for pair in t.T.tolist()}


def test_legacy_relation_overlap_is_explicit():
    _, layers = paper.relations(None)
    low, high, all_edges, decile = layers.values()
    assert not set(low) & set(high)
    assert set(low) | set(high) == set(all_edges)
    assert decile == all_edges[: len(all_edges) // 10]


def test_no_pair_crosses_layers_or_reverses_into_support():
    d = paper.prepare(None, paper.DEFAULTS, 42)
    train = keys(d["probes"] + [d["pool"]])
    val, test = keys(d["val"]), keys(d["tests"])
    assert not (train & val or train & test or val & test)
    assert keys(d["supports"]) <= train
    for j, support in enumerate(d["supports"]):
        expected = torch.bincount(support[0], minlength=len(d["x"])).float().log1p()
        torch.testing.assert_close(d["x"][:, 2 * j], expected)
    assert d["split_sha256"] == paper.prepare(None, paper.DEFAULTS, 42)["split_sha256"]

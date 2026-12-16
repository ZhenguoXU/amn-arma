import torch

from amn_arma.study import DEFAULTS, evaluate, prepare, schedule, train


def test_global_holdout_and_frozen_probes():
    cfg = dict(DEFAULTS, epochs=4)
    data = prepare(None, cfg, 3)
    test_pairs = {tuple(e) for layer in data["tests"] for e in layer.T.tolist()}
    for graph in data["supports"] + data["probes"]:
        assert not test_pairs.intersection(tuple(sorted(p)) for p in graph.T.tolist())
    torch.manual_seed(3)
    state, history = train(data, cfg, 3)
    assert len({tuple(h["weights"]) for h in history}) == 3
    out = evaluate(data, state, cfg, 3)
    assert len(out["directions"]) == 12
    assert len(state["probes"]) == 12
    assert "nmi" in out["metrics"] and "ari" in out["metrics"]


def test_schedule():
    assert schedule(0, 10) < schedule(3, 10) < schedule(7, 10)

import pytest
import torch

from amn_arma.cli import sample
from amn_arma.models import AMN_ARMA_Model
from amn_arma.training import fit, loss_terms, parse_graph


def test_alignment_and_shape():
    data = sample()
    z, weights, loss = fit(data, epochs=2)
    assert z.shape == (9, 8)
    assert torch.isfinite(z).all() and torch.isfinite(torch.tensor(loss))
    torch.testing.assert_close(weights.sum(1), torch.ones(9))
    assert weights.shape == (9, 2)


def test_validate_before_propagating():
    data = sample()
    data["relations"]["row"].append([0, 9])
    with pytest.raises(ValueError, match="invalid node"):
        parse_graph(data)


def test_all_filters_train():
    x, edges = parse_graph(sample())
    model = AMN_ARMA_Model(3, 16, 8, 2)
    sum(loss_terms(model, x, edges)).backward()
    for conv in model.convs:
        assert conv.alpha.grad is not None and torch.isfinite(conv.alpha.grad).all()
    with pytest.raises(ValueError):
        model(x, edges[:1])

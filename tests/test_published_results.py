import json
import statistics
from pathlib import Path

import pytest


def reference():
    data = json.loads(
        (Path(__file__).resolve().parents[1] / "benchmarks/paper.json").read_text(encoding="utf8")
    )
    assert [r["seed"] for r in data["runs"]] == data["config"]["seeds"]
    for key, row in data["summary"].items():
        values = [r["metrics"][key] for r in data["runs"]]
        assert row["mean"] == pytest.approx(statistics.mean(values))
        assert row["sd"] == pytest.approx(statistics.pstdev(values))
    return data


def test_twelve_directed_transfers_match_published_means():
    ref = reference()
    for r, c in zip(ref["runs"], ref["checks"], strict=True):
        for model in ("amn", "arma"):
            rows = c["results"][model]["directions"]
            assert len({(x["source"], x["target"]) for x in rows}) == 12
            assert all(x["source"] != x["target"] for x in rows)
            assert r["metrics"][model + "_auc"] == pytest.approx(
                statistics.mean(row["auc"] for row in rows)
            )
        assert r["metrics"]["paired_auc_gap"] == pytest.approx(
            r["metrics"]["amn_auc"] - r["metrics"]["arma_auc"]
        )

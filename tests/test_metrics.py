import pytest

from src.evaluation.metrics import precision_at_k, recall_at_k, f1_score


def test_precision_at_k():
    assert precision_at_k(["a", "b", "c"], {"a", "c"}, 2) == 0.5


def test_recall_at_k():
    assert recall_at_k(["a", "b", "c"], {"a", "c"}, 2) == 0.5


def test_f1_score():
    assert f1_score(0.5, 1.0) == pytest.approx(2 / 3)


def test_invalid_k():
    with pytest.raises(ValueError):
        precision_at_k(["a"], {"a"}, 0)

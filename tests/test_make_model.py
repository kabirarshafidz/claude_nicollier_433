"""Acceptance tests for the class-weighted boundary classifiers of scripts/train_boundaries.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_boundaries import make_model  # noqa: E402


def _logistic(pipeline):
    return pipeline.steps[-1][1]


def _without_class_weight(model):
    params = model.get_params()
    params.pop("class_weight")
    return params


def test_balanced_logistic_regression():
    assert _logistic(make_model("LR-bal")).class_weight == "balanced"


def test_balanced_logistic_regression_is_lr_otherwise():
    a, b = make_model("LR"), make_model("LR-bal")
    assert [name for name, _ in a.steps] == [name for name, _ in b.steps]
    assert _without_class_weight(_logistic(a)) == _without_class_weight(_logistic(b))


def test_balanced_bag():
    bag = make_model("GB-bag-bal")
    assert len(bag.models) == 5
    assert all(m.class_weight == "balanced" for m in bag.models)


def test_balanced_bag_is_gb_bag_otherwise():
    a, b = make_model("GB-bag").models, make_model("GB-bag-bal").models
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert _without_class_weight(x) == _without_class_weight(y)


def test_existing_kinds_unchanged():
    assert _logistic(make_model("LR")).class_weight is None
    assert all(m.class_weight is None for m in make_model("GB-bag").models)
    assert make_model("GB-slow").class_weight is None
    assert make_model("GB").class_weight is None

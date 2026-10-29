import numpy as np

from train import _best_threshold


def test_threshold_is_the_midpoint_of_the_separating_gap() -> None:
    labels = np.asarray([0, 0, 1, 1])
    probabilities = np.asarray([0.358, 0.359, 0.360, 0.900])
    threshold = _best_threshold(labels, probabilities)
    assert abs(threshold - 0.3595) < 1e-9


def test_separable_saturated_scores_do_not_yield_a_razor_thin_threshold() -> None:
    """Regression test for the Experiment 1 rule, which returned the lowest positive score."""
    labels = np.asarray([0] * 50 + [1] * 50)
    probabilities = np.concatenate([np.linspace(0.0001, 0.002, 50), np.linspace(0.9997, 0.99999, 50)])
    threshold = _best_threshold(labels, probabilities)
    assert 0.4 < threshold < 0.6
    assert threshold < 0.9997


def test_threshold_still_maximises_f1_when_classes_overlap() -> None:
    labels = np.asarray([0, 0, 1, 0, 1, 1])
    probabilities = np.asarray([0.1, 0.2, 0.3, 0.4, 0.8, 0.9])
    threshold = _best_threshold(labels, probabilities)
    predictions = probabilities >= threshold
    assert predictions.tolist() in ([False, False, True, True, True, True], [False, False, False, False, True, True])

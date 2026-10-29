import numpy as np

from train import _best_threshold


def test_threshold_search_uses_observed_scores_not_a_coarse_fixed_grid() -> None:
    labels = np.asarray([0, 0, 1, 1])
    probabilities = np.asarray([0.358, 0.359, 0.360, 0.900])
    threshold = _best_threshold(labels, probabilities)
    assert threshold == 0.36

from collections import Counter

import numpy as np

from tools.evaluate_react_metrics import action_loops, bidirectional_cd, f1, pair_loop_counts


def test_hungarian_pairing_is_order_invariant():
    predicted = [Counter(line=4), Counter(circle=1)]
    target = [Counter(circle=1), Counter(line=3, arc=1)]
    counts = pair_loop_counts(predicted, target)
    assert counts["circle"] == {"tp": 1, "fp": 0, "fn": 0}
    assert counts["line"] == {"tp": 3, "fp": 1, "fn": 0}
    assert counts["arc"] == {"tp": 0, "fp": 0, "fn": 1}


def test_action_loops_ignores_inactive_slots():
    action = {
        "profile_count": 1,
        "loop_count": [1, 0],
        "curve_count": [[2, 0], [0, 0]],
        "curve_type": [[[1, 2, 3], [3]], [[1], [1]]],
    }
    assert action_loops(action) == [Counter(line=1, circle=1)]


def test_bidirectional_cd_and_f1():
    target = np.asarray([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    predicted = target + np.asarray([1.0, 0.0, 0.0])
    cd_sum_mm, cd_direction_mean_mm, diagonal, normalized = bidirectional_cd(predicted, target)
    assert cd_sum_mm == 2.0
    assert cd_direction_mean_mm == 1.0
    assert diagonal == 2.0
    assert normalized == 1.0
    assert f1({"tp": 3, "fp": 1, "fn": 2}) == 6 / 9
    assert f1({"tp": 0, "fp": 0, "fn": 0}) is None

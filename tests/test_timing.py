import numpy as np
import pytest

from guard.timing import percentile, stats


@pytest.mark.parametrize("q", [0, 25, 50, 95, 99, 100])
def test_percentile_matches_numpy(q):
    values = [0.31, 0.12, 0.25, 0.19, 0.4, 0.22, 0.18]
    assert percentile(values, q) == pytest.approx(float(np.percentile(values, q)))


def test_stats_of_no_checks():
    assert stats([]) == {"n": 0}
    assert stats([0.2])["p95"] == 0.2

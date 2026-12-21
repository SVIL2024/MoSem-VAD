"""Regression checks for the paired false-alarm replay."""

import numpy as np
import pytest

from scripts.verify import replay_alert_sensitivity as alert


def test_alert_frames_align_ids_and_count_only_real_frames():
    # The last score for B covers one frame. A ends on a full clip.
    axis = {"B": {"frames": 25}, "A": {"frames": 24}}
    bundle = {
        "ids": np.array(["B", "A"]),
        "clip_counts": np.array([2, 1]),
        "scores": np.array([0.25, 0.75, 0.50]),
    }
    counts = alert.alert_frames(bundle, "scores", axis, (0.50, 0.25))
    np.testing.assert_array_equal(counts, [[24, 1], [24, 25]])

    for key, values, message in (
        ("ids", ["B", "B"], "video IDs"),
        ("clip_counts", [1, 2], "clip counts"),
        ("scores", [0.25, np.nan, 0.50], "invalid clip scores"),
    ):
        with pytest.raises(ValueError, match=message):
            alert.alert_frames({**bundle, key: np.array(values)}, "scores", axis, (0.50,))


@pytest.mark.parametrize("dataset, groups, expected", [
    ("ucf", 289, [[-5.11, -7.92, -2.59], [-3.11, -5.56, -1.05]]),
    ("xd", 447, [[-7.33, -10.07, -4.76], [-8.89, -11.81, -6.12]]),
])
def test_paired_source_intervals_match_paper(dataset, groups, expected):
    report = alert.replay(dataset, alert.results_root(alert.REPO))
    assert report["groups"] == groups
    diffs = report["MoSem-VAD_minus_baseline_vFAR_tau99_pp"]
    for arm, row in zip(("Dual-MLP", "Dual-Conv1D"), expected):
        values = [diffs[arm]["difference"], *diffs[arm]["ci95"]]
        np.testing.assert_array_equal(np.round(values, 2), row)

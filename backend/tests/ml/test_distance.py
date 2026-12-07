"""The distance maths in ``app/ml/inference/distance.py``, without a model."""

from __future__ import annotations

import numpy as np
import pytest

from app.ml.inference import distance as D


def _line_with_outliers(seed, n, slope, intercept, noise, outlier_share):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 10, n)
    y = slope * x + intercept + rng.normal(0, noise, n)
    k = int(n * outlier_share)
    y[:k] = rng.uniform(y.min(), y.max() * 3, k)
    return x, y


# scikit-learn 1.7's answer on the same data, which is what Haucke's code
# calls: RANSACRegressor(LinearRegression(positive=True),
# is_model_valid=coef > 0, random_state=42), slope and intercept read back
# through predict(). sklearn is not a dependency of the app or the tests,
# so the numbers are stored. Both are random searches with different
# draws, so they can only agree within the noise of the data.
SKLEARN_ANSWERS = [
    # (seed, n, slope, intercept, noise, outlier share), (slope, intercept)
    ((1, 400, 2.0, 5.0, 0.2, 0.2), (1.996697, 5.051053)),
    ((2, 1000, 0.5, -1.0, 0.05, 0.4), (0.494079, -0.980157)),
    ((3, 200, 3.0, 0.0, 0.5, 0.1), (2.999882, 0.032107)),
]


@pytest.mark.parametrize(("data", "expected"), SKLEARN_ANSWERS)
def test_ransac_line_agrees_with_sklearn_within_the_noise(data, expected):
    x, y = _line_with_outliers(*data)
    slope, intercept = D.ransac_line(x, y)
    grid = np.linspace(0, 10, 11)
    ours = slope * grid + intercept
    theirs = expected[0] * grid + expected[1]
    noise = data[4]
    assert np.max(np.abs(ours - theirs)) <= 3 * noise


def test_ransac_line_ignores_outliers():
    x, y = _line_with_outliers(4, 500, 1.5, 2.0, 0.01, 0.3)
    slope, intercept = D.ransac_line(x, y)
    assert slope == pytest.approx(1.5, abs=0.01)
    assert intercept == pytest.approx(2.0, abs=0.05)


def test_ransac_line_is_the_same_every_run():
    x, y = _line_with_outliers(5, 300, 1.0, 0.0, 0.1, 0.2)
    assert D.ransac_line(x, y) == D.ransac_line(x, y)


def test_ransac_line_refuses_a_falling_line():
    x = np.arange(10.0)
    with pytest.raises(ValueError, match="positive slope"):
        D.ransac_line(x, -x)


def test_ransac_line_needs_two_samples():
    with pytest.raises(ValueError, match="two samples"):
        D.ransac_line(np.array([1.0]), np.array([1.0]))


def test_align_recovers_a_known_scale_and_shift():
    reference = np.random.default_rng(6).uniform(1, 50, (40, 40))
    depth = (reference - 3.0) / 2.0  # the same scene, other units
    assert D.align(depth, reference) == pytest.approx(reference)


def test_align_fits_only_the_pixels_not_excluded():
    reference = np.random.default_rng(7).uniform(1, 50, (40, 40))
    depth = reference.copy()
    exclude = np.zeros(depth.shape, bool)
    exclude[:, :28] = True  # most of the photo, as a large box would
    depth[exclude] = 500.0  # nothing like the reference there
    aligned = D.align(depth, reference, exclude)
    assert aligned[~exclude] == pytest.approx(reference[~exclude])


def test_fit_reference_and_to_metres_give_back_the_points():
    distances = np.array([2.0, 5.0, 10.0, 15.0])
    values = 3.0 / distances + 0.1  # raw depth that is exactly linear in 1/Z
    fit = D.fit_reference(values, distances)
    assert D.to_metres(values, fit) == pytest.approx(distances)


def test_to_metres_keeps_the_limits():
    fit = (1.0, 0.0)  # raw depth is one over the distance
    metres = D.to_metres(np.array([5.0, 0.01, -1.0]), fit)
    assert metres == pytest.approx([D.MIN_M, D.MAX_M, D.MAX_M])


def test_fit_reference_needs_two_points():
    with pytest.raises(ValueError, match="two points"):
        D.fit_reference(np.array([1.0]), np.array([5.0]))


def test_leave_one_out_is_zero_on_exact_points_and_finds_a_bad_one():
    distances = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
    values = 3.0 / distances + 0.1
    assert D.leave_one_out(values, distances) == pytest.approx([0.0] * 5, abs=1e-9)
    typo = distances.copy()
    typo[2] = 16.0  # typed 16 for 6
    errors = D.leave_one_out(values, typo)
    assert int(np.argmax(np.abs(errors))) == 2


def test_leave_one_out_needs_three_points():
    with pytest.raises(ValueError, match="three points"):
        D.leave_one_out(np.array([1.0, 2.0]), np.array([5.0, 3.0]))


def test_patch_value_is_the_median_around_the_point():
    depth = np.zeros((10, 10))
    depth[4:7, 4:7] = 1.0
    depth[5, 5] = 100.0  # one odd pixel does not move a median
    assert D.patch_value(depth, 0.55, 0.55) == 1.0


def test_patch_value_works_at_the_edge():
    depth = np.arange(100.0).reshape(10, 10)
    assert D.patch_value(depth, 0.0, 0.0) == np.median(depth[0:2, 0:2])
    assert D.patch_value(depth, 1.0, 1.0) == np.median(depth[8:10, 8:10])


def test_box_distance_takes_the_low_percentile_inside_the_box():
    metres = np.full((100, 100), 20.0)  # background
    metres[40:60, 40:60] = np.linspace(5.0, 9.0, 400).reshape(20, 20)  # the animal
    distance = D.box_distance(metres, [0.4, 0.4, 0.2, 0.2])
    inside = metres[40:60, 40:60]
    assert distance == np.percentile(inside, D.BOX_PERCENTILE, method="nearest")
    assert distance in inside


def test_box_distance_is_none_at_the_far_limit():
    metres = np.full((50, 50), D.MAX_M)
    assert D.box_distance(metres, [0.1, 0.1, 0.5, 0.5]) is None


def test_box_distance_is_none_for_an_empty_box():
    assert D.box_distance(np.full((50, 50), 5.0), [0.2, 0.2, 0.0, 0.3]) is None


def test_box_distance_reads_a_box_smaller_than_one_pixel():
    metres = np.full((10, 10), 7.0)
    assert D.box_distance(metres, [0.51, 0.51, 0.01, 0.01]) == 7.0


@pytest.mark.parametrize(
    ("metres", "text"),
    [(1.4, "1 m"), (12.5, "13 m"), (24.9, "25 m"), (25.0, "25+ m")],
)
def test_format_box_distance(metres, text):
    """Whole metres, half rounding up as in the front end's Math.round,
    and the far limit as "or more"."""
    assert D.format_box_distance(metres) == text


def test_same_shape_allows_a_resize_and_refuses_another_ratio():
    assert D.same_shape(4000, 3000, 4000, 3000)
    assert D.same_shape(2000, 1500, 4000, 3000)
    assert D.same_shape(1333, 1000, 4000, 3000)  # rounding of a resize
    assert not D.same_shape(1920, 1080, 4000, 3000)  # 16:9 against 4:3
    assert not D.same_shape(3000, 4000, 4000, 3000)  # turned on its side

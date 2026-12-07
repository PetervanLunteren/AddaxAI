"""
Camera-to-animal distance from relative depth: the maths, without a model.

The method is Haucke et al. 2022 (Ecological Informatics), as implemented in
https://github.com/timmh/distance-estimation (MIT):

1. A depth model gives every photo a picture of relative inverse depth
   ("raw depth" below: larger is closer, in units that differ per photo).
2. A photo's raw depth is lined up with the raw depth of one reference
   photo of the same camera, by a robust straight line over the
   background (`align`).
3. Points at a known distance on the reference turn its raw depth into
   metres, by a straight line to one over the distance (`fit_reference`,
   `to_metres`).
4. An animal's distance is the 20th percentile of the metres inside its
   box (`box_distance`).

Everything works on the model's own output grid. Boxes and points are
fractions of the image, so the photo's pixel size never enters.

This module runs inside the model subprocess (no ``app.*`` on the path)
as well as in the backend and the tests, so it imports nothing but numpy.
"""

from __future__ import annotations

import numpy as np

# Haucke's `min_depth` and `max_depth`. A distance is kept inside this
# range, and a box that reads the far limit gets no distance at all.
MIN_M = 1.0
MAX_M = 25.0

# Haucke's `bbox_sampling_percentile`: low enough to read the animal and
# not the background behind it, high enough to skip a stray near pixel.
BOX_PERCENTILE = 20

# How far the width over the height of a picture may differ from the
# reference image's and still count as the same shape: rounding of a
# resize, not 4:3 against 16:9.
SHAPE_TOLERANCE = 0.01


def same_shape(width: int, height: int, ref_width: int, ref_height: int) -> bool:
    """
    Whether a picture has the shape of the reference image.

    Every picture is squeezed onto the model's one square grid and lined
    up with the reference cell by cell. That only holds for the same view:
    a camera's 16:9 video does not show what its 4:3 photo shows, and its
    distances came out shifted (15% in a test) without any sign of it. The
    shape is what can be checked; a video of the same shape with a
    narrower view cannot be told apart.

    Written without a division, so the database side can ask the same
    question in SQL (``crud/distance_estimate._same_shape``).
    """
    return abs(width * ref_height - ref_width * height) <= SHAPE_TOLERANCE * ref_width * height

# scikit-learn's RANSACRegressor defaults, which Haucke's code relies on.
_RANSAC_TRIALS = 100
_RANSAC_SEED = 42

Fit = tuple[float, float]


def _least_squares_line(x: np.ndarray, y: np.ndarray) -> Fit:
    """Slope and intercept of the least-squares line of y on x."""
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept)


def _r_squared(y: np.ndarray, predicted: np.ndarray) -> float:
    """Share of the variance in ``y`` that ``predicted`` explains."""
    total = float(((y - y.mean()) ** 2).sum())
    return 1.0 - float(((y - predicted) ** 2).sum()) / total if total else 0.0


def ransac_line(x: np.ndarray, y: np.ndarray) -> Fit:
    """
    Robust straight line ``y = slope * x + intercept`` with a positive slope.

    The same procedure as scikit-learn's ``RANSACRegressor`` around a
    ``LinearRegression(positive=True)``, which is what Haucke's code calls:
    draw two samples, take the line through them, count the samples within
    the median absolute deviation of ``y``, keep the line with the most,
    and refit by least squares on its inliers. The draws are seeded, so a
    photo gets the same answer every run.

    Raises ValueError when no draw gives a line with a positive slope.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size < 2:
        raise ValueError("a line needs at least two samples")

    threshold = float(np.median(np.abs(y - np.median(y))))
    rng = np.random.default_rng(_RANSAC_SEED)
    best_inliers: np.ndarray | None = None
    best_count, best_score = 0, -np.inf
    for _ in range(_RANSAC_TRIALS):
        i, j = rng.choice(x.size, size=2, replace=False)
        if x[i] == x[j]:
            continue
        slope = (y[j] - y[i]) / (x[j] - x[i])
        if slope <= 0:
            continue
        predicted = y[i] + slope * (x - x[i])
        inliers = np.abs(y - predicted) <= threshold
        count = int(inliers.sum())
        if count < best_count or count < 2:
            continue
        # A tie on the number of inliers goes to the line that explains
        # them best (R squared), as in scikit-learn.
        score = _r_squared(y[inliers], predicted[inliers])
        if count > best_count or score > best_score:
            best_inliers, best_count, best_score = inliers, count, score

    if best_inliers is None or best_count < 2:
        raise ValueError("no line with a positive slope fits the samples")
    return _least_squares_line(x[best_inliers], y[best_inliers])


def align(
    depth: np.ndarray, reference: np.ndarray, exclude: np.ndarray | None = None
) -> np.ndarray:
    """
    ``depth`` in the units of ``reference``: both are raw depth of the same
    scene, and the line between them is fitted over the pixels where
    ``exclude`` is False.
    """
    keep = slice(None) if exclude is None else ~exclude
    slope, intercept = ransac_line(depth[keep], reference[keep])
    return slope * depth + intercept


def fit_reference(values: np.ndarray, distances: np.ndarray) -> Fit:
    """
    The line from raw depth to one over the distance, by least squares over
    the reference points. ``values`` is the raw depth at each point,
    ``distances`` its known distance in metres.
    """
    values = np.asarray(values, dtype=np.float64)
    distances = np.asarray(distances, dtype=np.float64)
    if values.size < 2:
        raise ValueError("a reference needs at least two points")
    return _least_squares_line(values, 1.0 / distances)


def to_metres(depth: np.ndarray, fit: Fit) -> np.ndarray:
    """Raw depth in reference units to metres, kept between MIN_M and MAX_M."""
    slope, intercept = fit
    inverse = slope * np.asarray(depth, dtype=np.float64) + intercept
    return 1.0 / np.clip(inverse, 1.0 / MAX_M, 1.0 / MIN_M)


def leave_one_out(values: np.ndarray, distances: np.ndarray) -> list[float]:
    """
    Per point, the error in metres (fitted minus known) when it is predicted
    from a fit on all the other points. This is the honest figure for a
    reference: the error at the points themselves is small by construction.
    Needs at least three points.
    """
    values = np.asarray(values, dtype=np.float64)
    distances = np.asarray(distances, dtype=np.float64)
    if values.size < 3:
        raise ValueError("leaving one out needs at least three points")
    errors = []
    for i in range(values.size):
        others = np.arange(values.size) != i
        fit = fit_reference(values[others], distances[others])
        errors.append(float(to_metres(values[i], fit)) - float(distances[i]))
    return errors


def patch_value(depth: np.ndarray, x: float, y: float) -> float:
    """Median raw depth of the 3 by 3 patch around the point at fractions (x, y)."""
    height, width = depth.shape
    row = min(max(int(y * height), 0), height - 1)
    col = min(max(int(x * width), 0), width - 1)
    patch = depth[max(row - 1, 0) : row + 2, max(col - 1, 0) : col + 2]
    return float(np.median(patch))


def box_distance(metres: np.ndarray, bbox: list[float]) -> float | None:
    """
    The distance of what is in ``bbox`` (x, y, width, height as fractions,
    origin top left): the BOX_PERCENTILE of the metres inside it, as a value
    that occurs there. None when the box reads the far limit, where the
    number is the limit and not a measurement, or when it is empty.
    """
    x, y, box_width, box_height = bbox
    if box_width <= 0 or box_height <= 0:
        return None
    # Edges round to the nearest pixel, as in Haucke's code, and a box
    # always covers at least one pixel of the grid.
    height, width = metres.shape
    left = min(max(round(x * width), 0), width - 1)
    top = min(max(round(y * height), 0), height - 1)
    right = min(max(round((x + box_width) * width), left + 1), width)
    bottom = min(max(round((y + box_height) * height), top + 1), height)
    inside = metres[top:bottom, left:right]
    distance = float(np.percentile(inside, BOX_PERCENTILE, method="nearest"))
    return None if distance >= MAX_M else distance


def format_box_distance(distance_m: float) -> str:
    """
    A stored distance as the box label shows it: whole metres, "12 m", and
    "25+ m" at the far limit, which the app stores as MAX_M to mean "MAX_M
    or more". Half a metre rounds up, as JavaScript's ``Math.round`` does,
    not to the even number as Python's ``round`` does. The front end's copy
    is ``formatBoxDistance`` in ``frontend/src/lib/distance-reference.ts``.
    """
    if distance_m >= MAX_M:
        return f"{MAX_M:.0f}+ m"
    return f"{int(distance_m + 0.5)} m"

"""Schemas for dashboard statistics endpoints."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class CaptureDateCoverage(BaseModel):
    """How many of a project's media files have a capture date. Drives
    the "N images have no capture date" warning banner."""

    total: int
    without_date: int


class DashboardOverview(BaseModel):
    total_files: int
    total_observations: int
    total_sequences: int
    total_deployments: int
    total_sites: int
    trap_nights: int
    first_file_date: str | None
    last_file_date: str | None


class SpeciesCount(BaseModel):
    # `species` is the stable scientific-preferring key (used for colour and
    # selection). `common_name` is the parallel common label; the client
    # renders one or the other per the display preference.
    species: str
    common_name: str | None = None
    count: int
    # Distinct taxonomy IDs this row covers, for deep-linking the dashboard
    # bar to the Labels page filtered to these labels (F1). Empty for bars
    # with no taxonomy (e.g. "No taxonomy", or category-only rows).
    label_taxonomy_ids: list[str] = Field(default_factory=list)


class DashboardSummary(BaseModel):
    """Headline figures for the dashboard tiles.

    `events` counts independent events holding an in-scope observation,
    `observations` sums their effective counts (human count, else MaxN),
    the same quantity the map divides by trap nights. `trap_nights` is the
    plain sum, so a project without capture dates reads 0 rather than 1.
    """

    events: int
    observations: int
    trap_nights: int
    sites_with_detections: int


class AttributeCount(BaseModel):
    """One value of sex, life stage or behaviour. `value` None is unknown."""

    value: str | None
    count: int


class Demographics(BaseModel):
    """Observations split by the three cohort attributes. Each list sums
    to `observations`, because a NULL attribute is counted as unknown."""

    observations: int
    sex: list[AttributeCount]
    life_stage: list[AttributeCount]
    behavior: list[AttributeCount]


class AnimalPhoto(BaseModel):
    """One random confident detection for the dashboard photos.

    `captured_date` is the camera's own calendar date, so it needs no
    timezone handling on the wire.
    """

    detection_id: str
    file_id: str
    label: str | None
    category: str
    scientific_name: str | None
    common_name: str | None
    confidence: float
    site_name: str | None
    captured_date: date | None


class HourlyCount(BaseModel):
    hour: int
    count: int


class SunBands(BaseModel):
    """Fractional-hour timestamps for civil twilight + day boundaries.

    Computed server-side via python-astral from the project's averaged
    site lat/lon, its IANA timezone, and a reference date drawn from
    the filter range midpoint. Fed to the Activity pattern chart so
    the frontend can color each hour bar as night / dawn-dusk / day.

    Ordered within one day, so values may leave [0, 24). See
    DEVELOPERS.md, "Sun bands are ordered, not clamped to the clock".
    """

    dawn: float
    sunrise: float
    sunset: float
    dusk: float

    @model_validator(mode="after")
    def _ordered_within_one_day(self) -> "SunBands":
        if not (self.dawn < self.sunrise < self.sunset < self.dusk < self.dawn + 24):
            raise ValueError(f"sun bands out of order: {self}")
        return self


class ActivityPatternResponse(BaseModel):
    hours: list[HourlyCount]
    total_observations: int
    sun_bands: SunBands | None = None
    # Number of deployments in the filtered set that have no site
    # assigned. They are silently excluded from the sun-time
    # computation; the UI renders a banner when this is non-zero.
    deployments_without_site: int = 0


TrendGranularity = Literal["day", "week", "month"]


class DetectionTrendPoint(BaseModel):
    """One period of the Explore trend and the observations in it."""

    period: str  # "2024-01-15", "2024-W03" or "2024-01"
    start: date
    end: date
    count: int


class DetectionTrendResponse(BaseModel):
    """`first_date` and `last_date` bound the periods: the date filter, or
    else the first and last day with an observation. A span of years too
    wide to chart (a corrupt capture year) comes back with those two
    dates and no points."""

    granularity: TrendGranularity
    first_date: date | None
    last_date: date | None
    points: list[DetectionTrendPoint]


class RateSummary(BaseModel):
    """Mean of per-site rates with its spread, per 100 trap nights.

    `n_sites` is how many sites went into it. `mean` is None without a
    site, `sd` and the interval are None with fewer than two.
    """

    n_sites: int
    mean: float | None
    sd: float | None
    ci_low: float | None
    ci_high: float | None


class TrendPeriod(RateSummary):
    period: str  # "2024-W03" or "2024-01"
    start: date
    end: date


class SpeciesRate(RateSummary):
    label: str
    label_taxonomy_id: str | None
    common_name: str
    scientific_name: str


class TrendSeries(BaseModel):
    """One line of the Trend page. `label_taxonomy_id` is None for the
    line that sums every label in scope."""

    label_taxonomy_id: str | None
    periods: list[TrendPeriod]


class RateTrendResponse(BaseModel):
    """`first_date` and `last_date` are the first and last day a camera at
    a site ran in scope, with the same wide-span rule as the trend.
    Without effort, or with a span too wide, there are no series."""

    granularity: TrendGranularity
    first_date: date | None
    last_date: date | None
    series: list[TrendSeries]


class SpeciesRatesResponse(BaseModel):
    """The Species rates page. The dates are as on `RateTrendResponse`."""

    first_date: date | None
    last_date: date | None
    species: list[SpeciesRate]


class ClassCounts(BaseModel):
    """Counts per detector class, by the class's own name, plus the empty
    files. One shape for the dashboard's Files tile (files per class) and
    the deployment and site info sheets (individuals per class).

    Keyed by whatever the detector calls its classes ("animal", "person",
    "fish", "elasmobranch"), largest first, classes with nothing left out.
    It used to be three fixed fields, animal / person / vehicle, which put
    every shark under "animal" and showed "Person 0, Vehicle 0" on
    projects whose detector knows neither.
    """

    classes: dict[str, int]
    empty: int


class LabelProgressRow(BaseModel):
    """Per-class verification progress for the dashboard's scrollable list.

    Counts are at the detection level: each detection has exactly one
    label, so rows partition cleanly. `scientific_name` is read from
    `label_taxonomy.scientific_name` when present, otherwise it falls back
    to the capitalised category for built-in (Person / Vehicle) and
    unclassified (Animal) detections.
    """

    label_taxonomy_id: str | None
    common_name: str
    scientific_name: str
    verified: int
    total: int


class VerificationProgressByLabel(BaseModel):
    rows: list[LabelProgressRow]


class SpeciesObservationCount(BaseModel):
    """One species (or category) and its MaxN sum within a single site.

    `common_name` / `scientific_name` are the two display strings; the
    client renders one per the display preference. `label` is the raw key.
    """

    label: str
    common_name: str
    scientific_name: str
    label_taxonomy_id: str | None
    count: int


class ObservationRateMapFeature(BaseModel):
    """One site plotted on the map.

    A site can have multiple deployments over time. `trap_nights` and
    `observation_count` are summed across the site's deployments;
    `rate_per_100` is the summed count divided by summed nights * 100,
    matching the dashboard's metric. `earliest_start_local` and
    `latest_end_local` describe the full monitoring range across the
    site's contributing deployments, not clipped to the active filter
    window. Sites without a `site_id` (deployments lacking a site
    assignment) are counted via `ObservationRateMapResponse.deployments_without_site`.
    """

    site_id: str
    site_name: str
    latitude: float
    longitude: float
    deployment_count: int
    earliest_start_local: date
    latest_end_local: date | None
    trap_nights: int
    observation_count: int
    rate_per_100: float
    species_breakdown: list[SpeciesObservationCount]


class ObservationRateMapResponse(BaseModel):
    features: list[ObservationRateMapFeature]
    # Number of deployments that otherwise passed the filters but had
    # no camera site assigned. Surfaced so the UI can render a
    # "X deployments without a site" banner.
    deployments_without_site: int = 0


# ---------------------------------------------------------------------------
# Activity overlap (Plots → Activity overlap page)
# ---------------------------------------------------------------------------


SampleSizeWarning = Literal["low_n_30", "low_n_50", "low_n_75"]
DielClass = Literal["diurnal", "nocturnal", "crepuscular", "cathemeral"]
DeltaEstimator = Literal["delta1", "delta4"]
TimeAxis = Literal["clock", "sun"]


class SpeciesActivity(BaseModel):
    """Per-species inputs to the activity-overlap chart.

    `kde_density` is the von Mises KDE evaluated on a 240-point grid
    over [0, 24) hours (matching `ml.activity_analysis.KDE_GRID_SAMPLES`),
    normalized so the integral over the grid is 1.0. The frontend draws
    this as a smooth curve.

    `raw_detection_times` is the underlying sample (decimal hours) used
    for the rug ticks under the curve. Capped at 5000 entries to bound
    payload size on huge datasets — the rug only needs visual density,
    not every single tick.

    `diel_density_by_phase` keys are "day", "night", "twilight" and sum
    to ~1.0. Surfaced so a UI tooltip can show the exact rule that
    produced the diel classification.
    """

    label: str
    n: int
    raw_detection_times: list[float]
    kde_density: list[float]
    diel_class: DielClass
    diel_density_by_phase: dict[str, float]
    sample_size_warning: SampleSizeWarning | None = None
    # Count of observations skipped because their date had no defined
    # sunrise (polar night / day). Always 0 in clock mode.
    dropped_polar: int = 0


class OverlapStat(BaseModel):
    """Pairwise activity overlap coefficient and bootstrap CI.

    Δ = ∫ min(f_a, f_b) dt over [0, 24], where f_a and f_b are the
    species' KDE densities. CI is from a 1000-rep percentile bootstrap.
    `delta_estimator` is the conventional Ridout & Linkie 2009 label
    (delta4 above min-N=50, delta1 below) — the underlying KDE method
    is the same for both, the label tells the reader which name to cite.
    """

    delta_estimator: DeltaEstimator
    delta: float
    ci_low: float
    ci_high: float
    bootstrap_reps: int
    min_n: int


class ActivityOverlapResponse(BaseModel):
    """Full payload for the Plots → Activity overlap page.

    `species_b` is None when the user has only picked one species; the
    chart still renders one curve in that case. `overlap` is None
    whenever we don't have two non-empty species to compare.

    `project_timezone` and `independence_interval_seconds` are
    read-only echoes of the two project settings that the user needs
    to know when reading the chart (x-axis interpretation and event
    grouping). The frontend surfaces them in the footer.
    """

    species_a: SpeciesActivity
    species_b: SpeciesActivity | None
    overlap: OverlapStat | None
    sun_bands: SunBands | None
    # Reference date the clock-mode `sun_bands` were computed for
    # (the midpoint of the filter range by default). Echoed so the
    # chart can caption the bands with the day they represent. Null
    # when sun_bands is null.
    sun_bands_reference_date: date | None = None
    # Mean dawn / sunrise / sunset / dusk across every observation's
    # date. Populated only in sun-time mode; the chart uses it to paint
    # twilight bands at the anchor positions.
    anchor_sun_bands: SunBands | None = None
    # Axis convention of the returned KDE: "clock" = raw wall-clock
    # hour, "sun" = Vazquez-anchored sun time.
    time_axis: TimeAxis = "clock"
    project_timezone: str
    independence_interval_seconds: int
    # Number of deployments in the filtered set that have no site
    # assigned. They are silently excluded from sun-time averaging;
    # the UI renders a banner when this is non-zero and sun mode is
    # active.
    deployments_without_site: int = 0

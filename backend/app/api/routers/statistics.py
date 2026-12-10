"""Statistics router for dashboard analytics."""

from datetime import date
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.api.crud import performance as performance_crud
from app.api.crud import rate_trend as rate_trend_crud
from app.api.crud import statistics as stats_crud
from app.api.crud import timeline as timeline_crud
from app.api.schemas.performance import PerformanceResponse
from app.api.schemas.statistics import (
    ActivityOverlapResponse,
    ActivityPatternResponse,
    AnimalPhoto,
    CaptureDateCoverage,
    ClassCounts,
    DashboardOverview,
    DashboardSummary,
    Demographics,
    DetectionTrendResponse,
    ObservationRateMapResponse,
    RateTrendResponse,
    SpeciesCount,
    SpeciesRatesResponse,
    VerificationProgressByLabel,
)
from app.api.schemas.timeline import TimelineResponse
from app.db.base import get_db

router = APIRouter(prefix="/api/statistics", tags=["statistics"])


def _parse_site_ids(site_ids: str | None) -> list[str] | None:
    """Split comma-separated site IDs into a list, or return None."""
    if not site_ids:
        return None
    return [s.strip() for s in site_ids.split(",") if s.strip()]


def _parse_taxon_ids(label_taxonomy_ids: str | None) -> list[str] | None:
    """The dashboard label filter: absent means every label, a list narrows.

    A param that is present but holds no ids is refused rather than read
    as "all": a taxon whose ids resolved to nothing must never widen
    every card to the whole project without anyone noticing.
    """
    if label_taxonomy_ids is None:
        return None
    ids = _parse_site_ids(label_taxonomy_ids)
    if not ids:
        raise HTTPException(
            status_code=422,
            detail="label_taxonomy_ids is present but holds no ids",
        )
    return ids


def _valid_date(value: str | None, field: str) -> str | None:
    """Validate an ISO date query param, keeping its string form.

    The CRUD layer parses these with datetime.fromisoformat, so a
    malformed value must be rejected here with a 422 rather than
    surfacing as a 500 mid-query.
    """
    _parse_date(value, field)
    return value


@router.get("/overview", response_model=DashboardOverview)
def overview(
    project_id: str = Query(...),
    site_ids: str | None = Query(None),
    date_from: str | None = Query(None),
    date_to: str | None = Query(None),
    db: Session = Depends(get_db),
) -> DashboardOverview:
    return stats_crud.get_dashboard_overview(
        db, project_id, _parse_site_ids(site_ids),
        _valid_date(date_from, "date_from"), _valid_date(date_to, "date_to"),
    )


@router.get("/capture-date-coverage", response_model=CaptureDateCoverage)
def capture_date_coverage(
    project_id: str = Query(...),
    db: Session = Depends(get_db),
) -> CaptureDateCoverage:
    total, without_date = stats_crud.get_capture_date_coverage(db, project_id)
    return CaptureDateCoverage(total=total, without_date=without_date)


@router.get("/species", response_model=list[SpeciesCount])
def species_distribution(
    project_id: str = Query(...),
    site_ids: str | None = Query(None),
    date_from: str | None = Query(None),
    date_to: str | None = Query(None),
    taxonomic_rank: str | None = Query(None),
    count_mode: str = Query("events"),
    wildlife_only: bool = Query(False),
    db: Session = Depends(get_db),
) -> list[SpeciesCount]:
    # Returns every observed species. The dashboard bars trim to the top
    # 10 client-side; the Explore and activity overlap pickers list them all.
    return stats_crud.get_species_distribution(
        db, project_id, _parse_site_ids(site_ids),
        _valid_date(date_from, "date_from"), _valid_date(date_to, "date_to"),
        taxonomic_rank, count_mode, wildlife_only,
    )


@router.get("/activity-pattern", response_model=ActivityPatternResponse)
def activity_pattern(
    project_id: str = Query(...),
    label_taxonomy_ids: str | None = Query(None),
    site_ids: str | None = Query(None),
    date_from: str | None = Query(None),
    date_to: str | None = Query(None),
    db: Session = Depends(get_db),
) -> ActivityPatternResponse:
    return stats_crud.get_activity_pattern(
        db, project_id, _parse_taxon_ids(label_taxonomy_ids),
        _parse_site_ids(site_ids),
        _valid_date(date_from, "date_from"), _valid_date(date_to, "date_to"),
    )


@router.get("/activity-overlap", response_model=ActivityOverlapResponse)
def activity_overlap(
    project_id: str = Query(..., description="Project ID"),
    species_a: str = Query(..., description="Display name of the first species"),
    species_b: str | None = Query(
        None,
        description="Display name of the second species. Omit for single-species mode.",
    ),
    site_ids: str | None = Query(None, description="Comma-separated site IDs"),
    date_from: str | None = Query(None, description="ISO date (YYYY-MM-DD)"),
    date_to: str | None = Query(None, description="ISO date (YYYY-MM-DD)"),
    taxonomic_rank: str | None = Query(
        None,
        description=(
            "Taxonomic rank for label resolution "
            "(raw|all|species|genus|family|order|class)"
        ),
    ),
    time_axis: Literal["clock", "sun"] = Query(
        "clock",
        description=(
            "clock = raw wall-clock hour; sun = Vazquez 2019 double-anchored "
            "transform using per-date sunrise / sunset from the project's "
            "timezone. Degrades to clock when no site coordinates exist."
        ),
    ),
    db: Session = Depends(get_db),
) -> ActivityOverlapResponse:
    """
    Activity overlap payload for the Plots → Activity overlap page.

    Backs a 1-or-2 species comparison with KDE curves, sun bands, diel
    classification, and (when both species have data) the Ridout &
    Linkie overlap coefficient \u0394 with a bootstrap CI.
    """
    return stats_crud.get_activity_overlap(
        db,
        project_id,
        species_a,
        species_b,
        _parse_site_ids(site_ids),
        _valid_date(date_from, "date_from"),
        _valid_date(date_to, "date_to"),
        taxonomic_rank,
        time_axis,
    )


@router.get("/detection-trend", response_model=DetectionTrendResponse)
def detection_trend(
    project_id: str = Query(...),
    label_taxonomy_ids: str | None = Query(None),
    site_ids: str | None = Query(None),
    date_from: str | None = Query(None),
    date_to: str | None = Query(None),
    granularity: Literal["day", "week", "month"] | None = Query(None),
    db: Session = Depends(get_db),
) -> DetectionTrendResponse:
    """The Explore trend. Without `granularity` the span decides."""
    return rate_trend_crud.get_detection_trend(
        db, project_id, _parse_taxon_ids(label_taxonomy_ids),
        _parse_site_ids(site_ids),
        _valid_date(date_from, "date_from"), _valid_date(date_to, "date_to"),
        granularity,
    )


@router.get("/rate-trend", response_model=RateTrendResponse)
def rate_trend(
    project_id: str = Query(...),
    label_taxonomy_ids: str | None = Query(None),
    site_ids: str | None = Query(None),
    date_from: str | None = Query(None),
    date_to: str | None = Query(None),
    granularity: Literal["week", "month"] | None = Query(None),
    per_species: bool = Query(False),
    db: Session = Depends(get_db),
) -> RateTrendResponse:
    """The Trend page: the mean of site rates per week or month, as one
    line for the picked labels summed or one line per label.
    A day is not offered: across sites it is mostly zeros."""
    taxon_ids = _parse_taxon_ids(label_taxonomy_ids)
    limit = rate_trend_crud.MAX_SPECIES_LINES
    if per_species and not 1 <= len(taxon_ids or []) <= limit:
        raise HTTPException(
            status_code=422,
            detail=f"A line per species needs 1 to {limit} labels",
        )
    return rate_trend_crud.get_rate_trend(
        db, project_id, taxon_ids,
        _parse_site_ids(site_ids),
        _valid_date(date_from, "date_from"), _valid_date(date_to, "date_to"),
        granularity, per_species,
    )


@router.get("/species-rates", response_model=SpeciesRatesResponse)
def species_rates(
    project_id: str = Query(...),
    label_taxonomy_ids: str | None = Query(None),
    site_ids: str | None = Query(None),
    date_from: str | None = Query(None),
    date_to: str | None = Query(None),
    db: Session = Depends(get_db),
) -> SpeciesRatesResponse:
    """The Species rates page: the mean of site rates per label."""
    return rate_trend_crud.get_species_rates(
        db, project_id, _parse_taxon_ids(label_taxonomy_ids),
        _parse_site_ids(site_ids),
        _valid_date(date_from, "date_from"), _valid_date(date_to, "date_to"),
    )


@router.get("/summary", response_model=DashboardSummary)
def dashboard_summary(
    project_id: str = Query(...),
    label_taxonomy_ids: str | None = Query(None),
    site_ids: str | None = Query(None),
    date_from: str | None = Query(None),
    date_to: str | None = Query(None),
    db: Session = Depends(get_db),
) -> DashboardSummary:
    """Headline figures for the dashboard tiles."""
    return stats_crud.get_dashboard_summary(
        db, project_id, _parse_taxon_ids(label_taxonomy_ids),
        _parse_site_ids(site_ids),
        _valid_date(date_from, "date_from"), _valid_date(date_to, "date_to"),
    )


@router.get("/demographics", response_model=Demographics)
def demographics(
    project_id: str = Query(...),
    label_taxonomy_ids: str | None = Query(None),
    site_ids: str | None = Query(None),
    date_from: str | None = Query(None),
    date_to: str | None = Query(None),
    db: Session = Depends(get_db),
) -> Demographics:
    """Observations split by sex, life stage and behaviour."""
    return stats_crud.get_demographics(
        db, project_id, _parse_taxon_ids(label_taxonomy_ids),
        _parse_site_ids(site_ids),
        _valid_date(date_from, "date_from"), _valid_date(date_to, "date_to"),
    )


@router.get("/animal-photos", response_model=list[AnimalPhoto])
def animal_photos(
    project_id: str = Query(...),
    limit: int = Query(..., ge=1, le=12),
    label_taxonomy_ids: str | None = Query(None),
    site_ids: str | None = Query(None),
    date_from: str | None = Query(None),
    date_to: str | None = Query(None),
    wildlife_only: bool = Query(False),
    min_box_px: int | None = Query(None, ge=1),
    db: Session = Depends(get_db),
) -> list[AnimalPhoto]:
    """Random confident detections for the dashboard photos."""
    return stats_crud.get_animal_photos(
        db, project_id, limit, _parse_taxon_ids(label_taxonomy_ids),
        _parse_site_ids(site_ids),
        _valid_date(date_from, "date_from"), _valid_date(date_to, "date_to"),
        wildlife_only, min_box_px,
    )


@router.get("/categories", response_model=ClassCounts)
def categories(
    project_id: str = Query(...),
    site_ids: str | None = Query(None),
    date_from: str | None = Query(None),
    date_to: str | None = Query(None),
    db: Session = Depends(get_db),
) -> ClassCounts:
    return stats_crud.get_detection_categories(
        db, project_id, _parse_site_ids(site_ids),
        _valid_date(date_from, "date_from"), _valid_date(date_to, "date_to"),
    )


@router.get(
    "/verification-progress-by-label",
    response_model=VerificationProgressByLabel,
)
def verification_progress_by_label(
    project_id: str = Query(...),
    site_ids: str | None = Query(None),
    date_from: str | None = Query(None),
    date_to: str | None = Query(None),
    db: Session = Depends(get_db),
) -> VerificationProgressByLabel:
    return stats_crud.get_verification_progress_by_label(
        db, project_id, _parse_site_ids(site_ids),
        _valid_date(date_from, "date_from"), _valid_date(date_to, "date_to"),
    )


@router.get("/observation-rate-map", response_model=ObservationRateMapResponse)
def observation_rate_map(
    project_id: str = Query(...),
    site_ids: str | None = Query(None),
    date_from: str | None = Query(None),
    date_to: str | None = Query(None),
    label_taxonomy_ids: str | None = Query(None),
    db: Session = Depends(get_db),
) -> ObservationRateMapResponse:
    """Per-site observation rate features for the Map page."""
    return stats_crud.get_observation_rate_map(
        db,
        project_id,
        _parse_site_ids(site_ids),
        _valid_date(date_from, "date_from"),
        _valid_date(date_to, "date_to"),
        _parse_site_ids(label_taxonomy_ids),
    )


@router.get("/timeline", response_model=TimelineResponse)
def deployment_timeline(
    project_id: str = Query(...),
    site_ids: str | None = Query(None),
    date_from: str | None = Query(None),
    date_to: str | None = Query(None),
    heatmap: bool = Query(
        True, description="Include the per-site daily file counts"
    ),
    db: Session = Depends(get_db),
) -> TimelineResponse:
    """Deployment timeline payload for the Insights → Deployment timeline page."""
    return timeline_crud.get_deployment_timeline(
        db,
        project_id,
        site_ids=_parse_site_ids(site_ids),
        date_from=_parse_date(date_from, "date_from"),
        date_to=_parse_date(date_to, "date_to"),
        include_heatmap=heatmap,
    )


def _parse_date(value: str | None, field: str) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError as err:
        raise HTTPException(
            status_code=422, detail=f"Invalid ISO date for {field}: {value}",
        ) from err


def _parse_top_n(value: str) -> int | None:
    if value == "all":
        return None
    try:
        n = int(value)
    except ValueError as err:
        raise HTTPException(
            status_code=422, detail=f"Invalid top_n: {value}",
        ) from err
    if n <= 0:
        raise HTTPException(status_code=422, detail="top_n must be positive")
    return n


@router.get("/performance", response_model=PerformanceResponse)
def classification_performance(
    project_id: str = Query(...),
    site_ids: str | None = Query(None),
    taxonomic_rank: Literal[
        "all", "class", "order", "family", "genus", "species"
    ] = Query("all"),
    top_n: str = Query("20", description="Integer or the literal 'all'"),
    db: Session = Depends(get_db),
) -> PerformanceResponse:
    """Confusion matrix + per-class metrics for verified detections."""
    try:
        return performance_crud.get_classification_performance(
            db,
            project_id,
            site_ids=_parse_site_ids(site_ids),
            taxonomic_rank=taxonomic_rank,
            top_n=_parse_top_n(top_n),
        )
    except ValueError as err:
        raise HTTPException(status_code=404, detail=str(err)) from err

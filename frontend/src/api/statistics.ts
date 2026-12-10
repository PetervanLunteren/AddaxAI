/**
 * Statistics API endpoints.
 *
 * Following DEVELOPERS.md principles:
 * - Type hints everywhere
 * - Explicit operations
 */

import { api } from "../lib/api-client";
import type { ClassCounts } from "./types";

// --- Response types (matching backend schemas) ---

export interface DashboardOverview {
  total_files: number;
  total_observations: number;
  total_sequences: number;
  total_deployments: number;
  total_sites: number;
  trap_nights: number;
  first_file_date: string | null;
  last_file_date: string | null;
}

export interface CaptureDateCoverage {
  total: number;
  without_date: number;
}

export interface SpeciesCount {
  /** Stable scientific-preferring key (used for colour and selection). */
  species: string;
  common_name: string | null;
  count: number;
  /** Distinct taxonomy IDs this row covers: a dashboard bar opens Explore
   *  filtered to them. Empty for rows with no taxonomy, which therefore
   *  cannot be picked. */
  label_taxonomy_ids: string[];
}

/** Headline figures for the dashboard tiles. */
export interface DashboardSummary {
  events: number;
  /** Sum of effective counts (human count, else MaxN). */
  observations: number;
  /** Plain sum; 0 when no file has a capture date. */
  trap_nights: number;
  sites_with_detections: number;
}

/** One value of sex, life stage or behaviour. `value` null is unknown. */
export interface AttributeCount {
  value: string | null;
  count: number;
}

export interface Demographics {
  observations: number;
  sex: AttributeCount[];
  life_stage: AttributeCount[];
  behavior: AttributeCount[];
}

/** A random confident detection for the dashboard photos. */
export interface AnimalPhoto {
  detection_id: string;
  file_id: string;
  label: string | null;
  category: string;
  scientific_name: string | null;
  common_name: string | null;
  confidence: number;
  site_name: string | null;
  /** Camera calendar date, YYYY-MM-DD. */
  captured_date: string | null;
}

/**
 * What a dashboard card is looking at. `labelTaxonomyIds` undefined means
 * every label, like every label filter in the app; a list narrows it. An
 * empty array is a bug and the backend answers 422 rather than widening
 * to everything.
 */
export interface DashboardScope {
  labelTaxonomyIds?: string[];
  siteIds?: string[];
  dateFrom?: string;
  dateTo?: string;
}

export interface HourlyCount {
  hour: number;
  count: number;
}

/** Values may leave [0, 24); test membership with `inSunBand` (lib/sun-bands.ts). */
export interface SunBands {
  /** Fractional hour when civil twilight starts. */
  dawn: number;
  /** Fractional hour when the sun clears the horizon. */
  sunrise: number;
  /** Fractional hour when the sun drops below the horizon. */
  sunset: number;
  /** Fractional hour when civil twilight ends. */
  dusk: number;
}

export interface ActivityPatternResponse {
  hours: HourlyCount[];
  total_observations: number;
  /** Null when the project has no sites or astral can't compute. */
  sun_bands: SunBands | null;
  /** Deployments in the filtered set that have no camera site assigned.
   * They are silently excluded from sun-band averaging; the UI
   * surfaces a banner when this is non-zero. */
  deployments_without_site: number;
}

export type TrendGranularity = "day" | "week" | "month";
/** The Trend page's period sizes: a day across sites is mostly zeros. */
export type TrendPeriodSize = Exclude<TrendGranularity, "day">;

/** One period of the Explore trend and the observations in it. */
export interface DetectionTrendPoint {
  /** "2024-01-15", "2024-W03" or "2024-01". */
  period: string;
  start: string;
  end: string;
  count: number;
}

/**
 * `first_date` and `last_date` bound the periods: the date filter, or else
 * the first and last day with an observation. A span of years too wide to
 * chart comes back with those two dates and no points (lib/date-span.ts).
 */
export interface DetectionTrendResponse {
  granularity: TrendGranularity;
  first_date: string | null;
  last_date: string | null;
  points: DetectionTrendPoint[];
}

/**
 * Mean of per-site rates with its spread, per 100 trap nights. `mean` is
 * null without a site; `sd` and the interval are null with fewer than two.
 */
export interface RateSummary {
  n_sites: number;
  mean: number | null;
  sd: number | null;
  ci_low: number | null;
  ci_high: number | null;
}

export interface TrendPeriod extends RateSummary {
  period: string;
  start: string;
  end: string;
}

export interface SpeciesRate extends RateSummary {
  label: string;
  label_taxonomy_id: string | null;
  common_name: string;
  scientific_name: string;
}

/** One line of the Trend page. `label_taxonomy_id` is null for the line
 *  that sums every label in scope. */
export interface TrendSeries {
  label_taxonomy_id: string | null;
  periods: TrendPeriod[];
}

/** Without effort, or with a span too wide to chart, there are no series. */
export interface RateTrendResponse {
  granularity: TrendGranularity;
  first_date: string | null;
  last_date: string | null;
  series: TrendSeries[];
}

/** The Species rates page. The dates are as on `RateTrendResponse`. */
export interface SpeciesRatesResponse {
  first_date: string | null;
  last_date: string | null;
  species: SpeciesRate[];
}

export interface LabelProgressRow {
  label_taxonomy_id: string | null;
  common_name: string;
  scientific_name: string;
  verified: number;
  total: number;
}

export interface VerificationProgressByLabel {
  rows: LabelProgressRow[];
}

export interface SpeciesObservationCount {
  label: string;
  common_name: string;
  scientific_name: string;
  label_taxonomy_id: string | null;
  count: number;
}

export interface ObservationRateMapFeature {
  site_id: string;
  site_name: string;
  latitude: number;
  longitude: number;
  /** Number of deployments that contribute to this site feature. */
  deployment_count: number;
  /** Min start_date across the site's contributing deployments. */
  earliest_start_local: string;
  /** Max end_date across the site's contributing deployments, or null
   * if no contributing deployment has an end date set (defensive). */
  latest_end_local: string | null;
  /** Summed trap nights across the site's deployments, clipped to the
   * active date filter window. */
  trap_nights: number;
  /** Summed MaxN observations across the site's deployments. */
  observation_count: number;
  rate_per_100: number;
  species_breakdown: SpeciesObservationCount[];
}

export interface ObservationRateMapResponse {
  features: ObservationRateMapFeature[];
  /** Deployments that passed the filter but have no site (and thus no
   * lat/lon). Surfaces in the map page as a banner. */
  deployments_without_site: number;
}

export interface ObservationRateMapFilters {
  siteIds?: string[];
  dateFrom?: string;
  dateTo?: string;
  labelTaxonomyIds?: string[];
}

// --- Activity overlap (Plots → Activity overlap page) ---

export type DielClass =
  | "diurnal"
  | "nocturnal"
  | "crepuscular"
  | "cathemeral";

export type DeltaEstimator = "delta1" | "delta4";

export type SampleSizeWarning = "low_n_30" | "low_n_50" | "low_n_75";

export type TimeAxis = "clock" | "sun";

export interface SpeciesActivity {
  label: string;
  n: number;
  /** Decimal hours [0..24) for the rug ticks under the curve. Capped at 5000. */
  raw_detection_times: number[];
  /** 240-point von Mises KDE over [0..24), normalized to integrate to 1. */
  kde_density: number[];
  diel_class: DielClass;
  /** {"day": number, "night": number, "twilight": number} summing to ~1. */
  diel_density_by_phase: Record<string, number>;
  sample_size_warning: SampleSizeWarning | null;
  /** Observations skipped because their date had no defined sunrise (polar). */
  dropped_polar: number;
}

export interface OverlapStat {
  delta_estimator: DeltaEstimator;
  delta: number;
  ci_low: number;
  ci_high: number;
  bootstrap_reps: number;
  min_n: number;
}

export interface ActivityOverlapResponse {
  species_a: SpeciesActivity;
  species_b: SpeciesActivity | null;
  overlap: OverlapStat | null;
  /** Single-reference clock-time bands (midpoint date, project avg lat/lon). */
  sun_bands: SunBands | null;
  /** ISO date (YYYY-MM-DD) the clock-mode bands were computed for. Null when sun_bands is null. */
  sun_bands_reference_date: string | null;
  /** Mean-anchored dawn/sunrise/sunset/dusk across observations. Non-null only in sun mode. */
  anchor_sun_bands: SunBands | null;
  /** The axis the returned KDE is in. May differ from the requested axis when
   * sun mode was not possible (no site coordinates, all-polar dataset) and
   * the backend silently downgraded to clock. */
  time_axis: TimeAxis;
  /** IANA timezone the project's camera clocks are set to. */
  project_timezone: string;
  independence_interval_seconds: number;
  /** Deployments in the filtered set that have no camera site assigned.
   * They are silently excluded from sun-band averaging; the UI
   * surfaces a banner in sun mode when this is non-zero. */
  deployments_without_site: number;
}

export interface ActivityOverlapFilters {
  speciesA: string;
  speciesB?: string;
  siteIds?: string[];
  dateFrom?: string;
  dateTo?: string;
  taxonomicRank?: string;
  timeAxis?: TimeAxis;
}

// --- Shared helpers ---

/**
 * Build query string with project_id and optional filter params.
 * Only includes params that are actually provided.
 */
function buildParams(
  projectId: string,
  options?: { siteIds?: string; dateFrom?: string; dateTo?: string; taxonomicRank?: string }
): string {
  const params = new URLSearchParams();
  params.set("project_id", projectId);

  if (options?.siteIds) params.set("site_ids", options.siteIds);
  if (options?.dateFrom) params.set("date_from", options.dateFrom);
  if (options?.dateTo) params.set("date_to", options.dateTo);
  if (options?.taxonomicRank) params.set("taxonomic_rank", options.taxonomicRank);

  return params.toString();
}

function scopeParams(projectId: string, scope?: DashboardScope): URLSearchParams {
  const params = new URLSearchParams();
  params.set("project_id", projectId);
  if (scope?.labelTaxonomyIds !== undefined) {
    params.set("label_taxonomy_ids", scope.labelTaxonomyIds.join(","));
  }
  if (scope?.siteIds?.length) params.set("site_ids", scope.siteIds.join(","));
  if (scope?.dateFrom) params.set("date_from", scope.dateFrom);
  if (scope?.dateTo) params.set("date_to", scope.dateTo);
  return params;
}

function trendParams(
  projectId: string,
  scope: DashboardScope,
  granularity?: TrendGranularity,
): URLSearchParams {
  const params = scopeParams(projectId, scope);
  if (granularity) params.set("granularity", granularity);
  return params;
}

// --- API client ---

export const statisticsApi = {
  /**
   * Dashboard overview counts (files, detections, sequences, etc.)
   */
  getOverview: (projectId: string, siteIds?: string, dateFrom?: string, dateTo?: string) => {
    const query = buildParams(projectId, { siteIds, dateFrom, dateTo });
    return api.get<DashboardOverview>(`/api/statistics/overview?${query}`);
  },

  /** Media-file count + how many have no capture date (warning banner). */
  getCaptureDateCoverage: (projectId: string) => {
    const query = buildParams(projectId, {});
    return api.get<CaptureDateCoverage>(
      `/api/statistics/capture-date-coverage?${query}`,
    );
  },

  /**
   * Species distribution (species name + detection count)
   */
  getSpeciesDistribution: (projectId: string, siteIds?: string, dateFrom?: string, dateTo?: string, taxonomicRank?: string, countMode?: string, wildlifeOnly?: boolean) => {
    const query = buildParams(projectId, { siteIds, dateFrom, dateTo, taxonomicRank });
    const modeParam = countMode ? `&count_mode=${countMode}` : "";
    // wildlife_only drops person/vehicle categories and non-wildlife
    // labels (blank, bait, human, ...); the dashboard's wildlife chart
    // uses it, the activity overlap picker keeps the full list.
    const wildlifeParam = wildlifeOnly ? "&wildlife_only=true" : "";
    // Returns every matching species; the dashboard bars slice to 10 client-side.
    return api.get<SpeciesCount[]>(`/api/statistics/species?${query}${modeParam}${wildlifeParam}`);
  },

  /** Hourly observations for the activity clock. */
  getActivityPattern: (projectId: string, scope: DashboardScope) =>
    api.get<ActivityPatternResponse>(
      `/api/statistics/activity-pattern?${scopeParams(projectId, scope)}`,
    ),

  /** Observations per period for the Explore trend. Without a
   *  granularity the backend picks one from the span. */
  getDetectionTrend: (
    projectId: string,
    scope: DashboardScope,
    granularity?: TrendGranularity,
  ) =>
    api.get<DetectionTrendResponse>(
      `/api/statistics/detection-trend?${trendParams(projectId, scope, granularity)}`,
    ),

  /** The Trend page: mean site rate per week or month, as one line for
   *  the labels in scope summed or, with `perSpecies`, one per label. */
  getRateTrend: (
    projectId: string,
    scope: DashboardScope,
    granularity?: TrendPeriodSize,
    perSpecies = false,
  ) => {
    const params = trendParams(projectId, scope, granularity);
    if (perSpecies) params.set("per_species", "true");
    return api.get<RateTrendResponse>(`/api/statistics/rate-trend?${params}`);
  },

  /** The Species rates page: mean site rate per species. */
  getSpeciesRates: (projectId: string, scope: DashboardScope) =>
    api.get<SpeciesRatesResponse>(
      `/api/statistics/species-rates?${scopeParams(projectId, scope)}`,
    ),

  /** Events, observations, trap nights and sites for the dashboard tiles. */
  getDashboardSummary: (projectId: string, scope?: DashboardScope) =>
    api.get<DashboardSummary>(
      `/api/statistics/summary?${scopeParams(projectId, scope)}`,
    ),

  /** Observations split by sex, life stage and behaviour. */
  getDemographics: (projectId: string, scope: DashboardScope) =>
    api.get<Demographics>(
      `/api/statistics/demographics?${scopeParams(projectId, scope)}`,
    ),

  /** Random confident detections, a fresh pick per request. `wildlifeOnly`
   *  for the Overview's "Gracious random animal". */
  getAnimalPhotos: (
    projectId: string,
    limit: number,
    scope?: DashboardScope,
    wildlifeOnly = false,
    minBoxPx?: number,
  ) => {
    const params = scopeParams(projectId, scope);
    params.set("limit", String(limit));
    if (wildlifeOnly) params.set("wildlife_only", "true");
    if (minBoxPx !== undefined) params.set("min_box_px", String(minBoxPx));
    return api.get<AnimalPhoto[]>(`/api/statistics/animal-photos?${params}`);
  },

  /**
   * Detection category breakdown (animal, person, vehicle, empty)
   */
  getDetectionCategories: (projectId: string, siteIds?: string, dateFrom?: string, dateTo?: string) => {
    const query = buildParams(projectId, { siteIds, dateFrom, dateTo });
    return api.get<ClassCounts>(`/api/statistics/categories?${query}`);
  },

  /**
  /**
   * Per-class verification progress. Each row is one label; counts are
   * verified / total detections that pass the project floor (with the
   * verified-override). Sorted by total descending. Excludes the
   * "false detection" label.
   */
  getVerificationProgressByLabel: (projectId: string, siteIds?: string, dateFrom?: string, dateTo?: string) => {
    const query = buildParams(projectId, { siteIds, dateFrom, dateTo });
    return api.get<VerificationProgressByLabel>(
      `/api/statistics/verification-progress-by-label?${query}`,
    );
  },

  /**
   * Per-site observation rate features for the Map page. Each feature
   * aggregates across the site's contributing deployments.
   * Rate = observations / trap nights * 100, where observations is
   * sum(SequenceObservation.max_n) per sequence.
   */
  getObservationRateMap: (
    projectId: string,
    filters?: ObservationRateMapFilters
  ) => {
    const params = new URLSearchParams();
    params.set("project_id", projectId);
    if (filters?.siteIds?.length) {
      params.set("site_ids", filters.siteIds.join(","));
    }
    if (filters?.dateFrom) params.set("date_from", filters.dateFrom);
    if (filters?.dateTo) params.set("date_to", filters.dateTo);
    if (filters?.labelTaxonomyIds?.length) {
      params.set("label_taxonomy_ids", filters.labelTaxonomyIds.join(","));
    }
    return api.get<ObservationRateMapResponse>(
      `/api/statistics/observation-rate-map?${params.toString()}`
    );
  },

  /**
   * Activity overlap payload for the Plots → Activity overlap page.
   * Returns 1- or 2-species KDE curves, sun bands, diel classification,
   * and the Ridout & Linkie overlap coefficient Δ with bootstrap CI
   * (when both species have data).
   */
  getActivityOverlap: (
    projectId: string,
    filters: ActivityOverlapFilters
  ) => {
    const params = new URLSearchParams();
    params.set("project_id", projectId);
    params.set("species_a", filters.speciesA);
    if (filters.speciesB) params.set("species_b", filters.speciesB);
    if (filters.siteIds?.length) {
      params.set("site_ids", filters.siteIds.join(","));
    }
    if (filters.dateFrom) params.set("date_from", filters.dateFrom);
    if (filters.dateTo) params.set("date_to", filters.dateTo);
    if (filters.taxonomicRank) params.set("taxonomic_rank", filters.taxonomicRank);
    if (filters.timeAxis) params.set("time_axis", filters.timeAxis);
    return api.get<ActivityOverlapResponse>(
      `/api/statistics/activity-overlap?${params.toString()}`
    );
  },
};

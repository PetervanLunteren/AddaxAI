/**
 * Deployment timeline chart — row-per-site Gantt + concurrent-cameras strip.
 *
 * One `<svg>` hosts three regions stacked vertically:
 *   - Top: x-axis with month / year ticks.
 *   - Below it: step-function area chart of concurrent active cameras.
 *     It sits above the Gantt so the survey-wide summary stays visible
 *     however many site rows follow.
 *   - Bottom: one row per site, drawn in one of two view modes.
 *
 * Bars mode answers *when* a site was monitored: one bar per trap-night
 * interval, each on its own track when subfolders ran in parallel, joined
 * back to the row spine by L-shaped connectors.
 *
 * Heatmap mode answers *how much* it captured: the row collapses to a
 * single strip of coloured cells over a faint band marking the
 * deployment's configured period. A cell is one day, growing to a week or
 * four weeks when the range is long or the project has many rows (see
 * `chooseBinDays`). Tracks carry no information here since the cells
 * already pool every camera at the site, so the row is one track tall and
 * the spine and connectors are not drawn.
 *
 * Dates arrive as `YYYY-MM-DD` strings. They are parsed via
 * `Date.UTC(...)` to stay tz-agnostic (same reasoning as frontend/src/lib/datetime.ts).
 */

import { t } from "i18next";
import { useCallback, useMemo, useState } from "react";
import { formatNumber } from "../../lib/numbers";
import { formatLocale } from "../../lib/locale";
import { useNavigate } from "react-router-dom";
import { Loader2 } from "lucide-react";

import type {
  HeatmapPoint,
  TimelineDeployment,
  TimelineResponse,
  TimelineSite,
  TrapNightInterval,
} from "../../api/timeline";
import { NO_SITE_SENTINEL } from "../../lib/filter-url";
import {
  calculateRateDomain,
  getRateColor,
  type RateScaleDomain,
} from "../../lib/heat-color-scale";

const BAR_FILL = "var(--primary-ink)";
// eslint-disable-next-line no-restricted-syntax -- a CSS colour
const CONCURRENT_FILL = "color-mix(in srgb, var(--primary-ink) 18%, transparent)";
const CONCURRENT_STROKE = "var(--primary-ink)";
const GRID_STROKE = "var(--chart-grid)";
const CONNECTOR_STROKE = "hsl(var(--muted-foreground) / 0.55)";

type Density = "normal" | "compact";
type ViewMode = "bars" | "heatmap";

/** Faint band behind the heatmap cells marking the configured deployment
 *  period, so a stretch with no cells reads as "deployed, captured
 *  nothing" rather than "no camera here". */
// eslint-disable-next-line no-restricted-syntax -- a CSS colour
const HEATMAP_WINDOW_FILL = "color-mix(in srgb, var(--primary-ink) 8%, transparent)";

/** Cell bin sizes in days, smallest first. */
const BIN_DAYS = [1, 7, 28];

/** Above this many visible days a single day is sub-pixel on a normal
 *  screen, so cells bin to whole ISO weeks to stay readable. */
const WEEKLY_BIN_DAY_THRESHOLD = 365;

/** Cap on cells drawn across every row. Each cell is an SVG rect plus a
 *  title, so a large project multiplies quickly: 200 sites over four years
 *  reached 39,600 cells and 80,000 DOM nodes, which took seconds to draw
 *  and left the page unresponsive. Coarsening the bin keeps the shape of
 *  the data while bounding the node count. */
const CELL_BUDGET = 12000;

/** Monday 5 Jan 1970, the anchor every bin is aligned to. Keeps 7-day bins
 *  on ISO Mondays and larger bins on whole weeks. */
const BIN_EPOCH = Date.UTC(1970, 0, 5);

interface DensityConfig {
  /** Height per track (one parallel subfolder = one track).
   *  Clean deployments use exactly one track per site row. */
  trackHeight: number;
  /** Vertical gap between site rows (not between tracks inside a row). */
  rowGap: number;
  barHeight: number;
  labelWidth: number;
  showLabels: boolean;
  barRadius: number;
}

const DENSITY: Record<Density, DensityConfig> = {
  normal: {
    trackHeight: 22,
    rowGap: 4,
    barHeight: 12,
    labelWidth: 160,
    showLabels: true,
    barRadius: 2,
  },
  compact: {
    trackHeight: 6,
    rowGap: 1,
    barHeight: 4,
    labelWidth: 24,
    showLabels: false,
    barRadius: 0,
  },
};

const CONCURRENT_HEIGHT = 70;
const AXIS_HEIGHT = 28;
const RIGHT_PADDING = 16;
const TOP_PADDING = 4;
const SECTION_GAP = 14;
const CONCURRENT_Y_LABEL_WIDTH = 28;

/** Pixel margin between the vertical branch connector and the bar's edge.
 *  Keeps the "split" and "merge" points visibly offset from the bar, so the
 *  branch reads as a clear L-shape rather than sitting flush against the bar. */
const BRANCH_MARGIN = 5;

const MS_PER_DAY = 86_400_000;

function parseDate(s: string): number {
  // s is YYYY-MM-DD. Date.UTC gives tz-agnostic ms.
  const [y, m, d] = s.split("-").map(Number);
  return Date.UTC(y, m - 1, d);
}

function formatYMD(ms: number): string {
  const d = new Date(ms);
  const y = d.getUTCFullYear();
  const m = String(d.getUTCMonth() + 1).padStart(2, "0");
  const day = String(d.getUTCDate()).padStart(2, "0");
  return `${y}-${m}-${day}`;
}

function formatDateLabel(s: string): string {
  // s is "YYYY-MM-DD". Render in the app's locale with
  // day-short-month-year ordering, UTC-anchored so the date doesn't
  // shift by the viewer's timezone. Example outputs:
  //   en-GB  → "4 Apr 2024"
  //   en-US  → "Apr 4, 2024"
  //   nl-NL  → "4 apr. 2024"
  const [y, m, d] = s.split("-").map(Number);
  return new Date(Date.UTC(y, m - 1, d)).toLocaleDateString(formatLocale(), {
    day: "numeric",
    month: "short",
    year: "numeric",
    timeZone: "UTC",
  });
}

interface MonthTick {
  ms: number;
  label: string;
  major: boolean;
}

function generateMonthTicks(xMinMs: number, xMaxMs: number): MonthTick[] {
  const ticks: MonthTick[] = [];
  const start = new Date(xMinMs);
  let y = start.getUTCFullYear();
  let m = start.getUTCMonth();
  if (start.getUTCDate() > 1) m += 1;
  while (true) {
    const tickMs = Date.UTC(y, m, 1);
    if (tickMs > xMaxMs) break;
    const major = m === 0;
    ticks.push({
      ms: tickMs,
      label: new Date(tickMs).toLocaleDateString(formatLocale(), {
        month: "short",
        year: major ? "numeric" : undefined,
        timeZone: "UTC",
      }),
      major,
    });
    m += 1;
    if (m > 11) {
      m = 0;
      y += 1;
    }
  }

  // Note: short ranges (< 1 month) produce zero month ticks, but
  // that's fine. The chart always renders deployment-start and
  // deployment-end labels separately; with no months in between the
  // user just sees those two endpoints, which is what they want.
  return ticks;
}

function formatShortDate(ms: number): string {
  return new Date(ms).toLocaleDateString(formatLocale(), {
    day: "numeric",
    month: "short",
    year: "numeric",
    timeZone: "UTC",
  });
}

/**
 * Greedy interval-graph colouring: returns a track index per interval
 * such that intervals sharing a track never overlap. The minimum number
 * of tracks equals the largest set of intervals active at one time,
 * which is exactly "how many parallel subfolders need to stack" for
 * this deployment. Disjoint sequential intervals collapse onto track 0.
 *
 * Input intervals come from the backend sorted by start; we preserve
 * their original order in the output so the caller can zip back.
 */
function assignTracks(
  intervals: TrapNightInterval[],
): { trackByIndex: number[]; trackCount: number } {
  const lastEnds: string[] = []; // per track, the latest assigned end (YMD)
  const trackByIndex = new Array<number>(intervals.length);
  const sortedIdx = intervals
    .map((_, i) => i)
    .sort((a, b) => intervals[a].start.localeCompare(intervals[b].start));
  for (const i of sortedIdx) {
    const iv = intervals[i];
    let placed = -1;
    for (let track = 0; track < lastEnds.length; track++) {
      if (lastEnds[track] < iv.start) {
        lastEnds[track] = iv.end;
        placed = track;
        break;
      }
    }
    if (placed < 0) {
      lastEnds.push(iv.end);
      placed = lastEnds.length - 1;
    }
    trackByIndex[i] = placed;
  }
  return { trackByIndex, trackCount: lastEnds.length };
}

/** Start of the bin containing `ms`, in UTC. Anchored to `BIN_EPOCH`. */
function binStartUtc(ms: number, binDays: number): number {
  if (binDays === 1) return ms;
  const span = binDays * MS_PER_DAY;
  return BIN_EPOCH + Math.floor((ms - BIN_EPOCH) / span) * span;
}

/**
 * Smallest bin that keeps cells wide enough to see and the total cell
 * count under `CELL_BUDGET`. One rule covers both failure modes: a long
 * range makes each day sub-pixel, and many rows multiply the cell count.
 */
function chooseBinDays(visibleDays: number, rowCount: number): number {
  for (const days of BIN_DAYS) {
    const subPixel = days === 1 && visibleDays > WEEKLY_BIN_DAY_THRESHOLD;
    const cells = rowCount * Math.ceil(visibleDays / days);
    if (!subPixel && cells <= CELL_BUDGET) return days;
  }
  return BIN_DAYS[BIN_DAYS.length - 1];
}

interface HeatmapIndex {
  /** site_id ("no-site" for the null row) → cell start ms → file count. */
  cellsBySite: Map<string, Map<number, number>>;
  /** Colour normalisation, computed over the binned cells. */
  domain: RateScaleDomain;
}

/**
 * Bucket the flat per-site-per-day rows into a lookup the row render can
 * hit cheaply, and derive the colour domain from the result.
 *
 * The domain has to come from the *binned* counts: a 7-day cell holds up
 * to seven days of files, so scaling it against daily numbers would paint
 * every long-range cell the same dark teal.
 */
function buildHeatmapIndex(
  rows: HeatmapPoint[] | undefined,
  binDays: number,
): HeatmapIndex {
  const cellsBySite = new Map<string, Map<number, number>>();
  // `heatmap` is required by the response schema, so undefined only shows
  // up in dev, when an HMR reload re-renders against a response cached
  // before the field existed. Tolerated rather than thrown on: a throw
  // would send the whole page to the error boundary over a dev-only case.
  for (const row of rows ?? []) {
    const cellMs = binStartUtc(parseDate(row.date), binDays);
    const key = row.site_id ?? "no-site";
    let cells = cellsBySite.get(key);
    if (!cells) {
      cells = new Map<number, number>();
      cellsBySite.set(key, cells);
    }
    cells.set(cellMs, (cells.get(cellMs) ?? 0) + row.count);
  }
  const counts: number[] = [];
  for (const cells of cellsBySite.values()) counts.push(...cells.values());
  // Most cells hold few files and a few hold very many. Ending the ramp
  // at the 66th percentile keeps the many small cells visible on a
  // light card; the legend prints that value with a "+".
  return { cellsBySite, domain: calculateRateDomain(counts, 0.66) };
}

const HOVER_LABEL_HEIGHT = 20;

/**
 * White callout shared by the concurrent-strip and heatmap-cell hovers.
 *
 * `x` is the anchor's centre; the box is clamped so it never leaves the
 * plot. Width is estimated from the text length, which is enough for a
 * single line at a fixed font size.
 */
function HoverLabel({
  text,
  x,
  y,
  plotLeft,
  plotRight,
}: {
  text: string;
  x: number;
  y: number;
  plotLeft: number;
  plotRight: number;
}) {
  const w = Math.max(120, text.length * 6.5);
  const boxX = Math.max(plotLeft, Math.min(plotRight - w, x - w / 2));
  return (
    <>
      <rect
        x={boxX}
        y={y}
        width={w}
        height={HOVER_LABEL_HEIGHT}
        rx={3}
        ry={3}
        fill="hsl(var(--card))"
        stroke={CONNECTOR_STROKE}
      />
      <text
        x={boxX + w / 2}
        y={y + 14}
        fontSize={11}
        fill="hsl(var(--foreground))"
        textAnchor="middle"
      >
        {text}
      </text>
    </>
  );
}

/** The legend caption, which says what one cell covers. */
function legendCaption(binDays: number): string {
  if (binDays === 1) return t("timeline.legend.perDay", "Files per day");
  if (binDays === 7) return t("timeline.legend.perWeek", "Files per week");
  return t("timeline.legend.perDays", {
    count: binDays,
    defaultValue_one: "Files per {{count}} days",
    defaultValue_other: "Files per {{count}} days",
  });
}

/**
 * CSS gradient matching the cell colours.
 *
 * The cells interpolate in Lab (chroma-js) while a two-stop CSS gradient
 * interpolates in sRGB, which drifted noticeably in the middle. Sampling
 * the real scale at a few points keeps the legend honest.
 */
function legendGradient(cap: number): string {
  const stops = [0, 0.25, 0.5, 0.75, 1].map((f) =>
    getRateColor(Math.max(1, f * cap), cap),
  );
  return `linear-gradient(to right, ${stops.join(", ")})`;
}

/**
 * Right edge of a deployment's configured period.
 *
 * `configured_end` is nullable (an open deployment). Fall back to the last
 * day the camera actually captured something, and finally to the start day,
 * so an open deployment's band stops where the evidence stops instead of
 * running to the end of the chart.
 */
function effectiveEnd(dep: TimelineDeployment): string {
  if (dep.configured_end) return dep.configured_end;
  let latest: string | null = null;
  for (const iv of dep.intervals) {
    if (latest === null || iv.end > latest) latest = iv.end;
  }
  return latest ?? dep.configured_start;
}

/** Decide which ticks to label given available pixel width. */
function thinLabels(ticks: MonthTick[], plotWidth: number): Set<number> {
  const MIN_PX = 56;
  const span = ticks.length > 1 ? ticks.length : 1;
  const spacingPx = plotWidth / span;
  const keep = new Set<number>();
  if (ticks.length === 0) return keep;
  let step = 1;
  while (spacingPx * step < MIN_PX) step += 1;
  for (let i = 0; i < ticks.length; i += step) keep.add(i);
  // Always keep majors (January) if we can.
  ticks.forEach((tick, i) => {
    if (tick.major) keep.add(i);
  });
  return keep;
}

interface DeploymentTimelineChartProps {
  data: TimelineResponse | undefined;
  loading: boolean;
  projectId: string;
  density?: Density;
  /** Bars = when a site was monitored, heatmap = how much it captured. */
  viewMode?: ViewMode;
  /** Called with YYYY-MM-DD strings when the user finishes a
   *  drag-to-zoom on the date axis. Parent page is expected to
   *  write these into the dateFrom / dateTo filter so the timeline
   *  refetches at the narrower range. */
  onZoom?: (from: string, to: string) => void;
}

/** Minimum drag distance in pixels before we treat a click on the
 *  axis as a zoom intent. Below this we ignore the gesture so a
 *  stray click doesn't accidentally clobber the filters. */
const ZOOM_DRAG_THRESHOLD_PX = 4;

export function DeploymentTimelineChart({
  data,
  loading,
  projectId,
  density = "normal",
  viewMode = "bars",
  onZoom,
}: DeploymentTimelineChartProps) {
  const densityConfig = DENSITY[density];
  const navigate = useNavigate();
  const [width, setWidth] = useState(960);
  const [hover, setHover] = useState<{
    x: number;
    dateMs: number;
    count: number;
  } | null>(null);
  const [drag, setDrag] = useState<{ startX: number; currentX: number } | null>(
    null,
  );
  // Heatmap cell readout. Separate from `hover` above, which belongs to the
  // concurrent strip and carries a different shape.
  const [cellHover, setCellHover] = useState<{
    x: number;
    y: number;
    text: string;
  } | null>(null);

  // The chart is as wide as its box. A ref callback and not an effect: the
  // box is not there while the data loads, so an effect on mount found
  // nothing to measure and the chart kept its starting width.
  const measureBox = useCallback((box: HTMLDivElement) => {
    const observer = new ResizeObserver(([entry]) =>
      setWidth(Math.max(320, Math.floor(entry.contentRect.width))),
    );
    observer.observe(box);
    return () => observer.disconnect();
  }, []);

  const geometry = useMemo(() => {
    if (!data || data.sites.length === 0) return null;
    const xMin = data.date_range_from ? parseDate(data.date_range_from) : null;
    const xMax = data.date_range_to ? parseDate(data.date_range_to) : null;
    if (xMin === null || xMax === null || xMax <= xMin) return null;

    const plotLeft = densityConfig.labelWidth;
    const plotRight = width - RIGHT_PADDING - CONCURRENT_Y_LABEL_WIDTH;
    const plotWidth = Math.max(100, plotRight - plotLeft);

    // Per-site geometry: row height = max parallel-subfolder count across the
    // site's deployments, using greedy track assignment per deployment so
    // disjoint-sequential intervals collapse to one track. No cap: if a
    // deployment bundles 20 cameras, the row grows to accommodate all 20.
    const axisY = TOP_PADDING + AXIS_HEIGHT;
    // Concurrent strip first, directly under the axis, so it is visible
    // without scrolling on projects with hundreds of rows.
    const concurrentTop = axisY + SECTION_GAP;
    const concurrentBottom = concurrentTop + CONCURRENT_HEIGHT;
    interface SiteGeom {
      trackCount: number;
      rowTop: number;
      rowHeight: number;
      depTracks: Map<string, { trackByIndex: number[]; trackCount: number }>;
    }
    const siteGeoms: SiteGeom[] = [];
    let cursorY = concurrentBottom + SECTION_GAP;
    for (const site of data.sites) {
      const depTracks = new Map<
        string,
        { trackByIndex: number[]; trackCount: number }
      >();
      let maxDepTrackCount = 1;
      for (const dep of site.deployments) {
        const assigned = assignTracks(dep.intervals);
        depTracks.set(dep.deployment_id, assigned);
        maxDepTrackCount = Math.max(maxDepTrackCount, assigned.trackCount);
      }
      // Heatmap cells already pool every camera at the site for a given
      // day, so tracks carry no information there and the row collapses
      // to a single strip.
      const trackCount = viewMode === "heatmap" ? 1 : maxDepTrackCount;
      const rowHeight = trackCount * densityConfig.trackHeight;
      siteGeoms.push({
        trackCount,
        rowTop: cursorY,
        rowHeight,
        depTracks,
      });
      cursorY += rowHeight + densityConfig.rowGap;
    }
    const ganttBottom = cursorY;
    const totalHeight = ganttBottom + 18;

    const dateToX = (ms: number) =>
      plotLeft + ((ms - xMin) / (xMax - xMin)) * plotWidth;
    const yMsToX = (ms: number) => {
      if (ms <= xMin) return plotLeft;
      if (ms >= xMax) return plotRight;
      return dateToX(ms);
    };

    const monthTicks = generateMonthTicks(xMin, xMax);
    const labelledIdx = thinLabels(monthTicks, plotWidth);

    return {
      xMin,
      xMax,
      plotLeft,
      plotRight,
      plotWidth,
      siteGeoms,
      totalHeight,
      axisY,
      ganttBottom,
      concurrentTop,
      concurrentBottom,
      dateToX,
      yMsToX,
      monthTicks,
      labelledIdx,
    };
  }, [data, width, densityConfig, viewMode]);

  // Heatmap lookup + colour domain. Hooks have to run before the early
  // returns below, so this tolerates a null geometry.
  const visibleDays = geometry
    ? Math.max(1, Math.round((geometry.xMax - geometry.xMin) / MS_PER_DAY))
    : 0;
  const binDays = chooseBinDays(visibleDays, data?.sites.length ?? 0);
  const heatmap = useMemo(
    () =>
      viewMode === "heatmap" && data
        ? buildHeatmapIndex(data.heatmap, binDays)
        : null,
    [data, viewMode, binDays],
  );

  if (loading && !data) {
    return (
      <div className="flex items-center justify-center rounded-lg border bg-card p-16">
        <Loader2 className="h-6 w-6 animate-spin text-muted-foreground" />
        <span className="ml-2 text-sm text-muted-foreground">
          {t("timeline.chart.loading", "Computing timeline...")}
        </span>
      </div>
    );
  }

  if (!data || data.sites.length === 0) {
    return (
      <div className="rounded-lg border bg-card p-8 text-center space-y-2">
        <div className="text-sm font-medium text-foreground">
          {t("timeline.chart.empty", "No deployments to show")}
        </div>
        <div className="text-sm text-muted-foreground max-w-xl mx-auto">
          {t("timeline.chart.emptyHelp", "Analyse a folder on the Process page to populate the timeline. Deployments appear here once their files have been processed.")}
        </div>
      </div>
    );
  }

  if (!geometry) {
    return (
      <div className="rounded-lg border bg-card p-8 text-center text-sm text-muted-foreground">
        {t("timeline.chart.noDates", "Cannot render the timeline: deployments have no date range yet.")}
      </div>
    );
  }

  const cellSpanMs = binDays * MS_PER_DAY;

  const maxConc = data.metrics.max_concurrent_cameras;
  const concurrentY = (count: number) => {
    if (maxConc <= 0) return geometry.concurrentBottom;
    const frac = count / maxConc;
    return geometry.concurrentBottom - frac * CONCURRENT_HEIGHT;
  };

  // Build step-function path for concurrent-cameras chart.
  const concurrentPathD = (() => {
    if (data.concurrent_cameras.length === 0) return "";
    const parts: string[] = [];
    let prevY = geometry.concurrentBottom;
    parts.push(`M ${geometry.plotLeft} ${prevY}`);
    for (const p of data.concurrent_cameras) {
      const x = geometry.yMsToX(parseDate(p.date));
      parts.push(`L ${x} ${prevY}`);
      prevY = concurrentY(p.count);
      parts.push(`L ${x} ${prevY}`);
    }
    parts.push(`L ${geometry.plotRight} ${prevY}`);
    return parts.join(" ");
  })();

  const concurrentFillD =
    concurrentPathD
      ? `${concurrentPathD} L ${geometry.plotRight} ${geometry.concurrentBottom} L ${geometry.plotLeft} ${geometry.concurrentBottom} Z`
      : "";

  const handleSiteClick = (site: TimelineSite) => {
    const param = site.site_id ?? NO_SITE_SENTINEL;
    navigate(`/projects/${projectId}/deployments?site_ids=${param}`);
  };

  const handleDeploymentClick = (dep: TimelineDeployment) => {
    navigate(`/projects/${projectId}/deployments?info=${dep.deployment_id}`);
  };

  return (
    <div ref={measureBox} className="w-full">
      <div className="flex flex-wrap items-center gap-x-5 gap-y-2 pb-3 text-xs text-muted-foreground">
        <span className="flex items-center gap-1.5">
          <span
            aria-hidden
            className="inline-block h-3 w-4 rounded-sm"
            style={{ backgroundColor: BAR_FILL }}
          />
          {t("common.trapNights", "Trap nights")}
        </span>
      </div>
      <svg
        width={width}
        height={geometry.totalHeight}
        role="img"
        aria-label={t("nav.timeline", "Deployment timeline")}
      >
        {/* Month gridlines across both Gantt and concurrent regions */}
        {geometry.monthTicks.map((tick, i) => {
          const x = geometry.dateToX(tick.ms);
          return (
            <line
              key={`grid-${i}`}
              x1={x}
              x2={x}
              y1={geometry.axisY}
              y2={geometry.ganttBottom}
              stroke={GRID_STROKE}
              strokeWidth={1}
              shapeRendering="crispEdges"
            />
          );
        })}

        {/* Axis labels. A label only renders when its estimated text box
            does not collide with anything already placed. The endpoint
            labels (rendered unconditionally below) claim their space
            first, then year labels, then plain months left to right.
            This is what keeps "Feb" from running into "Jan 2014" and a
            month label from sliding under a wide endpoint date. */}
        {(() => {
          const startX = geometry.dateToX(geometry.xMin);
          const endX = geometry.dateToX(geometry.xMax);
          // 11px system font runs ~6.5px per character.
          const approxWidth = (s: string) => s.length * 6.5;
          const GAP = 10;
          const occupied: Array<[number, number]> = [
            [startX, startX + approxWidth(formatShortDate(geometry.xMin))],
            [endX - approxWidth(formatShortDate(geometry.xMax)), endX],
          ];
          const fits = (lo: number, hi: number) =>
            occupied.every(([a, b]) => hi + GAP <= a || lo - GAP >= b);
          const visible = new Set<number>();
          const order = [...geometry.monthTicks.keys()].sort(
            (a, b) =>
              Number(geometry.monthTicks[b].major) -
                Number(geometry.monthTicks[a].major) || a - b,
          );
          for (const i of order) {
            if (!geometry.labelledIdx.has(i)) continue;
            const tick = geometry.monthTicks[i];
            const half = approxWidth(tick.label) / 2;
            const x = geometry.dateToX(tick.ms);
            if (!fits(x - half, x + half)) continue;
            occupied.push([x - half, x + half]);
            visible.add(i);
          }
          return geometry.monthTicks.map((tick, i) => {
            if (!visible.has(i)) return null;
            return (
              <text
                key={`label-${i}`}
                x={geometry.dateToX(tick.ms)}
                y={TOP_PADDING + 14}
                fontSize={11}
                fill="hsl(var(--muted-foreground))"
                textAnchor="middle"
              >
                {tick.label}
              </text>
            );
          });
        })()}

        {/* Endpoint labels: deployment start / end, day precision.
            Anchored start / end so the text flows inward and never
            overflows the chart bounds. pointer-events="none" so the
            drag-to-zoom rect overlay below still catches mousedowns
            on top of the labels. */}
        <text
          x={geometry.dateToX(geometry.xMin)}
          y={TOP_PADDING + 14}
          fontSize={11}
          fill="hsl(var(--muted-foreground))"
          textAnchor="start"
          fontWeight={500}
          pointerEvents="none"
        >
          {formatShortDate(geometry.xMin)}
        </text>
        <text
          x={geometry.dateToX(geometry.xMax)}
          y={TOP_PADDING + 14}
          fontSize={11}
          fill="hsl(var(--muted-foreground))"
          textAnchor="end"
          fontWeight={500}
          pointerEvents="none"
        >
          {formatShortDate(geometry.xMax)}
        </text>

        {/* Axis baseline */}
        <line
          x1={geometry.plotLeft}
          x2={geometry.plotRight}
          y1={geometry.axisY}
          y2={geometry.axisY}
          stroke={GRID_STROKE}
          shapeRendering="crispEdges"
        />

        {/* Drag-to-zoom overlay on the axis strip. Sits above the
            month labels and below the bars, so dragging across the
            top picks a new date range without blocking clicks on
            site / deployment bars below. */}
        {onZoom && (
          <rect
            x={geometry.plotLeft}
            y={TOP_PADDING}
            width={geometry.plotRight - geometry.plotLeft}
            height={AXIS_HEIGHT}
            fill="transparent"
            style={{ cursor: "col-resize" }}
            onMouseDown={(e) => {
              const bbox = (
                e.currentTarget as SVGRectElement
              ).getBoundingClientRect();
              const svgX = geometry.plotLeft + (e.clientX - bbox.left);
              setDrag({ startX: svgX, currentX: svgX });
            }}
            onMouseMove={(e) => {
              if (!drag) return;
              const bbox = (
                e.currentTarget as SVGRectElement
              ).getBoundingClientRect();
              const svgX = geometry.plotLeft + (e.clientX - bbox.left);
              const clamped = Math.max(
                geometry.plotLeft,
                Math.min(geometry.plotRight, svgX),
              );
              setDrag({ ...drag, currentX: clamped });
            }}
            onMouseUp={() => {
              if (!drag) return;
              const { startX, currentX } = drag;
              setDrag(null);
              if (Math.abs(currentX - startX) < ZOOM_DRAG_THRESHOLD_PX) return;
              const xToMs = (x: number): number => {
                const frac =
                  (x - geometry.plotLeft) / geometry.plotWidth;
                return geometry.xMin + frac * (geometry.xMax - geometry.xMin);
              };
              const a = xToMs(Math.min(startX, currentX));
              const b = xToMs(Math.max(startX, currentX));
              onZoom(formatYMD(a), formatYMD(b));
            }}
            onMouseLeave={() => {
              // Cancel a drag that left the strip; the user can
              // re-grab from inside if they want to retry.
              if (drag) setDrag(null);
            }}
          />
        )}

        {/* Drag selection band. Spans the full plot height so the
            user sees exactly which deployments fall in the range. */}
        {drag && drag.currentX !== drag.startX && (
          <rect
            x={Math.min(drag.startX, drag.currentX)}
            y={geometry.axisY}
            width={Math.abs(drag.currentX - drag.startX)}
            height={geometry.ganttBottom - geometry.axisY}
            fill={BAR_FILL}
            opacity={0.12}
            pointerEvents="none"
          />
        )}

        {/* Gantt rows */}
        {data.sites.map((site, rowIdx) => {
          const siteGeom = geometry.siteGeoms[rowIdx];
          const siteName =
            site.site_id === null ? t("common.noSite", "(no site)") : site.site_name;
          const { rowTop, rowHeight, depTracks } = siteGeom;
          const rowCenterY = rowTop + rowHeight / 2;
          // Per-deployment local-track → y coordinate: position tracks
          // symmetrically around the row centre, spaced by trackHeight.
          // A deployment with trackCount=1 places its bar on the centre.
          const depTrackCenterY = (depTrackCount: number, localTrack: number) =>
            rowCenterY
            + (localTrack - (depTrackCount - 1) / 2) * densityConfig.trackHeight;
          return (
            <g key={site.site_id ?? "no-site"}>
              {densityConfig.showLabels && (
                <>
                  <text
                    x={densityConfig.labelWidth - 12}
                    y={rowCenterY + 4}
                    fontSize={12}
                    fill="hsl(var(--foreground))"
                    textAnchor="end"
                    style={{ cursor: "pointer" }}
                    onClick={() => handleSiteClick(site)}
                  >
                    <title>
                      {t("timeline.chart.openSite", "{{site}}: click to open Deployments filtered to this site", {
                        site: siteName,
                      })}
                    </title>
                    {siteName}
                  </text>
                </>
              )}

              {/* Horizontal spine at row centre, label → plot end. This is
                  the "main line" the user referred to. Single-interval
                  deployments sit on it; parallel-interval deployments fan
                  off it via per-interval vertical connectors drawn below. */}
              {viewMode === "bars" && (
              <line
                x1={densityConfig.labelWidth - 10}
                x2={geometry.plotRight}
                y1={rowCenterY}
                y2={rowCenterY}
                stroke={CONNECTOR_STROKE}
                strokeWidth={1}
                shapeRendering="crispEdges"
              />
              )}

              {/* Branch connectors: for every interval whose track sits off
                  the spine, draw an L-shape on each side — vertical split
                  BRANCH_MARGIN px before the bar, short horizontal feeler
                  into the bar, then mirror after the bar. This gives the
                  branch a visible offset from the bar instead of sitting
                  flush against it. */}
              {viewMode === "bars" && site.deployments.map((dep) => {
                const depInfo = depTracks.get(dep.deployment_id);
                if (!depInfo || depInfo.trackCount <= 1) return null;
                return (
                  <g key={`conn-${dep.deployment_id}`}>
                    {dep.intervals.map((iv, j) => {
                      const track = depInfo.trackByIndex[j];
                      const y = depTrackCenterY(depInfo.trackCount, track);
                      if (y === rowCenterY) return null;
                      const barStart = geometry.yMsToX(parseDate(iv.start));
                      const barEnd = geometry.yMsToX(
                        parseDate(iv.end) + MS_PER_DAY,
                      );
                      const splitX = barStart - BRANCH_MARGIN;
                      const mergeX = barEnd + BRANCH_MARGIN;
                      return (
                        <g key={`conn-${dep.deployment_id}-${j}`}>
                          {/* split: vertical from spine to track */}
                          <line
                            x1={splitX}
                            x2={splitX}
                            y1={rowCenterY}
                            y2={y}
                            stroke={CONNECTOR_STROKE}
                            strokeWidth={1}
                            shapeRendering="crispEdges"
                          />
                          {/* feeler into the bar */}
                          <line
                            x1={splitX}
                            x2={barStart}
                            y1={y}
                            y2={y}
                            stroke={CONNECTOR_STROKE}
                            strokeWidth={1}
                            shapeRendering="crispEdges"
                          />
                          {/* feeler out of the bar */}
                          <line
                            x1={barEnd}
                            x2={mergeX}
                            y1={y}
                            y2={y}
                            stroke={CONNECTOR_STROKE}
                            strokeWidth={1}
                            shapeRendering="crispEdges"
                          />
                          {/* merge: vertical from track back to spine */}
                          <line
                            x1={mergeX}
                            x2={mergeX}
                            y1={rowCenterY}
                            y2={y}
                            stroke={CONNECTOR_STROKE}
                            strokeWidth={1}
                            shapeRendering="crispEdges"
                          />
                        </g>
                      );
                    })}
                  </g>
                );
              })}

              {/* Bars. Each interval sits on its assigned track y. Single-
                  interval deployments stay on rowCenterY (spine). */}
              {viewMode === "bars" && site.deployments.map((dep) => {
                const depInfo = depTracks.get(dep.deployment_id);
                return (
                  <g key={dep.deployment_id}>
                    {dep.intervals.map((iv, j) => {
                      const track = depInfo ? depInfo.trackByIndex[j] : 0;
                      const depTrackCount = depInfo ? depInfo.trackCount : 1;
                      const trackY = depTrackCenterY(depTrackCount, track);
                      const barY = trackY - densityConfig.barHeight / 2;
                      const ivStart = geometry.yMsToX(parseDate(iv.start));
                      const ivEnd = geometry.yMsToX(
                        parseDate(iv.end) + MS_PER_DAY,
                      );
                      const ivW = Math.max(1, ivEnd - ivStart);
                      return (
                        <rect
                          key={`${dep.deployment_id}-${j}`}
                          x={ivStart}
                          y={barY}
                          width={ivW}
                          height={densityConfig.barHeight}
                          fill={BAR_FILL}
                          rx={densityConfig.barRadius}
                          ry={densityConfig.barRadius}
                          style={{ cursor: "pointer" }}
                          onClick={() => handleDeploymentClick(dep)}
                        >
                          <title>
                            {[
                              `${siteName}, ${dep.deployment_label}`,
                              dep.camera_model &&
                                t("timeline.bar.camera", "Camera: {{model}}", {
                                  model: dep.camera_model,
                                }),
                              t("timeline.bar.period", "Period: {{from}} → {{to}}", {
                                from: formatDateLabel(iv.start),
                                to: formatDateLabel(iv.end),
                              }),
                              t("timeline.bar.trapNights", "Trap-nights: {{number}}", {
                                number: iv.trap_nights,
                              }),
                              t("timeline.bar.files", "Files: {{number}}", {
                                number: formatNumber(dep.file_count),
                              }),
                            ]
                              .filter(Boolean)
                              .join("\n")}
                          </title>
                        </rect>
                      );
                    })}
                  </g>
                );
              })}

              {/* Heatmap: a faint band per deployment showing its
                  configured period, so days inside it with no cell read as
                  "deployed, captured nothing". */}
              {viewMode === "heatmap" && site.deployments.map((dep) => {
                const bandY = rowCenterY - densityConfig.barHeight / 2;
                const start = geometry.yMsToX(parseDate(dep.configured_start));
                const end = geometry.yMsToX(
                  parseDate(effectiveEnd(dep)) + MS_PER_DAY,
                );
                return (
                  <rect
                    key={`window-${dep.deployment_id}`}
                    x={start}
                    y={bandY}
                    width={Math.max(1, end - start)}
                    height={densityConfig.barHeight}
                    fill={HEATMAP_WINDOW_FILL}
                    rx={densityConfig.barRadius}
                    ry={densityConfig.barRadius}
                  />
                );
              })}

              {/* Heatmap cells, drawn on top of the bands. */}
              {viewMode === "heatmap" && heatmap &&
                Array.from(
                  heatmap.cellsBySite.get(site.site_id ?? "no-site") ?? [],
                ).map(([cellMs, count]) => {
                  const cellY = rowCenterY - densityConfig.barHeight / 2;
                  // Clamped to the plot box, the same way the bars are. An
                  // unclamped cell overhangs the axis labels, and a bin
                  // snapped to a Monday before the range start overhangs
                  // the site labels.
                  const x = geometry.yMsToX(cellMs);
                  const w = Math.max(
                    1,
                    geometry.yMsToX(cellMs + cellSpanMs) - x,
                  );
                  // One readout instead of a native tooltip: cells get down
                  // to 4px tall in compact mode, where the row is too thin
                  // to identify by eye and a 1s tooltip delay is too slow
                  // to scan with.
                  const when =
                    binDays === 1
                      ? formatDateLabel(formatYMD(cellMs))
                      : `${formatDateLabel(formatYMD(cellMs))} – ${formatDateLabel(
                          formatYMD(cellMs + (binDays - 1) * MS_PER_DAY),
                        )}`;
                  return (
                    <rect
                      key={cellMs}
                      x={x}
                      y={cellY}
                      width={w}
                      height={densityConfig.barHeight}
                      fill={getRateColor(count, heatmap.domain.cap)}
                      onMouseEnter={() =>
                        setCellHover({
                          x: x + w / 2,
                          y: cellY,
                          text: [
                            siteName,
                            when,
                            t("timeline.chart.fileCount", {
                              count,
                              number: formatNumber(count),
                              defaultValue_one: "{{number}} file",
                              defaultValue_other: "{{number}} files",
                            }),
                          ].join(" · "),
                        })
                      }
                      onMouseLeave={() => setCellHover(null)}
                    />
                  );
                })}
            </g>
          );
        })}

        {/* Concurrent-cameras fill + line */}
        {concurrentFillD && (
          <path
            d={concurrentFillD}
            fill={CONCURRENT_FILL}
            stroke="none"
          />
        )}
        {concurrentPathD && (
          <path
            d={concurrentPathD}
            fill="none"
            stroke={CONCURRENT_STROKE}
            strokeWidth={1.5}
          />
        )}
        <line
          x1={geometry.plotLeft}
          x2={geometry.plotRight}
          y1={geometry.concurrentBottom}
          y2={geometry.concurrentBottom}
          stroke={GRID_STROKE}
          shapeRendering="crispEdges"
        />
        {maxConc > 0 && (
          <>
            <line
              x1={geometry.plotLeft}
              x2={geometry.plotRight}
              y1={concurrentY(maxConc)}
              y2={concurrentY(maxConc)}
              stroke={GRID_STROKE}
              strokeDasharray="2 2"
              shapeRendering="crispEdges"
            />
            <text
              x={geometry.plotRight + 4}
              y={concurrentY(maxConc) + 4}
              fontSize={11}
              fill="hsl(var(--muted-foreground))"
            >
              {maxConc}
            </text>
            <text
              x={geometry.plotRight + 4}
              y={geometry.concurrentBottom + 4}
              fontSize={11}
              fill="hsl(var(--muted-foreground))"
            >
              0
            </text>
          </>
        )}
        {/* Hover overlay + crosshair for the concurrent strip */}
        <rect
          x={geometry.plotLeft}
          y={geometry.concurrentTop}
          width={geometry.plotRight - geometry.plotLeft}
          height={CONCURRENT_HEIGHT}
          fill="transparent"
          style={{ cursor: "crosshair" }}
          onMouseMove={(e) => {
            const bbox = (e.currentTarget as SVGRectElement).getBoundingClientRect();
            const offsetX = e.clientX - bbox.left;
            const svgX = geometry.plotLeft + offsetX;
            const ms =
              geometry.xMin
              + (offsetX / geometry.plotWidth) * (geometry.xMax - geometry.xMin);
            let count = 0;
            for (const p of data.concurrent_cameras) {
              if (parseDate(p.date) > ms) break;
              count = p.count;
            }
            setHover({ x: svgX, dateMs: ms, count });
          }}
          onMouseLeave={() => setHover(null)}
        />
        {hover && (() => {
          const y = concurrentY(hover.count);
          const label = t("timeline.chart.camerasOn", {
            date: formatDateLabel(formatYMD(hover.dateMs)),
            count: hover.count,
            defaultValue_one: "{{date}}, {{count}} camera",
            defaultValue_other: "{{date}}, {{count}} cameras",
          });
          const labelY = y - 8 - HOVER_LABEL_HEIGHT < geometry.concurrentTop
            ? y + 8
            : y - 8 - HOVER_LABEL_HEIGHT;
          return (
            <g pointerEvents="none">
              <line
                x1={hover.x}
                x2={hover.x}
                y1={geometry.concurrentTop}
                y2={geometry.concurrentBottom}
                stroke={CONNECTOR_STROKE}
                strokeWidth={1}
                shapeRendering="crispEdges"
              />
              <circle
                cx={hover.x}
                cy={y}
                r={3}
                fill={CONCURRENT_STROKE}
              />
              <HoverLabel
                text={label}
                x={hover.x}
                y={labelY}
                plotLeft={geometry.plotLeft}
                plotRight={geometry.plotRight}
              />
            </g>
          );
        })()}

        {densityConfig.showLabels && (
          <text
            x={densityConfig.labelWidth - 8}
            y={concurrentY(maxConc) + 4}
            fontSize={11}
            fill="hsl(var(--muted-foreground))"
            textAnchor="end"
          >
            {t("timeline.chart.concurrent", "Concurrent cameras")}
          </text>
        )}

        {/* Heatmap cell readout, drawn last so it sits above the rows.
            Sits above the hovered cell, or below it when the row is near
            the top of the plot. */}
        {cellHover && (
          <g pointerEvents="none">
            <HoverLabel
              text={cellHover.text}
              x={cellHover.x}
              y={
                cellHover.y - 6 - HOVER_LABEL_HEIGHT < geometry.concurrentBottom
                  ? cellHover.y + densityConfig.barHeight + 6
                  : cellHover.y - 6 - HOVER_LABEL_HEIGHT
              }
              plotLeft={geometry.plotLeft}
              plotRight={geometry.plotRight}
            />
          </g>
        )}
      </svg>

      {/* Legend. Lives here rather than on the page because the scale is
          data-dependent: it is recomputed from the visible cells. */}
      {viewMode === "heatmap" && heatmap && heatmap.domain.max > 0 && (
        <div className="mt-3 flex items-center gap-2 text-xs text-muted-foreground">
          <span>{legendCaption(binDays)}</span>
          {heatmap.domain.cap <= 1 ? (
            // Every cell holds the same count, so there is no scale to
            // show. A gradient reading "1 … 1+" looks broken.
            <>
              <div
                className="h-2 w-4 rounded-sm"
                style={{ background: getRateColor(1, 1) }}
              />
              <span>1</span>
            </>
          ) : (
            <>
              <span>1</span>
              <div
                className="h-2 w-24 rounded-sm"
                style={{ background: legendGradient(heatmap.domain.cap) }}
              />
              <span>
                {formatNumber(heatmap.domain.cap)}
                {heatmap.domain.max > heatmap.domain.cap && "+"}
              </span>
            </>
          )}
        </div>
      )}
    </div>
  );
}

/**
 * Activity pattern: 24-hour clock face of observation counts.
 *
 * Pure SVG clock ported from AddaxAI-Connect: 24 radial bars around
 * a circle with hour 0 at the top, color-coded by time of day.
 * Hovering over any bar snaps to the nearest hour and shows the
 * count in the center. Counts become a rate in the user's rate unit
 * when the parent supplies a trapNights prop. What it counts
 * comes from the page as one `scope` (taxon, sites, dates).
 */

import { t } from "i18next";
import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { Card, CardContent } from "../ui/card";
import { CARD_HOVER_PILL } from "./card-hover-pill";
import { DashboardCardHeader } from "./DashboardCardHeader";
import { MissingDatesIcon } from "./MissingDatesWarning";
import {
  statisticsApi,
  type SunBands,
  type DashboardScope,
} from "../../api/statistics";
import { overlapsSunBand } from "../../lib/sun-bands";
import { RATE_UNITS, formatRate, getRateUnit, rateValue } from "../../lib/trap-night-rate";

// Time-of-day color bands. Fed by project-specific sunrise/sunset
// (astral, backend) so the dawn/day/dusk/night boundaries reflect
// the real sun position at the project's site lat/lon for the
// filter date range.
const NIGHT_COLOR = "#0f6064";
const TWILIGHT_COLOR = "#ff8945";
const DAY_COLOR = "#71b7ba";

/**
 * Pick a color for a given hour based on the project's sun bands.
 *
 * Each bar represents the one-hour span `[hour, hour + 1)`. We
 * classify by overlap, not by point-membership, because at low
 * latitudes civil twilight is only ~20 minutes wide and would
 * otherwise never intersect an integer hour. Twilight takes
 * priority when an hour touches both a twilight window and
 * day/night, so crepuscular activity stays visually obvious.
 *
 * Falls back to the neutral day color when sun bands aren't
 * available (no sites in the project, astral declined to compute,
 * etc.).
 */
function getHourColor(hour: number, sunBands: SunBands | null): string {
  if (!sunBands) return DAY_COLOR;
  const { dawn, sunrise, sunset, dusk } = sunBands;
  const touches = (start: number, end: number) =>
    overlapsSunBand(hour, hour + 1, start, end);

  if (touches(dawn, sunrise) || touches(sunset, dusk)) return TWILIGHT_COLOR;
  if (touches(sunrise, sunset)) return DAY_COLOR;
  return NIGHT_COLOR;
}

interface ActivityClockProps {
  hours: { hour: number; count: number }[];
  /** If non-null, counts are already normalized and suffix the center tooltip. */
  normalized: boolean;
  sunBands: SunBands | null;
}

function ActivityClock({ hours, normalized, sunBands }: ActivityClockProps) {
  // 200x200 viewBox centered at (100, 100). Inner empty circle gives the
  // center tooltip room; outer ring leaves space for hour labels.
  const cx = 100;
  const cy = 100;
  const innerR = 30;
  const outerR = 82;
  const labelR = 92;
  const barWidth = 5;
  const maxBarLength = outerR - innerR;

  const maxCount = Math.max(1, ...hours.map((h) => h.count));

  // hour 0 -> top of the circle: subtract 90 degrees from the standard
  // SVG angle (0 deg = right, increasing clockwise).
  const hourAngle = (hour: number) => ((hour * 15 - 90) * Math.PI) / 180;

  const [hoveredHour, setHoveredHour] = useState<number | null>(null);
  const hoveredEntry =
    hoveredHour !== null ? hours.find((h) => h.hour === hoveredHour) ?? null : null;

  // Snap cursor to the nearest 15-degree slot. Anywhere inside the
  // outer circle counts as a hover; outside clears it.
  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * 200;
    const y = ((e.clientY - rect.top) / rect.height) * 200;
    const dx = x - cx;
    const dy = y - cy;
    const dist = Math.sqrt(dx * dx + dy * dy);
    if (dist > outerR + 6) {
      setHoveredHour(null);
      return;
    }
    // atan2 returns angle in [-pi, pi] with 0 at the right side.
    // Rotate by +90 deg so 0 is at the top, then snap to nearest 15 deg slot.
    let deg = (Math.atan2(dy, dx) * 180) / Math.PI;
    deg = (deg + 90 + 360) % 360;
    setHoveredHour(Math.round(deg / 15) % 24);
  };

  return (
    <svg
      viewBox="0 0 200 200"
      className="w-full h-full"
      role="img"
      aria-label={t("dashboard.activity.clock", "Hourly activity clock")}
      onMouseMove={handleMouseMove}
      onMouseLeave={() => setHoveredHour(null)}
    >
      {/* Faint guide circles for visual scale */}
      <circle
        cx={cx}
        cy={cy}
        r={innerR + maxBarLength * 0.5}
        fill="none"
        stroke="var(--chart-grid)"
        strokeWidth={0.5}
      />
      <circle
        cx={cx}
        cy={cy}
        r={outerR}
        fill="none"
        stroke="var(--chart-grid)"
        strokeWidth={0.5}
      />

      {/* 24 radial bars */}
      {hours.map(({ hour, count }) => {
        const angle = hourAngle(hour);
        const length = (count / maxCount) * maxBarLength;
        const x1 = cx + innerR * Math.cos(angle);
        const y1 = cy + innerR * Math.sin(angle);
        const x2 = cx + (innerR + length) * Math.cos(angle);
        const y2 = cy + (innerR + length) * Math.sin(angle);
        const isHovered = hoveredHour === hour;
        return (
          <line
            key={hour}
            x1={x1}
            y1={y1}
            x2={x2}
            y2={y2}
            stroke={getHourColor(hour, sunBands)}
            strokeWidth={isHovered ? barWidth + 2 : barWidth}
            strokeLinecap="round"
          />
        );
      })}

      {/* 8 hour labels every 3 hours, around the rim */}
      {[0, 3, 6, 9, 12, 15, 18, 21].map((hour) => {
        const angle = hourAngle(hour);
        const x = cx + labelR * Math.cos(angle);
        const y = cy + labelR * Math.sin(angle);
        return (
          <text
            key={hour}
            x={x}
            y={y}
            textAnchor="middle"
            dominantBaseline="middle"
            fontSize={9}
            fill="currentColor"
            className="text-muted-foreground"
          >
            {hour}
          </text>
        );
      })}

      {/* Hover details in the center of the clock */}
      {hoveredEntry && (
        <g style={{ pointerEvents: "none" }}>
          <rect
            x={cx - 38}
            y={cy - 16}
            width={76}
            height={32}
            rx={3}
            fillOpacity={0.85}
            style={{
              fill: "hsl(var(--card))",
              stroke: "hsl(var(--border))",
              strokeWidth: 0.5,
            }}
          />
          <text
            x={cx}
            y={cy - 4}
            textAnchor="middle"
            dominantBaseline="middle"
            fontSize={10}
            fontWeight="bold"
            fill="currentColor"
            className="text-foreground"
          >
            {`${hoveredEntry.hour.toString().padStart(2, "0")}:00`}
          </text>
          <text
            x={cx}
            y={cy + 7}
            textAnchor="middle"
            dominantBaseline="middle"
            fontSize={7}
            fill="currentColor"
            className="text-muted-foreground"
          >
            {normalized
              ? `${formatRate(hoveredEntry.count)} ${RATE_UNITS[getRateUnit()].short}`
              : t("dashboard.activity.observationCount", {
                  count: hoveredEntry.count,
                  defaultValue_one: "{{count}} observation",
                  defaultValue_other: "{{count}} observations",
                })}
          </text>
        </g>
      )}
    </svg>
  );
}

interface ActivityPatternChartProps {
  projectId: string;
  scope: DashboardScope;
  /** Trap nights in the same scope, so bars read as a rate. */
  trapNights?: number;
  /** Activity overlap with the same sites and dates. */
  compareHref: string;
}

export const ActivityPatternChart: React.FC<ActivityPatternChartProps> = ({
  projectId,
  scope,
  trapNights,
  compareHref,
}) => {
  const { data: activityData, isLoading } = useQuery({
    queryKey: ["statistics", "activity-pattern", projectId, scope],
    queryFn: () => statisticsApi.getActivityPattern(projectId, scope),
  });

  const normalized = !!trapNights && trapNights > 0;
  const norm = (n: number) =>
    normalized ? rateValue(n, trapNights as number) : n;

  // Build a full 24-hour array, filling missing hours with 0, applying
  // the rate if requested.
  const hours = useMemo(() => {
    const hourMap = new Map<number, number>();
    activityData?.hours.forEach((h) => hourMap.set(h.hour, h.count));
    const result: { hour: number; count: number }[] = [];
    for (let h = 0; h < 24; h++) {
      result.push({ hour: h, count: norm(hourMap.get(h) ?? 0) });
    }
    return result;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activityData, trapNights]);

  const hasActivity = hours.some((h) => h.count > 0);
  const sunBands: SunBands | null = activityData?.sun_bands ?? null;

  return (
    <Card className="group">
      <DashboardCardHeader
        title={t("dashboard.activity.title", "Activity pattern")}
        caption={t("dashboard.activity.caption", "Observations by hour of day")}
        marker={<MissingDatesIcon projectId={projectId} />}
        actions={
          <Link to={compareHref} className={CARD_HOVER_PILL}>
            {t("dashboard.activity.compare", "Compare species")}
          </Link>
        }
        info={
          <>
            <p>
              {t("dashboard.activity.info", "Observations by hour of day (each event's confirmed count, or the AI's count where not yet confirmed) of the labels, sites and dates chosen above.")}
            </p>
            <p>
              {t("dashboard.activity.infoBands", "The bands show night, twilight, and day from the site coordinates and timezone. They are hidden when no site has coordinates.")}
            </p>
            <p>
              {t("dashboard.activity.infoCompare", "To set species side by side, use Compare species. It opens Activity overlap with the same sites and dates.")}
            </p>
          </>
        }
      />
      <CardContent>
        <div className="aspect-square w-full max-h-80 mx-auto">
          {isLoading ? (
            <div className="flex items-center justify-center h-full">
              <p className="text-muted-foreground">{t("common.loading", "Loading...")}</p>
            </div>
          ) : hasActivity ? (
            <ActivityClock
              hours={hours}
              normalized={normalized}
              sunBands={sunBands}
            />
          ) : (
            <div className="flex items-center justify-center h-full">
              <p className="text-muted-foreground">{t("dashboard.activity.none", "No activity data available")}</p>
            </div>
          )}
        </div>
        {sunBands && hasActivity && (
          <div className="flex flex-wrap items-center justify-center gap-x-6 gap-y-1 mt-4 text-xs text-muted-foreground">
            <span className="flex items-center gap-1.5">
              <span
                className="inline-block h-3 w-3 rounded-full"
                style={{ backgroundColor: NIGHT_COLOR }}
              />
              {t("dashboard.activity.night", "Night")}
            </span>
            <span className="flex items-center gap-1.5">
              <span
                className="inline-block h-3 w-3 rounded-full"
                style={{ backgroundColor: TWILIGHT_COLOR }}
              />
              {t("dashboard.activity.twilight", "Dawn / Dusk")}
            </span>
            <span className="flex items-center gap-1.5">
              <span
                className="inline-block h-3 w-3 rounded-full"
                style={{ backgroundColor: DAY_COLOR }}
              />
              {t("dashboard.activity.day", "Day")}
            </span>
          </div>
        )}
      </CardContent>
    </Card>
  );
};

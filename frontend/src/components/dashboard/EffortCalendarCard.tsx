/**
 * Survey effort at a glance: when the cameras were running, as a calendar
 * of weeks (columns) by years (rows), darker for more cameras.
 *
 * Every rate against trap nights rests on this effort, and a gap in it is
 * the first thing to see before reading any trend. The data is the
 * deployment timeline's own cameras-running series, fetched without the
 * per-site daily file counts it does not use (megabytes on a big
 * project), and the whole card opens the timeline page for the detail.
 */

import { t } from "i18next";
import { useMemo } from "react";
import { formatLocale } from "../../lib/locale";
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";

import { timelineApi } from "../../api/timeline";
import { exceedsChartYears } from "../../lib/date-span";
import {
  effortLevel,
  effortYears,
  WEEKS_PER_YEAR,
  weeklyCameras,
} from "../../lib/effort-calendar";
import { cn } from "../../lib/utils";
import { Card, CardContent } from "../ui/card";
import { DashboardCardHeader } from "./DashboardCardHeader";
import { WideSpanNotice } from "./WideSpanNotice";

/* eslint-disable no-restricted-syntax -- CSS colours */
/** Teal ink at four strengths, so it reads in both themes. */
const LEVEL_FILL = [
  undefined,
  "color-mix(in srgb, var(--primary-ink) 30%, transparent)",
  "color-mix(in srgb, var(--primary-ink) 55%, transparent)",
  "color-mix(in srgb, var(--primary-ink) 80%, transparent)",
  "var(--primary-ink)",
];
/* eslint-enable no-restricted-syntax */

const MONTHS = Array.from({ length: 12 }, (_, month) =>
  new Date(Date.UTC(2023, month, 1)).toLocaleDateString(formatLocale(), {
    month: "short",
    timeZone: "UTC",
  }),
);
/** Week column each month starts in (non-leap year; a day off is invisible). */
const MONTH_WEEK = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334].map(
  (dayOfYear) => Math.floor(dayOfYear / 7),
);

const weekStartLabel = (year: number, week: number) =>
  new Date(Date.UTC(year, 0, 1 + week * 7)).toLocaleDateString(formatLocale(), {
    day: "numeric",
    month: "short",
    year: "numeric",
    timeZone: "UTC",
  });

interface EffortCalendarCardProps {
  projectId: string;
  className?: string;
}

export function EffortCalendarCard({ projectId, className }: EffortCalendarCardProps) {
  const { data, isLoading } = useQuery({
    queryKey: ["timeline", projectId, "effort-calendar"],
    queryFn: () => timelineApi.get(projectId, { withoutHeatmap: true }),
  });

  const points = data?.concurrent_cameras ?? [];
  const span = effortYears(points);
  const tooWide = span !== null && exceedsChartYears(span);
  const rows = useMemo(() => weeklyCameras(data?.concurrent_cameras ?? []), [data]);
  // Per row, never one spread over every cell: that overflowed the stack
  // on a 4,000-year span and blanked the dashboard.
  const max = rows.reduce((m, r) => Math.max(m, ...r.weeks), 0);
  // eslint-disable-next-line i18next/no-literal-string -- CSS
  const grid = { gridTemplateColumns: `repeat(${WEEKS_PER_YEAR}, minmax(0, 1fr))` };

  return (
    // The whole card is the link, so the week tooltips stay reachable.
    <Link
      to={`/projects/${projectId}/insights/timeline`}
      aria-label={t("dashboard.effort.open", "Open the deployment timeline")}
      className={cn("block", className)}
    >
    <Card className="flex h-full flex-col transition-shadow hover:shadow-md">
      <DashboardCardHeader title={t("dashboard.effort.title", "Survey effort")} caption={t("dashboard.effort.caption", "Cameras running per week")} />
      <CardContent className="flex flex-1 flex-col">
        {isLoading ? (
          <div className="h-20 animate-pulse rounded-md bg-muted" />
        ) : tooWide ? (
          <WideSpanNotice span={span} className="py-6" />
        ) : rows.length === 0 ? (
          <p className="py-6 text-center text-sm text-muted-foreground">
            {t("dashboard.effort.empty", "No capture dates to show effort for")}
          </p>
        ) : (
          <div className="space-y-1 text-[10px] text-muted-foreground">
            <div className="flex gap-2">
              <span className="w-8 shrink-0" />
              <div className="grid flex-1 gap-[2px]" style={grid}>
                {MONTHS.map((m, i) => (
                  <span
                    key={i}
                    className="whitespace-nowrap"
                    style={{ gridColumnStart: MONTH_WEEK[i] + 1 }}
                  >
                    {m}
                  </span>
                ))}
              </div>
            </div>
            {rows.map(({ year, weeks }) => (
              <div key={year} className="flex items-center gap-2">
                <span className="w-8 shrink-0 tabular-nums">{year}</span>
                <div className="grid flex-1 gap-[2px]" style={grid}>
                  {weeks.map((cameras, w) => {
                    const level = effortLevel(cameras, max);
                    return (
                      <span
                        key={w}
                        className={cn("aspect-square rounded-[2px]", level === 0 && "bg-muted")}
                        style={{ backgroundColor: LEVEL_FILL[level] }}
                        title={t("dashboard.effort.week", {
                          date: weekStartLabel(year, w),
                          count: cameras,
                          defaultValue_one: "Week of {{date}}: {{count}} camera",
                          defaultValue_other: "Week of {{date}}: {{count}} cameras",
                        })}
                      />
                    );
                  })}
                </div>
              </div>
            ))}
            <div className="flex items-center justify-end gap-1 pt-1">
              <span className="mr-1">{t("dashboard.effort.none", "None")}</span>
              {LEVEL_FILL.map((fill, level) => (
                <span
                  key={level}
                  className={cn("h-2.5 w-2.5 rounded-[2px]", level === 0 && "bg-muted")}
                  style={{ backgroundColor: fill }}
                />
              ))}
              <span className="ml-1">
                {t("dashboard.effort.cameraCount", {
                  count: max,
                  defaultValue_one: "{{count}} camera",
                  defaultValue_other: "{{count}} cameras",
                })}
              </span>
            </div>
          </div>
        )}
      </CardContent>
    </Card>
    </Link>
  );
}

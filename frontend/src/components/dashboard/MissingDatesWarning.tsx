/**
 * Warnings for media files with no capture date.
 *
 * Folder mode is data-agnostic: images with no EXIF capture date are
 * ingested but can't appear in time-based views (activity, trends,
 * trap-night rates). Two surfaces share one self-fetched count:
 * - `MissingDatesBanner`: page-wide amber notice for the systemic
 *   impact (trap-nights feed almost every rate), used on the dashboard
 *   and the time-based insights pages.
 * - `MissingDatesIcon`: a small amber icon for a single purely
 *   time-axis card, marking that its data excludes the date-less files.
 *
 * Both render nothing when every media file has a capture date.
 */
import { t } from "i18next";
import { useQuery } from "@tanstack/react-query";
import { formatNumber } from "../../lib/numbers";
import { AlertTriangle } from "lucide-react";

import { statisticsApi } from "../../api/statistics";
import { Callout } from "../ui/callout";
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from "../ui/tooltip";

function useCaptureDateCoverage(projectId: string | undefined) {
  return useQuery({
    queryKey: ["capture-date-coverage", projectId],
    queryFn: () => statisticsApi.getCaptureDateCoverage(projectId!),
    enabled: !!projectId,
    staleTime: 60_000,
  });
}

export function MissingDatesBanner({
  projectId,
}: {
  projectId: string | undefined;
}) {
  const { data } = useCaptureDateCoverage(projectId);
  if (!data || data.without_date === 0) return null;
  const dated = data.total - data.without_date;
  return (
    <Callout variant="warning">
      {t("dashboard.missingDates.files", {
        count: data.total,
        missing: formatNumber(data.without_date),
        total: formatNumber(data.total),
        defaultValue_one: "{{missing}} of {{total}} files have no capture date.",
        defaultValue_other: "{{missing}} of {{total}} files have no capture date.",
      })}{" "}
      {t("dashboard.missingDates.metrics", {
        count: dated,
        number: formatNumber(dated),
        defaultValue_one:
          "Time-based metrics (activity, trends, trap-night rates) cover only the {{number}} dated ones.",
        defaultValue_other:
          "Time-based metrics (activity, trends, trap-night rates) cover only the {{number}} dated ones.",
      })}
    </Callout>
  );
}

export function MissingDatesIcon({
  projectId,
}: {
  projectId: string | undefined;
}) {
  const { data } = useCaptureDateCoverage(projectId);
  if (!data || data.without_date === 0) return null;
  return (
    <TooltipProvider>
      <Tooltip>
        <TooltipTrigger asChild>
          <span className="inline-flex">
            <AlertTriangle className="h-4 w-4 text-warning-ink" />
          </span>
        </TooltipTrigger>
        <TooltipContent className="max-w-xs">
          {t("dashboard.missingDates.excluded", {
            count: data.without_date,
            number: formatNumber(data.without_date),
            defaultValue_one: "Excludes {{number}} file with no capture date.",
            defaultValue_other: "Excludes {{number}} files with no capture date.",
          })}
        </TooltipContent>
      </Tooltip>
    </TooltipProvider>
  );
}

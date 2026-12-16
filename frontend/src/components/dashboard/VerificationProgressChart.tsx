/**
 * One progress bar for project-wide observations verified, plus a
 * per-label breakdown below. The three-row design (Sequences / Media /
 * Observations) is gone: every Verify-page surface now reports the
 * same "percent observations verified" number, so showing three
 * different counts here was misleading.
 */

import { t } from "i18next";
import { useQuery } from "@tanstack/react-query";
import { formatNumber, formatPercent } from "../../lib/numbers";
import { Card, CardContent } from "../ui/card";
import { DashboardCardHeader } from "./DashboardCardHeader";
import { Separator } from "../ui/separator";
import { sequencesApi } from "../../api/sequences";
import { labelsApi } from "../../api/labels";
import { statisticsApi } from "../../api/statistics";
import { resolveSpeciesName } from "../../lib/species-name-mode";
import { cn } from "../../lib/utils";

interface VerificationProgressChartProps {
  projectId: string;
  /** Placement from the page, e.g. flex-1 to fill a column. */
  className?: string;
  siteIds?: string;
  dateFrom?: string;
  dateTo?: string;
}

interface BarRow {
  label: string;
  /** Absent while the row's own request is still running. */
  counts?: { verified: number; total: number };
}

function SlimProgressRow({ label, counts }: BarRow) {
  const { verified, total } = counts ?? { verified: 0, total: 0 };
  const pct = total > 0 ? (verified / total) * 100 : 0;

  return (
    <div className="space-y-1.5">
      <div className="flex justify-between items-baseline text-sm">
        <span className="truncate pr-2">{label}</span>
        <span className="text-muted-foreground tabular-nums shrink-0">
          {counts ? (
            total > 0 ? (
              t("dashboard.verification.progress", "{{verified}} of {{total}} ({{percent}})", {
                verified: formatNumber(verified),
                total: formatNumber(total),
                percent: formatPercent(verified / total),
              })
            ) : (
              t("dashboard.verification.progressEmpty", "{{verified}} of {{total}}", {
                verified: formatNumber(verified),
                total: formatNumber(total),
              })
            )
          ) : (
            t("common.loading", "Loading...")
          )}
        </span>
      </div>
      <div className="h-2 rounded-full bg-muted overflow-hidden">
        <div
          className="h-full rounded-full transition-all duration-300"
          style={{ width: `${pct}%`, backgroundColor: "var(--primary-ink)" }}
        />
      </div>
    </div>
  );
}

export const VerificationProgressChart: React.FC<VerificationProgressChartProps> = ({
  projectId,
  className,
  siteIds,
  dateFrom,
  dateTo,
}) => {
  // Filter args narrow both queries to the user's current site / date
  // scope on the dashboard.
  const filterArgs = {
    site_ids: siteIds ? siteIds.split(",") : undefined,
    date_from: dateFrom,
    date_to: dateTo,
  };

  // The card has three requests, and on a large project they take
  // seconds to tens of seconds each. Every part shows as soon as its own
  // request is back, so the card never waits for the slowest one.
  const { data: sequenceCounts, isLoading: countsLoading } = useQuery({
    queryKey: ["statistics", "verification-progress", "events", projectId, siteIds, dateFrom, dateTo],
    queryFn: () => sequencesApi.count(projectId, filterArgs),
  });
  // The Labels bar counts files, from the same endpoint the Labels page
  // pill reads, so the two surfaces can never disagree. Deliberately not
  // the sequences stats' own file counts: those queries apply the project
  // threshold, which drops sequences with nothing passing, and that is
  // exactly where the empty files live. On a real project it was 41
  // files short.
  const { data: labelsProgress, isLoading: labelsLoading } = useQuery({
    queryKey: ["labels-progress", projectId, filterArgs],
    queryFn: () => labelsApi.progress(projectId, filterArgs),
  });
  const { data: labelStats, isLoading: perLabelLoading } = useQuery({
    queryKey: ["statistics", "verification-progress", "by-label", projectId, siteIds, dateFrom, dateTo],
    queryFn: () =>
      statisticsApi.getVerificationProgressByLabel(projectId, siteIds, dateFrom, dateTo),
  });

  // Two jobs, two bars: Labels (checking what the AI found and what it
  // missed, file-level) and Counts (sequence species + count sign-off,
  // sequence-level). They are separate pages and complete independently, so
  // one number can't represent both.
  //
  // A label is one call to make: a box above the threshold, or a file
  // the AI found nothing in, which carries the label "nothing here".
  // That covers both halves of the Labels page, so this cannot read
  // 100% while every empty file is untouched. The per-taxon list below
  // is per-detection only, because one file can hold two species, so it
  // is headed separately rather than as this bar's breakdown.
  const labelsRow: BarRow = {
    label: t("dashboard.verification.labels", "Labels verified"),
    counts: labelsProgress && {
      verified: labelsProgress.verified_labels,
      total: labelsProgress.total_labels,
    },
  };
  const countsRow: BarRow = {
    label: t("dashboard.verification.counts", "Counts confirmed"),
    counts: sequenceCounts && {
      verified: sequenceCounts.confirmed,
      total: sequenceCounts.count,
    },
  };
  // Nothing to verify is only known once both bars have answered.
  const stillLoading = labelsLoading || countsLoading;
  const hasWork =
    (labelsRow.counts?.total ?? 0) > 0 || (countsRow.counts?.total ?? 0) > 0;

  return (
    <Card className={cn("flex flex-col", className)}>
      <DashboardCardHeader
        title={t("dashboard.verification.title", "Verification")}
        caption={t("dashboard.verification.caption", "Progress overall and per label")}
        info={
          <>
            <p>
              {t("dashboard.verification.info", "Two jobs. \"Labels verified\" is the percent of labels you have checked on the Labels page: every box above your detection threshold, plus one for each file the AI found nothing in. \"Counts confirmed\" is the percent of sequences signed off on the Counts page. The list below covers the boxes only, because a file the AI found nothing in has no species to break down.")}
            </p>
          </>
        }
      />
      <CardContent className="flex flex-1 flex-col">
        {stillLoading || hasWork ? (
          // The list takes whatever height the card is given and scrolls
          // inside it. Absolutely placed so its length never adds to the
          // card's own height: the Overview stretches this card to end
          // level with the column beside it, however long the list is.
          <div className="relative min-h-64 flex-1">
          <div className="scroll-shade absolute inset-0 overflow-y-auto rounded-lg bg-muted/50 p-3">
            <div className="flex flex-col gap-3">
              <SlimProgressRow {...labelsRow} />
              <SlimProgressRow {...countsRow} />
              {perLabelLoading && (
                <p className="text-xs text-muted-foreground">
                  {t("dashboard.verification.loadingTaxa", "Loading the list per taxon...")}
                </p>
              )}
              {labelStats && labelStats.rows.length > 0 && (
                <>
                  <Separator className="my-1" />
                  {/* Per-detection, unlike the file-level bar above, so
                      the heading names its unit rather than reading as
                      that bar's breakdown. */}
                  <div className="text-xs font-medium text-muted-foreground">
                    {t("dashboard.verification.perTaxon", "Verified detections per taxon")}
                  </div>
                  {labelStats.rows.map((row) => (
                    <SlimProgressRow
                      key={row.label_taxonomy_id ?? row.scientific_name}
                      label={resolveSpeciesName(row)}
                      counts={row}
                    />
                  ))}
                </>
              )}
            </div>
          </div>
          </div>
        ) : (
          <div className="flex items-center justify-center h-40">
            <p className="text-muted-foreground">{t("dashboard.verification.none", "No data to verify")}</p>
          </div>
        )}
      </CardContent>
    </Card>
  );
};

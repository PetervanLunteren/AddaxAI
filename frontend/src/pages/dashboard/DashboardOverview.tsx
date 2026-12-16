/**
 * Dashboard Overview: the whole project, no filters.
 *
 * A filter is a promise every card has to keep, and a filter nobody can
 * see is worse than none, so this tab has none at all. It holds what is
 * about the project as a whole: a random animal for the eye, how much was
 * recorded (files) and the effort behind it (trap nights, and when the
 * cameras ran), what lives there, and how much a person has checked.
 * Sequence and observation totals depend on which labels you count, so they
 * live on the Explore tab, next to the filter that decides that.
 */

import { t } from "i18next";
import { useQuery } from "@tanstack/react-query";
import { className } from "../../lib/class-name";
import { formatNumber } from "../../lib/numbers";
import { useParams } from "react-router-dom";

import { statisticsApi } from "../../api/statistics";
import { AnimalPhotosCard } from "../../components/dashboard/AnimalPhotosCard";
import { EffortCalendarCard } from "../../components/dashboard/EffortCalendarCard";
import { MissingDatesBanner } from "../../components/dashboard/MissingDatesWarning";
import { StatTile } from "../../components/dashboard/StatTile";
import { VerificationProgressChart } from "../../components/dashboard/VerificationProgressChart";
import { WildlifeChart } from "../../components/dashboard/WildlifeChart";
import { formatCameraDate } from "../../lib/datetime";
import { shareNote } from "../../lib/share";

// The overview sends "YYYY-MM-DD HH:MM:SS"; the T makes it ISO.
const monthYear = (stamp: string) =>
  formatCameraDate(stamp.replace(" ", "T"), { month: "short", year: "numeric" });

export default function DashboardOverview() {
  const { projectId } = useParams<{ projectId: string }>();
  const id = projectId as string;

  const { data: overview, isLoading: overviewLoading } = useQuery({
    queryKey: ["statistics", "overview", id],
    queryFn: () => statisticsApi.getOverview(id),
  });
  const { data: categories } = useQuery({
    queryKey: ["statistics", "categories", id],
    queryFn: () => statisticsApi.getDetectionCategories(id),
  });

  // From the overview, which already works trap nights out; asking the
  // summary as well computed them twice and slowed big projects down.
  const trapNights = overview?.trap_nights ?? 0;
  const span =
    overview?.first_file_date && overview.last_file_date
      ? t("common.fromTo", "{{from}} to {{to}}", {
          from: monthYear(overview.first_file_date),
          to: monthYear(overview.last_file_date),
        })
      : null;

  return (
    <div className="space-y-6">
      <MissingDatesBanner projectId={id} />

      {/* Two columns that each flow on their own, as on Explore, so no
          card is stretched to a neighbour's height. Verification fills
          the right column to end level with the left; its list scrolls. */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="flex flex-col gap-6">
          {/* Hidden when nothing is confident enough. */}
          <AnimalPhotosCard projectId={id} variant="hero" />
          <WildlifeChart projectId={id} trapNights={trapNights} />
        </div>
        <div className="flex flex-col gap-6">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <StatTile
              label={t("common.files", "Files")}
              value={formatNumber(overview?.total_files ?? 0)}
              note={
                categories
                  ? shareNote([
                      // Per detector class, named as the info sheets name it.
                      ...Object.entries(categories.classes).map(
                        ([name, count]) => ({ label: className(name), count }),
                      ),
                      { label: t("common.empty", "Empty"), count: categories.empty },
                    ])
                  : undefined
              }
              loading={overviewLoading}
            />
            <StatTile
              label={t("common.trapNights", "Trap nights")}
              value={formatNumber(trapNights)}
              note={
                overview
                  ? [
                      // Only what exists: "0 sites" is noise.
                      overview.total_sites > 0 &&
                        t("dashboard.tile.siteCount", {
                          count: overview.total_sites,
                          number: formatNumber(overview.total_sites),
                          defaultValue_one: "{{number}} site",
                          defaultValue_other: "{{number}} sites",
                        }),
                      overview.total_deployments > 0 &&
                        t("dashboard.tile.deploymentCount", {
                          count: overview.total_deployments,
                          number: formatNumber(overview.total_deployments),
                          defaultValue_one: "{{number}} deployment",
                          defaultValue_other: "{{number}} deployments",
                        }),
                      span,
                    ]
                      .filter(Boolean)
                      .join(" · ")
                  : undefined
              }
              loading={overviewLoading}
            />
          </div>
          <EffortCalendarCard projectId={id} />
          <VerificationProgressChart projectId={id} className="flex-1" />
        </div>
      </div>
    </div>
  );
}

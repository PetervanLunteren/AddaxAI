/**
 * Summary metrics cards for the Insights → Deployment timeline page.
 *
 * Mirrors the dashboard summary-card style (title + big value on the
 * left, tinted icon box on the right) so the two views feel coherent.
 */

import { t } from "i18next";
import {
  CalendarDays,
  Camera,
  FolderOpen,
  Hourglass,
  MapPin,
} from "lucide-react";
import { formatNumber } from "../../lib/numbers";
import { formatLocale } from "../../lib/locale";
import type { LucideIcon } from "lucide-react";

import type { TimelineMetrics } from "../../api/timeline";
import { Card, CardContent } from "../ui/card";

interface DeploymentTimelineMetricsProps {
  metrics: TimelineMetrics | undefined;
  loading: boolean;
}

const CARD_COLOR = "#0f6064";

function compact(n: number): string {
  if (n < 10_000) return formatNumber(n);
  return n.toLocaleString(formatLocale(), {
    notation: "compact",
    maximumFractionDigits: 1,
  });
}

function formatMedian(value: number | null): string {
  if (value === null) return "–";
  const rounded = Math.round(value * 10) / 10;
  return t("timeline.metrics.days", "{{number}} d", { number: formatNumber(rounded) });
}

interface SummaryCard {
  id: string;
  title: string;
  fullTitle?: string;
  value: string;
  icon: LucideIcon;
}

export function DeploymentTimelineMetrics({
  metrics,
  loading,
}: DeploymentTimelineMetricsProps) {
  const cards: SummaryCard[] = [
    {
      id: "sites",
      title: t("common.sites", "Sites"),
      value: loading && !metrics ? "..." : compact(metrics?.site_count ?? 0),
      icon: MapPin,
    },
    {
      id: "deployments",
      title: t("common.deployments", "Deployments"),
      value: loading && !metrics ? "..." : compact(metrics?.deployment_count ?? 0),
      icon: FolderOpen,
    },
    {
      id: "trap-nights",
      title: t("common.trapNights", "Trap nights"),
      value: loading && !metrics ? "..." : compact(metrics?.total_trap_nights ?? 0),
      icon: CalendarDays,
    },
    {
      id: "median-length",
      title: t("timeline.metrics.median", "Median length"),
      fullTitle: t("timeline.metrics.medianFull", "Median deployment length"),
      value:
        loading && !metrics
          ? "..."
          : formatMedian(metrics?.median_deployment_length_days ?? null),
      icon: Hourglass,
    },
    {
      id: "max-cameras",
      title: t("timeline.metrics.max", "Max cameras"),
      fullTitle: t("timeline.metrics.maxFull", "Max concurrent cameras"),
      value:
        loading && !metrics
          ? "..."
          : compact(metrics?.max_concurrent_cameras ?? 0),
      icon: Camera,
    },
  ];

  return (
    <div className="grid gap-4 grid-cols-2 md:grid-cols-3 xl:grid-cols-5">
      {cards.map((card) => (
        <Card key={card.id}>
          <CardContent className="p-4">
            <div className="flex items-center justify-between">
              <div>
                <p
                  className="text-sm font-medium text-muted-foreground"
                  title={card.fullTitle}
                >
                  {card.title}
                </p>
                <p className="text-2xl font-bold mt-1">{card.value}</p>
              </div>
              <div
                className="p-3 rounded-lg"
                style={{ backgroundColor: `${CARD_COLOR}20` }}
              >
                <card.icon className="h-6 w-6" style={{ color: CARD_COLOR }} />
              </div>
            </div>
          </CardContent>
        </Card>
      ))}
    </div>
  );
}

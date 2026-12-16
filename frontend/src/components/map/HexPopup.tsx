/**
 * Popup shown when a user clicks a hexagon. Aggregates all sites
 * within the hex and lists them alphabetically with their individual
 * rates.
 */

import { t } from "i18next";
import type { HexCell } from "../../lib/hex-grid";
import { formatNumber } from "../../lib/numbers";
import { formatLocale } from "../../lib/locale";
import { describeRatePer100 } from "../../lib/trap-night-rate";

interface HexPopupProps {
  hexCell: HexCell;
}

export function HexPopup({ hexCell }: HexPopupProps) {
  const {
    trap_nights,
    observation_count,
    rate_per_100,
    site_count,
    sites,
  } = hexCell;

  const orderedSites = [...sites].sort((a, b) =>
    a.site_name.localeCompare(b.site_name, formatLocale(), { sensitivity: "base" })
  );

  return (
    <div className="p-2 min-w-[280px] max-w-[400px]">
      <div className="mb-3 pb-2 border-b border-border">
        <div className="font-semibold text-foreground mb-1 text-sm">
          {t("map.popup.aggregated", "Aggregated metrics")}
        </div>
        <div className="space-y-1 text-xs">
          <div className="flex justify-between">
            <span className="text-muted-foreground">{t("common.sites", "Sites")}</span>
            <span className="font-medium">{formatNumber(site_count)}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-muted-foreground">{t("map.popup.totalNights", "Total trap nights")}</span>
            <span className="font-medium">{formatNumber(trap_nights)}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-muted-foreground">{t("map.popup.totalObservations", "Total observations")}</span>
            <span className="font-medium">{formatNumber(observation_count)}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-muted-foreground">{t("common.rate", "Rate")}</span>
            <span className="font-medium">
              {describeRatePer100(rate_per_100)}
            </span>
          </div>
        </div>
      </div>

      <div>
        <div className="font-semibold text-foreground mb-2 text-sm">
          {t("map.popup.siteList", {
            count: orderedSites.length,
            defaultValue_one: "Site ({{count}})",
            defaultValue_other: "Sites ({{count}})",
          })}
        </div>
        <div className="scroll-shade max-h-[200px] overflow-y-auto space-y-2">
          {orderedSites.map((site) => {
            const isZero = site.observation_count === 0;
            const depSuffix =
              site.deployment_count > 1
                ? ` (${t("common.deploymentCount", {
                    count: site.deployment_count,
                    defaultValue_one: "{{count}} deployment",
                    defaultValue_other: "{{count}} deployments",
                  })})`
                : "";
            return (
              <div
                key={site.site_id}
                className="p-2 bg-muted rounded text-[11px] space-y-0.5"
              >
                <div className="font-medium text-foreground">
                  {site.site_name}
                  <span className="text-muted-foreground font-normal">{depSuffix}</span>
                </div>
                <div className="flex justify-between text-muted-foreground">
                  <span>{t("map.popup.nights", "Trap nights: {{nights}}", { nights: formatNumber(site.trap_nights) })}</span>
                  <span>
                    {t("map.popup.observations", "Obs: {{number}}", { number: formatNumber(site.observation_count) })}
                    {isZero && (
                      <span className="text-muted-foreground ml-1">{t("map.popup.empty", "(empty)")}</span>
                    )}
                  </span>
                </div>
                {!isZero && (
                  <div className="text-muted-foreground">
                    {t("map.popup.rate", "Rate: {{rate}}", { rate: describeRatePer100(site.rate_per_100) })}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}

/**
 * Popup shown when a user clicks a single-site marker.
 *
 * Shows site name as the primary identifier, the active monitoring
 * range across the site's deployments, effort + rate metrics, and a
 * per-species chip list coloured via getSpeciesColor so chips match
 * the rest of the dashboard.
 */

import { t } from "i18next";
import type { ObservationRateMapFeature } from "../../api/statistics";
import { formatNumber } from "../../lib/numbers";
import { formatCameraDate } from "../../lib/datetime";
import { resolveSpeciesName } from "../../lib/species-name-mode";
import { describeRatePer100 } from "../../lib/trap-night-rate";
import {
  getSpeciesColor,
  getContrastTextColor,
  useSpeciesColorsVersion,
} from "../../utils/species-colors";

interface SitePopupProps {
  feature: ObservationRateMapFeature;
}

export function SitePopup({ feature }: SitePopupProps) {
  // Repaint the chips when the project's colour map lands.
  useSpeciesColorsVersion();
  const {
    site_name,
    deployment_count,
    earliest_start_local,
    latest_end_local,
    trap_nights,
    observation_count,
    rate_per_100,
    species_breakdown,
  } = feature;

  const startStr = formatCameraDate(earliest_start_local);
  const endStr = latest_end_local ? formatCameraDate(latest_end_local) : null;

  return (
    <div className="p-1 min-w-[220px]">
      <div className="font-semibold text-sm mb-1">{site_name}</div>
      <div className="text-xs text-muted-foreground mb-2">
        {endStr ? t("common.fromTo", "{{from}} to {{to}}", { from: startStr, to: endStr }) : startStr}
      </div>

      <div className="space-y-1 text-xs">
        <div className="flex justify-between">
          <span className="text-muted-foreground">{t("common.deployments", "Deployments")}</span>
          <span className="font-medium">{formatNumber(deployment_count)}</span>
        </div>
        <div className="flex justify-between">
          <span className="text-muted-foreground">{t("common.trapNights", "Trap nights")}</span>
          <span className="font-medium">{formatNumber(trap_nights)}</span>
        </div>
        <div className="flex justify-between">
          <span className="text-muted-foreground">{t("common.observations", "Observations")}</span>
          <span className="font-medium">{formatNumber(observation_count)}</span>
        </div>
        <div className="flex justify-between border-t pt-1 mt-1">
          <span className="text-muted-foreground">{t("common.rate", "Rate")}</span>
          <span className="font-semibold">
            {describeRatePer100(rate_per_100)}
          </span>
        </div>
      </div>

      {species_breakdown.length > 0 && (
        <div className="mt-3 pt-2 border-t">
          <div className="text-xs font-semibold text-muted-foreground mb-1">
            {t("common.topSpecies", "Top species")}
          </div>
          <div className="flex flex-wrap gap-1">
            {species_breakdown.slice(0, 8).map((sp) => {
              const bg = getSpeciesColor(sp.label_taxonomy_id ?? sp.label);
              const fg = getContrastTextColor(bg);
              return (
                <span
                  key={`${sp.label_taxonomy_id ?? sp.label}`}
                  className="rounded px-1.5 py-0.5 text-[10px] font-medium"
                  style={{ backgroundColor: bg, color: fg }}
                >
                  {resolveSpeciesName(sp)}
                </span>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}

/**
 * Site info sheet.
 *
 * Read-only side drawer triggered from the Sites table's rows. Shows a
 * small map marker, site metadata, and stats aggregated across every
 * deployment at the site. Buttons: Edit (opens the Add / edit site
 * modal), Show (opens Google Maps in the system browser), Delete
 * (opens the delete confirmation).
 */

import { useQuery } from "@tanstack/react-query";
import { t } from "i18next";
import { ExternalLink, Pencil, Trash2 } from "lucide-react";

import { sitesApi, type SiteInfo } from "../../api/sites";
import { formatCameraDateTime } from "../../lib/datetime";
import { formatNumber, formatPercent } from "../../lib/numbers";
import { resolveSpeciesName } from "../../lib/species-name-mode";
import { describeRatePer100 } from "../../lib/trap-night-rate";
import { Button } from "../ui/button";
import {
  IdWithCopy,
  NotSet,
  ObservationCategoriesSection,
  Row,
  Section,
  formatBytes,
} from "../ui/info-sheet-parts";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from "../ui/sheet";
import { Separator } from "../ui/separator";
import { TagPills } from "../ui/tag-pills";
import { SiteLocationMap } from "./SiteLocationMap";

interface SiteInfoSheetProps {
  siteId: string | null;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  /** Opens the Edit dialog for this site. Parent closes the sheet. */
  onEdit?: () => void;
  /** Opens the Delete confirmation for this site. Parent closes the sheet. */
  onDelete?: () => void;
}

export function SiteInfoSheet({
  siteId,
  open,
  onOpenChange,
  onEdit,
  onDelete,
}: SiteInfoSheetProps) {
  const { data, isLoading, isError } = useQuery({
    queryKey: ["sites", siteId, "info"],
    queryFn: () => sitesApi.getInfo(siteId!),
    enabled: open && !!siteId,
  });

  const googleMapsUrl = data
    ? `https://www.google.com/maps/search/?api=1&query=${data.latitude},${data.longitude}`
    : undefined;

  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent className="scroll-shade w-full overflow-y-auto sm:max-w-xl">
        <SheetHeader>
          <SheetTitle>{t("sites.info.title", "Site info")}</SheetTitle>
          <SheetDescription>
            {t("sites.info.description", "Investigation snapshot for this site.")}
          </SheetDescription>
        </SheetHeader>

        <div className="mt-4 grid grid-cols-3 gap-2">
          <Button
            type="button"
            variant="outline"
            onClick={onEdit}
            disabled={!onEdit}
          >
            <Pencil className="mr-2 h-4 w-4" />
            {t("common.edit", "Edit")}
          </Button>
          <Button
            type="button"
            variant="outline"
            onClick={() =>
              googleMapsUrl &&
              window.open(googleMapsUrl, "_blank", "noopener,noreferrer")
            }
            disabled={!googleMapsUrl}
            title={t("sites.info.openMaps", "Open in Google Maps")}
          >
            <ExternalLink className="mr-2 h-4 w-4" />
            {t("sites.info.show", "Show")}
          </Button>
          <Button
            type="button"
            variant="outline"
            className="text-destructive hover:text-destructive"
            onClick={onDelete}
            disabled={!onDelete}
          >
            <Trash2 className="mr-2 h-4 w-4" />
            {t("common.delete", "Delete")}
          </Button>
        </div>

        {isLoading && (
          <p className="mt-6 text-sm text-muted-foreground">{t("common.loading", "Loading...")}</p>
        )}
        {isError && (
          <p className="mt-6 text-sm text-destructive">
            {t("sites.info.failed", "Could not load site info.")}
          </p>
        )}
        {data && <InfoBody info={data} />}
      </SheetContent>
    </Sheet>
  );
}

function InfoBody({ info }: { info: SiteInfo }) {
  const firstLast =
    info.first_captured_at_local && info.last_captured_at_local
      ? t("common.fromTo", "{{from}} to {{to}}", {
          from: formatCameraDateTime(info.first_captured_at_local),
          to: formatCameraDateTime(info.last_captured_at_local),
        })
      : null;
  const hasTags = Object.keys(info.tags).length > 0;

  return (
    <div className="mt-6 space-y-6 text-sm">
      <SiteLocationMap latitude={info.latitude} longitude={info.longitude} />

      <Section title={t("common.reference", "Reference")}>
        <Row label={t("sites.info.id", "Site ID")} value={<IdWithCopy value={info.site_id} />} />
      </Section>

      <Separator />

      <Section title={t("common.metadata", "Metadata")}>
        <Row
          label={t("common.coordinates", "Coordinates")}
          value={`${info.latitude.toFixed(4)}, ${info.longitude.toFixed(4)}`}
        />
        <Row
          label={t("sites.column.elevation", "Elevation")}
          value={
            info.elevation_m === null ? (
              <NotSet />
            ) : (
              `${formatNumber(info.elevation_m)} m`
            )
          }
        />
        <Row label={t("sites.filter.habitat", "Habitat")} value={info.habitat_type ?? <NotSet />} />
        <Row label={t("common.notes", "Notes")} value={info.notes ?? <NotSet />} />
        <Row
          label={t("common.tags", "Tags")}
          value={hasTags ? <TagPills tags={info.tags} /> : <NotSet />}
        />
      </Section>

      <Separator />

      <Section title={t("common.deployments", "Deployments")}>
        <Row
          label={t("common.count", "Count")}
          value={formatNumber(info.deployment_count)}
        />
        <Row label={t("common.firstLastFile", "First / last file")} value={firstLast ?? <NotSet />} />
        <Row
          label={t("common.trapNights", "Trap nights")}
          value={
            info.trap_nights === null ? (
              <NotSet />
            ) : (
              formatNumber(info.trap_nights)
            )
          }
        />
      </Section>

      <Separator />

      <Section title={t("common.files", "Files")}>
        <Row
          label={t("common.count", "Count")}
          value={t(
            "common.fileCounts",
            "{{total}} total ({{images}} images, {{videos}} videos)",
            {
              total: formatNumber(info.files.total),
              images: formatNumber(info.files.images),
              videos: formatNumber(info.files.videos),
            },
          )}
        />
        <Row label={t("common.sizeOnDisk", "Size on disk")} value={formatBytes(info.total_size_bytes)} />
        <Row
          label={t("common.verified", "Verified")}
          value={
            <span>
              {formatNumber(info.verification.verified)} /{" "}
              {formatNumber(info.verification.total)}
              {info.verification.total > 0 && (
                <span className="ml-2 text-muted-foreground">
                  (
                  {formatPercent(info.verification.verified / info.verification.total)}
                  )
                </span>
              )}
            </span>
          }
        />
      </Section>

      <Separator />

      <Section title={t("common.observations", "Observations")}>
        <Row label={t("common.sequences", "Sequences")} value={formatNumber(info.sequence_count)} />
        <Row
          label={t("common.observations", "Observations")}
          value={formatNumber(info.observation_count)}
        />
        <Row
          label={t("common.rate", "Rate")}
          value={
            info.observation_rate_per_100_trap_nights === null ? (
              <NotSet />
            ) : (
              describeRatePer100(info.observation_rate_per_100_trap_nights)
            )
          }
        />
      </Section>

      <Separator />

      <ObservationCategoriesSection categories={info.detection_categories} />

      <Separator />

      <Section title={t("common.topSpecies", "Top species")}>
        {info.top_species.length === 0 ? (
          <p className="text-muted-foreground">{t("common.noClassifiedObservations", "No classified observations.")}</p>
        ) : (
          <ol className="space-y-1">
            {info.top_species.map((s, i) => (
              <li
                key={s.label}
                className="flex items-baseline justify-between gap-4"
              >
                <span className="truncate">
                  <span className="tabular-nums text-muted-foreground">
                    {i + 1}.
                  </span>{" "}
                  {resolveSpeciesName(s)}
                </span>
                <span className="tabular-nums">
                  {formatNumber(s.count)}
                </span>
              </li>
            ))}
          </ol>
        )}
      </Section>
    </div>
  );
}

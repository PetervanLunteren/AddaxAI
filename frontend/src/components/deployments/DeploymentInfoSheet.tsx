/**
 * Deployment info sheet.
 *
 * Read-only side drawer triggered from the Deployments table's row
 * dropdown. Shows investigation-level metadata that isn't in the row:
 * folder path, file-type split, size on disk, verification progress,
 * sequence / observation counts, detection-category breakdown, top
 * species, trap nights + rate, mean detection / classification
 * confidence, first and last capture timestamps. Plus jump-to links
 * for Verify (filtered by this deployment's site) and Dashboard.
 */

import { t } from "i18next";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { formatNumber, formatPercent } from "../../lib/numbers";
import { useState } from "react";
import { toast } from "sonner";
import { FolderOpen, Pencil, Play, Ruler, Scissors, Trash2 } from "lucide-react";

import { deploymentsApi, type DeploymentInfo } from "../../api/deployments";
import { distanceApi } from "../../api/distance";
import type { DistanceStatus } from "../../api/types";
import { formatMetres } from "../../lib/distance-reference";
import { distanceStatusLabel, needsDistanceRun } from "../../lib/distance-status";
import { formatCameraDateTime } from "../../lib/datetime";
import { invalidateAfterReferenceChange } from "../../lib/invalidate-label-queries";
import { isElectron } from "../../lib/platform";
import { resolveSpeciesName } from "../../lib/species-name-mode";
import { describeRatePer100 } from "../../lib/trap-night-rate";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "../ui/alert-dialog";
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

interface DeploymentInfoSheetProps {
  deploymentId: string | null;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  /** Opens the Edit dialog for this deployment. Parent closes the sheet. */
  onEdit?: () => void;
  /** Opens the Split dialog for this deployment. Parent closes the sheet. */
  onSplit?: () => void;
  /** Opens the Delete confirmation for this deployment. Parent closes the sheet. */
  onDelete?: () => void;
  /** Opens the reference points of distance estimation. Parent closes the sheet. */
  onDistance?: () => void;
  /** The deployment's distance status, from the Deployments page's stats. */
  distanceStatus?: DistanceStatus | null;
  /** Starts a distance run for this deployment. Parent closes the sheet. */
  onEstimate?: () => void;
}

export function DeploymentInfoSheet({
  deploymentId,
  open,
  onOpenChange,
  onEdit,
  onSplit,
  onDelete,
  onDistance,
  distanceStatus,
  onEstimate,
}: DeploymentInfoSheetProps) {
  const { data, isLoading, isError } = useQuery({
    queryKey: ["deployments", deploymentId, "info"],
    queryFn: () => deploymentsApi.getInfo(deploymentId!),
    enabled: open && !!deploymentId,
  });

  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent className="scroll-shade w-full overflow-y-auto sm:max-w-xl">
        <SheetHeader>
          <SheetTitle>{t("deploymentInfo.sheet.title", "Deployment info")}</SheetTitle>
          <SheetDescription>
            {t("deploymentInfo.sheet.description", "Investigation snapshot for this deployment.")}
          </SheetDescription>
        </SheetHeader>

        <div className="mt-4 grid grid-cols-2 gap-2">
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
              data?.folder_path && window.electronAPI?.openPath(data.folder_path)
            }
            disabled={!data?.folder_path}
            title={
              !data?.folder_path
                ? t("deployments.folder.notSet", "No folder path set")
                : isElectron()
                  ? t("deploymentInfo.folder.explorer", "Open in file explorer")
                  : t("deploymentInfo.folder.desktopOnly", "Only works in the desktop app")
            }
          >
            <FolderOpen className="mr-2 h-4 w-4" />
            {t("deploymentInfo.folder.open", "Open folder")}
          </Button>
          <Button
            type="button"
            variant="outline"
            onClick={onSplit}
            disabled={!onSplit || !data?.folder_path}
          >
            <Scissors className="mr-2 h-4 w-4" />
            {t("deployments.action.split", "Split")}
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
            {t("deploymentInfo.sheet.failed", "Could not load deployment info.")}
          </p>
        )}
        {data && deploymentId && (
          <InfoBody
            info={data}
            deploymentId={deploymentId}
            onDistance={onDistance}
            distanceStatus={distanceStatus ?? null}
            onEstimate={onEstimate}
          />
        )}
      </SheetContent>
    </Sheet>
  );
}

function InfoBody({
  info,
  deploymentId,
  onDistance,
  distanceStatus,
  onEstimate,
}: {
  info: DeploymentInfo;
  deploymentId: string;
  onDistance?: () => void;
  distanceStatus: DistanceStatus | null;
  onEstimate?: () => void;
}) {
  const firstLast =
    info.first_captured_at_local && info.last_captured_at_local
      ? t("common.fromTo", "{{from}} to {{to}}", {
          from: formatCameraDateTime(info.first_captured_at_local),
          to: formatCameraDateTime(info.last_captured_at_local),
        })
      : null;

  return (
    <div className="mt-6 space-y-6 text-sm">
      <Section title={t("common.reference", "Reference")}>
        <Row
          label={t("deploymentInfo.sheet.id", "Deployment ID")}
          value={<IdWithCopy value={info.deployment_id} />}
        />
      </Section>

      <Separator />

      <Section title={t("deploymentInfo.section.location", "Location")}>
        <Row label={t("deploymentInfo.folder.path", "Path")} value={info.folder_path ?? <NotSet />} />
        <Row label={t("deployments.badge.paired", "Paired cameras")} value={info.paired_cameras ? t("deploymentInfo.paired.yes", "Yes") : t("deploymentInfo.paired.no", "No")} />
        <Row label={t("deployments.column.site", "Site")} value={info.site_name} />
      </Section>

      <Separator />

      <DistanceSection
        deploymentId={deploymentId}
        status={distanceStatus}
        onDistance={onDistance}
        onEstimate={onEstimate}
      />

      <Separator />

      <Section title={t("deploymentInfo.section.dates", "Dates")}>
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

      {info.warnings && info.warnings.length > 0 && (
        <>
          <Separator />
          <DeploymentWarningsSection warnings={info.warnings} />
        </>
      )}
    </div>
  );
}

function describeWarningType(type: string): string {
  switch (type) {
    case "video_processing_failure":
      return t("deploymentInfo.warning.unreadable", "Could not be read");
    case "video_frames_failed":
      return t("deploymentInfo.warning.frames", "Some frames not analysed");
    case "skipped_by_media_filter":
      // Not a fault: the user asked for this. It is listed because the files
      // are absent from every count and export, so the deployment has to say
      // they exist.
      return t("deploymentInfo.warning.mediaFilter", "Skipped by 'Media to analyse'");
    default:
      return type;
  }
}

function DeploymentWarningsSection({
  warnings,
}: {
  warnings: NonNullable<DeploymentInfo["warnings"]>;
}) {
  // Files with no capture date were still analysed and live in the
  // database; they are NOT skipped. Keep them separate from the
  // genuinely-skipped files (corrupt / unreadable) so the user isn't told a
  // processed file was dropped.
  const dateless = warnings.filter((w) => w.type === "missing_timestamp");
  // A processing warning is not a skipped file. Nothing was left out of
  // the database, so it must stay out of the "Skipped files" section,
  // whose whole text says those files are absent from the dashboard.
  const processing = warnings.filter((w) => w.type === "smoothing_failed");
  const skipped = warnings.filter(
    (w) => w.type !== "missing_timestamp" && w.type !== "smoothing_failed",
  );

  // Group skipped files by type so the user reads "3 files: could not be
  // read" rather than a flat list. Inside each group the paths are listed.
  const groups = new Map<string, typeof warnings>();
  for (const w of skipped) {
    const existing = groups.get(w.type) ?? [];
    existing.push(w);
    groups.set(w.type, existing);
  }

  return (
    <>
      {skipped.length > 0 && (
        <Section title={t("deploymentInfo.skipped.title", "Skipped files")}>
          <p className="mb-3 text-xs text-muted-foreground">
            {t("deploymentInfo.skipped.count", {
              count: skipped.length,
              defaultValue_one: "{{count}} file was skipped during analysis.",
              defaultValue_other: "{{count}} files were skipped during analysis.",
            })}{" "}
            {t("deploymentInfo.skipped.help", "They are not in the database and won't appear on the dashboard.")}
          </p>
          {/* Cap visual height. Real-world deployments are 10k+ files, so a
              skip list can be hundreds of rows long; we cap the vertical
              footprint and let the user scroll. Long paths get a per-row
              horizontal scrollbar so they're not truncated. */}
          <div className="scroll-shade max-h-72 space-y-3 overflow-auto rounded-md border bg-muted/30 p-3">
            {Array.from(groups.entries()).map(([type, items]) => (
              <div key={type}>
                <div className="text-xs font-medium" style={{ color: "#882000" }}>
                  {describeWarningType(type)} ({items.length})
                </div>
                <ul className="mt-1 space-y-0.5 text-xs text-muted-foreground">
                  {items.map((w, idx) => (
                    <li
                      key={`${w.path}-${idx}`}
                      className="whitespace-nowrap font-mono"
                    >
                      {w.path}
                      {w.reason && (
                        <span className="ml-1 text-muted-foreground/60">
                          — {w.reason}
                        </span>
                      )}
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        </Section>
      )}

      {skipped.length > 0 && dateless.length > 0 && <Separator />}

      {dateless.length > 0 && (
        <Section title={t("deploymentInfo.dateless.title", "Files without a date")}>
          <p className="text-xs text-muted-foreground">
            {t("deploymentInfo.dateless.count", {
              count: dateless.length,
              defaultValue_one: "{{count}} file had no capture date.",
              defaultValue_other: "{{count}} files had no capture date.",
            })}{" "}
            {t("deploymentInfo.dateless.help", "They were still analysed and are in the database, just left out of time-based stats, charts, and trap-night effort.")}
          </p>
        </Section>
      )}

      {(skipped.length > 0 || dateless.length > 0) &&
        processing.length > 0 && <Separator />}

      {processing.length > 0 && (
        <Section title={t("deploymentInfo.section.notRun", "Steps that did not run")}>
          {processing.map((w, idx) => (
            <p key={idx} className="text-xs text-muted-foreground">
              {w.message}
            </p>
          ))}
        </Section>
      )}
    </>
  );
}


/** The reference points of distance estimation: how many, how good, the
 *  status of the distances, and the ways to set points and estimate. A
 *  paired deployment is two cameras, which one reference cannot hold, so
 *  it is told to split instead. */
function DistanceSection({
  deploymentId,
  status,
  onDistance,
  onEstimate,
}: {
  deploymentId: string;
  status: DistanceStatus | null;
  onDistance?: () => void;
  onEstimate?: () => void;
}) {
  const queryClient = useQueryClient();
  const { data } = useQuery({
    queryKey: ["distance-reference", deploymentId],
    queryFn: () => distanceApi.getReference(deploymentId),
  });
  // Removing takes the distances with it, so it asks first.
  const [confirmRemove, setConfirmRemove] = useState(false);
  const remove = useMutation({
    mutationFn: () => distanceApi.remove(deploymentId),
    onSuccess: () => {
      invalidateAfterReferenceChange(queryClient, deploymentId);
      toast.success(t("distance.remove.done", "Reference points removed"));
      setConfirmRemove(false);
    },
    onError: (err) =>
      toast.error(t("distance.remove.failed", "Could not remove the reference points"), {
        description: err instanceof Error ? err.message : String(err),
      }),
  });
  if (!data) return null;
  const reference = data.reference;

  return (
    <Section title={t("distance.info.title", "Distance")}>
      {data.paired_cameras ? (
        <p className="text-sm text-muted-foreground">
          {t("distance.info.paired", "Distance estimation needs one camera at one position. Split this deployment to set reference points per camera.")}
        </p>
      ) : (
        <>
          <Row
            label={t("distance.info.points", "Reference points")}
            value={
              // A count, so none is 0: "n/a" would say it does not apply.
              reference
                ? t("distance.info.pointsError", "{{points}}, average error {{error}}", {
                    points: reference.points.length,
                    error: formatMetres(reference.fit.expected_error_m),
                  })
                : "0"
            }
          />
          {status && (
            <Row label={t("distance.info.distances", "Distances")} value={distanceStatusLabel(status)} />
          )}
          {/* A camera that takes a photo and a video per trigger: only the
              kind its reference image is can be measured. Said here,
              because no run takes these files or names them. */}
          {status && status.other_shape_files > 0 && (
            <Row
              label={t("distance.info.noDistance", "No distance")}
              value={t("distance.info.otherShape", {
                count: status.other_shape_files,
                defaultValue_one: "{{count}} file is not the shape of the reference image",
                defaultValue_other: "{{count}} files are not the shape of the reference image",
              })}
            />
          )}
          {/* The same buttons as the sheet's own actions at the top. */}
          <div className="grid grid-cols-2 gap-2 pt-1">
            <Button type="button" variant="outline" onClick={onDistance}
              disabled={!onDistance}>
              <Ruler className="mr-2 h-4 w-4" />
              {reference ? t("distance.info.editPoints", "Edit reference points") : t("distance.info.setPoints", "Set reference points")}
            </Button>
            {onEstimate && status && needsDistanceRun(status) && (
              <Button type="button" variant="outline" onClick={onEstimate}>
                <Play className="mr-2 h-4 w-4" />
                {t("deployments.action.estimate", "Estimate distances")}
              </Button>
            )}
            {reference && (
              <Button type="button" variant="outline"
                className="text-destructive hover:text-destructive"
                onClick={() => setConfirmRemove(true)}>
                <Trash2 className="mr-2 h-4 w-4" />
                {t("distance.remove.button", "Remove reference points")}
              </Button>
            )}
          </div>
          <AlertDialog open={confirmRemove} onOpenChange={setConfirmRemove}>
            <AlertDialogContent>
              <AlertDialogHeader>
                <AlertDialogTitle>{t("distance.remove.title", "Remove the reference points?")}</AlertDialogTitle>
                <AlertDialogDescription>
                  {t("distance.remove.help", "This also removes the distances of this deployment, because they were estimated with these points.")}
                </AlertDialogDescription>
              </AlertDialogHeader>
              <AlertDialogFooter>
                <AlertDialogCancel>{t("common.cancel", "Cancel")}</AlertDialogCancel>
                <AlertDialogAction
                  onClick={(e) => {
                    e.preventDefault();
                    remove.mutate();
                  }}
                  disabled={remove.isPending}
                  className="bg-destructive text-destructive-foreground hover:bg-destructive/90"
                >
                  {remove.isPending ? t("distance.remove.busy", "Removing...") : t("distance.remove.confirm", "Remove")}
                </AlertDialogAction>
              </AlertDialogFooter>
            </AlertDialogContent>
          </AlertDialog>
        </>
      )}
    </Section>
  );
}

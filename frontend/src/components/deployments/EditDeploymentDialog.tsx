/**
 * Edit deployment dialog.
 *
 * Metadata-only: site, datetime offset, paired cameras, notes, tags. Folder linking
 * is handled by the per-group RelinkGroupBanner at the top of the
 * deployments page.
 */

import { t } from "i18next";
import { useEffect, useState } from "react";
import { Trans } from "react-i18next";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Pencil } from "lucide-react";
import { deploymentsApi } from "../../api/deployments";
import type { DeploymentResponse } from "../../api/types";
import { useFolderScan } from "../../hooks/useFolderScan";
import { useTaskProgress } from "../../hooks/useTaskProgress";
import { invalidateProjectData } from "../../lib/invalidate-project";
import {
  showReprocessFailed,
  startReprocessIfNeeded,
  warnIfDeploymentsSkipped,
} from "../../lib/reprocessSettings";
import { camerasFromSampleFiles, formatOffsetSummary } from "../../lib/utils";

/** Same keys with the same non-zero values. */
function sameOffsets(a: Record<string, number>, b: Record<string, number>): boolean {
  const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
  for (const k of keys) if ((a[k] ?? 0) !== (b[k] ?? 0)) return false;
  return true;
}
import { ApplySettingsModal } from "../settings/ApplySettingsModal";
import { Button } from "../ui/button";
import { Callout } from "../ui/callout";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "../ui/dialog";
import { Label } from "../ui/label";
import { Textarea } from "../ui/textarea";
import { TagsEditor } from "../ui/tags-editor";
import { AddSiteModal } from "../analyses/AddSiteModal";
import { DatetimeOffsetModal } from "../analyses/DatetimeOffsetModal";
import { PairedCamerasCheckbox } from "../analyses/PairedCamerasCheckbox";
import { invalidateAfterReferenceChange } from "../../lib/invalidate-label-queries";
import { SiteSelector } from "../analyses/SiteSelector";

interface EditDeploymentDialogProps {
  deployment: DeploymentResponse;
  projectId: string;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  /** Opens the Split dialog for the same deployment. Parent is expected to
   * close this Edit dialog before opening the Split one. */
  onSplit?: () => void;
  /** Whether the deployment has reference points for distance estimation.
   *  Pairing its cameras removes them, and the dialog says so first. */
  hasReferencePoints: boolean;
}

export function EditDeploymentDialog({
  deployment,
  projectId,
  open,
  onOpenChange,
  onSplit,
  hasReferencePoints,
}: EditDeploymentDialogProps) {
  const queryClient = useQueryClient();

  const [siteId, setSiteId] = useState<string | null>(deployment.site_id);
  const [datetimeOffset, setDatetimeOffset] = useState<number>(
    deployment.datetime_offset_seconds ?? 0
  );
  const [pairedCameras, setPairedCameras] = useState<boolean>(
    deployment.paired_cameras
  );
  const [cameraOffsets, setCameraOffsets] = useState<Record<string, number>>(
    deployment.camera_offsets ?? {}
  );
  const [notes, setNotes] = useState<string>(deployment.notes ?? "");
  const [tags, setTags] = useState<Record<string, string>>(deployment.tags ?? {});
  const [offsetModalOpen, setOffsetModalOpen] = useState(false);
  const [showAddSiteModal, setShowAddSiteModal] = useState(false);
  // A paired-cameras change regroups the deployment's sequences in the
  // PATCH and then needs a reprocess so smoothing runs on the new
  // grouping. Same job and same modal as saving analysis settings.
  const [reprocessJobId, setReprocessJobId] = useState<string | null>(null);

  // Reset all state when the modal opens with a different deployment
  useEffect(() => {
    if (open) {
      setSiteId(deployment.site_id);
      setDatetimeOffset(deployment.datetime_offset_seconds ?? 0);
      setPairedCameras(deployment.paired_cameras);
      setCameraOffsets(deployment.camera_offsets ?? {});
      setNotes(deployment.notes ?? "");
      setTags(deployment.tags ?? {});
    }
  }, [open, deployment]);

  // Only scan the folder when the dialog is open AND the folder is
  // known to be valid — otherwise the scan just errors out.
  const canAdjustDates =
    open && deployment.folder_status === "valid" && !!deployment.folder_path;
  const { data: scanResult } = useFolderScan(
    canAdjustDates ? deployment.folder_path : null
  );

  const pairedChanged = pairedCameras !== deployment.paired_cameras;
  // Offsets are sent as {} when the pair is turned off, which un-shifts.
  const effectiveCameraOffsets = pairedCameras ? cameraOffsets : {};
  const cameraOffsetsChanged = !sameOffsets(
    effectiveCameraOffsets,
    deployment.camera_offsets ?? {}
  );
  // Both change the sequence grouping: the PATCH regroups, then a reprocess
  // re-runs smoothing on the new grouping.
  const needsReprocess = pairedChanged || cameraOffsetsChanged;

  const invalidateAfterSave = () => {
    queryClient.invalidateQueries({ queryKey: ["deployments", projectId] });
    queryClient.invalidateQueries({ queryKey: ["deployment-stats", projectId] });
    queryClient.invalidateQueries({ queryKey: ["sites-with-stats", projectId] });
    // Slideout uses ["deployments", deploymentId, "info"], not the
    // project-scoped key above, so it needs its own invalidation.
    queryClient.invalidateQueries({
      queryKey: ["deployments", deployment.id, "info"],
    });
    // Offset changes shift every File.captured_at_local in the
    // deployment, which feeds sequences, dashboard charts, the
    // verification grid, and timeline insights. Invalidate broadly
    // so views that read off file timestamps refresh too.
    queryClient.invalidateQueries({ queryKey: ["sequences"] });
    queryClient.invalidateQueries({ queryKey: ["files"] });
    queryClient.invalidateQueries({ queryKey: ["statistics"] });
    // Pairing removed the reference points and the distances with them.
    if (hasReferencePoints && pairedChanged) {
      invalidateAfterReferenceChange(queryClient, deployment.id);
    }
  };

  const updateMutation = useMutation({
    mutationFn: async () => {
      await deploymentsApi.update(deployment.id, {
        site_id: siteId,
        datetime_offset_seconds: datetimeOffset || null,
        paired_cameras: pairedCameras,
        camera_offsets: effectiveCameraOffsets,
        notes: notes.trim() || null,
        tags,
      });
      // The PATCH already regrouped the sequences; the reprocess re-runs
      // smoothing on them. Null when the project has no classifications.
      return needsReprocess ? await startReprocessIfNeeded(projectId) : null;
    },
    onSuccess: (jobId) => {
      if (jobId) {
        setReprocessJobId(jobId);
        return; // modal takes over; dialog closes in onComplete
      }
      invalidateAfterSave();
      onOpenChange(false);
    },
  });

  const reprocessProgress = useTaskProgress({
    taskId: reprocessJobId,
    onComplete: (data) => {
      setReprocessJobId(null);
      warnIfDeploymentsSkipped(data);
      // The reprocess rewrote labels and sequences project-wide.
      invalidateProjectData(queryClient, projectId);
      invalidateAfterSave();
      onOpenChange(false);
    },
    // The PATCH saved the edit, so the dialog closes as after any save. A
    // form left open would be clean, and its Save would start no new job.
    onError: (reason) => {
      setReprocessJobId(null);
      invalidateProjectData(queryClient, projectId);
      invalidateAfterSave();
      showReprocessFailed(reason);
      onOpenChange(false);
    },
  });

  const offsetButtonDisabled =
    deployment.folder_status !== "valid" || !scanResult;
  const offsetLabel = formatOffsetSummary(datetimeOffset, effectiveCameraOffsets);

  return (
    <>
      <Dialog open={open} onOpenChange={onOpenChange}>
        <DialogContent className="max-w-2xl max-h-[90vh] overflow-y-auto">
          <DialogHeader>
            <DialogTitle>{t("deploymentEdit.dialog.title", "Edit deployment")}</DialogTitle>
            <DialogDescription>
              {t("deploymentEdit.dialog.description", "Update this deployment's metadata")}
            </DialogDescription>
          </DialogHeader>

          <div className="space-y-4">
            {/* Site picker. Optional: leaving it blank marks the
                deployment as site-less (batch or unknown location).
                Reuses the analyses SiteSelector so the [+] new-site
                affordance is consistent across the app. */}
            <div>
              <SiteSelector
                projectId={projectId}
                value={siteId}
                onChange={setSiteId}
                onAddNew={() => setShowAddSiteModal(true)}
              />
              {onSplit && (
                <p className="mt-1 text-xs text-muted-foreground">
                  <Trans
                    i18nKey="deploymentEdit.site.splitHelp"
                    defaults="If this deployment contains files from multiple sites, <split>split</split> it first, then assign each part its site."
                    components={{
                      split: (
                        <button
                          type="button"
                          onClick={onSplit}
                          className="text-primary underline underline-offset-2"
                        />
                      ),
                    }}
                  />
                </p>
              )}
            </div>

            {/* Datetime offset (opens DatetimeOffsetModal on click) */}
            <div className="space-y-2">
              <Label>{t("deploymentEdit.offset.label", "Datetime offset")}</Label>
              <Button
                type="button"
                variant="outline"
                className="w-full justify-between font-normal"
                disabled={offsetButtonDisabled}
                onClick={() => setOffsetModalOpen(true)}
                title={
                  deployment.folder_status !== "valid"
                    ? t("deploymentEdit.offset.relinkFirst", "Relink the folder first to adjust dates")
                    : undefined
                }
              >
                <span
                  className={
                    datetimeOffset === 0 ? "text-muted-foreground" : ""
                  }
                >
                  {offsetLabel}
                </span>
                <Pencil className="h-4 w-4 opacity-50" />
              </Button>
            </div>

            {/* Paired cameras. Changing it regroups this deployment's
                sequences on save, so say what that costs before the click. */}
            <div className="space-y-3">
              <PairedCamerasCheckbox
                checked={pairedCameras}
                onChange={setPairedCameras}
              />
              {needsReprocess && (
                <Callout variant="warning" size="compact">
                  {t("deploymentEdit.paired.regroup", "Saving regroups this deployment's sequences. Confirmed counts stay only on sequences whose files stay together.")}
                </Callout>
              )}
              {/* Paired cameras never hold reference points or distances:
                  two views, and one reference image fits one. */}
              {hasReferencePoints && pairedCameras && !deployment.paired_cameras && (
                <Callout variant="warning" size="compact">
                  {t("deploymentEdit.paired.removesPoints", "Saving also removes the reference points and the distances of this deployment. Paired cameras cannot have them.")}
                </Callout>
              )}
            </div>

            {/* Notes */}
            <div className="space-y-2">
              <Label htmlFor="edit-deployment-notes">{t("common.notes", "Notes")}</Label>
              <p className="text-xs text-muted-foreground">
                {t("deploymentEdit.notes.help", "Free-text for your own records. Shown on the deployment's info panel.")}
              </p>
              <Textarea
                id="edit-deployment-notes"
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                maxLength={1000}
                placeholder={t("deploymentEdit.notes.example", "e.g., Lens was covered in baboon fingerprints")}
              />
            </div>

            {/* Tags */}
            <TagsEditor
              value={tags}
              onChange={setTags}
              keyPlaceholder={t("deploymentEdit.tags.keyExample", "e.g., season")}
              valuePlaceholder={t("deploymentEdit.tags.valueExample", "e.g., wet")}
              description={t("deploymentEdit.tags.help", "Labels to group and filter deployments later.")}
            />

            {updateMutation.isError && (
              <p className="text-sm font-medium text-destructive">
                {t("deploymentEdit.save.failed", "Failed to save: {{reason}}", {
                  reason:
                    updateMutation.error instanceof Error
                      ? updateMutation.error.message
                      : String(updateMutation.error),
                })}
              </p>
            )}
          </div>

          <DialogFooter>
            <Button
              type="button"
              variant="outline"
              onClick={() => onOpenChange(false)}
            >
              {t("common.cancel", "Cancel")}
            </Button>
            <Button
              type="button"
              onClick={() => updateMutation.mutate()}
              disabled={updateMutation.isPending || !!reprocessJobId}
            >
              {updateMutation.isPending || reprocessJobId
                ? t("deploymentEdit.save.busy", "Saving...")
                : t("deploymentEdit.save.button", "Save changes")}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      {/* Reprocess progress after a paired-cameras change (shared with
          the Settings page and the folder-run analysis panel) */}
      <ApplySettingsModal
        open={!!reprocessJobId}
        message={reprocessProgress.message}
        progress={reprocessProgress.progress}
        fallbackMessage={t("deploymentEdit.save.regrouping", "Regrouping...")}
      />

      {/* Datetime offset modal: only render when folder is valid + scanned */}
      {scanResult && deployment.folder_path && (
        <DatetimeOffsetModal
          open={offsetModalOpen}
          onOpenChange={setOffsetModalOpen}
          sampleFiles={scanResult.sample_files}
          folderPath={deployment.folder_path}
          currentOffsetSeconds={datetimeOffset}
          onApply={(seconds, camera) => {
            if (camera) {
              setCameraOffsets((prev) => {
                const next = { ...prev, [camera]: seconds };
                return Object.fromEntries(Object.entries(next).filter(([, s]) => s !== 0));
              });
            } else {
              setDatetimeOffset(seconds);
            }
          }}
          cameras={camerasFromSampleFiles(scanResult.sample_files)}
          pairedCameras={pairedCameras}
          cameraOffsets={effectiveCameraOffsets}
          // The queue entry's mtime opt-in is gone after analysis, so
          // derive it: when the scan finds no metadata dates, any dates
          // in the DB can only have come from file modification times,
          // and those are the reference the offset must be computed
          // against.
          useFileMtimeFallback={scanResult.missing_datetime}
        />
      )}

      {/* Add-site modal triggered by the [+] button in SiteSelector.
          Selects the newly-created site automatically. */}
      <AddSiteModal
        projectId={projectId}
        open={showAddSiteModal}
        onOpenChange={setShowAddSiteModal}
        onSiteCreated={(newSiteId) => setSiteId(newSiteId)}
      />
    </>
  );
}

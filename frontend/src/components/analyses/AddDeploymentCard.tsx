/**
 * Add Deployment Card Component
 *
 * Redesigned to match Create Project modal style.
 * Clean, simple inputs with info tooltips and inline validation.
 */

import { t } from "i18next";
import { useState } from "react";
import { Trans } from "react-i18next";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { ChevronDown, Plus, Upload } from "lucide-react";
import {
  Card,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Callout } from "@/components/ui/callout";
import { SETTING_CAPTIONS } from "@/lib/settingCaptions";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { TypeToConfirmDialog } from "@/components/ui/type-to-confirm-dialog";
import { deploymentQueueApi } from "@/api/deployment-queue";
import { deploymentsApi } from "@/api/deployments";
import { Label } from "@/components/ui/label";
import { FieldHeader } from "@/components/ui/field-header";
import { Textarea } from "@/components/ui/textarea";
import { TagsEditor } from "@/components/ui/tags-editor";
import { FolderSelector } from "./FolderSelector";
import { SiteSelector } from "./SiteSelector";
import { AddSiteModal } from "./AddSiteModal";
import { ImportDeploymentsDialog } from "./ImportDeploymentsDialog";
import { DatetimeOffsetModal } from "./DatetimeOffsetModal";
import { PairedCamerasCheckbox } from "./PairedCamerasCheckbox";
import { camerasFromSampleFiles } from "@/lib/utils";

/** Drop zero entries so {} means "no camera offsets". */
function withoutZeros(offsets: Record<string, number>): Record<string, number> {
  return Object.fromEntries(Object.entries(offsets).filter(([, s]) => s !== 0));
}
import { useFolderScan } from "@/hooks/useFolderScan";

interface AddDeploymentCardProps {
  projectId: string;
}

export function AddDeploymentCard({ projectId }: AddDeploymentCardProps) {
  const queryClient = useQueryClient();

  // Form state
  const [folderPath, setFolderPath] = useState<string | null>(null);
  const [siteId, setSiteId] = useState<string | null>(null);
  const [showAddSiteModal, setShowAddSiteModal] = useState(false);
  const [, setTouchedFields] = useState({ folder: false, site: false });
  const [datetimeOffsetSeconds, setDatetimeOffsetSeconds] = useState(0);
  const [fileMtimeChecked, setFileMtimeChecked] = useState(false);
  const [pairedCameras, setPairedCameras] = useState(false);
  // Per-camera offsets (paired cameras only), keyed by subfolder name.
  const [cameraOffsets, setCameraOffsets] = useState<Record<string, number>>({});
  const [offsetModalOpen, setOffsetModalOpen] = useState(false);
  const [notes, setNotes] = useState("");
  const [tags, setTags] = useState<Record<string, string>>({});
  // Options (paired cameras, notes, tags) are collapsed by default: all
  // are optional, all are editable later on the deployment itself, and
  // most deployments need none of them. Not persisted, matching the
  // "Advanced settings" collapsible in FolderRunModelStep.
  const [metadataOpen, setMetadataOpen] = useState(false);
  // Reprocess confirmation: shown when the folder is already a deployment.
  const [confirmReprocess, setConfirmReprocess] = useState(false);
  // The bulk alternative to this form. It lives on this card rather than in
  // the page header because this card is the create surface: the two ways to
  // add a deployment belong next to each other, the same as "Import from CSV"
  // sits beside "New site" on the Sites page.
  const [importOpen, setImportOpen] = useState(false);

  // Get folder scan results for validation
  const { data: scanResult, isLoading: isScanning } = useFolderScan(folderPath);

  // Existing queue entries and project deployments — used to block
  // re-adding a folder that's already accounted for. We block on:
  //   - any deployment in this project pointing at the same folder
  //     (it's already in the DB, no duplicates)
  //   - any queue entry with status pending/processing (it's about to
  //     become a deployment)
  // Failed queue entries do NOT block: they were never persisted as a
  // deployment, so re-adding the same folder is a legitimate retry.
  const { data: queueEntries } = useQuery({
    queryKey: ["deployment-queue", projectId],
    queryFn: () => deploymentQueueApi.list(projectId),
  });
  const { data: projectDeployments } = useQuery({
    queryKey: ["deployments", projectId],
    queryFn: () => deploymentsApi.list({ projectId }),
  });

  // Validation
  const hasFiles = scanResult && scanResult.total_count > 0;
  // Only send the opt-in while the scan still reports no capture dates.
  // Guards the case where the box is ticked and a later refetch turns up
  // real dates: the checkbox unmounts, but raw state would persist.
  const useFileMtimeFallback = Boolean(
    fileMtimeChecked && scanResult?.missing_datetime,
  );
  const blockingDeployment = folderPath
    ? projectDeployments?.find((d) => d.folder_path === folderPath)
    : undefined;
  const blockingQueueEntry = folderPath
    ? queueEntries?.find(
        (e) =>
          e.folder_path === folderPath &&
          (e.status === "pending" || e.status === "processing"),
      )
    : undefined;
  // A pending/processing queue entry still blocks (can't reprocess something
  // mid-flight). An existing deployment no longer blocks: adding it again
  // reprocesses the folder after a confirm (see handleSubmit).
  // Missing capture dates no longer block adding a deployment: the backend
  // ingests date-less files (they drop out of time-based stats), and the
  // folder scan shows a non-blocking note about it.
  const isValid = Boolean(
    folderPath && hasFiles && !blockingQueueEntry && !isScanning,
  );

  // Validation messages (for button tooltip). Site is optional (users
  // can run deployment-agnostic batches), so a missing site no longer
  // blocks submission.
  const validationMessages: string[] = [];
  if (!folderPath) {
    validationMessages.push(t("addDeployment.why.selectFolder", "Select a folder"));
  } else if (isScanning) {
    validationMessages.push(t("addDeployment.why.scanning", "Scanning folder..."));
  } else if (!hasFiles) {
    validationMessages.push(t("addDeployment.why.noImages", "Selected folder contains no images"));
  } else if (blockingQueueEntry) {
    validationMessages.push(
      blockingQueueEntry.status === "processing"
        ? t("addDeployment.why.processing", "This folder is already in the queue (status: processing). Remove it from the queue first.")
        : t("addDeployment.why.pending", "This folder is already in the queue (status: pending). Remove it from the queue first."),
    );
  }

  // One mutation for both submits. For a folder that is already a
  // deployment the request names that deployment, and the backend deletes it
  // only after every check on the new entry has passed. The delete used to
  // be a request of its own, sent first: a refused entry then left the user
  // without the old results and without a new run.
  const addToQueue = useMutation({
    mutationFn: () => {
      if (!folderPath || !scanResult) throw new Error("Select a folder");
      return deploymentQueueApi.create({
        project_id: projectId,
        folder_path: folderPath,
        site_id: siteId,
        video_count: scanResult.video_count,
        image_count: scanResult.image_count,
        datetime_offset_seconds: datetimeOffsetSeconds || null,
        use_file_mtime_fallback: useFileMtimeFallback,
        paired_cameras: pairedCameras,
        camera_offsets: pairedCameras ? cameraOffsets : {},
        notes: notes.trim() || null,
        tags,
        replace_deployment_id: blockingDeployment?.id,
      });
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["deployment-queue", projectId] });
      setConfirmReprocess(false);
      setFolderPath(null);
      setSiteId(null);
      setDatetimeOffsetSeconds(0);
      setFileMtimeChecked(false);
      setPairedCameras(false);
      setCameraOffsets({});
      setNotes("");
      setTags({});
    },
    // Also after a failure: the card says whether the folder is a deployment,
    // and that has to be what the database holds now.
    onSettled: () =>
      queryClient.invalidateQueries({ queryKey: ["deployments", projectId] }),
  });

  // The submit error, shown as a callout above the button (no window.alert:
  // it blocks the page and cannot be styled or read back by tests). The
  // mutation owns the state; dismiss resets it, and picking another folder
  // clears it too. A refused reprocess shows it in its confirm dialog as well.
  const submitError = addToQueue.error;
  const clearSubmitError = () => addToQueue.reset();

  const handleSubmit = () => {
    if (!folderPath || !scanResult) return;

    // Already a deployment: confirm the overwrite before reprocessing.
    if (blockingDeployment) {
      clearSubmitError(); // the dialog must not open on an earlier refusal
      setConfirmReprocess(true);
      return;
    }

    addToQueue.mutate();
  };

  const handleSiteCreated = (newSiteId: string) => {
    setSiteId(newSiteId);
  };

  return (
    <>
      <Card>
        {/* Only the title shares a row with the button. The description stays
            a direct child of CardHeader so it keeps the standard title-to-
            caption gap (space-y-1.5) and the full card width, matching every
            other card and the captioned fields below. Nesting it inside the
            flex row silently drops both. */}
        <CardHeader>
          <div className="flex items-center justify-between gap-3">
            <CardTitle>{t("addDeployment.card.title", "New deployment")}</CardTitle>
            {/* -my-1.5 cancels the button's extra height. A sm button is 36px
                and the title's line box is 24px, so without it the row grows
                and the caption below sits 12px lower than on a card whose
                header has no button. The button must not move the caption. */}
            <Button
              variant="outline"
              size="sm"
              className="shrink-0 -my-1.5"
              onClick={() => setImportOpen(true)}
            >
              <Upload className="mr-2 h-4 w-4" />
              {t("common.importCsv", "Import from CSV")}
            </Button>
          </div>
          {/* Which fields are optional is marked on the fields themselves,
              the same way the CSV import dialog marks its columns. Saying it
              once up here meant saying it before the reader had seen the
              fields it was talking about. */}
          <CardDescription>{t("addDeployment.card.description", "Pick a folder to add it to the queue.")}</CardDescription>
        </CardHeader>

        <CardContent className="space-y-6">
          {/* Folder selector */}
          <FolderSelector
            variant="source"
            value={folderPath}
            onChange={(path) => {
              setFolderPath(path);
              setDatetimeOffsetSeconds(0); // Reset offset when folder changes
              setCameraOffsets({}); // the cameras belong to the old folder
              setFileMtimeChecked(false); // and the file-date opt-in
              clearSubmitError(); // a stale error would describe the old folder
              setTouchedFields((prev) => ({ ...prev, folder: true }));
            }}
            datetimeOffsetSeconds={datetimeOffsetSeconds}
            cameraOffsets={cameraOffsets}
            onAdjustDates={() => setOffsetModalOpen(true)}
            missingDateNote={t("addDeployment.missingDates", "AddaxAI will still detect and classify these files, but with no date they are left out of time-based stats, charts, and trap-night effort.")}
            useFileMtimeFallback={useFileMtimeFallback}
            onUseFileMtimeFallbackChange={setFileMtimeChecked}
            caption={SETTING_CAPTIONS.folder}
          />

          {/* Site selector (optional). When the user leaves it blank
              the deployment is created without a camera site, which is
              valid for batches spanning multiple locations or backlog
              data where the location is unknown. */}
          <SiteSelector
            projectId={projectId}
            value={siteId}
            onChange={(id) => {
              setSiteId(id);
              setTouchedFields((prev) => ({ ...prev, site: true }));
            }}
            onAddNew={() => setShowAddSiteModal(true)}
            deploymentGps={scanResult?.gps_location ?? null}
          />

          {/* Options: paired cameras, notes, tags */}
          <Collapsible open={metadataOpen} onOpenChange={setMetadataOpen}>
            <CollapsibleTrigger asChild>
              <button
                type="button"
                className="flex items-center gap-2 text-left text-sm font-semibold leading-none transition-colors hover:text-primary"
              >
                <span>
                  {t("addDeployment.options.title", "Options")}
                  <span className="ml-1 font-normal text-muted-foreground">
                    {t("csvImport.columns.optional", "optional")}
                  </span>
                </span>
                <ChevronDown
                  className={`h-4 w-4 transition-transform ${
                    metadataOpen ? "rotate-180" : ""
                  }`}
                />
              </button>
            </CollapsibleTrigger>
            <CollapsibleContent className="space-y-6 pt-4">
              {/* Paired cameras: the subfolders are dependent cameras. */}
              <PairedCamerasCheckbox
                checked={pairedCameras}
                onChange={(v) => {
                  setPairedCameras(v);
                  if (!v) setCameraOffsets({}); // offsets belong to the pair
                }}
              />

              {/* Notes */}
              <div className="space-y-2">
                <FieldHeader
                  label={<Label htmlFor="deployment-notes">{t("common.notes", "Notes")}</Label>}
                  caption={t("addDeployment.options.notesHelp", "Free-text for your own records. Shown on the deployment's info panel.")}
                />
                <Textarea
                  id="deployment-notes"
                  value={notes}
                  onChange={(e) => setNotes(e.target.value)}
                  maxLength={1000}
                  placeholder={t("addDeployment.options.notesExample", "e.g., Lens was covered in baboon fingerprints")}
                />
              </div>

              {/* Tags */}
              <TagsEditor
                value={tags}
                onChange={setTags}
                keyPlaceholder={t("addDeployment.options.tagKey", "e.g., season")}
                valuePlaceholder={t("addDeployment.options.tagValue", "e.g., wet")}
                description={t("addDeployment.options.tagsHelp", "Labels to group and filter deployments later.")}
              />
            </CollapsibleContent>
          </Collapsible>
        </CardContent>

        <CardFooter className="flex-col gap-3 items-stretch">
          {submitError && (
            <Callout variant="error" size="compact" onDismiss={clearSubmitError}>
              {submitError instanceof Error
                ? submitError.message
                : t("addDeployment.error", "Something went wrong. Try again.")}
            </Callout>
          )}
          {/* Surface duplicate-blocker messages above the disabled button so
              users don't have to hover to see why they're blocked. */}
          {(blockingDeployment || blockingQueueEntry) && (
            <Callout
              variant="warning"
              size="compact"
              action={
                blockingDeployment ? (
                  <Button
                    asChild
                    variant="outline"
                    size="sm"
                    className="shrink-0 border-warning-border bg-card text-amber-900 dark:text-warning-ink hover:bg-warning-subtle"
                  >
                    <Link
                      to={`/projects/${projectId}/deployments?info=${blockingDeployment.id}`}
                    >
                      {t("common.view", "View")}
                    </Link>
                  </Button>
                ) : undefined
              }
            >
              {blockingDeployment ? (
                t("addDeployment.exists", "This folder is already a deployment in this project.")
              ) : blockingQueueEntry?.status === "processing" ? (
                <Trans
                  i18nKey="addDeployment.queued.processing"
                  defaults="This folder is already in the queue (status: <status>processing</status>)."
                  components={{ status: <strong /> }}
                />
              ) : (
                <Trans
                  i18nKey="addDeployment.queued.pending"
                  defaults="This folder is already in the queue (status: <status>pending</status>)."
                  components={{ status: <strong /> }}
                />
              )}
            </Callout>
          )}
          <TooltipProvider>
            <Tooltip>
              <TooltipTrigger asChild>
                <div className="w-full">
                  <Button
                    onClick={handleSubmit}
                    disabled={!isValid || addToQueue.isPending}
                    className="w-full"
                    size="lg"
                  >
                    <Plus className="h-4 w-4 mr-2" />
                    {addToQueue.isPending
                      ? t("addDeployment.button.adding", "Adding...")
                      : blockingDeployment
                        ? t("addDeployment.button.reprocess", "Reprocess folder")
                        : t("addDeployment.button.add", "Add to queue")}
                  </Button>
                </div>
              </TooltipTrigger>
              {!isValid && validationMessages.length > 0 && (
                <TooltipContent>
                  <div className="space-y-1">
                    {validationMessages.map((msg, index) => (
                      <p key={index} className="text-sm">
                        • {msg}
                      </p>
                    ))}
                  </div>
                </TooltipContent>
              )}
            </Tooltip>
          </TooltipProvider>
        </CardFooter>
      </Card>

      {/* Datetime offset modal */}
      {folderPath && scanResult && (
        <DatetimeOffsetModal
          open={offsetModalOpen}
          onOpenChange={setOffsetModalOpen}
          sampleFiles={scanResult.sample_files}
          folderPath={folderPath}
          currentOffsetSeconds={datetimeOffsetSeconds}
          onApply={(seconds, camera) => {
            if (camera) {
              setCameraOffsets((prev) => withoutZeros({ ...prev, [camera]: seconds }));
            } else {
              setDatetimeOffsetSeconds(seconds);
            }
          }}
          cameras={camerasFromSampleFiles(scanResult.sample_files)}
          pairedCameras={pairedCameras}
          cameraOffsets={cameraOffsets}
          useFileMtimeFallback={useFileMtimeFallback}
        />
      )}

      {/* Reprocess confirmation. A refusal is shown inside it, and trying
          again is safe: the backend deletes nothing before its checks pass. */}
      <TypeToConfirmDialog
        open={confirmReprocess}
        onOpenChange={setConfirmReprocess}
        title={t("addDeployment.reprocess.title", "Reprocess this folder?")}
        confirmWord="REPROCESS"
        confirmLabel={t("addDeployment.reprocess.confirm", "Overwrite and reprocess")}
        pendingLabel={t("addDeployment.reprocess.pending", "Reprocessing...")}
        onConfirm={() => addToQueue.mutate()}
        isPending={addToQueue.isPending}
        error={addToQueue.error?.message ?? null}
        variant="destructive"
      >
        <p className="text-sm text-muted-foreground">
          {t("addDeployment.reprocess.warning", "This folder is already in the database. Processing it again overwrites the previous predictions, including any verifications, count confirmations and distance reference points. This cannot be undone.")}
        </p>
      </TypeToConfirmDialog>

      {/* Add site modal */}
      <AddSiteModal
        projectId={projectId}
        open={showAddSiteModal}
        onOpenChange={setShowAddSiteModal}
        onSiteCreated={handleSiteCreated}
        initialLocation={
          scanResult?.gps_location
            ? { lat: scanResult.gps_location.latitude, lon: scanResult.gps_location.longitude }
            : undefined
        }
      />

      {/* Bulk alternative to the form above */}
      <ImportDeploymentsDialog
        projectId={projectId}
        open={importOpen}
        onOpenChange={setImportOpen}
      />
    </>
  );
}

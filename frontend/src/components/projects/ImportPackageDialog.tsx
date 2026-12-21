/**
 * Import a project package: pick the folder, see what the import would
 * do, confirm, watch it run, land on the project.
 *
 * The preview comes from the backend and is the whole decision surface.
 * A package whose project is not on this computer creates it; one whose
 * project is here adds its deployments, and the ones already here are
 * skipped or replaced, the user's choice. Replacing deletes this
 * computer's version of those deployments, so it goes through the
 * type-to-confirm gate every other such delete uses.
 */

import { t } from "i18next";
import { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useNavigate } from "react-router-dom";
import { toast } from "sonner";

import {
  packagesApi,
  type PackageImportResult,
  type PackagePreview,
} from "../../api/packages";
import { useTaskProgress } from "../../hooks/useTaskProgress";
import { ApiError } from "../../lib/api-client";
import { invalidateProjectData } from "../../lib/invalidate-project";
import { formatNumber } from "../../lib/numbers";
import { FolderSelector } from "../analyses/FolderSelector";
import { JobMetricsProgress } from "../export/JobMetricsProgress";
import { JobProgressModal } from "../folder-run/JobProgressModal";
import { Button } from "../ui/button";
import { Callout } from "../ui/callout";
import { CaptionedRadioGroup } from "../ui/captioned-radio-group";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "../ui/dialog";
import { TypeToConfirmDialog } from "../ui/type-to-confirm-dialog";

type Existing = "skip" | "replace";

const EXISTING_OPTIONS = [
  {
    value: "replace" as const,
    label: t("bundle.replace.label", "Replace them with the bundle's version"),
    caption:
      t("bundle.replace.help", "For work coming back from a colleague. Their labels, corrections and counts win; what this computer had for those deployments is deleted."),
  },
  {
    value: "skip" as const,
    label: t("bundle.skip.label", "Leave them as they are"),
    caption: t("bundle.skip.help", "Only the deployments that are not here yet are added."),
  },
];

interface ImportPackageDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

export function ImportPackageDialog({ open, onOpenChange }: ImportPackageDialogProps) {
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const [path, setPath] = useState("");
  const [existing, setExisting] = useState<Existing>("replace");
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [jobId, setJobId] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const preview = useQuery({
    queryKey: ["package-preview", path],
    queryFn: () => packagesApi.preview(path),
    enabled: open && path.length > 0,
    retry: false,
    // Never from cache: the same package reads differently after it was
    // imported once, and a stale "create" preview must not hide the
    // deployments a Replace would delete.
    staleTime: 0,
    gcTime: 0,
  });
  const data: PackagePreview | undefined = preview.data;
  const previewError =
    preview.error instanceof ApiError
      ? preview.error.message
      : preview.error
        ? t("bundle.import.readFailed", "Could not read the bundle.")
        : null;

  const existingCount = data ? data.deployments.filter((d) => d.exists).length : 0;
  const newCount = data ? data.deployments.length - existingCount : 0;
  const replacing = existing === "replace" && existingCount > 0;
  const running = jobId !== null;
  // The one case with nothing to do. A bundle without deployments is not
  // it: that brings the project and its sites, which is how a lead hands
  // out a project before the members add their own deployments.
  const nothingToImport = existingCount > 0 && newCount === 0 && !replacing;
  const canImport = !!data && data.problems.length === 0 && !starting && !nothingToImport;

  const progress = useTaskProgress({
    taskId: jobId,
    onComplete: (payload) => {
      const result = payload as unknown as PackageImportResult;
      setJobId(null);
      void queryClient.invalidateQueries({ queryKey: ["projects"] });
      invalidateProjectData(queryClient, result.project_id);
      reset();
      onOpenChange(false);
      toast.success(
        result.project_created
          ? t("bundle.done.created", {
              count: result.deployments_created,
              number: formatNumber(result.deployments_created),
              defaultValue_one: "Project created with {{number}} deployment",
              defaultValue_other: "Project created with {{number}} deployments",
            })
          : t("bundle.done.added", {
              count: result.deployments_created,
              number: formatNumber(result.deployments_created),
              replaced: formatNumber(result.deployments_replaced),
              skipped: formatNumber(result.deployments_skipped),
              defaultValue_one: "{{number}} deployment added, {{replaced}} replaced, {{skipped}} left as they were",
              defaultValue_other: "{{number}} deployments added, {{replaced}} replaced, {{skipped}} left as they were",
            }),
      );
      navigate(`/projects/${result.project_id}/dashboard`);
    },
    onError: (msg) => {
      setJobId(null);
      setError(msg);
    },
  });

  const reset = () => {
    setPath("");
    setExisting("replace");
    setError(null);
    setConfirmOpen(false);
  };

  const close = (next: boolean) => {
    if (running) return;
    if (!next) reset();
    onOpenChange(next);
  };

  const start = async () => {
    setError(null);
    setStarting(true);
    try {
      // `replacing`, not the radio: the request may only replace what
      // this preview showed and the confirm gate covered.
      const { job_id } = await packagesApi.importPackage(path, replacing);
      setConfirmOpen(false);
      setJobId(job_id);
    } catch (err) {
      setConfirmOpen(false);
      setError(err instanceof Error ? err.message : t("bundle.import.failed", "Import failed"));
    } finally {
      setStarting(false);
    }
  };

  const onImportClick = () => {
    if (replacing) setConfirmOpen(true);
    else void start();
  };

  const headline = (() => {
    if (!data) return null;
    if (!data.project_exists) {
      return t("bundle.preview.create", {
        count: data.deployments.length,
        number: formatNumber(data.deployments.length),
        project: data.project_name,
        defaultValue_one: "Create project \"{{project}}\" with {{number}} deployment.",
        defaultValue_other: "Create project \"{{project}}\" with {{number}} deployments.",
      });
    }
    if (existingCount > 0) {
      return t("bundle.preview.addSome", {
        count: newCount,
        number: formatNumber(newCount),
        project: data.project_name,
        existing: formatNumber(existingCount),
        defaultValue_one: "Add to \"{{project}}\": {{number}} new deployment, {{existing}} already on this computer.",
        defaultValue_other: "Add to \"{{project}}\": {{number}} new deployments, {{existing}} already on this computer.",
      });
    }
    return t("bundle.preview.add", {
      count: newCount,
      number: formatNumber(newCount),
      project: data.project_name,
      defaultValue_one: "Add to \"{{project}}\": {{number}} new deployment.",
      defaultValue_other: "Add to \"{{project}}\": {{number}} new deployments.",
    });
  })();

  const details = (() => {
    if (!data) return null;
    const files = data.deployments.reduce((n, d) => n + d.files, 0);
    return data.includes_media
      ? t("bundle.preview.withMedia", {
          count: files,
          number: formatNumber(files),
          defaultValue_one: "{{number}} file, photos and videos included.",
          defaultValue_other: "{{number}} files, photos and videos included.",
        })
      : t("bundle.preview.dataOnly", {
          count: files,
          number: formatNumber(files),
          defaultValue_one: "{{number}} file, data only, no photos.",
          defaultValue_other: "{{number}} files, data only, no photos.",
        });
  })();

  return (
    <>
      <Dialog open={open && !running && !confirmOpen} onOpenChange={close}>
        <DialogContent className="max-h-[90vh] max-w-2xl overflow-y-auto">
          <DialogHeader>
            <DialogTitle>{t("bundle.import.title", "Import bundle")}</DialogTitle>
            <DialogDescription>
              {t("bundle.import.help", "An AddaxAI bundle is a folder written by the Export page of another AddaxAI, its name ending in .addaxai-bundle. It opens as a new project, or adds to the same project when that is already here.")}
            </DialogDescription>
          </DialogHeader>

          <div className="space-y-4">
            <FolderSelector
              variant="source"
              value={path || null}
              onChange={(p) => {
                setPath(p);
                setError(null);
              }}
              hideLabel
              hideScanResult
              noScan
              pickerTitle={t("bundle.import.choose", "Choose an AddaxAI bundle")}
            />

            {preview.isFetching && (
              <p className="text-sm text-muted-foreground">{t("bundle.import.reading", "Reading the bundle...")}</p>
            )}

            {previewError && (
              <Callout variant="error" size="compact">
                {previewError}
              </Callout>
            )}

            {data && (
              <div className="space-y-3">
                <p className="text-sm font-medium">{headline}</p>
                <p className="text-xs text-muted-foreground">
                  {details}{" "}
                  {t("bundle.preview.madeWith", "Made with AddaxAI {{version}}.", { version: data.app_version })}
                </p>

                {data.problems.map((p) => (
                  <Callout key={p} variant="error" size="compact">
                    {p}
                  </Callout>
                ))}
                {data.warnings.map((w) => (
                  <Callout key={w} variant="warning" size="compact">
                    {w}
                  </Callout>
                ))}
                {data.includes_media && data.problems.length === 0 && (
                  <Callout variant="info" size="compact">
                    {t("bundle.import.mediaInside", "The photos stay inside the bundle. Keep it where it is, or move it to its final place before importing.")}
                  </Callout>
                )}

                {existingCount > 0 && data.problems.length === 0 && (
                  <CaptionedRadioGroup
                    name="package-existing"
                    value={existing}
                    onChange={setExisting}
                    options={EXISTING_OPTIONS}
                  />
                )}

                {data.problems.length === 0 && nothingToImport && (
                  <p className="text-sm text-muted-foreground">
                    {t("bundle.import.nothing", "Nothing to import: every deployment in this bundle is already here. Choose Replace to take the bundle's version.")}
                  </p>
                )}
              </div>
            )}

            {error && (
              <Callout variant="error" size="compact">
                {error}
              </Callout>
            )}
          </div>

          <DialogFooter>
            <Button type="button" variant="outline" onClick={() => close(false)}>
              {t("common.cancel", "Cancel")}
            </Button>
            <Button type="button" onClick={onImportClick} disabled={!canImport}>
              {starting ? t("bundle.import.starting", "Starting...") : t("bundle.import.submit", "Import")}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      <TypeToConfirmDialog
        open={confirmOpen}
        onOpenChange={setConfirmOpen}
        title={t("bundle.replace.title", "Replace deployments?")}
        confirmWord="REPLACE"
        confirmLabel={t("bundle.replace.submit", "Replace and import")}
        pendingLabel={t("bundle.import.starting", "Starting...")}
        onConfirm={() => void start()}
        isPending={starting}
        error={error}
        variant="destructive"
      >
        <Callout variant="warning">
          {t("bundle.replace.warning", {
            count: existingCount,
            number: formatNumber(existingCount),
            defaultValue_one: "This replaces {{number}} deployment on this computer with the bundle's version, including any labels, corrections and counts made here. A backup of the database is taken first.",
            defaultValue_other: "This replaces {{number}} deployments on this computer with the bundle's version, including any labels, corrections and counts made here. A backup of the database is taken first.",
          })}
        </Callout>
      </TypeToConfirmDialog>

      <JobProgressModal open={running} title={t("bundle.import.importing", "Importing bundle")} isCancelling={false}>
        <JobMetricsProgress
          message={progress.message}
          metrics={progress.metrics}
          phaseProgress={progress.progress}
        />
      </JobProgressModal>
    </>
  );
}

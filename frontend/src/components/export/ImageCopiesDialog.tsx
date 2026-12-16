/**
 * Image copies: the folder-run media options and their tree preview, on
 * the shared export dialog. The options, the preview and the layout
 * memory come from `useMediaOptions`, the hook the folder-run Save step
 * composes too, so a user learns one form; starting runs the same
 * save-outputs job a folder run uses. The deployment picker stays in
 * the form's "Which files" block, next to the other filters, so this
 * dialog passes no scope to the shell.
 */

import { t } from "i18next";
import { useQuery } from "@tanstack/react-query";

import { exportApi } from "../../api/export";
import type { SaveOutputsResult } from "../../api/folder-runs";
import { projectQueryOptions } from "../../api/projects";
import { formatNumber } from "../../lib/numbers";
import { collectIssues } from "../../pages/folder-run/save/media-options";
import { OutputPreviewPanel } from "../../pages/folder-run/save/OutputPreviewPanel";
import { IssuesPanel, MediaBody } from "../../pages/folder-run/save/SaveShared";
import { useMediaOptions } from "../../pages/folder-run/save/useMediaOptions";
import { Card, CardContent } from "../ui/card";
import { ExportDialog, WIDE_COLUMNS, type ExportResultView } from "./ExportDialog";
import type { ExportDialogComponentProps } from "./FileExportDialogs";

function describeResult(data: unknown): ExportResultView {
  const result = data as SaveOutputsResult;
  // Separation always runs for this export and counts one placement per
  // copied file, with the label filter and the empties toggle applied.
  const copied = result.separate_folders?.written_count ?? 0;
  const issues = collectIssues(result);
  return {
    title:
      copied > 0
        ? t("export.copies.written", {
            count: copied,
            number: formatNumber(copied),
            defaultValue_one: "{{number}} copy written",
            defaultValue_other: "{{number}} copies written",
          })
        : t("export.copies.nothing", "Nothing copied"),
    folder: result.output_dir,
    details: (
      <>
        <p className="text-sm text-muted-foreground">
          {t("export.copies.where", "The copies are in the addaxai-media folder.")}
        </p>
        {issues.length > 0 && <IssuesPanel issues={issues} />}
      </>
    ),
  };
}

export function ImageCopiesDialog({ projectId, onClose }: ExportDialogComponentProps) {
  // Same key as the pages around the dialog, so this is a cache read.
  const { data: project } = useQuery({
    ...projectQueryOptions(projectId),
  });
  const media = useMediaOptions({
    projectId,
    projectThreshold: project?.counting_threshold,
    alwaysEnabled: true,
  });
  return (
    <ExportDialog
      projectId={projectId}
      title={t("export.copies.title", "Image copies")}
      description={t("export.copies.help", "Copies of your images in species folders, with your labels in the image metadata. Originals are never touched.")}
      onClose={onClose}
      canStart={media.hasFilesToCopy}
      start={async (outputDir) => {
        media.remember();
        const { job_id } = await exportApi.prepareImageCopies(projectId, {
          ...media.requestFields,
          output_dir: outputDir,
        });
        return { jobId: job_id };
      }}
      describeResult={describeResult}
      folderCaption={t("export.copies.folder", "Copies go into an addaxai-media folder inside the folder you pick. Exporting again replaces it. Your originals are never touched.")}
      cancellable
      wide
    >
      {(outputDir) => (
        <div className={WIDE_COLUMNS}>
          <Card>
            <CardContent className="p-6">
              <MediaBody form={media} />
            </CardContent>
          </Card>
          <OutputPreviewPanel
            media={media}
            outputDir={outputDir}
            fallbackName="output-folder"
            preview={media.preview}
            isLoading={media.previewLoading}
            emptyMessage={t("export.copies.pickDeployment", "Pick at least one deployment to see the preview")}
          />
        </div>
      )}
    </ExportDialog>
  );
}

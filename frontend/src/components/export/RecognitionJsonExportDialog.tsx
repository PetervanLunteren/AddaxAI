/**
 * Recognition file: writes `addaxai-recognitions.json` into the folder of
 * every selected deployment, the file Timelapse reads. The one export
 * without a Save in: the file belongs next to the photos.
 */

import { t } from "i18next";
import { useState } from "react";
import { Trans } from "react-i18next";

import {
  exportApi,
  type ExportScope,
  type RecognitionJsonExportResult,
} from "../../api/export";
import { formatNumber } from "../../lib/numbers";
import { basename } from "../../lib/path-utils";
import { Callout } from "../ui/callout";
import { ExportDialog, type ExportResultView } from "./ExportDialog";
import type { ExportDialogComponentProps } from "./FileExportDialogs";

function describeResult(data: unknown): ExportResultView {
  const { written, skipped } = data as RecognitionJsonExportResult;
  return {
    title: t("export.recognition.written", {
      count: written.length,
      number: formatNumber(written.length),
      defaultValue_one: "Written into {{number}} folder",
      defaultValue_other: "Written into {{number}} folders",
    }),
    details:
      skipped.length > 0 ? (
        <Callout variant="warning" size="compact">
          <p>
            {t("export.recognition.skipped", {
              count: skipped.length,
              number: formatNumber(skipped.length),
              defaultValue_one: "Skipped {{number}} folder:",
              defaultValue_other: "Skipped {{number}} folders:",
            })}
          </p>
          <ul className="mt-1 list-disc pl-5">
            {skipped.map((s) => (
              <li key={s.deployment_id}>
                {s.folder_path ? basename(s.folder_path) : t("export.scope.noFolder", "(no folder)")}: {s.reason}
              </li>
            ))}
          </ul>
        </Callout>
      ) : undefined,
  };
}

export function RecognitionJsonExportDialog({
  projectId,
  onClose,
}: ExportDialogComponentProps) {
  const [scope, setScope] = useState<ExportScope | undefined>();
  return (
    <ExportDialog
      projectId={projectId}
      title={t("export.recognition.title", "Recognition file")}
      description={t("export.recognition.help", "The file Timelapse reads, in the MegaDetector output format, with your labels and corrections.")}
      onClose={onClose}
      scope={scope}
      onScopeChange={setScope}
      needsFolder={false}
      start={async () => {
        const { job_id } = await exportApi.prepareRecognitionJson(projectId, scope);
        return { jobId: job_id };
      }}
      describeResult={describeResult}
    >
      <p className="text-sm text-muted-foreground">
        <Trans
          i18nKey="export.recognition.where"
          defaults="AddaxAI writes <file/> into the folder of every selected deployment, with paths relative to that folder. A file already there is replaced. Open Timelapse on a deployment folder to import it."
          components={{ file: <code>addaxai-recognitions.json</code> }}
        />
      </p>
    </ExportDialog>
  );
}

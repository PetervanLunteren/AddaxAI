/**
 * AddaxAI bundle (a project package in the code): the selected deployments, with or without their
 * photos, as a folder another AddaxAI imports. On the shared export
 * dialog; the body is the contents choice and a size line.
 */

import { t } from "i18next";
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";

import { exportApi, type ExportScope } from "../../api/export";
import type { PackageExportResult } from "../../api/packages";
import { formatNumber } from "../../lib/numbers";
import { CaptionedRadioGroup } from "../ui/captioned-radio-group";
import { formatBytes } from "../ui/info-sheet-parts";
import { ExportDialog, ExportSection, type ExportResultView } from "./ExportDialog";
import type { ExportDialogComponentProps } from "./FileExportDialogs";

type Contents = "data" | "media";

const CONTENTS_OPTIONS = [
  {
    value: "data" as const,
    label: t("export.bundle.data", "Data only"),
    caption:
      t("export.bundle.dataHelp", "Labels, corrections and counts. The photos and videos must already be on the other computer, where you reconnect each folder once."),
  },
  {
    value: "media" as const,
    label: t("export.bundle.media", "With photos and videos"),
    caption:
      t("export.bundle.mediaHelp", "Self-contained: the deployment folders are copied into the bundle. As large as those folders. Keep the bundle where it is after importing."),
  },
];

const deploymentCount = (n: number) =>
  t("export.bundle.deployments", {
    count: n,
    number: formatNumber(n),
    defaultValue_one: "{{number}} deployment",
    defaultValue_other: "{{number}} deployments",
  });

const fileCount = (n: number) =>
  t("export.bundle.files", {
    count: n,
    number: formatNumber(n),
    defaultValue_one: "{{number}} file",
    defaultValue_other: "{{number}} files",
  });

function describeResult(data: unknown): ExportResultView {
  const result = data as PackageExportResult;
  const counts = {
    deployments: deploymentCount(result.deployments),
    files: fileCount(result.files),
  };
  return {
    title: t("export.bundle.written", "Bundle written"),
    folder: result.package_dir,
    details: (
      <p className="text-sm text-muted-foreground">
        {result.includes_media
          ? t("export.bundle.wroteMedia", "{{deployments}}, {{files}}, photos and videos included.", counts)
          : t("export.bundle.wroteData", "{{deployments}}, {{files}}, data only.", counts)}{" "}
        {t("export.bundle.next", "On the other computer, choose File > Import bundle…. Importing a later bundle of the same project adds new deployments and can replace the ones already there.")}
      </p>
    ),
  };
}

export function ProjectPackageDialog({ projectId, onClose }: ExportDialogComponentProps) {
  const [scope, setScope] = useState<ExportScope | undefined>();
  const [contents, setContents] = useState<Contents>("data");
  const nothingSelected = scope?.deploymentIds?.length === 0;

  const { data: size } = useQuery({
    queryKey: ["package-size", projectId, scope?.deploymentIds ?? "all"],
    queryFn: () => exportApi.packageSize(projectId, scope),
    enabled: !nothingSelected,
  });

  const bytes = size ? size.data_bytes + (contents === "media" ? size.media_bytes : 0) : 0;
  const sizeLine = size
    ? t("export.bundle.size", "{{deployments}}, {{files}}, about {{size}}.", {
        deployments: deploymentCount(size.deployments),
        files: fileCount(size.files),
        size: formatBytes(bytes),
      })
    : "";

  return (
    <ExportDialog
      projectId={projectId}
      title={t("export.bundle.title", "AddaxAI bundle")}
      description={t("export.bundle.help", "Your labels and corrections for the selected deployments or the whole project, to open in another AddaxAI: to continue on another computer, or to let a team member check them and send them back.")}
      onClose={onClose}
      scope={scope}
      onScopeChange={setScope}
      folderCaption={t("export.bundle.folder", "The bundle is written as a new folder inside the folder you pick, named after the project.")}
      start={async (outputDir) => {
        const { job_id } = await exportApi.preparePackage(projectId, {
          output_dir: outputDir,
          deployment_ids: scope?.deploymentIds,
          include_media: contents === "media",
        });
        return { jobId: job_id };
      }}
      describeResult={describeResult}
      cancellable
    >
      <ExportSection title={t("export.dialog.contents", "Contents")}>
        <CaptionedRadioGroup
          name="package-contents"
          value={contents}
          onChange={setContents}
          options={CONTENTS_OPTIONS}
        />
        <p className="text-xs text-muted-foreground">{sizeLine}</p>
      </ExportSection>
    </ExportDialog>
  );
}

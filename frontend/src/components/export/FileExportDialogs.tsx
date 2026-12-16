/**
 * The three exports that write files into a picked folder: the tables,
 * the spatial layers and Camtrap DP. Each is a set of choices on the
 * shared ExportDialog; they share how a result reads and the warning
 * about deployments that have no site.
 */

import { t } from "i18next";
import { useState } from "react";
import { Trans } from "react-i18next";
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";

import { deploymentsApi } from "../../api/deployments";
import {
  exportApi,
  type ExportScope,
  type ObservationFormat,
  type SpatialFormat,
  type WrittenFiles,
} from "../../api/export";
import { projectsApi } from "../../api/projects";
import { NO_SITE_SENTINEL } from "../../lib/filter-url";
import {
  FRAMES_TABLE_CAPTION,
  FRAMES_TABLE_LABEL,
  loadIncludeFrames,
  saveIncludeFrames,
} from "../../lib/export-prefs";
import { Callout } from "../ui/callout";
import { CaptionedRadioGroup } from "../ui/captioned-radio-group";
import { ExportDialog, ExportSection, type ExportResultView } from "./ExportDialog";

export interface ExportDialogComponentProps {
  projectId: string;
  onClose: () => void;
}

function describeWritten(data: unknown): ExportResultView {
  const { output_dir, files } = data as WrittenFiles;
  return {
    title: t("export.files.written", {
      count: files.length,
      defaultValue_one: "File written",
      defaultValue_other: "{{count}} files written",
    }),
    folder: output_dir,
    details: (
      <ul className="space-y-1 px-3 font-mono text-xs text-muted-foreground">
        {files.map((name) => (
          <li key={name}>{name}</li>
        ))}
      </ul>
    ),
  };
}

const target = (outputDir: string, scope: ExportScope | undefined) => ({
  output_dir: outputDir,
  deployment_ids: scope?.deploymentIds,
});

/** How many of the selected deployments have no site, so no coordinates. */
function useWithoutSite(projectId: string, scope: ExportScope | undefined): number {
  const { data: deployments } = useQuery({
    queryKey: ["deployments", projectId],
    queryFn: () => deploymentsApi.list({ projectId }),
  });
  const selected = scope?.deploymentIds ? new Set(scope.deploymentIds) : null;
  return (deployments ?? []).filter(
    (d) => d.site_id === null && (!selected || selected.has(d.id)),
  ).length;
}

function WithoutSiteWarning({
  projectId,
  count,
  output,
}: {
  projectId: string;
  count: number;
  /** What the deployments are left out of. Each has its own sentence. */
  output: "layers" | "package";
}) {
  if (count === 0) return null;
  // Not `<link>` in the text: that is an HTML tag without content, so the
  // words would end up outside the link.
  const link = (
    <Link
      to={`/projects/${projectId}/deployments?site_ids=${NO_SITE_SENTINEL}`}
      className="underline"
    />
  );
  return (
    <Callout variant="warning" size="compact">
      {output === "layers" ? (
        <Trans
          i18nKey="export.noSite.layers"
          defaults="{{count}} selected deployments have no camera site, so no coordinates, and are left out of the spatial layers. Add sites on the <page>Deployments page</page>."
          count={count}
          tOptions={{
            defaultValue_one: "{{count}} selected deployment has no camera site, so no coordinates, and is left out of the spatial layers. Add sites on the <page>Deployments page</page>.",
            defaultValue_other: "{{count}} selected deployments have no camera site, so no coordinates, and are left out of the spatial layers. Add sites on the <page>Deployments page</page>.",
          }}
          components={{ page: link }}
        />
      ) : (
        <Trans
          i18nKey="export.noSite.package"
          defaults="{{count}} selected deployments have no camera site, so no coordinates, and are left out of the package. Add sites on the <page>Deployments page</page>."
          count={count}
          tOptions={{
            defaultValue_one: "{{count}} selected deployment has no camera site, so no coordinates, and is left out of the package. Add sites on the <page>Deployments page</page>.",
            defaultValue_other: "{{count}} selected deployments have no camera site, so no coordinates, and are left out of the package. Add sites on the <page>Deployments page</page>.",
          }}
          components={{ page: link }}
        />
      )}
    </Callout>
  );
}

const TABLE_FORMATS = [
  {
    value: "xlsx" as const,
    label: t("export.spreadsheet.excel", "Excel workbook (XLSX)"),
    caption: t("export.spreadsheet.excelHelp", "One file with a sheet per table: Summary, Counts, Detections, Files and Deployments."),
  },
  {
    value: "csv" as const,
    label: "CSV",
    caption: t("export.spreadsheet.csvHelp", "The same five tables as five files, for R, Python or any spreadsheet."),
  },
  {
    value: "tsv" as const,
    label: "TSV",
    caption: t("export.spreadsheet.tsvHelp", "As CSV, separated by tabs."),
  },
];

export function SpreadsheetExportDialog({ projectId, onClose }: ExportDialogComponentProps) {
  const [scope, setScope] = useState<ExportScope | undefined>();
  const [format, setFormat] = useState<ObservationFormat>("xlsx");
  const [includeFrames, setIncludeFrames] = useState(loadIncludeFrames);
  return (
    <ExportDialog
      projectId={projectId}
      title={t("export.spreadsheet.title", "Spreadsheet")}
      description={t("export.spreadsheet.help", "Summary, counts, detections, files and deployments, including species labels and your corrections.")}
      onClose={onClose}
      scope={scope}
      onScopeChange={setScope}
      start={async (outputDir) => {
        saveIncludeFrames(includeFrames);
        return {
          result: await exportApi.writeTables(projectId, {
            ...target(outputDir, scope),
            format,
            include_frames: includeFrames,
          }),
        };
      }}
      describeResult={describeWritten}
    >
      <ExportSection title={t("export.dialog.format", "Format")}>
        <CaptionedRadioGroup
          name="tables-format"
          value={format}
          onChange={setFormat}
          options={TABLE_FORMATS}
        />
      </ExportSection>
      {/* What goes in, not which file type, so not under Format. "Contents"
          is the title the Camtrap DP and bundle dialogs use for this. */}
      <ExportSection title={t("export.dialog.contents", "Contents")}>
        <label className="flex cursor-pointer items-start gap-3 rounded-md border px-3 py-3 text-sm">
          <input
            type="checkbox"
            className="mt-0.5 h-4 w-4 shrink-0 accent-primary"
            checked={includeFrames}
            onChange={(e) => setIncludeFrames(e.target.checked)}
          />
          <span>
            {FRAMES_TABLE_LABEL}
            <span className="mt-0.5 block text-xs text-muted-foreground">
              {FRAMES_TABLE_CAPTION}
            </span>
          </span>
        </label>
      </ExportSection>
    </ExportDialog>
  );
}

const SPATIAL_FORMATS = [
  {
    value: "gpkg" as const,
    label: "GeoPackage",
    caption: t("export.spatial.gpkgHelp", "One file with both layers. Opens directly in QGIS and ArcGIS."),
  },
  {
    value: "geojson" as const,
    label: "GeoJSON",
    caption: t("export.spatial.geojsonHelp", "Plain text, for web maps and scripts."),
  },
  {
    value: "shapefile" as const,
    label: t("export.spatial.shapefile", "Shapefile"),
    caption: t("export.spatial.shapefileHelp", "A ZIP with one shapefile per layer, for older GIS tools."),
  },
];

export function SpatialExportDialog({ projectId, onClose }: ExportDialogComponentProps) {
  const [scope, setScope] = useState<ExportScope | undefined>();
  const [format, setFormat] = useState<SpatialFormat>("gpkg");
  const withoutSite = useWithoutSite(projectId, scope);
  return (
    <ExportDialog
      projectId={projectId}
      title={t("export.spatial.title", "Spatial")}
      description={t("export.spatial.help", "Two point layers for GIS tools: one point per camera, and one per camera per species.")}
      onClose={onClose}
      scope={scope}
      onScopeChange={setScope}
      start={async (outputDir) => ({
        result: await exportApi.writeSpatial(projectId, { ...target(outputDir, scope), format }),
      })}
      describeResult={describeWritten}
    >
      <ExportSection title={t("export.dialog.format", "Format")}>
        <CaptionedRadioGroup
          name="spatial-format"
          value={format}
          onChange={setFormat}
          options={SPATIAL_FORMATS}
        />
      </ExportSection>
      <WithoutSiteWarning projectId={projectId} count={withoutSite} output="layers" />
    </ExportDialog>
  );
}

const CAMTRAP_CONTENTS = [
  {
    value: "metadata" as const,
    label: t("export.camtrap.metadata", "Metadata only"),
    caption: t("export.camtrap.metadataHelp", "Deployments, media and observations as the standard's three tables. Small."),
  },
  {
    value: "thumbnails" as const,
    label: t("export.camtrap.thumbnails", "With thumbnails"),
    caption: t("export.camtrap.thumbnailsHelp", "Adds a small image of every file, so the package stands on its own. Larger and slower."),
  },
];

export function CamtrapDPExportDialog({ projectId, onClose }: ExportDialogComponentProps) {
  const [scope, setScope] = useState<ExportScope | undefined>();
  const [contents, setContents] = useState<"metadata" | "thumbnails">("metadata");
  const withoutSite = useWithoutSite(projectId, scope);
  const { data: noDate } = useQuery({
    queryKey: ["files-without-date", projectId],
    queryFn: () => projectsApi.getFilesWithoutDate(projectId),
  });
  return (
    <ExportDialog
      projectId={projectId}
      title="Camtrap DP"
      description={t("export.camtrap.help", "A standardised, community-developed exchange format for sharing and archiving camera trap data.")}
      onClose={onClose}
      scope={scope}
      onScopeChange={setScope}
      start={async (outputDir) => {
        const { job_id } = await exportApi.prepareCamtrapDP(projectId, {
          ...target(outputDir, scope),
          include_thumbnails: contents === "thumbnails",
        });
        return { jobId: job_id };
      }}
      describeResult={describeWritten}
    >
      <ExportSection title={t("export.dialog.contents", "Contents")}>
        <CaptionedRadioGroup
          name="camtrap-contents"
          value={contents}
          onChange={setContents}
          options={CAMTRAP_CONTENTS}
        />
      </ExportSection>
      <Callout variant="info" size="compact">
        <Trans
          i18nKey="export.camtrap.oneCamera"
          defaults="Camtrap DP expects every deployment to be one camera at one place for one period, the photos of a single SD card. Check your <page>deployments</page> before you share the package."
          components={{
            page: <Link to={`/projects/${projectId}/deployments`} className="underline" />,
          }}
        />
      </Callout>
      <WithoutSiteWarning projectId={projectId} count={withoutSite} output="package" />
      {(noDate?.count ?? 0) > 0 && (
        <Callout variant="warning" size="compact">
          {t("export.camtrap.noDate", "Files without a capture date are left out of the package.")}
        </Callout>
      )}
    </ExportDialog>
  );
}

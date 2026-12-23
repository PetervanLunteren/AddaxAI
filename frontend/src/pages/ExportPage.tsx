/**
 * Export page (project mode): one card, one row per export, every row the
 * same: what it is on the left, one Export button on the right. Every
 * button opens the same dialog shell (`components/export/ExportDialog`):
 * which deployments, the export's own choices, where to save it, Start.
 *
 * A dialog is mounted only while it is open, so each opening starts from
 * the defaults.
 */

import { t } from "i18next";
import { Fragment, useState, type ComponentType } from "react";
import { useParams } from "react-router-dom";
import { Trans } from "react-i18next";
import { Download, ExternalLink } from "lucide-react";

import { Card, CardContent } from "../components/ui/card";
import { Button } from "../components/ui/button";
import { Callout } from "../components/ui/callout";
import {
  CamtrapDPExportDialog,
  SpatialExportDialog,
  SpreadsheetExportDialog,
  type ExportDialogComponentProps,
} from "../components/export/FileExportDialogs";
import { RecognitionJsonExportDialog } from "../components/export/RecognitionJsonExportDialog";
import { ImageCopiesDialog } from "../components/export/ImageCopiesDialog";
import { ProjectPackageDialog } from "../components/export/ProjectPackageDialog";

/** How to share a dataset with model developers, on docs.addaxai.com. */
const SHARE_DATA_GUIDE_URL = "https://docs.addaxai.com/docs/guides/share-your-data/";

interface ExportKind {
  id: string;
  title: string;
  description: string;
  Dialog: ComponentType<ExportDialogComponentProps>;
}

const EXPORTS: ExportKind[] = [
  {
    id: "spreadsheet",
    title: t("export.spreadsheet.title", "Spreadsheet"),
    description:
      t("export.spreadsheet.help", "Summary, counts, detections, files and deployments, including species labels and your corrections."),
    Dialog: SpreadsheetExportDialog,
  },
  {
    id: "spatial",
    title: t("export.spatial.title", "Spatial"),
    description: t("export.page.spatial", "Geographic point layers for GIS tools (QGIS, ArcGIS)."),
    Dialog: SpatialExportDialog,
  },
  {
    id: "camtrap-dp",
    // eslint-disable-next-line no-restricted-syntax -- the name of the standard
    title: "Camtrap DP",
    description:
      t("export.camtrap.help", "A standardised, community-developed exchange format for sharing and archiving camera trap data."),
    Dialog: CamtrapDPExportDialog,
  },
  {
    id: "recognition",
    title: t("export.recognition.title", "Recognition file"),
    description:
      t("export.page.recognition", "The file Timelapse reads, with your labels and corrections, written into each deployment folder."),
    Dialog: RecognitionJsonExportDialog,
  },
  {
    id: "image-copies",
    title: t("export.copies.title", "Image copies"),
    description:
      t("export.page.copies", "Copies of your images in species folders, with your labels in the image metadata. Optional boxes and blur."),
    Dialog: ImageCopiesDialog,
  },
  {
    id: "package",
    title: t("export.bundle.title", "AddaxAI bundle"),
    description:
      t("export.bundle.help", "Your labels and corrections for the selected deployments or the whole project, to open in another AddaxAI: to continue on another computer, or to let a team member check them and send them back."),
    Dialog: ProjectPackageDialog,
  },
];

export default function ExportPage() {
  const { projectId } = useParams<{ projectId: string }>();
  const [openId, setOpenId] = useState<string | null>(null);
  const open = EXPORTS.find((e) => e.id === openId);

  return (
    <div className="min-h-screen">
      <header className="border-b bg-card/80 backdrop-blur-sm">
        <div className="mx-auto max-w-7xl px-4 py-4 sm:px-6 lg:px-8">
          <h1 className="text-2xl font-bold tracking-tight">{t("export.page.title", "Export")}</h1>
          <p className="text-sm text-muted-foreground">
            {t("export.page.help", "Export project data in standardised formats")}
          </p>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-6 px-4 py-8 sm:px-6 lg:px-8">
        <Card>
          <CardContent className="pt-6">
            {EXPORTS.map((kind, i) => (
              <Fragment key={kind.id}>
                {i > 0 && <div className="my-6 border-t" />}
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-[minmax(0,1fr)_12rem] sm:items-center sm:gap-4">
                  <div>
                    <h3 className="text-sm font-medium">{kind.title}</h3>
                    <p className="mt-1 text-sm text-muted-foreground">
                      {kind.description}
                    </p>
                  </div>
                  <Button
                    type="button"
                    className="w-full gap-2"
                    onClick={() => setOpenId(kind.id)}
                  >
                    <Download className="h-4 w-4" />
                    {t("export.page.export", "Export…")}
                  </Button>
                </div>
              </Fragment>
            ))}
          </CardContent>
        </Card>

        <Callout variant="info">
          <Trans
            i18nKey="export.share.nudge"
            defaults="Want to help make the AI better on your own photos? Consider sharing your verified labels with model developers. <guide>How to share your data<icon/></guide>"
            components={{
              guide: (
                <a
                  href={SHARE_DATA_GUIDE_URL}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1 underline hover:opacity-80"
                />
              ),
              icon: <ExternalLink className="h-3 w-3" />,
            }}
          />
        </Callout>
      </main>

      {projectId && open && (
        <open.Dialog projectId={projectId} onClose={() => setOpenId(null)} />
      )}
    </div>
  );
}

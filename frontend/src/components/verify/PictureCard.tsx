/**
 * The first card of a picture viewer's panel: which photo or video is on
 * screen. Its name with the way to it on disk (`FileLocation`), and when
 * it was taken. Shared by the Files and Detections viewers and the
 * reference points of distance estimation, so every place that shows one
 * picture describes it the same way.
 *
 * A viewer adds its own lines under the date as children, such as where in
 * a video an animal was.
 */

import { t } from "i18next";
import type { ReactNode } from "react";

import { formatCameraDate, formatCameraTime } from "../../lib/datetime";
import { FileLocation } from "./FileLocation";
import { DetailCard } from "./VerifyDetailShell";

interface PictureCardProps {
  filePath: string;
  fileType: "image" | "video" | string;
  /** Camera-local capture time, or null when the file has none. */
  capturedAt: string | null | undefined;
  /** Written after the time on the same line, e.g. the site. */
  place?: string | null;
  children?: ReactNode;
}

export function PictureCard({ filePath, fileType, capturedAt, place, children }: PictureCardProps) {
  return (
    <DetailCard title={fileType === "video" ? t("files.type.video", "Video") : t("files.type.image", "Image")}>
      <div className="space-y-0.5 text-xs text-muted-foreground">
        <FileLocation filePath={filePath} />
        <div>
          {capturedAt ? (
            <>
              {formatCameraDate(capturedAt, { day: "numeric", month: "short", year: "numeric" })}{" "}
              {formatCameraTime(capturedAt, { hour: "2-digit", minute: "2-digit" })}
            </>
          ) : (
            t("files.picture.noCaptureTime", "No capture time")
          )}
          {place && ` · ${place}`}
        </div>
        {children}
      </div>
    </DetailCard>
  );
}

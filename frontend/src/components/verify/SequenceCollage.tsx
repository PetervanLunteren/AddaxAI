/**
 * SequenceCollage - thumbnail area for sequence cards on the Verify page.
 *
 * Renders 1 to 4 representative frames inside a fixed 16:9 area:
 *   1: full card
 *   2: two equal halves, left/right
 *   3: 2 top tiles + 1 wide bottom
 *   4: 2x2
 *
 * Each tile fetches its file detail via the shared ["file", fileId]
 * query and hands it to FrameThumbnail, which draws the bboxes in image
 * space and slices them to the tile so they stay aligned in every layout.
 */

import { useQuery } from "@tanstack/react-query";
import { Layers } from "lucide-react";

import { fileQueryOptions } from "../../api/files";
import { FrameThumbnail } from "./FrameThumbnail";
import { useImageFilter } from "./viewer-tools";
import { cn } from "../../lib/utils";

interface SequenceCollageProps {
  /** Up to four file IDs from SequenceSummary.collage_file_ids. Empty
   *  renders the same placeholder as today's empty-thumbnail card. */
  fileIds: string[];
  detectionThreshold: number;
}

const FRAME_CLASSES = cn(
  "aspect-video bg-muted relative overflow-hidden rounded-t-lg",
);

export function SequenceCollage({ fileIds, detectionThreshold }: SequenceCollageProps) {
  if (fileIds.length === 0) {
    return (
      <div className={FRAME_CLASSES}>
        <div className="flex items-center justify-center h-full">
          <Layers className="h-8 w-8 text-muted-foreground/30" />
        </div>
      </div>
    );
  }

  if (fileIds.length === 1) {
    return (
      <div className={FRAME_CLASSES}>
        <SequenceCollageTile
          fileId={fileIds[0]}
          detectionThreshold={detectionThreshold}
        />
      </div>
    );
  }

  if (fileIds.length === 2) {
    return (
      <div className={`${FRAME_CLASSES} grid grid-cols-2 gap-0.5`}>
        {fileIds.map((id) => (
          <SequenceCollageTile
            key={id}
            fileId={id}
            detectionThreshold={detectionThreshold}
          />
        ))}
      </div>
    );
  }

  if (fileIds.length === 3) {
    return (
      <div className={`${FRAME_CLASSES} grid grid-cols-2 grid-rows-2 gap-0.5`}>
        <SequenceCollageTile
          fileId={fileIds[0]}
          detectionThreshold={detectionThreshold}
        />
        <SequenceCollageTile
          fileId={fileIds[1]}
          detectionThreshold={detectionThreshold}
        />
        <SequenceCollageTile
          fileId={fileIds[2]}
          detectionThreshold={detectionThreshold}
          className="col-span-2"
        />
      </div>
    );
  }

  return (
    <div className={`${FRAME_CLASSES} grid grid-cols-2 grid-rows-2 gap-0.5`}>
      {fileIds.slice(0, 4).map((id) => (
        <SequenceCollageTile
          key={id}
          fileId={id}
          detectionThreshold={detectionThreshold}
        />
      ))}
    </div>
  );
}

interface SequenceCollageTileProps {
  fileId: string;
  detectionThreshold: number;
  className?: string;
}

function SequenceCollageTile({
  fileId,
  detectionThreshold,
  className,
}: SequenceCollageTileProps) {
  const { data: file } = useQuery(fileQueryOptions(fileId, "cards"));
  const imageFilter = useImageFilter();

  return (
    <FrameThumbnail
      fileId={fileId}
      file={file}
      detectionThreshold={detectionThreshold}
      className={className}
      imageFilter={imageFilter}
    />
  );
}

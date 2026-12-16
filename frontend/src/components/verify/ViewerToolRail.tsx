/**
 * The left tool rail every large viewer shares: the Counts sequence modal,
 * the Detections modal and the Files viewer. One mental model: the rail
 * is how you LOOK at the picture (brightness/contrast, the box toggle,
 * flag, like, download and open in file explorer, each a plain icon),
 * identical everywhere; what you DECIDE lives in each modal's right
 * column and legitimately differs per surface. `children` holds a
 * host's own looking-tools (the Counts modal's event loop) so the rail
 * stays one component without pretending the hosts are identical.
 *
 * The state behind it lives in `viewer-tools.ts`: brightness/contrast
 * in one shared persisted store (`useImageAdjust`), triage per host
 * (`useFileTriage`). The host consumes them too (the filter lands on
 * its image, the F key on its keydown handler), and a hook and the
 * rail sharing one mutation is what keeps the key and the button from
 * drifting.
 */

import { t } from "i18next";
import type { ReactNode } from "react";
import {
  Download,
  Eye,
  EyeOff,
  Flag,
  FolderOpen,
  Heart,
  SquareDashed,
} from "lucide-react";

import { cn } from "@/lib/utils";
import { useRevealInFolder } from "@/lib/file-reveal";
import { Button } from "../ui/button";
import { ViewControls } from "./ViewControls";
import type { FileTriage, HoldToPeek, RailFile } from "./viewer-tools";

interface ViewerToolRailProps {
  boxesHidden: boolean;
  onToggleBoxes: () => void;
  /** The focused file; the flag, like and explorer buttons wait for it. */
  file: RailFile | null | undefined;
  triage: FileTriage;
  /** "Download video" / "Download image" / "Download crop". */
  downloadLabel: string;
  onDownload: () => void;
  /** The flag shortcut shown in the tooltip. The Counts modal says "T"
   *  because its count panel owns F (sex: female). */
  flagKey?: string;
  /** "Hold to show all stored boxes" (`useHoldToPeek`). Only the
   *  viewers that show a whole file pass it: the Detections modal judges
   *  one detection and has no button. `disabled` while a clip plays. */
  peek?: HoldToPeek & { disabled: boolean };
  /** Extra rail tools between the box toggle and the flag (the Counts
   *  modal's event loop). */
  children?: ReactNode;
}

export function ViewerToolRail({
  boxesHidden,
  onToggleBoxes,
  file,
  triage,
  downloadLabel,
  onDownload,
  flagKey = "F",
  peek,
  children,
}: ViewerToolRailProps) {
  const revealInFolder = useRevealInFolder();

  return (
    <>
      {/* Image: brightness / contrast (seeing a dark IR animal). */}
      <ViewControls />
      {/* Show / hide the AI boxes — toggle off to see the scene without
          the AI's boxes anchoring you. */}
      <Button
        variant="ghost"
        size="icon"
        className="h-8 w-8"
        onClick={onToggleBoxes}
        title={boxesHidden ? t("viewer.boxes.show", "Show AI boxes (B)") : t("viewer.boxes.hide", "Hide AI boxes (B)")}
      >
        {boxesHidden ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
      </Button>
      {/* Every stored box of the frame, for as long as it is held, so
          a person can see what a lower threshold would show. */}
      {peek && (
        <Button
          variant="ghost"
          size="icon"
          className={cn("h-8 w-8", peek.peeking && "bg-accent text-primary-ink")}
          disabled={peek.disabled}
          title={
            peek.disabled
              ? t("viewer.boxes.storedPaused", "Pause the video to show all stored boxes")
              : t("viewer.boxes.storedHold", "Hold to show all stored boxes (I)")
          }
          {...peek.holdProps}
        >
          <SquareDashed className="h-4 w-4" />
        </Button>
      )}
      {children}
      {/* Flag for review — the one triage action worth its own key. */}
      <Button
        variant="ghost"
        size="icon"
        className="h-8 w-8"
        onClick={() => file && triage.toggleFlag(file)}
        disabled={!file || triage.pending}
        title={file?.flagged ? t("viewer.file.unflag", "Remove flag") : t("viewer.file.flag", "Flag for review ({{key}})", { key: flagKey })}
      >
        <Flag
          className={cn("h-4 w-4", file?.flagged && "fill-[#71b7ba] text-[#71b7ba]")}
        />
      </Button>
      {/* Like — flag's sibling triage mark, so it gets the same direct
          click. There used to be a kebab menu here holding like,
          download and reveal, inherited from a Counts-era frequency
          call; a hidden feature is an unused feature, and the rail has
          room, so everything is a plain icon now. */}
      <Button
        variant="ghost"
        size="icon"
        className="h-8 w-8"
        onClick={() => file && triage.toggleLike(file)}
        disabled={!file || triage.pending}
        title={file?.favorited ? t("viewer.file.unlike", "Unlike") : t("viewer.file.like", "Like")}
      >
        <Heart
          className={cn(
            "h-4 w-4",
            file?.favorited && "fill-[#882000] text-[#882000]",
          )}
        />
      </Button>
      <Button
        variant="ghost"
        size="icon"
        className="h-8 w-8"
        onClick={onDownload}
        title={downloadLabel}
      >
        <Download className="h-4 w-4" />
      </Button>
      {window.electronAPI && (
        <Button
          variant="ghost"
          size="icon"
          className="h-8 w-8"
          onClick={() => file && void revealInFolder({ file_path: file.file_path })}
          disabled={!file}
          title={t("viewer.file.openExplorer", "Open in file explorer")}
        >
          <FolderOpen className="h-4 w-4" />
        </Button>
      )}
    </>
  );
}

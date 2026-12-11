/**
 * The row above the grid in a focused view: the way back, and one fact
 * the view shows nowhere else.
 *
 * Three views use it: an animal's frames, the suggestions review and
 * find similar. Each is a piece of work you step into from the grid, and
 * in each the filter card and the toolbar are hidden, because their
 * controls do not apply there. This bar is what is left, so they feel
 * the same.
 *
 * The context line names the view, so it still reads after a break:
 * "Frames the AI followed" plus the clip name (nothing else in that view
 * shows it), or "Suggestions left: 8, in all sites, all dates": the
 * review runs inside the scope and the filter bar is hidden, so its
 * line says which sites and dates. It says "followed", not "one
 * animal", because whether it was one animal is what the view checks.
 * It names no species: every card below carries its own label chip.
 *
 * Find similar adds a picture: the crop the view is about. It is the
 * reference, not a card, so it stays when that crop gets its verdict and
 * leaves the grid below.
 *
 * It is drawn like the grid's own sequence rows, a label and a rule, not
 * as one more bordered card. The way back is an outline button, the same
 * as the step's Back button below the grid.
 */

import { ArrowLeft } from "lucide-react";

import { Button } from "../ui/button";
import { useImageFilter } from "./viewer-tools";

interface FocusedViewBarProps {
  /** Where Back goes, said on the button: "Back to detections", or
   *  "Back to suggestions" for frames opened from a suggestion. */
  backLabel: string;
  /** What the view is: "Frames the AI followed, <clip>" or
   *  "Suggestions left: <n>, in <sites>, <dates>". */
  context: string;
  /** The crop the view is about, shown small before the context line.
   *  Find similar only. */
  pictureUrl?: string;
  onBack: () => void;
}

export function FocusedViewBar({
  backLabel,
  context,
  pictureUrl,
  onBack,
}: FocusedViewBarProps) {
  const imageFilter = useImageFilter();

  return (
    <div
      data-testid="focused-view-bar"
      className="flex flex-wrap items-center gap-x-3 gap-y-2 px-1 pt-1 pb-4"
    >
      <Button variant="outline" size="sm" onClick={onBack}>
        <ArrowLeft className="h-4 w-4" />
        {backLabel}
      </Button>

      {pictureUrl && (
        <img
          src={pictureUrl}
          alt=""
          data-testid="focused-view-picture"
          className="h-9 w-9 shrink-0 rounded border border-border object-cover"
          style={imageFilter ? { filter: imageFilter } : undefined}
        />
      )}

      {context && (
        <span className="truncate text-sm text-muted-foreground">{context}</span>
      )}

      <div className="h-px min-w-8 flex-1 bg-border" />
    </div>
  );
}

/**
 * A button that says why it is off.
 *
 * A disabled button takes no pointer, so a `title` on it never shows: the
 * tooltip sits on a span around it. Without a reason it is only the span.
 * Needs a `TooltipProvider` above it.
 */

import type { ReactNode } from "react";

import { Tooltip, TooltipContent, TooltipTrigger } from "./tooltip";

export function WhyOff({ reason, children }: { reason: string | null; children: ReactNode }) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <span>{children}</span>
      </TooltipTrigger>
      {reason && <TooltipContent>{reason}</TooltipContent>}
    </Tooltip>
  );
}

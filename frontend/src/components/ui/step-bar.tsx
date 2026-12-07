/**
 * A row of numbered steps: the current one highlighted, the ones before it
 * ticked, the ones after it muted. Used by the folder run and by the
 * reference points of distance estimation.
 *
 * The bar only draws. Which steps can be clicked is the caller's rule,
 * given as `reachable`: the index of the last step a click may go to.
 */

import { Fragment } from "react";
import { Check } from "lucide-react";
import { cn } from "../../lib/utils";

interface StepBarProps<Id extends string> {
  steps: { id: Id; label: string }[];
  current: Id;
  /** Steps up to and including this index are clickable. -1 for none. */
  reachable: number;
  onStepClick?: (step: Id) => void;
}

export function StepBar<Id extends string>({
  steps,
  current,
  reachable,
  onStepClick,
}: StepBarProps<Id>) {
  const currentIndex = steps.findIndex((s) => s.id === current);

  // Capped and centered rather than full-width. With only four short
  // steps a full-width row (the max-w-7xl band) stretches the connectors
  // to ~500px each and pins the chips to the far edges, which reads as
  // empty space, not progress. 36rem keeps the chips grouped so the row
  // scans as one unit. Mature wizards constrain the stepper this way.
  return (
    <ol className="mx-auto flex w-full max-w-[36rem] items-start">
      {steps.map((step, index) => {
        const isCurrent = index === currentIndex;
        const isDone = index < currentIndex;
        const isClickable =
          !!onStepClick && index <= reachable && !isCurrent;
        // The connector entering this step from the left is filled once
        // the previous step is complete.
        const connectorDone = index <= currentIndex;

        const chipInner = (
          <>
            <div
              className={cn(
                "flex h-7 w-7 shrink-0 items-center justify-center rounded-full text-xs font-semibold transition-colors",
                isCurrent && "bg-primary text-primary-foreground",
                isDone && "bg-primary/20 text-primary-ink",
                !isCurrent &&
                  !isDone &&
                  "bg-muted text-muted-foreground",
                isClickable && "group-hover:ring-2 group-hover:ring-primary/40",
              )}
              aria-current={isCurrent ? "step" : undefined}
            >
              {isDone ? (
                <Check className="h-4 w-4" />
              ) : (
                <span>{index + 1}</span>
              )}
            </div>
            <span
              className={cn(
                "hidden text-center text-xs font-medium sm:block",
                isCurrent && "text-foreground",
                isDone && "text-muted-foreground",
                !isCurrent && !isDone && "text-muted-foreground/70",
                isClickable && "group-hover:text-foreground",
              )}
            >
              {step.label}
            </span>
          </>
        );

        // Steps take their natural width and the connectors flex to
        // fill the gaps, so the first chip sits at the left edge and the
        // last at the right edge: the row spans the full content width.
        return (
          <Fragment key={step.id}>
            {index > 0 && (
              <li
                aria-hidden="true"
                className={cn(
                  "mx-2 mt-[13px] h-px flex-1",
                  connectorDone ? "bg-primary/30" : "bg-border",
                )}
              />
            )}
            <li className="shrink-0">
              {isClickable ? (
                <button
                  type="button"
                  onClick={() => onStepClick?.(step.id)}
                  className="group flex flex-col items-center gap-2 rounded focus:outline-none focus-visible:ring-2 focus-visible:ring-primary/40"
                >
                  {chipInner}
                </button>
              ) : (
                <div className="flex flex-col items-center gap-2">
                  {chipInner}
                </div>
              )}
            </li>
          </Fragment>
        );
      })}
    </ol>
  );
}

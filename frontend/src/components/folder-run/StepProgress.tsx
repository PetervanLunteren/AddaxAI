/**
 * Step progress indicator for the folder-run stepper.
 *
 * Draws the steps with the shared `StepBar` and decides which of them
 * can be clicked.
 *
 * Step ordering is fixed: setup → labels → counts → save.
 * "Completed" means a step preceding the current one.
 *
 * Direct navigation: before the analysis has run, only the current
 * step and steps already reached are clickable — jumping forward past
 * unfilled requirements (no models picked, no analysis run) lands the
 * user on a page that can't function. Once analysis has completed
 * (``furthest`` past "setup"), every step functions, so the whole row
 * unlocks and the user can hop freely between Setup, Labels, Counts and
 * Save.
 * When ``furthest`` isn't known yet (e.g. the brand-new-run path before
 * a run id exists) only the current step is interactive.
 */

import { t } from "i18next";
import type { FolderRunStep } from "../../api/folder-runs";
import { StepBar } from "../ui/step-bar";

interface Step {
  id: FolderRunStep;
  label: string;
}

const STEPS: Step[] = [
  { id: "setup", label: t("folderRun.step.setup", "Setup") },
  { id: "labels", label: t("folderRun.step.labels", "Labels") },
  { id: "counts", label: t("folderRun.step.counts", "Counts") },
  { id: "save", label: t("folderRun.step.save", "Save") },
];

interface StepProgressProps {
  current: FolderRunStep;
  /** Backend's persisted ``folder_run_state.step`` — the furthest
   * step the user has reached. Chips at or before this index are
   * clickable. Omit (or pass undefined) when no run is loaded yet;
   * in that case nothing is clickable. */
  furthest?: FolderRunStep;
  /** Called when the user clicks a clickable chip. */
  onStepClick?: (step: FolderRunStep) => void;
}

export function StepProgress({
  current,
  furthest,
  onStepClick,
}: StepProgressProps) {
  const currentIndex = STEPS.findIndex((s) => s.id === current);
  const furthestIndex =
    furthest !== undefined
      ? STEPS.findIndex((s) => s.id === furthest)
      : -1;
  // `step` only ever advances past "setup" via the post-processing
  // modal (or a resumed run, which also already processed), so
  // furthest > setup is a reliable "analysis has run" signal. Once
  // that's true every step functions — labels has detections to edit,
  // save has results to write — so unlock the whole row. Before that
  // the gate still guards against clicking into a page that can't work
  // yet (no analysis run). The URL is the source of truth for what's
  // on screen, so the current step is always reachable too.
  const setupIndex = STEPS.findIndex((s) => s.id === "setup");
  const processed = furthestIndex > setupIndex;
  const reachableIndex = processed
    ? STEPS.length - 1
    : Math.max(currentIndex, furthestIndex);

  return (
    <StepBar steps={STEPS} current={current} reachable={reachableIndex} onStepClick={onStepClick} />
  );
}

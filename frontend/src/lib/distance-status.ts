/**
 * How the distance status of a deployment reads, in the Deployments
 * table and in the deployment sheet. The status itself comes from the
 * backend (`api/crud/distance_estimate.py`).
 */

import type { DistanceStatus } from "../api/types";

/** The status as words. Plain text wherever it shows: the actions are in
 *  the row menu, the selection bar and the sheet. */
export function distanceStatusLabel({ status }: Pick<DistanceStatus, "status">): string {
  switch (status) {
    case "none":
      return "Not set";
    case "to_estimate":
      return "Ready to estimate";
    case "estimated":
      return "Estimated";
  }
}

/** Whether a run has work to do on this deployment. */
export function needsDistanceRun(status: Pick<DistanceStatus, "missing_files">): boolean {
  return status.missing_files > 0;
}

/** The selected deployments a run would take: those with work. The rest
 *  of a selection is skipped, so a user can select freely. `rows` is every
 *  deployment, not only the ones a filter shows, so hidden selected rows
 *  count and a deleted deployment drops out. */
export function runnableIds(
  rows: { id: string; distance: Pick<DistanceStatus, "missing_files"> }[],
  selected: ReadonlySet<string>,
): string[] {
  return rows.filter((r) => selected.has(r.id) && needsDistanceRun(r.distance)).map((r) => r.id);
}

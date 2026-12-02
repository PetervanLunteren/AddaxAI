/**
 * How the distance status of a deployment reads, in the Deployments
 * table and in the deployment sheet. The status itself comes from the
 * backend (`api/crud/distance_estimate.py`).
 */

import type { DistanceStatus } from "../api/types";

/** The status as words, or null for a deployment without reference points. */
export function distanceStatusLabel({ status, missing_files }: DistanceStatus): string | null {
  switch (status) {
    case "none":
      return null;
    case "points_set":
      return "Ready to estimate";
    case "up_to_date":
      return "Estimated";
    case "out_of_date":
      return `${missing_files} ${missing_files === 1 ? "file" : "files"} to estimate`;
  }
}

/** Whether a run has work to do on this deployment. */
export function needsDistanceRun(status: DistanceStatus): boolean {
  return status.missing_files > 0;
}

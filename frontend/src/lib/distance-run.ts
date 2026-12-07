/**
 * The distance run that is open in the progress window.
 *
 * The window lives in the project layout (`AppLayout`), so it shows on
 * every project page and blocks the app wherever the user is, also after
 * a reload. The Deployments page, the deployment sheet and the reference
 * dialog start a run and hand its job id here.
 */

import { create } from "zustand";

/** The job type of a distance run, as the jobs API filters on it. */
export const DISTANCE_JOB = "distance_estimation";

interface DistanceRun {
  jobId: string | null;
  open: (jobId: string) => void;
  close: () => void;
}

export const useDistanceRun = create<DistanceRun>((set) => ({
  jobId: null,
  open: (jobId) => set({ jobId }),
  close: () => set({ jobId: null }),
}));

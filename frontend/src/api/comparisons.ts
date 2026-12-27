/**
 * API client for comparing two species models on a folder.
 */

import { API_BASE_URL, api, ApiError } from "../lib/api-client";
import { currentComparison } from "../lib/model-compare";
import { jobsApi } from "./jobs";
import type { ComparisonRequest, ComparisonResult } from "./types";

/** The job type of a comparison, as the backend names it. */
export const COMPARISON_JOB = "model_comparison";

/** A run or result, with the request it was started with. */
export interface ComparisonRun {
  id: string;
  request: ComparisonRequest;
}

/** What the page opens on: a run to watch, the last result, or neither. */
export interface ComparisonState {
  running: ComparisonRun | null;
  finished: (ComparisonRun & { result: ComparisonResult }) | null;
  /** Why the last run failed, for a page that was not open to hear it. */
  failure: string | null;
}

export const NO_COMPARISON: ComparisonState = { running: null, finished: null, failure: null };

export const comparisonsApi = {
  start: (request: ComparisonRequest) =>
    api.post<{ job_id: string }>("/api/comparisons", request),

  /** Removes the result and its crops for good. */
  close: (id: string) => api.delete<void>(`/api/comparisons/${id}`),

  cropUrl: (id: string, image: number, box: number) =>
    `${API_BASE_URL}/api/comparisons/${id}/crops/${image}/${box}`,

  /** Read from the job list, so it is the same after a restart. A closed
   *  comparison keeps its job row but answers 404. */
  current: async (): Promise<ComparisonState> => {
    const { running, completed, failure } = currentComparison(
      await jobsApi.list({ type: COMPARISON_JOB }),
    );
    // A start removes the result before it, so a failed run has none to show.
    if (running || failure || !completed) return { running, finished: null, failure };
    try {
      const result = await api.get<ComparisonResult>(`/api/comparisons/${completed.id}`);
      return { running: null, finished: { ...completed, result }, failure: null };
    } catch (e) {
      if (e instanceof ApiError && e.status === 404) return NO_COMPARISON;
      throw e;
    }
  },
};

/**
 * Distance estimation: the reference of a deployment, and the run.
 * Routes in backend/app/api/routers/distance.py.
 */

import { ApiError, api } from "../lib/api-client";
import type {
  DistanceCheckResponse,
  DistanceFileFilter,
  DistanceFileItem,
  DistanceReference,
  DistanceReferenceInput,
  DistanceReferenceState,
} from "./types";

const base = (deploymentId: string) =>
  `/api/deployments/${deploymentId}/distance-reference`;

export const distanceApi = {
  getReference: (deploymentId: string) =>
    api.get<DistanceReferenceState>(base(deploymentId)),

  /** The deployment's photos and videos, oldest first. */
  listFiles: (deploymentId: string, filter: DistanceFileFilter) =>
    api.get<DistanceFileItem[]>(`${base(deploymentId)}/files?filter=${filter}`),

  /** Fit the points with the depth model. A few seconds. */
  check: (deploymentId: string, body: DistanceReferenceInput) =>
    api.post<DistanceCheckResponse>(`${base(deploymentId)}/check`, body),

  save: (deploymentId: string, body: DistanceReference) =>
    api.put<void>(base(deploymentId), body),

  remove: (deploymentId: string) => api.delete<void>(base(deploymentId)),

  /** Start a distance run for one deployment, or for every deployment
   * with files to estimate. The progress comes over the job's WebSocket. */
  estimate: (projectId: string, deploymentId?: string) =>
    api.post<{ job_id: string }>(`/api/projects/${projectId}/distances/estimate`, {
      deployment_id: deploymentId ?? null,
    }),
};

/** The model a refused Check or run asks to set up, with what its setup
 * will do. */
export interface ModelSetupRequest {
  modelId: string;
  needs_weights: boolean;
  needs_env: boolean;
}

/** What a refused Check or run asks to set up, or null for any other
 * error. */
export function modelSetupRequired(err: unknown): ModelSetupRequest | null {
  if (!(err instanceof ApiError) || err.status !== 409) return null;
  const detail = err.detail as {
    error_kind?: unknown;
    model_id?: unknown;
    needs_weights?: unknown;
    needs_env?: unknown;
  } | null;
  if (detail?.error_kind !== "model_setup_required" || typeof detail.model_id !== "string") {
    return null;
  }
  return {
    modelId: detail.model_id,
    needs_weights: detail.needs_weights === true,
    needs_env: detail.needs_env === true,
  };
}

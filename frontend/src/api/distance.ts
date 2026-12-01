/**
 * Distance estimation: the reference of a deployment.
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
};

/** The model a refused Check asks to set up, or null for any other error. */
export function modelSetupRequired(err: unknown): string | null {
  if (!(err instanceof ApiError) || err.status !== 409) return null;
  const detail = err.detail as { error_kind?: unknown; model_id?: unknown } | null;
  return detail?.error_kind === "model_setup_required" && typeof detail.model_id === "string"
    ? detail.model_id
    : null;
}

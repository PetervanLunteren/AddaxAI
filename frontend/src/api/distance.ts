/**
 * Distance estimation: the reference of a deployment, and the run.
 * Routes in backend/app/api/routers/distance.py.
 */

import { t } from "i18next";
import { ApiError, api } from "../lib/api-client";
import { streamNdjson } from "../lib/ndjson-stream";
import type {
  DistanceCheckResponse,
  DistanceFileItem,
  DistanceReference,
  DistanceReferenceInput,
  DistanceReferenceState,
  SetupModel,
} from "./types";

/** How far a Check is: pictures the model has seen, of how many. Both 0
 * while the model is still loading. */
export interface DistanceCheckProgress {
  type: "progress";
  done: number;
  total: number;
}

const base = (deploymentId: string) =>
  `/api/deployments/${deploymentId}/distance-reference`;

export const distanceApi = {
  getReference: (deploymentId: string) =>
    api.get<DistanceReferenceState>(base(deploymentId)),

  /** The deployment's photos and videos, oldest first. */
  listFiles: (deploymentId: string) =>
    api.get<DistanceFileItem[]>(`${base(deploymentId)}/files`),

  /** Fit the points with the depth model: seconds, or longer with points
   * on many pictures. `onProgress` hears how far it is. Aborting `signal`
   * ends the request, and the backend then ends the model's script. */
  check: (
    deploymentId: string,
    body: DistanceReferenceInput,
    onProgress: (progress: DistanceCheckProgress) => void,
    signal: AbortSignal,
  ) =>
    streamNdjson<DistanceCheckResponse, DistanceCheckProgress>(
      `${base(deploymentId)}/check`,
      body,
      onProgress,
      signal,
    ),

  save: (deploymentId: string, body: DistanceReference) =>
    api.put<void>(base(deploymentId), body),

  remove: (deploymentId: string) => api.delete<void>(base(deploymentId)),

  /** Start a distance run for these deployments: one from a row, or a
   * selection of the table. Those without files to estimate are skipped.
   * The progress comes over the job's WebSocket. */
  estimate: (projectId: string, deploymentIds: string[]) =>
    api.post<{ job_id: string }>(`/api/projects/${projectId}/distances/estimate`, {
      deployment_ids: deploymentIds,
    }),
};

/** The depth model a refused Check or run asks to set up, as the setup
 * window takes it, or null for any other error. */
export function modelSetupRequired(err: unknown): SetupModel | null {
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
    model_id: detail.model_id,
    friendly_name: t("distance.depthModel", "Depth model for distance estimation"),
    emoji: "📏",
    needs_weights: detail.needs_weights === true,
    needs_env: detail.needs_env === true,
  };
}

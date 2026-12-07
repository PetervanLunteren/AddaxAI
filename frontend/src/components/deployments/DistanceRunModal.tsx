/**
 * The progress window of a distance run.
 *
 * The same window as an analysis: the shared `RunProgress` with one
 * "Distance" row, blocking the app until the run ends. Only the title and
 * the end summary are its own. It lives in the project layout and opens
 * on the job id in `useDistanceRun`; after a reload it finds a running
 * distance job of the project by itself.
 */

import { useEffect, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";

import { deploymentsApi } from "../../api/deployments";
import { jobsApi } from "../../api/jobs";
import { useTaskProgress } from "../../hooks/useTaskProgress";
import { DISTANCE_JOB, useDistanceRun } from "../../lib/distance-run";
import { invalidateProjectData } from "../../lib/invalidate-project";
import { logger } from "../../lib/logger";
import { basename } from "../../lib/path-utils";
import { RunProgress } from "../analyses/RunProgress";
import { Button } from "../ui/button";
import { Callout } from "../ui/callout";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "../ui/dialog";

/** The job's result, as `workers/distance_worker.py` stores it. */
interface DistanceResult {
  deployments: number;
  files: number;
  failed_files: number;
  /** The first of the failed files, from the deployment's folder on, with
   *  the reason in plain words. The rest are only counted. */
  unread_files: { path: string; reason: string }[];
  failed_deployments: { deployment_id: string; error: string }[];
}

const NO_RESULT: DistanceResult = {
  deployments: 0,
  files: 0,
  failed_files: 0,
  unread_files: [],
  failed_deployments: [],
};

type Outcome =
  | { kind: "completed"; result: DistanceResult }
  | { kind: "failed"; message: string }
  | { kind: "cancelled" };

const ROWS = [{ label: "Distance", phase: "distance" as const }];

const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;

export function DistanceRunModal({ projectId }: { projectId: string }) {
  const queryClient = useQueryClient();
  const { jobId, open, close } = useDistanceRun();
  const [outcome, setOutcome] = useState<Outcome | null>(null);
  const [isCancelling, setIsCancelling] = useState(false);

  useEffect(() => {
    setOutcome(null);
    setIsCancelling(false);
  }, [jobId]);

  // After a reload no page knows about the run: find it again.
  useEffect(() => {
    let current = true;
    jobsApi
      .list({ project_id: projectId, type: DISTANCE_JOB, status: "running" })
      .then((jobs) => {
        if (current && jobs.length > 0 && !useDistanceRun.getState().jobId) open(jobs[0].id);
      })
      .catch((err) => logger.error("Could not look for a running distance run", { err: String(err) }));
    return () => {
      current = false;
    };
  }, [projectId, open]);

  const ended = (next: Outcome) => {
    setOutcome(next);
    setIsCancelling(false);
    invalidateProjectData(queryClient, projectId);
  };
  const progress = useTaskProgress({
    taskId: jobId,
    // A run from before the backend sent its result to a late window has
    // none: every field then has its empty value, and nothing is undefined.
    onComplete: (data) =>
      ended({ kind: "completed", result: { ...NO_RESULT, ...(data as Partial<DistanceResult>) } }),
    onError: (message) => ended({ kind: "failed", message }),
    onCancelled: () => ended({ kind: "cancelled" }),
  });

  // The folder names of deployments that failed, for the summary.
  const { data: deployments } = useQuery({
    queryKey: ["deployments", projectId],
    queryFn: () => deploymentsApi.list({ projectId }),
    enabled: outcome?.kind === "completed" && outcome.result.failed_deployments.length > 0,
  });
  const folderOf = (id: string) => {
    const path = deployments?.find((d) => d.id === id)?.folder_path;
    return path ? basename(path) : "A deployment";
  };

  if (!jobId) return null;

  const title =
    outcome?.kind === "completed"
      ? "Distances estimated"
      : outcome?.kind === "cancelled"
        ? "Distance estimation cancelled"
        : outcome?.kind === "failed"
          ? "Distance estimation failed"
          : isCancelling
            ? "Cancelling..."
            : "Estimating distances";

  return (
    <Dialog open onOpenChange={outcome ? (o) => !o && close() : undefined}>
      <DialogContent className="sm:max-w-xl [&>button.absolute]:hidden">
        <DialogHeader>
          <DialogTitle>{title}</DialogTitle>
          <DialogDescription>
            {outcome?.kind === "completed"
              ? `${plural(outcome.result.files, "file")} measured in ${plural(outcome.result.deployments, "deployment")}.`
              : outcome?.kind === "cancelled"
                ? "The distances measured so far are kept. Estimate again to do the rest."
                : outcome?.kind === "failed"
                  ? outcome.message
                  : "AddaxAI is measuring how far each detection is from the camera."}
          </DialogDescription>
        </DialogHeader>

        <div className="space-y-3">
          {!outcome && (
            <RunProgress
              progress={progress}
              isWaiting={false}
              isCancelling={isCancelling}
              runName="distance estimation"
              stoppingText="Stopping the distance estimation..."
              rows={ROWS}
            />
          )}
          {outcome?.kind === "completed" && outcome.result.failed_files > 0 && (
            <Callout variant="warning">
              {plural(outcome.result.failed_files, "file")} could not be measured and{" "}
              {outcome.result.failed_files === 1 ? "keeps" : "keep"} no distance. The next run
              tries again.
              <ul className="mt-2 space-y-0.5">
                {outcome.result.unread_files.map((f) => (
                  // Only the path may break anywhere: the reason is words.
                  <li key={f.path}>
                    <span className="break-all font-mono">{f.path}</span>: {f.reason}
                  </li>
                ))}
                {outcome.result.failed_files > outcome.result.unread_files.length && (
                  <li>
                    and {outcome.result.failed_files - outcome.result.unread_files.length} more
                  </li>
                )}
              </ul>
            </Callout>
          )}
          {outcome?.kind === "completed" &&
            outcome.result.failed_deployments.map((f) => (
              <Callout key={f.deployment_id} variant="error">
                {folderOf(f.deployment_id)}: {f.error}
              </Callout>
            ))}
        </div>

        {outcome ? (
          <DialogFooter>
            <Button variant="outline" onClick={close}>
              Close
            </Button>
          </DialogFooter>
        ) : !isCancelling ? (
          <DialogFooter>
            <Button
              variant="outline"
              onClick={() => {
                setIsCancelling(true);
                progress.cancel();
              }}
            >
              Cancel
            </Button>
          </DialogFooter>
        ) : null}
      </DialogContent>
    </Dialog>
  );
}

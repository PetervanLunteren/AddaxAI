/**
 * Queue Card Component
 *
 * Displays list of deployment queue entries.
 * Shows count and "Run queue" button at bottom.
 * Simple vertical list layout (not kanban).
 */

import { t } from "i18next";
import { useEffect, useRef, useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { Play, Loader2, ListTodo, Eye, EyeOff } from "lucide-react";
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { deploymentQueueApi } from "@/api/deployment-queue";
import { jobsApi } from "@/api/jobs";
import { projectsApi } from "@/api/projects";
import { invalidateProjectData } from "@/lib/invalidate-project";
import { useModelSetupGate } from "@/lib/model-setup-gate";
import { QueueItem } from "./QueueItem";
import { RunQueueModal } from "./RunQueueModal";

interface QueueCardProps {
  projectId: string;
}

export function QueueCard({ projectId }: QueueCardProps) {
  const queryClient = useQueryClient();
  const [showRunModal, setShowRunModal] = useState(false);
  const [jobIds, setJobIds] = useState<string[]>([]);
  const [runQueueEntryIds, setRunQueueEntryIds] = useState<string[]>([]);
  const [processingCount, setProcessingCount] = useState(0);
  const [showAllStatuses, setShowAllStatuses] = useState(false);

  // Fetch queue entries
  const { data: entries, isLoading } = useQuery({
    queryKey: ["deployment-queue", projectId],
    queryFn: () => deploymentQueueApi.list(projectId),
    // Only poll when there are deployments being processed
    refetchInterval: (query) => {
      const hasProcessing = query.state.data?.some(
        (entry) => entry.status === "processing"
      );
      return hasProcessing ? 5000 : false;
    },
  });

  // Re-attach to a run already under way: the page was left, reloaded
  // or opened in another tab while the worker runs. The queue shows the
  // entry as processing; the running job is found through the jobs API
  // and the modal opens on it, where the socket replays the current
  // state. Until 2026-11-02 the run went on unseen, with no progress and
  // no cancel until it finished or failed. Once per mount: a modal the
  // person closed must not reopen on the next poll.
  const reattachedRef = useRef(false);
  useEffect(() => {
    const processing = (entries ?? []).filter((e) => e.status === "processing");
    if (processing.length === 0 || showRunModal || reattachedRef.current) return;
    reattachedRef.current = true;
    jobsApi
      .list({ project_id: projectId, type: "deployment_analysis", status: "running" })
      .then((jobs) => {
        if (jobs.length === 0) return;
        setJobIds([jobs[0].id]);
        setRunQueueEntryIds(processing.map((e) => e.id));
        setProcessingCount(processing.length);
        setShowRunModal(true);
      })
      .catch((error) => console.error("[QueueCard] re-attach failed:", error));
  }, [entries, showRunModal, projectId]);

  // Delete mutation
  const deleteMutation = useMutation({
    mutationFn: (id: string) => deploymentQueueApi.remove(id),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["deployment-queue", projectId] });
    },
  });

  // Process queue mutation
  const processQueueMutation = useMutation({
    mutationFn: () => deploymentQueueApi.process({ project_id: projectId }),
    onSuccess: (data) => {
      // Fire-and-forget invalidation so we don't block the mutation resolve
      void queryClient.invalidateQueries({ queryKey: ["deployment-queue", projectId] });
      return data;
    },
  });

  const handleDelete = async (id: string) => {
    await deleteMutation.mutateAsync(id);
  };

  const handleRunQueue = async () => {
    const pendingCount = entries?.filter((e) => e.status === "pending").length || 0;
    // The button is disabled without pending entries; this only guards a
    // stale click between a refetch and the re-render.
    if (pendingCount === 0) return;

    // Pre-flight: refuse to start if any of this project's configured
    // models is missing weights or env. The dialog (rendered in
    // AppLayout) will surface the per-model setup buttons; we force it
    // open in case the user dismissed it earlier this session.
    try {
      const readiness = await queryClient.fetchQuery({
        queryKey: ["project-model-readiness", projectId],
        queryFn: () => projectsApi.getModelReadiness(projectId),
        staleTime: 0,
      });
      if (!readiness.ready) {
        useModelSetupGate.getState().requestOpen();
        toast.warning(
          t("queue.run.needSetup", "Some models for this project need setup before you can run analyses."),
        );
        return;
      }
    } catch (error) {
      console.error("[QueueCard] readiness check failed:", error);
      // If the check itself fails we let the user proceed; the worker's
      // own preflight will catch a missing model with a clear error.
    }

    try {
      setProcessingCount(pendingCount);
      const result = await processQueueMutation.mutateAsync();
      setJobIds(result.job_ids);
      setRunQueueEntryIds(result.queue_entry_ids);
      setShowRunModal(true);
    } catch (error) {
      console.error("[QueueCard] Failed to process queue:", error);
      const message = error instanceof Error ? error.message : String(error);
      toast.error(t("queue.run.failed", "Failed to start processing: {{reason}}", { reason: message }));
    }
  };

  const pendingCount = entries?.filter((e) => e.status === "pending").length || 0;
  const hasPending = pendingCount > 0;
  const otherCount = (entries?.length || 0) - pendingCount;
  const visibleEntries = showAllStatuses
    ? (entries || [])
    : (entries || []).filter((e) => e.status === "pending");

  if (isLoading) {
    return (
      <Card>
        <CardContent className="pt-6">
          <div className="flex items-center justify-center py-12">
            <Loader2 className="h-8 w-8 text-muted-foreground animate-spin" />
          </div>
        </CardContent>
      </Card>
    );
  }

  return (
    <>
      <Card>
        {/* Only the title shares a row with the button. The description stays
            a direct child of CardHeader so it keeps the standard title-to-
            caption gap (space-y-1.5) and the full card width, matching every
            other card. Nesting it inside the flex row silently drops both. */}
        <CardHeader>
          <div className="flex items-center justify-between gap-3">
            <CardTitle>{t("queue.card.title", "Analysis queue")}</CardTitle>
            {/* -my-1.5 cancels the button's extra height, so the caption does
                not shift down by 12px the moment this button appears. Same
                reason as the Import button on the New deployment card. */}
            {otherCount > 0 && (
              <Button
                variant="ghost"
                size="sm"
                className="shrink-0 -my-1.5"
                onClick={() => setShowAllStatuses((v) => !v)}
              >
                {showAllStatuses ? (
                  <>
                    <EyeOff className="h-4 w-4 mr-2" />
                    {t("queue.card.hide", "Hide {{number}}", { number: otherCount })}
                  </>
                ) : (
                  <>
                    <Eye className="h-4 w-4 mr-2" />
                    {t("queue.card.showMore", "Show {{number}} more", { number: otherCount })}
                  </>
                )}
              </Button>
            )}
          </div>
          <CardDescription>
            {entries && entries.length > 0 ? (
              <span>
                {t("queue.card.pending", {
                  count: pendingCount,
                  defaultValue_one: "{{count}} deployment pending",
                  defaultValue_other: "{{count}} deployments pending",
                })}
              </span>
            ) : (
              <span>{t("queue.card.empty", "No deployments in queue yet")}</span>
            )}
          </CardDescription>
        </CardHeader>

        <CardContent>
          {visibleEntries.length > 0 ? (
            <div className="scroll-shade space-y-3 max-h-[500px] overflow-y-auto border border-border rounded-lg p-3">
              {visibleEntries.map((entry) => (
                <QueueItem key={entry.id} entry={entry} onDelete={handleDelete} />
              ))}
            </div>
          ) : (
            <div className="border border-border rounded-lg p-3">
              <div className="text-center py-12 text-muted-foreground">
                <ListTodo className="h-12 w-12 mx-auto mb-3 text-muted-foreground/50" />
                <p className="text-sm">{t("queue.list.empty", "No deployments in queue")}</p>
                <p className="text-xs mt-1">{t("queue.list.emptyHelp", "Add deployments using the form on the left")}</p>
              </div>
            </div>
          )}
        </CardContent>

        <CardFooter>
          <Button
            onClick={handleRunQueue}
            disabled={!hasPending}
            className="w-full"
            size="lg"
          >
            <Play className="h-4 w-4 mr-2" />
            {t("queue.run.button", "Run queue ({{number}})", { number: pendingCount })}
          </Button>
        </CardFooter>
      </Card>

      {/* Run queue modal */}
      <RunQueueModal
        open={showRunModal}
        onOpenChange={setShowRunModal}
        queueCount={processingCount}
        jobIds={jobIds}
        projectId={projectId}
        queueEntryIds={runQueueEntryIds}
        onAnalysisComplete={() => invalidateProjectData(queryClient, projectId)}
      />
    </>
  );
}
